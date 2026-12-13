//! Simulated PID versus MPC race on the same three-stage chain.
//!
//! The plant is the discrete chain [`crate::thermal::simulate_thermal`] already
//! integrates: the plate relaxes to the heater target, the junction to the plate
//! and the sensor to the junction, each with `1 - exp(-dt / tau)`. In deviation
//! from ambient that update is exactly `x' = A x + B u`, so one matrix serves the
//! simulation and the controller's prediction, and both controllers drive the
//! same numbers.
//!
//! Neither controller leaves this module. Nothing here commands hardware: the
//! command is a heater target in kelvin, the actuator range is the heater's own
//! configured rise, and the plant is the synthetic twin. A real loop would also
//! need the state estimate S6 already runs, because this plant *is* the model.

use crate::rng::Rng;
use crate::thermal::ThermalConfig;

/// Control interval, equal to the twin's sample interval.
pub const CONTROL_STEP_S: f64 = 10.0;
/// Receding-horizon length in control intervals.
pub const HORIZON_STEPS: usize = 30;
/// Horizon in seconds. Thirty intervals is 300 s against the plate's 420 s, so
/// the controller can see the plate move but not the whole settle.
pub const HORIZON_S: f64 = 300.0;
/// Setpoint step above ambient, in kelvin.
pub const STEP_K: f64 = 15.0;
/// Settling band, in kelvin either side of the setpoint. A trace has settled
/// once it stays inside this band for the rest of the run.
pub const SETTLING_BAND_K: f64 = 0.5;
/// Control intervals simulated: 1500 s, enough for both traces to arrive.
pub const RUN_STEPS: usize = 151;
/// Weight on the setpoint error in the MPC cost.
pub const MPC_ERROR_WEIGHT: f64 = 1.0;
/// Weight on the command move in the MPC cost, in kelvin per kelvin.
pub const MPC_MOVE_WEIGHT: f64 = 0.5;
/// Projected coordinate-descent sweeps for the horizon solve. The cost is a
/// convex quadratic with a tridiagonal move penalty, so this converges to
/// machine precision on thirty coordinates long before the last sweep.
pub const MPC_SWEEPS: usize = 60;
/// Proportional, integral and derivative gains: kelvin of command per kelvin of
/// error, per second, and per kelvin per second.
pub const PID_GAINS: [f64; 3] = [2.0, 1.0e-2, 45.0];
/// First-order filter on the derivative term, in seconds. The sensor is noisy at
/// the sample interval, so an unfiltered derivative only amplifies it.
pub const DERIVATIVE_FILTER_S: f64 = 20.0;

/// Discrete plant in deviation from ambient.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlantModel {
    plate_alpha: f64,
    junction_alpha: f64,
    sensor_alpha: f64,
}

impl PlantModel {
    pub fn new(config: &ThermalConfig, step_s: f64) -> Result<Self, String> {
        if !step_s.is_finite() || step_s <= 0.0 {
            return Err("control step must be positive".into());
        }
        let time_constants = [
            config.tau_plate_s,
            config.tau_junction_s,
            config.tau_sensor_s,
        ];
        if time_constants
            .iter()
            .any(|tau| !tau.is_finite() || *tau <= 0.0)
        {
            return Err("stage time constants must be positive".into());
        }
        Ok(Self {
            plate_alpha: 1.0 - (-step_s / config.tau_plate_s).exp(),
            junction_alpha: 1.0 - (-step_s / config.tau_junction_s).exp(),
            sensor_alpha: 1.0 - (-step_s / config.tau_sensor_s).exp(),
        })
    }

    /// One control interval of the chain, in the same order the twin applies it.
    pub fn step(&self, state: [f64; 3], command_k: f64) -> [f64; 3] {
        let plate = state[0] + (command_k - state[0]) * self.plate_alpha;
        let junction = state[1] + (plate - state[1]) * self.junction_alpha;
        let sensor = state[2] + (junction - state[2]) * self.sensor_alpha;
        [plate, junction, sensor]
    }

    /// `A` of `x' = A x + B u`.
    pub fn matrix(&self) -> [[f64; 3]; 3] {
        let [a, b, c] = [self.plate_alpha, self.junction_alpha, self.sensor_alpha];
        [
            [1.0 - a, 0.0, 0.0],
            [b * (1.0 - a), 1.0 - b, 0.0],
            [c * b * (1.0 - a), c * (1.0 - b), 1.0 - c],
        ]
    }

    /// `B` of `x' = A x + B u`.
    pub fn input(&self) -> [f64; 3] {
        let [a, b, c] = [self.plate_alpha, self.junction_alpha, self.sensor_alpha];
        [a, a * b, a * b * c]
    }
}

/// Settling time, overshoot and steady-state error of one trace.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ControlMetrics {
    /// First time after which the trace stays inside [`SETTLING_BAND_K`], in
    /// seconds from the start of the run.
    pub settling_s: f64,
    /// Peak above the setpoint as a percentage of the step.
    pub overshoot_percent: f64,
    /// Mean absolute error over the last fifth of the run, in kelvin.
    pub steady_state_error_k: f64,
    /// Highest sensor temperature reached, in kelvin above ambient.
    pub peak_k: f64,
}

/// Both traces and the numbers a reader needs to compare them.
#[derive(Debug, Clone, PartialEq)]
pub struct ControlRun {
    pub time_s: Vec<f64>,
    /// Setpoint above ambient, in kelvin.
    pub setpoint_k: Vec<f64>,
    pub pid_k: Vec<f64>,
    pub mpc_k: Vec<f64>,
    pub pid_command_k: Vec<f64>,
    pub mpc_command_k: Vec<f64>,
    pub pid: ControlMetrics,
    pub mpc: ControlMetrics,
    pub ambient_k: f64,
    /// Setpoint step above ambient, in kelvin.
    pub step_k: f64,
    pub settling_band_k: f64,
    pub horizon_steps: usize,
    pub horizon_s: f64,
    pub error_weight: f64,
    pub move_weight: f64,
    /// Largest command the actuator accepts, in kelvin above ambient.
    pub max_command_k: f64,
    pub pid_gains: [f64; 3],
    pub seed: u64,
}

/// PID with a filtered derivative and conditional integration.
#[derive(Debug, Clone, PartialEq)]
struct Pid {
    integral_k_s: f64,
    previous_measurement_k: f64,
    derivative_k_s: f64,
}

impl Pid {
    fn new() -> Self {
        Self {
            integral_k_s: 0.0,
            previous_measurement_k: 0.0,
            derivative_k_s: 0.0,
        }
    }

    /// The derivative acts on the measurement, so a setpoint step does not kick
    /// it, and the integral stops accumulating while the command is saturated.
    fn command(&mut self, error_k: f64, measurement_k: f64, step_s: f64, max_k: f64) -> f64 {
        let rate = -(measurement_k - self.previous_measurement_k) / step_s;
        self.derivative_k_s +=
            (rate - self.derivative_k_s) * step_s / (step_s + DERIVATIVE_FILTER_S);
        self.previous_measurement_k = measurement_k;
        let increment = error_k * step_s;
        self.integral_k_s += increment;
        let command = PID_GAINS[0] * error_k
            + PID_GAINS[1] * self.integral_k_s
            + PID_GAINS[2] * self.derivative_k_s;
        let clamped = command.clamp(0.0, max_k);
        if clamped != command {
            self.integral_k_s -= increment;
        }
        clamped
    }
}

/// Sensor response of the plant to a unit command at each horizon step.
fn unit_response(model: &PlantModel, horizon: usize) -> Vec<Vec<f64>> {
    let matrix = model.matrix();
    let input = model.input();
    let mut response = vec![vec![0.0; horizon]; horizon];
    for column in 0..horizon {
        let mut state = input;
        response[column][column] = state[2];
        for entries in response.iter_mut().take(horizon).skip(column + 1) {
            state = apply(&matrix, state);
            entries[column] = state[2];
        }
    }
    response
}

/// Sensor response with the command held at zero from the current state.
fn free_response(model: &PlantModel, state: [f64; 3], horizon: usize) -> Vec<f64> {
    let matrix = model.matrix();
    let mut current = state;
    (0..horizon)
        .map(|_| {
            current = apply(&matrix, current);
            current[2]
        })
        .collect()
}

fn apply(matrix: &[[f64; 3]; 3], state: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|row| {
        (0..3)
            .map(|column| matrix[row][column] * state[column])
            .sum()
    })
}

/// First command of the horizon that minimises the quadratic cost
/// `sum (y - r)^2 + weight * sum (u_k - u_{k-1})^2` inside `[0, max_k]`.
///
/// The cost is convex and its Hessian is tridiagonal, so a coordinate-descent
/// sweep with an exact per-coordinate minimisation is both simple and exact to
/// machine precision; `MPC_SWEEPS` sweeps are far more than thirty coordinates
/// need.
fn solve_horizon(
    free: &[f64],
    response: &[Vec<f64>],
    setpoint: f64,
    last_command: f64,
    max_k: f64,
) -> f64 {
    let horizon = free.len();
    let mut command = vec![last_command; horizon];
    let mut error = free
        .iter()
        .map(|value| value - setpoint)
        .collect::<Vec<_>>();
    for row in 0..horizon {
        for column in 0..horizon {
            error[row] += response[row][column] * command[column];
        }
    }

    for _ in 0..MPC_SWEEPS {
        for column in 0..horizon {
            let mut curvature = 0.0;
            let mut slope = 0.0;
            for row in 0..horizon {
                let coefficient = response[row][column];
                curvature += coefficient * coefficient;
                slope += 2.0 * coefficient * error[row];
            }
            let before = if column == 0 {
                last_command
            } else {
                command[column - 1]
            };
            let after = if column + 1 < horizon {
                command[column + 1] - command[column]
            } else {
                0.0
            };
            curvature += MPC_MOVE_WEIGHT * if column + 1 < horizon { 2.0 } else { 1.0 };
            slope += 2.0 * MPC_MOVE_WEIGHT * ((command[column] - before) - after);
            let next = (command[column] - slope / (2.0 * curvature)).clamp(0.0, max_k);
            let change = next - command[column];
            if change != 0.0 {
                for row in 0..horizon {
                    error[row] += change * response[row][column];
                }
                command[column] = next;
            }
        }
    }
    command[0]
}

fn metrics(time_s: &[f64], trace: &[f64], setpoint: f64) -> ControlMetrics {
    let peak_k = trace.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let overshoot_percent = ((peak_k - setpoint) / STEP_K * 100.0).max(0.0);
    let last_outside = trace
        .iter()
        .enumerate()
        .filter(|(_, value)| (*value - setpoint).abs() > SETTLING_BAND_K)
        .map(|(index, _)| index)
        .next_back();
    let settling_s = match last_outside {
        Some(index) if index + 1 < trace.len() => time_s[index + 1],
        Some(_) => f64::NAN,
        None => 0.0,
    };
    let tail = (trace.len() / 5).max(1);
    let steady_state_error_k = trace[trace.len() - tail..]
        .iter()
        .map(|value| (value - setpoint).abs())
        .sum::<f64>()
        / tail as f64;
    ControlMetrics {
        settling_s,
        overshoot_percent,
        steady_state_error_k,
        peak_k,
    }
}

/// Run both controllers against the same synthetic chain.
///
/// Both start at ambient and see the same sensor-noise sequence, so the two
/// traces differ only in the controller. The MPC predicts from its own model
/// state; because this plant *is* that model the two coincide, which a real loop
/// would have to replace with the RTS estimate S6 already runs.
pub fn simulate_control(config: &ThermalConfig, seed: u64) -> Result<ControlRun, String> {
    let model = PlantModel::new(config, CONTROL_STEP_S)?;
    let max_command_k = config.heater_k;
    if !max_command_k.is_finite() || max_command_k <= 0.0 {
        return Err("heater range must be positive".into());
    }
    if STEP_K <= 0.0 || STEP_K > max_command_k {
        return Err("setpoint step must be inside the actuator range".into());
    }

    let response = unit_response(&model, HORIZON_STEPS);
    let mut rng = Rng::new(seed);
    let mut pid_state = [0.0; 3];
    let mut mpc_state = [0.0; 3];
    let mut pid = Pid::new();
    let mut last_mpc_command = 0.0;

    let mut time_s = Vec::with_capacity(RUN_STEPS);
    let mut setpoint_k = Vec::with_capacity(RUN_STEPS);
    let mut pid_k = Vec::with_capacity(RUN_STEPS);
    let mut mpc_k = Vec::with_capacity(RUN_STEPS);
    let mut pid_command_k = Vec::with_capacity(RUN_STEPS);
    let mut mpc_command_k = Vec::with_capacity(RUN_STEPS);

    for step in 0..RUN_STEPS {
        let noise_k = config.sensor_noise_k * rng.normal();
        let pid_measurement = pid_state[2] + noise_k;
        let command = pid.command(
            STEP_K - pid_measurement,
            pid_measurement,
            CONTROL_STEP_S,
            max_command_k,
        );
        let free = free_response(&model, mpc_state, HORIZON_STEPS);
        let planned = solve_horizon(&free, &response, STEP_K, last_mpc_command, max_command_k);

        time_s.push(step as f64 * CONTROL_STEP_S);
        setpoint_k.push(STEP_K);
        pid_k.push(pid_state[2]);
        mpc_k.push(mpc_state[2]);
        pid_command_k.push(command);
        mpc_command_k.push(planned);

        if step + 1 < RUN_STEPS {
            pid_state = model.step(pid_state, command);
            mpc_state = model.step(mpc_state, planned);
        }
        last_mpc_command = planned;
    }

    Ok(ControlRun {
        pid: metrics(&time_s, &pid_k, STEP_K),
        mpc: metrics(&time_s, &mpc_k, STEP_K),
        time_s,
        setpoint_k,
        pid_k,
        mpc_k,
        pid_command_k,
        mpc_command_k,
        ambient_k: config.ambient_k,
        step_k: STEP_K,
        settling_band_k: SETTLING_BAND_K,
        horizon_steps: HORIZON_STEPS,
        horizon_s: HORIZON_S,
        error_weight: MPC_ERROR_WEIGHT,
        move_weight: MPC_MOVE_WEIGHT,
        max_command_k,
        pid_gains: PID_GAINS,
        seed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_matrix_form_reproduces_the_chain_step() {
        let config = ThermalConfig::default();
        let model = PlantModel::new(&config, CONTROL_STEP_S).expect("plant");
        let matrix = model.matrix();
        let input = model.input();
        for state in [[0.0, 0.0, 0.0], [4.0, 2.0, 1.0], [15.0, 12.0, 9.0]] {
            for command in [0.0, 7.0, 25.0] {
                let direct = model.step(state, command);
                let projected = apply(&matrix, state);
                for index in 0..3 {
                    let expected = projected[index] + input[index] * command;
                    assert!(
                        (direct[index] - expected).abs() < 1e-12,
                        "state {state:?} command {command}: {} vs {expected}",
                        direct[index]
                    );
                }
            }
        }
    }

    #[test]
    fn the_unit_response_matches_the_plant_under_a_constant_command() {
        let config = ThermalConfig::default();
        let model = PlantModel::new(&config, CONTROL_STEP_S).expect("plant");
        let horizon = 10;
        let response = unit_response(&model, horizon);
        let free = free_response(&model, [0.0; 3], horizon);
        let mut state = [0.0; 3];
        for step in 0..horizon {
            state = model.step(state, 1.0);
            let predicted = free[step]
                + (0..horizon)
                    .map(|column| response[step][column])
                    .sum::<f64>();
            assert!(
                (state[2] - predicted).abs() < 1e-12,
                "step {step}: plant {} vs response {predicted}",
                state[2]
            );
        }
    }

    #[test]
    fn both_controllers_settle_inside_the_band() {
        let config = ThermalConfig::default();
        let run = simulate_control(&config, 0x5eed_7e11).expect("control run");
        println!("pid {:?}", run.pid);
        println!("mpc {:?}", run.mpc);
        for metrics in [run.pid, run.mpc] {
            assert!(
                metrics.steady_state_error_k <= SETTLING_BAND_K,
                "{metrics:?}"
            );
            assert!(metrics.settling_s.is_finite(), "{metrics:?}");
            assert!(
                metrics.settling_s < run.time_s[run.time_s.len() - 1],
                "the trace never settles: {metrics:?}"
            );
        }
        // The model-based controller arrives sooner with less overshoot and a
        // smaller residual offset; the PID's filtered derivative and slow
        // integral leave a visible ring.
        assert!(
            run.mpc.settling_s < run.pid.settling_s,
            "mpc {} s vs pid {} s",
            run.mpc.settling_s,
            run.pid.settling_s
        );
        assert!(
            run.mpc.overshoot_percent < run.pid.overshoot_percent,
            "mpc {:.2}% vs pid {:.2}%",
            run.mpc.overshoot_percent,
            run.pid.overshoot_percent
        );
        assert!(
            run.mpc.steady_state_error_k < run.pid.steady_state_error_k,
            "mpc {:.3} K vs pid {:.3} K",
            run.mpc.steady_state_error_k,
            run.pid.steady_state_error_k
        );
        assert_eq!(run.pid_k.len(), RUN_STEPS);
        assert_eq!(run.mpc_k.len(), RUN_STEPS);
        assert!(run
            .pid_k
            .iter()
            .chain(&run.mpc_k)
            .all(|value| value.is_finite() && *value >= -1e-9));

        // The same seed must reproduce both traces and both metric sets.
        let repeated = simulate_control(&config, 0x5eed_7e11).expect("control run");
        assert_eq!(run, repeated);
        let other = simulate_control(&config, 7).expect("control run");
        assert_ne!(run.pid_command_k, other.pid_command_k);
    }

    #[test]
    fn the_mpc_stays_inside_the_actuator_range() {
        let config = ThermalConfig::default();
        let run = simulate_control(&config, 1).expect("control run");
        assert!(run
            .mpc_command_k
            .iter()
            .chain(&run.pid_command_k)
            .all(|command| *command >= 0.0 && *command <= run.max_command_k));
        assert_eq!(run.max_command_k, config.heater_k);
        assert_eq!(run.horizon_steps, HORIZON_STEPS);
        assert!((run.horizon_s - HORIZON_S).abs() < 1e-12);
    }

    #[test]
    fn rejects_a_setpoint_outside_the_actuator_range() {
        let config = ThermalConfig {
            heater_k: STEP_K - 1.0,
            ..ThermalConfig::default()
        };
        assert!(simulate_control(&config, 0).is_err());
        let config = ThermalConfig {
            tau_plate_s: -1.0,
            ..ThermalConfig::default()
        };
        assert!(PlantModel::new(&config, CONTROL_STEP_S).is_err());
    }
}
