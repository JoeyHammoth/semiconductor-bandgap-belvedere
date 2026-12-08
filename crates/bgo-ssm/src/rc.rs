//! Lumped RC model of the same chain DMDc fits blind.
//!
//! The thermal chain in [`crate::thermal`] is a cascade of three first-order
//! lags: the plate relaxes to the heater target, the junction to the plate, and
//! the sensor to the junction. As a lumped network that is three RC stages in
//! series with no back-reaction — the sensor cannot heat the junction — so the
//! continuous dynamics are
//!
//! ```text
//! dT_plate/dt  = -(T_plate  - T_target) / (R_p C_p)
//! dT_junction/dt = (T_plate  - T_junction) / (R_j C_j)
//! dT_sensor/dt =  (T_junction - T_sensor) / (R_s C_s)
//! ```
//!
//! and the eigenmodes are exactly `-1 / (R_i C_i)`. This module derives the
//! resistances and capacitances from the configured time constants and compares
//! the resulting exact constants against the two fitted estimators.
//!
//! Only the products `R_i C_i` are identified by a temperature trace, so the
//! capacitances are fixed at `1 J/K` and the resistances carry the time
//! constant in `K/W`. That normalisation is stated rather than hidden: the RC
//! values are exact *given the configured chain*, not a separate identification
//! of capacitance and resistance.
//!
//! A network with back-reaction would have eigenvalues that are not the
//! individual stage constants, in which case the comparison would be between an
//! analytic network solve and the fits. This chain has none, so the eigenvalues
//! are the configured constants, and the value of the comparison is that DMDc
//! and the grey-box fit are checked against them rather than against a
//! restatement of themselves.

use crate::dmd::ThermalModes;
use crate::greybox::GreyBoxFit;
use crate::thermal::ThermalConfig;

/// Relative modal disagreement that is surfaced as a visible difference rather
/// than left in a footnote.
pub const DISAGREEMENT_TOLERANCE: f64 = 0.05;

/// Three-stage RC ladder with the unit capacitance normalisation described in
/// the module docs.
#[derive(Debug, Clone, PartialEq)]
pub struct RcModel {
    /// Series resistances in `K/W`, plate → junction → sensor.
    pub resistance: [f64; 3],
    /// Node capacitances in `J/K`.
    pub capacitance: [f64; 3],
}

impl RcModel {
    /// Continuous-time eigenvalues in `1/s`, one per stage.
    pub fn eigenvalues(&self) -> [f64; 3] {
        std::array::from_fn(|index| -1.0 / (self.resistance[index] * self.capacitance[index]))
    }

    /// Stage time constants in seconds, in stage order.
    pub fn time_constants_s(&self) -> [f64; 3] {
        std::array::from_fn(|index| self.resistance[index] * self.capacitance[index])
    }

    /// Stage time constants sorted slowest first, matching DMDc's order.
    pub fn sorted_time_constants_s(&self) -> Vec<f64> {
        let mut values = self.time_constants_s().to_vec();
        values.sort_by(|left, right| right.total_cmp(left));
        values
    }

    /// Rate matrix of the ambient-referenced homogeneous system, such that
    /// `dT/dt = A T`. Row `i` is stage `i`'s equation.
    pub fn rate_matrix(&self) -> [[f64; 3]; 3] {
        let [first, second, third] = self.eigenvalues();
        [
            [first, 0.0, 0.0],
            [-second, second, 0.0],
            [0.0, -third, third],
        ]
    }

    /// Eigenvector of `rate_matrix` for stage `index`, normalised so the
    /// driving stage is 1. Only the numerical-integration test needs it.
    #[cfg(test)]
    fn mode_direction(&self, index: usize) -> [f64; 3] {
        let [a, b, c] = self.eigenvalues().map(f64::abs);
        match index {
            0 => [1.0, b / (b - a), c * b / ((b - a) * (c - a))],
            1 => [0.0, 1.0, c / (c - b)],
            // A displaced sensor with the rest of the chain at rest decays at
            // its own rate; nothing upstream reacts to it.
            _ => [0.0, 0.0, 1.0],
        }
    }
}

/// Build the RC model from the configured stage time constants.
pub fn rc_model(config: &ThermalConfig) -> Result<RcModel, String> {
    let time_constants = [
        config.tau_plate_s,
        config.tau_junction_s,
        config.tau_sensor_s,
    ];
    if let Some((index, _)) = time_constants
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite() || **value <= 0.0)
    {
        return Err(format!("stage {index} time constant must be positive"));
    }
    Ok(RcModel {
        capacitance: [1.0; 3],
        resistance: time_constants,
    })
}

/// Exact RC constants beside the two fitted estimates, with the modes where the
/// estimators disagree beyond [`DISAGREEMENT_TOLERANCE`] named explicitly.
#[derive(Debug, Clone, PartialEq)]
pub struct RcComparison {
    /// Exact constants from the configured RC network, slowest first.
    pub rc_time_constants_s: Vec<f64>,
    /// DMDc constants, slowest first.
    pub dmd_time_constants_s: Vec<f64>,
    /// Grey-box constants, slowest first.
    pub greybox_time_constants_s: Vec<f64>,
    /// Relative error of each DMDc mode against the exact RC constant.
    pub dmd_relative_error: Vec<f64>,
    /// Relative error of each grey-box mode against the exact RC constant.
    pub greybox_relative_error: Vec<f64>,
    /// The tolerance the `disagreement_modes` list was built with.
    pub tolerance: f64,
    /// Zero-based mode indices, slowest first, where either estimator is
    /// outside the tolerance.
    pub disagreement_modes: Vec<usize>,
}

/// Pair each estimator's modes with the RC constants by rank, slowest first.
///
/// Rank matching is the same rule the DMDc test uses against the configured
/// constants, and it is stated here because a nearest-value match would hide a
/// collapsed or merged mode instead of reporting it.
pub fn compare_estimators(
    config: &ThermalConfig,
    modes: &ThermalModes,
    greybox: &GreyBoxFit,
) -> Result<RcComparison, String> {
    let model = rc_model(config)?;
    let rc_time_constants_s = model.sorted_time_constants_s();
    let count = rc_time_constants_s
        .len()
        .min(modes.time_constants_s.len())
        .min(greybox.time_constants_s.len());
    if count == 0 {
        return Err("no fitted modes to compare".into());
    }
    let relative = |fitted: &[f64]| -> Vec<f64> {
        (0..count)
            .map(|index| {
                (fitted[index] - rc_time_constants_s[index]).abs() / rc_time_constants_s[index]
            })
            .collect()
    };
    let dmd_relative_error = relative(&modes.time_constants_s);
    let greybox_relative_error = relative(&greybox.time_constants_s);
    let disagreement_modes = (0..count)
        .filter(|index| {
            dmd_relative_error[*index] > DISAGREEMENT_TOLERANCE
                || greybox_relative_error[*index] > DISAGREEMENT_TOLERANCE
        })
        .collect();
    Ok(RcComparison {
        rc_time_constants_s: rc_time_constants_s[..count].to_vec(),
        dmd_time_constants_s: modes.time_constants_s[..count].to_vec(),
        greybox_time_constants_s: greybox.time_constants_s[..count].to_vec(),
        dmd_relative_error,
        greybox_relative_error,
        tolerance: DISAGREEMENT_TOLERANCE,
        disagreement_modes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dmd::estimate_thermal_modes;
    use crate::greybox::fit_output_error;
    use crate::thermal::simulate_thermal;

    fn multiply(matrix: &[[f64; 3]; 3], vector: [f64; 3]) -> [f64; 3] {
        std::array::from_fn(|row| {
            (0..3)
                .map(|column| matrix[row][column] * vector[column])
                .sum()
        })
    }

    /// Classical fourth-order Runge–Kutta on `dT/dt = A T`.
    fn integrate(matrix: &[[f64; 3]; 3], start: [f64; 3], step: f64, steps: usize) -> [f64; 3] {
        let mut state = start;
        for _ in 0..steps {
            let k1 = multiply(matrix, state);
            let k2 = multiply(
                matrix,
                std::array::from_fn(|index| state[index] + 0.5 * step * k1[index]),
            );
            let k3 = multiply(
                matrix,
                std::array::from_fn(|index| state[index] + 0.5 * step * k2[index]),
            );
            let k4 = multiply(
                matrix,
                std::array::from_fn(|index| state[index] + step * k3[index]),
            );
            for index in 0..3 {
                state[index] +=
                    step / 6.0 * (k1[index] + 2.0 * k2[index] + 2.0 * k3[index] + k4[index]);
            }
        }
        state
    }

    #[test]
    fn analytic_eigenvalues_match_a_numerical_integration_of_the_same_ode() {
        let config = ThermalConfig::default();
        let model = rc_model(&config).expect("rc model");
        let matrix = model.rate_matrix();
        let step = 1.0e-3;
        let duration = 5.0;
        let steps = (duration / step) as usize;
        for (index, tau) in model.time_constants_s().iter().enumerate() {
            let start = model.mode_direction(index);
            let integrated = integrate(&matrix, start, step, steps);
            let decay = (-duration / tau).exp();
            for (row, value) in integrated.iter().enumerate() {
                let expected = decay * start[row];
                let relative = (value - expected).abs() / expected.abs().max(1.0e-9);
                assert!(
                    relative <= 1.0e-9,
                    "mode {index} row {row}: integrated {value} vs analytic {expected} ({relative:e})"
                );
            }
        }
    }

    #[test]
    fn rc_constants_are_the_configured_time_constants() {
        let config = ThermalConfig::default();
        let model = rc_model(&config).expect("rc model");
        let constants = model.sorted_time_constants_s();
        let mut configured = vec![
            config.tau_plate_s,
            config.tau_junction_s,
            config.tau_sensor_s,
        ];
        configured.sort_by(|left, right| right.total_cmp(left));
        for (rc, truth) in constants.iter().zip(&configured) {
            assert!((rc - truth).abs() <= 1.0e-12 * truth);
            assert!(rc.is_finite() && *rc > 0.0);
        }
        for index in 0..3 {
            let tau = model.resistance[index] * model.capacitance[index];
            assert!((tau - model.time_constants_s()[index]).abs() <= 1.0e-12);
            assert!(model.eigenvalues()[index] < 0.0);
        }
    }

    #[test]
    fn comparison_flags_the_blind_fit_against_the_exact_constants() {
        let config = ThermalConfig::default();
        let run = simulate_thermal(&config).expect("thermal trace");
        let modes =
            estimate_thermal_modes(&config, &run.time_s, &run.observed_k).expect("DMDc modes");
        let greybox = fit_output_error(&config, &run.time_s, &run.observed_k).expect("grey-box");
        let comparison = compare_estimators(&config, &modes, &greybox).expect("comparison");

        println!(
            "rc {:?} dmd {:?} ({:?}) greybox {:?} ({:?}) flagged {:?}",
            comparison.rc_time_constants_s,
            comparison.dmd_time_constants_s,
            comparison.dmd_relative_error,
            comparison.greybox_time_constants_s,
            comparison.greybox_relative_error,
            comparison.disagreement_modes
        );
        assert_eq!(comparison.rc_time_constants_s.len(), 3);
        assert!(
            comparison
                .greybox_relative_error
                .iter()
                .all(|error| *error <= DISAGREEMENT_TOLERANCE),
            "grey-box errors {:?}",
            comparison.greybox_relative_error
        );
        assert!(
            comparison
                .dmd_relative_error
                .iter()
                .any(|error| *error > DISAGREEMENT_TOLERANCE),
            "the blind fit is expected to disagree somewhere: {:?}",
            comparison.dmd_relative_error
        );
        assert_eq!(
            comparison.disagreement_modes.len(),
            comparison
                .dmd_relative_error
                .iter()
                .zip(&comparison.greybox_relative_error)
                .filter(|(dmd, greybox)| **dmd > DISAGREEMENT_TOLERANCE
                    || **greybox > DISAGREEMENT_TOLERANCE)
                .count()
        );
        assert!(!comparison.disagreement_modes.is_empty());
    }

    #[test]
    fn rejects_a_non_positive_stage() {
        let config = ThermalConfig {
            tau_plate_s: 0.0,
            ..ThermalConfig::default()
        };
        assert!(rc_model(&config).is_err());
    }
}
