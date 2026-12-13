//! Log-domain Sinkhorn entropic transport.
//!
//! Solves `min_P <P, C> + eps * H(P)` over couplings with the given marginals,
//! with the scaling updates carried as log-potentials. Working in the log
//! domain keeps `exp(-C/eps)` from underflowing, so a small `epsilon` stays
//! finite; a short geometric schedule over `epsilon` warm-starts the dual
//! potentials before the final stage.
//!
//! The returned `converged` flag is measured on the marginals of the returned
//! plan, not on the size of the final update, so a run that ran out of
//! iterations cannot be mistaken for success.

/// Relative tolerance below which two mass totals count as the same.
const MASS_TOLERANCE: f64 = 1.0e-12;
/// Stages of the geometric `epsilon` schedule, from `4 * epsilon` down.
const SCHEDULE_STAGES: usize = 4;

/// The entropic plan, its transport cost and how the solve ended.
#[derive(Debug, Clone, PartialEq)]
pub struct Sinkhorn {
    /// Coupling matrix, row-major, `a.len() × b.len()`.
    pub plan: Vec<f64>,
    /// `<plan, cost>`.
    pub cost: f64,
    /// Total scaling sweeps across every schedule stage.
    pub iterations: usize,
    /// `true` when both marginals match the input weights to `marginal_error`.
    pub converged: bool,
    /// Largest absolute marginal deviation, normalised by the total mass.
    pub marginal_error: f64,
    /// The final entropy weight actually used.
    pub epsilon: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SinkhornError {
    Empty,
    DimensionMismatch,
    MassMismatch,
    NonPositiveWeight,
    NonFinite,
    InvalidConfig,
}

impl std::fmt::Display for SinkhornError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => write!(f, "both weight vectors must be non-empty"),
            Self::DimensionMismatch => write!(f, "cost matrix shape does not match the weights"),
            Self::MassMismatch => write!(f, "the two weight vectors carry different total mass"),
            Self::NonPositiveWeight => write!(f, "Sinkhorn needs strictly positive weights"),
            Self::NonFinite => write!(f, "weights, costs and settings must be finite"),
            Self::InvalidConfig => write!(f, "invalid epsilon, tolerance or iteration budget"),
        }
    }
}

impl std::error::Error for SinkhornError {}

/// Log-domain Sinkhorn coupling between weights `a` and `b` under `cost`.
///
/// `cost` is row-major with `a.len() * b.len()` entries. `epsilon` is the
/// entropy weight, `tolerance` the relative marginal deviation that counts as
/// convergence, and `max_iterations` a hard budget over all schedule stages.
pub fn sinkhorn_coupling(
    a: &[f64],
    b: &[f64],
    cost: &[f64],
    epsilon: f64,
    tolerance: f64,
    max_iterations: usize,
) -> Result<Sinkhorn, SinkhornError> {
    let (first, second) = (a.len(), b.len());
    if first == 0 || second == 0 {
        return Err(SinkhornError::Empty);
    }
    if cost.len() != first * second {
        return Err(SinkhornError::DimensionMismatch);
    }
    if a.iter()
        .chain(b)
        .any(|weight| !weight.is_finite() || *weight <= 0.0)
    {
        return Err(SinkhornError::NonPositiveWeight);
    }
    if cost.iter().any(|value| !value.is_finite()) {
        return Err(SinkhornError::NonFinite);
    }
    if !epsilon.is_finite() || epsilon <= 0.0 || !tolerance.is_finite() || tolerance <= 0.0 {
        return Err(SinkhornError::InvalidConfig);
    }
    if max_iterations == 0 {
        return Err(SinkhornError::InvalidConfig);
    }
    let mass_a = a.iter().sum::<f64>();
    let mass_b = b.iter().sum::<f64>();
    if !mass_a.is_finite() || (mass_a - mass_b).abs() > MASS_TOLERANCE * mass_a.max(mass_b) {
        return Err(SinkhornError::MassMismatch);
    }

    let ln_a = a.iter().map(|weight| weight.ln()).collect::<Vec<_>>();
    let ln_b = b.iter().map(|weight| weight.ln()).collect::<Vec<_>>();
    let mut f = vec![0.0; first];
    let mut g = vec![0.0; second];

    let stages = SCHEDULE_STAGES.min(max_iterations);
    let mass = mass_a.max(mass_b);
    // Anneal from a nearly uniform kernel (entropy weight at the cost scale)
    // down to the requested one, warm-starting the potentials at each step.
    let cost_scale = cost
        .iter()
        .fold(0.0f64, |largest, value| largest.max(value.abs()));
    let start_epsilon = epsilon.max(cost_scale);
    let mut iterations = 0;
    for stage in 0..stages {
        let fraction = if stages == 1 {
            1.0
        } else {
            stage as f64 / (stages - 1) as f64
        };
        let stage_epsilon = start_epsilon * (epsilon / start_epsilon).powf(fraction);
        let budget = (max_iterations - iterations) / (stages - stage).max(1);
        let mut used = 0;
        while used < budget {
            for row in 0..first {
                let offset = row * second;
                let best = (0..second)
                    .map(|column| (g[column] - cost[offset + column]) / stage_epsilon)
                    .fold(f64::NEG_INFINITY, f64::max);
                let total = (0..second)
                    .map(|column| {
                        ((g[column] - cost[offset + column]) / stage_epsilon - best).exp()
                    })
                    .sum::<f64>();
                f[row] = stage_epsilon * (ln_a[row] - best - total.ln());
            }
            for column in 0..second {
                let best = (0..first)
                    .map(|row| (f[row] - cost[row * second + column]) / stage_epsilon)
                    .fold(f64::NEG_INFINITY, f64::max);
                let total = (0..first)
                    .map(|row| {
                        ((f[row] - cost[row * second + column]) / stage_epsilon - best).exp()
                    })
                    .sum::<f64>();
                g[column] = stage_epsilon * (ln_b[column] - best - total.ln());
            }
            // The column update satisfies `b` by construction, so the row
            // marginals are the remaining error. Stop on that measurement, not
            // on the size of the last update.
            used += 1;
            iterations += 1;
            let deviation = (0..first)
                .map(|row| {
                    let offset = row * second;
                    let total = (0..second)
                        .map(|column| {
                            ((f[row] + g[column] - cost[offset + column]) / stage_epsilon).exp()
                        })
                        .sum::<f64>();
                    (total - a[row]).abs()
                })
                .fold(0.0, f64::max);
            if deviation / mass <= tolerance {
                break;
            }
        }
    }

    let mut plan = vec![0.0; first * second];
    let mut cost_sum = 0.0;
    for (row, row_potential) in f.iter().enumerate() {
        let offset = row * second;
        for (column, column_potential) in g.iter().enumerate() {
            let value =
                ((row_potential + column_potential - cost[offset + column]) / epsilon).exp();
            plan[offset + column] = value;
            cost_sum += value * cost[offset + column];
        }
    }
    if plan.iter().any(|value| !value.is_finite()) {
        return Err(SinkhornError::NonFinite);
    }

    let mut deviation: f64 = 0.0;
    for (row, weight) in a.iter().enumerate() {
        let offset = row * second;
        let total = plan[offset..offset + second].iter().sum::<f64>();
        deviation = deviation.max((total - weight).abs());
    }
    for column in 0..second {
        let total = (0..first)
            .map(|row| plan[row * second + column])
            .sum::<f64>();
        deviation = deviation.max((total - b[column]).abs());
    }
    let marginal_error = deviation / mass;

    Ok(Sinkhorn {
        plan,
        cost: cost_sum,
        iterations,
        converged: marginal_error <= tolerance,
        marginal_error,
        epsilon,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Five points on the real line; the exact W2 transport is the sorted
    /// pairing, so the reference cost is a one-line sum.
    const X: [f64; 5] = [0.0, 0.25, 0.5, 0.75, 1.0];
    const Y: [f64; 5] = [0.1, 0.3, 0.55, 0.7, 0.95];

    fn fixture() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let weights = vec![1.0 / X.len() as f64; X.len()];
        let mut cost = Vec::with_capacity(X.len() * Y.len());
        for first in X {
            for second in Y {
                cost.push((first - second) * (first - second));
            }
        }
        (weights.clone(), weights, cost)
    }

    fn exact_cost() -> f64 {
        X.iter()
            .zip(&Y)
            .map(|(first, second)| (first - second) * (first - second))
            .sum::<f64>()
            / X.len() as f64
    }

    #[test]
    fn the_plan_is_a_coupling_of_the_input_weights() {
        let (a, b, cost) = fixture();
        let result = sinkhorn_coupling(&a, &b, &cost, 1.0e-1, 1.0e-9, 20_000).expect("plan");
        assert!(result.converged);
        assert!(result.marginal_error <= 1.0e-9);
        let rows = a.len();
        let columns = b.len();
        for row in 0..rows {
            let total = result.plan[row * columns..(row + 1) * columns]
                .iter()
                .sum::<f64>();
            assert!(
                (total - a[row]).abs() <= 1.0e-9,
                "row {row} sums to {total}"
            );
        }
        for column in 0..columns {
            let total = (0..rows)
                .map(|row| result.plan[row * columns + column])
                .sum::<f64>();
            assert!(
                (total - b[column]).abs() <= 1.0e-9,
                "column {column} sums to {total}"
            );
        }
        let mass = result.plan.iter().sum::<f64>();
        assert!((mass - 1.0).abs() <= 1.0e-9);
    }

    #[test]
    fn the_cost_matches_exact_sorted_transport() {
        let (a, b, cost) = fixture();
        let result = sinkhorn_coupling(&a, &b, &cost, 1.0e-3, 1.0e-9, 20_000).expect("plan");
        assert!(
            result.converged,
            "marginal error {:e}",
            result.marginal_error
        );
        assert!(
            (result.cost - exact_cost()).abs() <= 1.0e-6,
            "cost {} vs exact {}",
            result.cost,
            exact_cost()
        );
    }

    #[test]
    fn a_smaller_epsilon_moves_the_cost_toward_the_exact_value() {
        let (a, b, cost) = fixture();
        let exact = exact_cost();
        let mut previous = f64::INFINITY;
        for epsilon in [0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 1.0e-3] {
            let result = sinkhorn_coupling(&a, &b, &cost, epsilon, 1.0e-9, 20_000).expect("plan");
            assert!(result.converged, "epsilon {epsilon} did not converge");
            assert!(result.cost.is_finite());
            // Entropic transport is bounded below by the exact cost; the slack
            // only absorbs the last bits once the plan is the exact pairing.
            assert!(
                result.cost >= exact - 1.0e-12,
                "epsilon {epsilon} fell below the exact cost"
            );
            assert!(
                result.cost < previous,
                "epsilon {epsilon} cost {} did not improve on {previous}",
                result.cost
            );
            previous = result.cost;
        }
        assert!(previous - exact <= 1.0e-6);
    }

    #[test]
    fn a_difficult_epsilon_reports_non_convergence() {
        let (a, b, cost) = fixture();
        let result = sinkhorn_coupling(&a, &b, &cost, 5.0e-3, 1.0e-12, 200).expect("plan");
        assert!(!result.converged);
        assert!(result.marginal_error > 1.0e-12);
        assert!(result.plan.iter().all(|value| value.is_finite()));
        assert!(result.cost.is_finite());
    }

    #[test]
    fn malformed_inputs_are_refused() {
        let (a, b, cost) = fixture();
        assert_eq!(
            sinkhorn_coupling(&[], &b, &[], 0.1, 1.0e-9, 10),
            Err(SinkhornError::Empty)
        );
        assert_eq!(
            sinkhorn_coupling(&a, &b, &cost[1..], 0.1, 1.0e-9, 10),
            Err(SinkhornError::DimensionMismatch)
        );
        let mut heavier = b.clone();
        heavier[0] += 0.5;
        assert_eq!(
            sinkhorn_coupling(&a, &heavier, &cost, 0.1, 1.0e-9, 10),
            Err(SinkhornError::MassMismatch)
        );
        let mut zero = a.clone();
        zero[0] = 0.0;
        assert_eq!(
            sinkhorn_coupling(&zero, &b, &cost, 0.1, 1.0e-9, 10),
            Err(SinkhornError::NonPositiveWeight)
        );
        assert_eq!(
            sinkhorn_coupling(&a, &b, &cost, 0.0, 1.0e-9, 10),
            Err(SinkhornError::InvalidConfig)
        );
        assert_eq!(
            sinkhorn_coupling(&a, &b, &cost, 0.1, 1.0e-9, 0),
            Err(SinkhornError::InvalidConfig)
        );
    }
}
