//! Distribution-free conformal wrappers: split conformal prediction and
//! conformalised quantile regression.
//!
//! Split conformal wraps a scalar point predictor as `prediction ± q`, where
//! `q` is the finite-sample conformal quantile of absolute calibration
//! residuals. Conformalised quantile regression widens a base interval
//! `[lower, upper]` by the conformal quantile of `max(lower - y, y - upper)`.
//!
//! Both guarantees are marginal and assume the calibration and evaluation
//! runs are exchangeable. Under a shifted design, prior or model the guarantee
//! does not hold, and these wrappers do not claim it.
//!
//! Boundaries: no I/O and no browser APIs, like the rest of the crate.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConformalError {
    Empty,
    NonFinite,
    InvalidLevel,
    InvalidFraction,
    LengthMismatch,
}

impl fmt::Display for ConformalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = match self {
            Self::Empty => "at least one calibration score is required",
            Self::NonFinite => "conformal inputs must be finite",
            Self::InvalidLevel => "miscoverage alpha must lie strictly between 0 and 1",
            Self::InvalidFraction => "calibration fraction must lie strictly between 0 and 1",
            Self::LengthMismatch => "conformal input arrays must have the same length",
        };
        f.write_str(message)
    }
}

impl std::error::Error for ConformalError {}

/// Small deterministic SplitMix64 stream, owned here so the split depends on
/// the seed alone and never on a platform RNG.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    fn next_below(&mut self, bound: u64) -> u64 {
        self.next_u64() % bound.max(1)
    }
}

/// Split `0..n` into calibration and evaluation index sets with one seeded
/// Fisher–Yates shuffle. Every index appears in exactly one set, so a
/// calibration run is never reused for evaluation.
pub fn split_indices(
    n: usize,
    calibration_fraction: f64,
    seed: u64,
) -> Result<(Vec<usize>, Vec<usize>), ConformalError> {
    if n < 2 {
        return Err(ConformalError::Empty);
    }
    if !(calibration_fraction > 0.0 && calibration_fraction < 1.0) {
        return Err(ConformalError::InvalidFraction);
    }
    let mut order: Vec<usize> = (0..n).collect();
    let mut rng = SplitMix64::new(seed);
    for index in (1..n).rev() {
        let swap = rng.next_below(index as u64 + 1) as usize;
        order.swap(index, swap);
    }
    let calibration_count = ((n as f64 * calibration_fraction).round() as usize).clamp(1, n - 1);
    let evaluation = order.split_off(calibration_count);
    Ok((order, evaluation))
}

/// Finite-sample conformal quantile at coverage `level = 1 - alpha`: the
/// `ceil((n + 1) * level)`-th smallest score. When that rank exceeds `n` the
/// exact marginal guarantee is unreachable at this sample size and the
/// function returns `+inf` instead of silently truncating.
///
/// The slice is sorted in place. Scores may be negative or zero; only
/// non-finite values are refused.
pub fn conformal_quantile(scores: &mut [f64], alpha: f64) -> Result<f64, ConformalError> {
    if scores.is_empty() {
        return Err(ConformalError::Empty);
    }
    if !(alpha > 0.0 && alpha < 1.0) {
        return Err(ConformalError::InvalidLevel);
    }
    if scores.iter().any(|score| !score.is_finite()) {
        return Err(ConformalError::NonFinite);
    }
    scores.sort_by(f64::total_cmp);
    let n = scores.len();
    let rank = ((n as f64 + 1.0) * (1.0 - alpha)).ceil();
    if rank > n as f64 {
        return Ok(f64::INFINITY);
    }
    let index = (rank as usize).max(1) - 1;
    Ok(scores[index])
}

/// Split-conformal wrapper for a scalar point predictor.
#[derive(Debug, Clone, PartialEq)]
pub struct SplitConformal {
    half_width: f64,
    alpha: f64,
    calibration_size: usize,
}

impl SplitConformal {
    /// Fit from absolute calibration residuals `|outcome - prediction|`.
    pub fn fit(absolute_residuals: &[f64], alpha: f64) -> Result<Self, ConformalError> {
        if absolute_residuals.iter().any(|score| *score < 0.0) {
            return Err(ConformalError::NonFinite);
        }
        let mut scores = absolute_residuals.to_vec();
        let half_width = conformal_quantile(&mut scores, alpha)?;
        Ok(Self {
            half_width,
            alpha,
            calibration_size: scores.len(),
        })
    }

    pub fn half_width(&self) -> f64 {
        self.half_width
    }

    pub fn alpha(&self) -> f64 {
        self.alpha
    }

    pub fn calibration_size(&self) -> usize {
        self.calibration_size
    }

    pub fn interval(&self, prediction: f64) -> (f64, f64) {
        (prediction - self.half_width, prediction + self.half_width)
    }

    pub fn covers(&self, prediction: f64, outcome: f64) -> bool {
        (outcome - prediction).abs() <= self.half_width
    }
}

/// Conformalised quantile regression wrapper for a base interval predictor.
#[derive(Debug, Clone, PartialEq)]
pub struct ConformalisedQuantile {
    radius: f64,
    alpha: f64,
    calibration_size: usize,
}

impl ConformalisedQuantile {
    /// Fit from calibration base intervals `[lower, upper]` and their true
    /// outcomes, using the conformity score `max(lower - y, y - upper)`.
    pub fn fit(
        lower: &[f64],
        upper: &[f64],
        truth: &[f64],
        alpha: f64,
    ) -> Result<Self, ConformalError> {
        if lower.len() != upper.len() || lower.len() != truth.len() {
            return Err(ConformalError::LengthMismatch);
        }
        if lower.is_empty() {
            return Err(ConformalError::Empty);
        }
        let mut scores = Vec::with_capacity(lower.len());
        for ((low, high), outcome) in lower.iter().zip(upper).zip(truth) {
            if ![low, high, outcome].iter().all(|value| value.is_finite()) {
                return Err(ConformalError::NonFinite);
            }
            scores.push((low - outcome).max(outcome - high));
        }
        let radius = conformal_quantile(&mut scores, alpha)?;
        Ok(Self {
            radius,
            alpha,
            calibration_size: truth.len(),
        })
    }

    pub fn radius(&self) -> f64 {
        self.radius
    }

    pub fn alpha(&self) -> f64 {
        self.alpha
    }

    pub fn calibration_size(&self) -> usize {
        self.calibration_size
    }

    pub fn interval(&self, base_lower: f64, base_upper: f64) -> (f64, f64) {
        (base_lower - self.radius, base_upper + self.radius)
    }

    pub fn covers(&self, base_lower: f64, base_upper: f64, outcome: f64) -> bool {
        outcome >= base_lower - self.radius && outcome <= base_upper + self.radius
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: u64) -> SplitMix64 {
        SplitMix64::new(seed)
    }

    #[test]
    fn the_split_is_deterministic_and_never_reuses_a_run() {
        let (calibration, evaluation) = split_indices(10, 0.5, 7).expect("split");
        assert_eq!(calibration.len(), 5);
        assert_eq!(evaluation.len(), 5);
        let mut seen: Vec<usize> = calibration.iter().chain(&evaluation).copied().collect();
        seen.sort_unstable();
        assert_eq!(seen, (0..10).collect::<Vec<_>>());
        let (again, rest) = split_indices(10, 0.5, 7).expect("split");
        assert_eq!(calibration, again);
        assert_eq!(evaluation, rest);
        let (other, _) = split_indices(10, 0.5, 8).expect("split");
        assert_ne!(calibration, other);
        assert!(matches!(
            split_indices(1, 0.5, 7),
            Err(ConformalError::Empty)
        ));
        assert!(matches!(
            split_indices(10, 1.0, 7),
            Err(ConformalError::InvalidFraction)
        ));
    }

    #[test]
    fn the_quantile_is_the_finite_sample_rank() {
        let mut scores = vec![4.0, 1.0, 3.0, 2.0, 5.0];
        // ceil((5 + 1) * 0.8) = 5, so the fifth smallest score.
        let value = conformal_quantile(&mut scores, 0.2).expect("quantile");
        assert_eq!(value, 5.0);
        // ceil(6 * 0.5) = 3, so the third smallest score.
        let average = conformal_quantile(&mut scores, 0.5).expect("quantile");
        assert_eq!(average, 3.0);
        // level = 1 - alpha cannot exceed n / (n + 1) = 5/6 here.
        let impossible = conformal_quantile(&mut scores, 0.1).expect("quantile");
        assert!(impossible.is_infinite());
        assert!(matches!(
            conformal_quantile(&mut [], 0.1),
            Err(ConformalError::Empty)
        ));
        assert!(matches!(
            conformal_quantile(&mut scores, 0.0),
            Err(ConformalError::InvalidLevel)
        ));
        let mut bad = vec![f64::NAN, 1.0];
        assert!(matches!(
            conformal_quantile(&mut bad, 0.5),
            Err(ConformalError::NonFinite)
        ));
    }

    #[test]
    fn split_conformal_coverage_tracks_the_nominal_level() {
        let total = 4_000;
        let mut rng = lcg(0x00c0_ffee);
        let mut residuals = Vec::with_capacity(total);
        for _ in 0..total {
            // Laplace-like heavy tail: |N(0,1)| plus an exponential jitter.
            let first = rng.next_u64();
            let second = rng.next_u64();
            let u1 = ((first >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
            let u2 = ((second >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
            let normal = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
            residuals.push(normal.abs());
        }
        let (calibration, evaluation) = split_indices(total, 0.25, 91).expect("split");
        let calibration_scores: Vec<f64> =
            calibration.iter().map(|index| residuals[*index]).collect();
        for alpha in [0.5, 0.2, 0.1, 0.05] {
            let wrapper = SplitConformal::fit(&calibration_scores, alpha).expect("fit");
            assert!(wrapper.half_width().is_finite());
            let covered = evaluation
                .iter()
                .filter(|index| residuals[**index] <= wrapper.half_width())
                .count() as f64
                / evaluation.len() as f64;
            let nominal = 1.0 - alpha;
            assert!(
                (covered - nominal).abs() <= 0.025,
                "alpha {alpha}: coverage {covered} vs nominal {nominal}"
            );
            let (low, high) = wrapper.interval(0.0);
            assert_eq!(low, -wrapper.half_width());
            assert_eq!(high, wrapper.half_width());
        }
        let negative = SplitConformal::fit(&[-1.0, 2.0], 0.1);
        assert!(matches!(negative, Err(ConformalError::NonFinite)));
    }

    #[test]
    fn conformalised_quantile_covers_a_biased_base_interval() {
        let total = 2_000;
        let mut rng = lcg(0x5eed);
        let mut lower = Vec::with_capacity(total);
        let mut upper = Vec::with_capacity(total);
        let mut truth = Vec::with_capacity(total);
        for index in 0..total {
            // A deliberately too-narrow base interval around a biased centre.
            let first = rng.next_u64();
            let u1 = ((first >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
            let error = (1.0 - 2.0 * u1) * 0.8;
            let centre = 1.0 + 0.1 * ((index % 17) as f64 - 8.0) / 8.0;
            lower.push(centre - 0.05);
            upper.push(centre + 0.05);
            truth.push(centre + error);
        }
        let (calibration, evaluation) = split_indices(total, 0.25, 33).expect("split");
        let calibration_lower: Vec<f64> = calibration.iter().map(|i| lower[*i]).collect();
        let calibration_upper: Vec<f64> = calibration.iter().map(|i| upper[*i]).collect();
        let calibration_truth: Vec<f64> = calibration.iter().map(|i| truth[*i]).collect();
        for alpha in [0.5, 0.2, 0.1, 0.05] {
            let wrapper = ConformalisedQuantile::fit(
                &calibration_lower,
                &calibration_upper,
                &calibration_truth,
                alpha,
            )
            .expect("fit");
            let covered = evaluation
                .iter()
                .filter(|i| wrapper.covers(lower[**i], upper[**i], truth[**i]))
                .count() as f64
                / evaluation.len() as f64;
            let nominal = 1.0 - alpha;
            assert!(
                (covered - nominal).abs() <= 0.03,
                "alpha {alpha}: coverage {covered} vs nominal {nominal}"
            );
            let (low, high) = wrapper.interval(1.0, 1.2);
            assert_eq!(low, 1.0 - wrapper.radius());
            assert_eq!(high, 1.2 + wrapper.radius());
        }
        assert!(matches!(
            ConformalisedQuantile::fit(&[0.0], &[1.0, 2.0], &[0.5], 0.1),
            Err(ConformalError::LengthMismatch)
        ));
    }
}
