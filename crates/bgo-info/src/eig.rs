//! Expected information gain by nested Monte Carlo.
//!
//! For a candidate measurement the estimator evaluates
//!
//! ```text
//! EIG = E_{theta ~ N(mu, S)} E_{y ~ N(j . theta, sigma^2)}
//!         [ ln p(y | theta) - ln p(y) ]
//! ```
//!
//! and reports it in bits. `N(mu, S)` is the current Gaussian *belief*, not the
//! prior of the whole campaign: the question a recommender asks is what the next
//! measurement adds to what is already known. That is also what keeps the inner
//! integral well-conditioned. A belief that has already been narrowed by the same
//! design points is comparable in width to one measurement's likelihood, so the
//! likelihood ratio `p(y | theta) / p(y)` is of order one over the belief and the
//! inner Monte Carlo converges. Starting from a wide prior instead makes the ratio
//! enormous for a peaked likelihood, and the `O(1/K)` bias of the log of a sample
//! mean then swamps the estimate; the artifact records that gap for the M0 grid
//! rather than leaving the choice implicit.
//!
//! The outer loop draws parameter states, the inner loop draws observations for
//! each state and estimates the marginal `p(y)` from a second, independent set of
//! belief draws. Common random numbers are used across candidates: the outer
//! states, the observation noise and the marginal's own draws are generated once
//! and reused, so differences between candidates are not sampling noise.
//!
//! The normalising constant `-1/2 ln(2 pi sigma^2)` appears in both terms and is
//! dropped; it cancels exactly in the difference.

use crate::{DesignCandidate, InfoError, Matrix};
use std::f64::consts::LN_2;

/// Outer parameter draws. The Monte Carlo standard error comes from their spread.
pub const DEFAULT_OUTER: usize = 256;
/// Observations drawn per outer state.
pub const DEFAULT_INNER: usize = 4;
/// Draws from the belief used to estimate the marginal likelihood. The inner
/// integral's `O(1/K)` bias goes as the squared coefficient of variation of the
/// likelihood ratio divided by `2K`, which is why `K` is the largest of the
/// three settings: at the M0 belief the measured bias is a fraction of one
/// standard error.
pub const DEFAULT_INNER_PRIOR: usize = 1024;
/// Fixed seed of the committed reference artifact.
pub const DEFAULT_SEED: u64 = 0x0e16_0e16;
/// Terms this far below the log-sum-exp maximum are below f64 resolution of the
/// sum and are skipped rather than exponentiated.
const MARGINAL_LOG_FLOOR: f64 = -40.0;

/// Gaussian belief over the reported parameters.
///
/// The covariance must be symmetric positive definite; the Cholesky factor is
/// computed once on construction and reused for every draw.
#[derive(Debug, Clone, PartialEq)]
pub struct GaussianBelief {
    pub mean: Vec<f64>,
    pub covariance: Matrix,
}

impl GaussianBelief {
    pub fn new(mean: Vec<f64>, covariance: Matrix) -> Result<Self, InfoError> {
        if mean.is_empty() {
            return Err(InfoError::Empty);
        }
        if covariance.rows() != mean.len() || covariance.cols() != mean.len() {
            return Err(InfoError::DimensionMismatch);
        }
        if mean.iter().any(|value| !value.is_finite()) {
            return Err(InfoError::NonFinite);
        }
        if !covariance.is_symmetric(1.0e-10) {
            return Err(InfoError::NotSymmetric);
        }
        let belief = Self { mean, covariance };
        belief.cholesky()?;
        Ok(belief)
    }

    /// Diagonal belief from per-parameter variances.
    pub fn diagonal(mean: Vec<f64>, variance: Vec<f64>) -> Result<Self, InfoError> {
        if mean.is_empty() || mean.len() != variance.len() {
            return Err(InfoError::DimensionMismatch);
        }
        if variance
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
        {
            return Err(InfoError::NonFinite);
        }
        let dimension = mean.len();
        let mut data = vec![0.0; dimension * dimension];
        for index in 0..dimension {
            data[index * dimension + index] = variance[index];
        }
        Self::new(mean, Matrix::new(dimension, dimension, data)?)
    }

    pub fn dimension(&self) -> usize {
        self.mean.len()
    }

    /// Lower-triangular Cholesky factor, row-major.
    fn cholesky(&self) -> Result<Vec<f64>, InfoError> {
        let dimension = self.dimension();
        let data = self.covariance.data();
        let mut lower = vec![0.0; dimension * dimension];
        for row in 0..dimension {
            for column in 0..=row {
                let mut value = data[row * dimension + column];
                for k in 0..column {
                    value -= lower[row * dimension + k] * lower[column * dimension + k];
                }
                if row == column {
                    if !value.is_finite() || value <= 0.0 {
                        return Err(InfoError::Singular);
                    }
                    lower[row * dimension + row] = value.sqrt();
                } else {
                    lower[row * dimension + column] = value / lower[column * dimension + column];
                }
            }
        }
        Ok(lower)
    }

    /// `mean + L z` for a standard normal `z`.
    fn draw(&self, lower: &[f64], normal: &[f64]) -> Vec<f64> {
        let dimension = self.dimension();
        (0..dimension)
            .map(|row| {
                self.mean[row]
                    + (0..=row)
                        .map(|column| lower[row * dimension + column] * normal[column])
                        .sum::<f64>()
            })
            .collect()
    }
}

/// Sample sizes of one grid evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EigSettings {
    pub outer: usize,
    pub inner: usize,
    pub inner_prior: usize,
    pub seed: u64,
}

impl Default for EigSettings {
    fn default() -> Self {
        Self {
            outer: DEFAULT_OUTER,
            inner: DEFAULT_INNER,
            inner_prior: DEFAULT_INNER_PRIOR,
            seed: DEFAULT_SEED,
        }
    }
}

/// One candidate's estimate.
#[derive(Debug, Clone, PartialEq)]
pub struct EigEstimate {
    /// Index of the candidate in the request, in input order.
    pub index: usize,
    pub temperature_k: f64,
    pub current_a: f64,
    /// Expected information gain in bits.
    pub bits: f64,
    /// Standard error of `bits` from the spread of the outer draws.
    pub standard_error_bits: f64,
    /// True when the candidate is already in the measured design. The design is
    /// a set of `(T, I)` points, so a repeat adds no row and contributes exactly
    /// zero rather than double-counting one setpoint as two independent runs.
    pub duplicate: bool,
}

/// Every candidate's estimate plus the settings that produced it.
#[derive(Debug, Clone, PartialEq)]
pub struct EigGrid {
    pub estimates: Vec<EigEstimate>,
    pub outer: usize,
    pub inner: usize,
    pub inner_prior: usize,
    pub seed: u64,
}

/// Nested-Monte-Carlo expected information gain for every candidate.
///
/// `measured` is the design already taken; a candidate whose `(T, I)` matches
/// one of those points is reported as a duplicate with exactly zero bits. The
/// estimate is deterministic for a given `settings`, and two candidates with the
/// same sensitivity row return bit-identical values because they share the
/// common random numbers.
pub fn nested_eig(
    belief: &GaussianBelief,
    measured: &[(f64, f64)],
    candidates: &[DesignCandidate],
    sigma: f64,
    settings: &EigSettings,
) -> Result<EigGrid, InfoError> {
    if candidates.is_empty() {
        return Err(InfoError::Empty);
    }
    if !sigma.is_finite() || sigma <= 0.0 {
        return Err(InfoError::NonPositiveSigma);
    }
    if settings.outer < 2 || settings.inner == 0 || settings.inner_prior == 0 {
        return Err(InfoError::DimensionMismatch);
    }
    let dimension = belief.dimension();
    if candidates
        .iter()
        .any(|candidate| candidate.jacobian_row.len() != dimension)
    {
        return Err(InfoError::DimensionMismatch);
    }
    if candidates.iter().any(|candidate| {
        candidate
            .jacobian_row
            .iter()
            .any(|value| !value.is_finite())
    }) {
        return Err(InfoError::NonFinite);
    }

    let lower = belief.cholesky()?;
    let mut rng = Lcg::new(settings.seed);
    let outer_states = (0..settings.outer)
        .map(|_| {
            let normal = (0..dimension).map(|_| rng.normal()).collect::<Vec<_>>();
            belief.draw(&lower, &normal)
        })
        .collect::<Vec<_>>();
    let noise = (0..settings.outer)
        .map(|_| {
            (0..settings.inner)
                .map(|_| rng.normal())
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let marginal_states = (0..settings.inner_prior)
        .map(|_| {
            let normal = (0..dimension).map(|_| rng.normal()).collect::<Vec<_>>();
            belief.draw(&lower, &normal)
        })
        .collect::<Vec<_>>();

    let mut estimates = Vec::with_capacity(candidates.len());
    for (index, candidate) in candidates.iter().enumerate() {
        // Reuse the candidate's marginal draws as predictions, so the inner loop
        // evaluates only a difference and an exponential. Terms 40 log units
        // below the maximum contribute less than f64 resolution and are skipped.
        if is_measured(measured, candidate) {
            estimates.push(EigEstimate {
                index,
                temperature_k: candidate.temperature_k,
                current_a: candidate.current_a,
                bits: 0.0,
                standard_error_bits: 0.0,
                duplicate: true,
            });
            continue;
        }

        let row = &candidate.jacobian_row;
        let marginal_prediction = marginal_states
            .iter()
            .map(|state| dot(row, state))
            .collect::<Vec<_>>();
        let mut contributions = Vec::with_capacity(settings.outer);
        for (outer_index, state) in outer_states.iter().enumerate() {
            let mean = dot(row, state);
            let mut total = 0.0;
            for noise_value in &noise[outer_index] {
                let observation = mean + sigma * noise_value;
                // ln p(y) from the marginal's own belief draws, in log space so a
                // far-tail observation does not underflow to zero.
                let mut maximum = f64::NEG_INFINITY;
                for prediction in &marginal_prediction {
                    let residual = (observation - prediction) / sigma;
                    maximum = maximum.max(-0.5 * residual * residual);
                }
                let mut sum = 0.0;
                for prediction in &marginal_prediction {
                    let residual = (observation - prediction) / sigma;
                    let term = -0.5 * residual * residual - maximum;
                    if term > MARGINAL_LOG_FLOOR {
                        sum += term.exp();
                    }
                }
                let log_marginal = maximum + sum.ln() - (settings.inner_prior as f64).ln();
                total += -0.5 * noise_value * noise_value - log_marginal;
            }
            contributions.push(total / settings.inner as f64);
        }
        let mean = contributions.iter().sum::<f64>() / settings.outer as f64;
        let variance = contributions
            .iter()
            .map(|value| (value - mean) * (value - mean))
            .sum::<f64>()
            / (settings.outer as f64 - 1.0);
        estimates.push(EigEstimate {
            index,
            temperature_k: candidate.temperature_k,
            current_a: candidate.current_a,
            bits: mean / LN_2,
            standard_error_bits: variance.sqrt() / (settings.outer as f64).sqrt() / LN_2,
            duplicate: false,
        });
    }

    Ok(EigGrid {
        estimates,
        outer: settings.outer,
        inner: settings.inner,
        inner_prior: settings.inner_prior,
        seed: settings.seed,
    })
}

/// Analytic expected information gain of one Gaussian observation, in bits.
///
/// `1/2 log2(1 + j S j^T / sigma^2)` is the mutual information of the noisy
/// observation `y = j . theta` under the belief, so this is the value the nested
/// estimator has to reproduce.
pub fn analytic_eig_bits(
    belief: &GaussianBelief,
    candidate: &DesignCandidate,
    sigma: f64,
) -> Result<f64, InfoError> {
    if !sigma.is_finite() || sigma <= 0.0 {
        return Err(InfoError::NonPositiveSigma);
    }
    let row = &candidate.jacobian_row;
    let dimension = belief.dimension();
    if row.len() != dimension {
        return Err(InfoError::DimensionMismatch);
    }
    if row.iter().any(|value| !value.is_finite()) {
        return Err(InfoError::NonFinite);
    }
    let covariance = belief.covariance.data();
    let mut quadratic = 0.0;
    for first in 0..dimension {
        for second in 0..dimension {
            quadratic += row[first] * covariance[first * dimension + second] * row[second];
        }
    }
    let signal_to_noise = quadratic / (sigma * sigma);
    if !signal_to_noise.is_finite() || signal_to_noise < 0.0 {
        return Err(InfoError::NonFinite);
    }
    Ok(0.5 * (1.0 + signal_to_noise).ln() / LN_2)
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

fn is_measured(measured: &[(f64, f64)], candidate: &DesignCandidate) -> bool {
    measured.iter().any(|(temperature, current)| {
        (*temperature - candidate.temperature_k).abs() <= 1.0e-9
            && (*current - candidate.current_a).abs() <= 1.0e-12
    })
}

/// Deterministic generator, so a fixed seed reproduces the artifact exactly.
struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let first = self.uniform().max(f64::MIN_POSITIVE);
        let second = self.uniform();
        (-2.0 * first.ln()).sqrt() * (std::f64::consts::TAU * second).cos()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate(temperature_k: f64, current_a: f64, row: [f64; 2]) -> DesignCandidate {
        DesignCandidate {
            temperature_k,
            current_a,
            jacobian_row: row.to_vec(),
        }
    }

    fn scalar_belief(variance: f64) -> GaussianBelief {
        GaussianBelief::diagonal(vec![0.0], vec![variance]).expect("one-dimensional belief")
    }

    #[test]
    fn analytic_eig_is_half_a_bit_at_unit_signal_to_noise() {
        let belief = scalar_belief(1.0);
        let candidate = DesignCandidate {
            temperature_k: 300.0,
            current_a: 1.0e-4,
            jacobian_row: vec![1.0],
        };
        let bits = analytic_eig_bits(&belief, &candidate, 1.0).expect("analytic EIG");
        assert!(
            (bits - 0.5).abs() < 1.0e-13,
            "expected 0.5 bits, got {bits}"
        );
    }

    #[test]
    fn nested_estimate_matches_the_analytic_value_within_two_standard_errors() {
        let belief = scalar_belief(1.0);
        let candidates = vec![DesignCandidate {
            temperature_k: 300.0,
            current_a: 1.0e-4,
            jacobian_row: vec![1.0],
        }];
        let grid = nested_eig(&belief, &[], &candidates, 1.0, &EigSettings::default())
            .expect("nested EIG");
        let estimate = &grid.estimates[0];
        let analytic = analytic_eig_bits(&belief, &candidates[0], 1.0).expect("analytic");
        println!(
            "nested {:.4} +/- {:.4} bits, analytic {:.4}",
            estimate.bits, estimate.standard_error_bits, analytic
        );
        assert!(estimate.standard_error_bits > 0.0);
        assert!(
            (estimate.bits - analytic).abs() <= 2.0 * estimate.standard_error_bits,
            "estimate {:.4} +/- {:.4} vs analytic {:.4}",
            estimate.bits,
            estimate.standard_error_bits,
            analytic
        );
    }

    #[test]
    fn a_duplicate_candidate_returns_exactly_zero_bits() {
        let belief = scalar_belief(1.0);
        let candidates = vec![DesignCandidate {
            temperature_k: 300.0,
            current_a: 1.0e-4,
            jacobian_row: vec![1.0],
        }];
        let grid = nested_eig(
            &belief,
            &[(300.0, 1.0e-4)],
            &candidates,
            1.0,
            &EigSettings::default(),
        )
        .expect("nested EIG");
        let estimate = &grid.estimates[0];
        assert!(estimate.duplicate);
        assert_eq!(estimate.bits, 0.0);
        assert_eq!(estimate.standard_error_bits, 0.0);
    }

    #[test]
    fn a_candidate_with_no_sensitivity_returns_zero_bits() {
        // The observation is pure noise for every parameter state, so the
        // likelihood and the marginal are identical draw by draw.
        let belief = GaussianBelief::diagonal(vec![0.0, 0.0], vec![1.0, 1.0]).expect("belief");
        let candidates = vec![candidate(300.0, 1.0e-4, [0.0, 0.0])];
        let grid = nested_eig(&belief, &[], &candidates, 1.0, &EigSettings::default())
            .expect("nested EIG");
        // Zero to floating-point resolution: the likelihood and the marginal are
        // the same number, computed through one extra scaling by sigma.
        assert!(grid.estimates[0].bits.abs() < 1.0e-15);
        assert!(grid.estimates[0].standard_error_bits.abs() < 1.0e-15);
    }

    #[test]
    fn common_random_numbers_make_equal_candidates_identical() {
        let belief = GaussianBelief::diagonal(vec![0.0, 0.0], vec![1.0, 2.0]).expect("belief");
        let candidates = vec![
            candidate(300.0, 1.0e-4, [1.0, 0.5]),
            candidate(320.0, 3.0e-4, [1.0, 0.5]),
        ];
        let grid = nested_eig(&belief, &[], &candidates, 0.7, &EigSettings::default())
            .expect("nested EIG");
        assert_eq!(grid.estimates[0].bits, grid.estimates[1].bits);
        assert_eq!(
            grid.estimates[0].standard_error_bits,
            grid.estimates[1].standard_error_bits
        );
    }

    #[test]
    fn a_fixed_seed_reproduces_the_grid() {
        let belief = GaussianBelief::diagonal(vec![0.0, 0.0], vec![1.0, 2.0]).expect("belief");
        let candidates = vec![
            candidate(300.0, 1.0e-4, [1.0, 0.0]),
            candidate(320.0, 3.0e-4, [0.0, 1.0]),
        ];
        let settings = EigSettings::default();
        let first = nested_eig(&belief, &[], &candidates, 0.7, &settings).expect("nested EIG");
        let second = nested_eig(&belief, &[], &candidates, 0.7, &settings).expect("nested EIG");
        assert_eq!(first, second);
    }

    #[test]
    fn a_wider_belief_gains_more_from_the_same_measurement() {
        let narrow = scalar_belief(1.0);
        let wide = scalar_belief(4.0);
        let candidate = DesignCandidate {
            temperature_k: 300.0,
            current_a: 1.0e-4,
            jacobian_row: vec![1.0],
        };
        let narrow_bits = analytic_eig_bits(&narrow, &candidate, 1.0).expect("analytic");
        let wide_bits = analytic_eig_bits(&wide, &candidate, 1.0).expect("analytic");
        assert!(wide_bits > narrow_bits);
    }

    #[test]
    fn rejects_a_non_positive_sigma_and_an_empty_grid() {
        let belief = scalar_belief(1.0);
        let candidates = vec![DesignCandidate {
            temperature_k: 300.0,
            current_a: 1.0e-4,
            jacobian_row: vec![1.0],
        }];
        assert_eq!(
            nested_eig(&belief, &[], &candidates, 0.0, &EigSettings::default()),
            Err(InfoError::NonPositiveSigma)
        );
        assert_eq!(
            nested_eig(&belief, &[], &[], 1.0, &EigSettings::default()),
            Err(InfoError::Empty)
        );
    }

    #[test]
    fn rejects_a_singular_belief() {
        let covariance = Matrix::from_rows(&[vec![1.0, 1.0], vec![1.0, 1.0]]).expect("matrix");
        assert_eq!(
            GaussianBelief::new(vec![0.0, 0.0], covariance),
            Err(InfoError::Singular)
        );
    }
}
