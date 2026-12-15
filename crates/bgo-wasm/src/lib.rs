//! WebAssembly surface for the Browser core.
//!
//! The JavaScript side speaks typed arrays; configuration crosses as small
//! structs. Each worker owns its own instance, so nothing here may hold global
//! mutable state.

#![forbid(unsafe_code)]

use bgo_infer::{
    bulk_ess, run_nested, run_svgd, split_rhat, Case, Diagnostics, LogLikePrior, MclmcConfig,
    MclmcOutput, Model, NestedConfig, SvgdConfig, SvgdTarget,
};
use bgo_info::{
    analyze_fisher, covariance_ellipse, d_optimal_next, fisher_from_jacobian, nested_eig,
    DesignCandidate, EigSettings, GaussianBelief, Matrix,
};
use bgo_nn::Flow;
use bgo_ot::{sinkhorn_coupling, sliced_wasserstein_2, Displacement};
use bgo_ssm::{
    compare_estimators, estimate_gap_shift, estimate_thermal_modes, fit_output_error,
    simulate_control, simulate_thermal, smooth_thermal, ThermalConfig, REFERENCE_TEMPERATURE_K,
};
use wasm_bindgen::prelude::*;

/// Core version, rendered in the status bar.
#[wasm_bindgen]
pub fn core_version() -> String {
    format!("bgo-wasm {}", env!("CARGO_PKG_VERSION"))
}

/// Ideal constant-current diode voltage from the model specification.
///
/// `eg_ev` is the gap in electronvolts; numerically it equals volts because
/// `E_g[J] / q = E_g[eV]`.
#[wasm_bindgen]
pub fn ideal_diode_voltage(current: f64, temperature: f64, ln_b: f64, eta: f64, eg_ev: f64) -> f64 {
    bgo_physics::ideal_diode_voltage(current, temperature, ln_b, eta, eg_ev)
}

/// Varshni gap at a temperature, in eV.
#[wasm_bindgen]
pub fn varshni_gap(eg0: f64, alpha: f64, beta: f64, temperature: f64) -> f64 {
    bgo_physics::varshni_gap(eg0, alpha, beta, temperature)
}

/// Bose-Einstein gap at a temperature, in eV.
///
/// `a_b_ev` is `S<hbar omega>` and `theta_b_k` is `<hbar omega> / k_B`.
#[wasm_bindgen]
pub fn bose_einstein_gap(eg0: f64, a_b_ev: f64, theta_b_k: f64, temperature: f64) -> f64 {
    bgo_physics::bose_einstein_gap(eg0, a_b_ev, theta_b_k, temperature)
}

/// A completed sampler run. Arrays are copied out of WASM once, then the
/// JavaScript side owns them; no live view into WASM memory crosses the
/// boundary.
#[wasm_bindgen]
pub struct SamplerOutput {
    output: MclmcOutput,
    draws: Vec<f64>,
}

impl SamplerOutput {
    fn new(output: MclmcOutput) -> Self {
        let draws = output.by_parameter().concat();
        Self { output, draws }
    }
}

#[wasm_bindgen]
impl SamplerOutput {
    /// Comma-separated reported parameter names, in draw-array order.
    #[wasm_bindgen(getter)]
    pub fn parameter_names(&self) -> String {
        self.output.parameter_names.join(",")
    }

    /// Parameter-major draws: `parameter_count * draws_per_parameter` values.
    #[wasm_bindgen(getter)]
    pub fn draws(&self) -> Vec<f64> {
        self.draws.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn parameter_count(&self) -> u32 {
        self.output.parameter_names.len() as u32
    }

    #[wasm_bindgen(getter)]
    pub fn draws_per_parameter(&self) -> u32 {
        if self.output.parameter_names.is_empty() {
            0
        } else {
            (self.draws.len() / self.output.parameter_names.len()) as u32
        }
    }

    #[wasm_bindgen(getter)]
    pub fn chain_count(&self) -> u32 {
        self.output.chains.len() as u32
    }

    #[wasm_bindgen(getter)]
    pub fn draws_per_chain(&self) -> u32 {
        self.draws_per_parameter()
            .checked_div(self.chain_count())
            .unwrap_or(0)
    }

    /// Chain-major absolute energy errors, one value per post-warmup draw.
    #[wasm_bindgen(getter)]
    pub fn energy_error_trace(&self) -> Vec<f64> {
        self.output
            .energy_error_trace
            .iter()
            .flatten()
            .copied()
            .collect()
    }

    #[wasm_bindgen(getter)]
    pub fn rhat(&self) -> Vec<f64> {
        self.output.diagnostics.rhat.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn ess_bulk(&self) -> Vec<f64> {
        self.output.diagnostics.ess_bulk.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn rhat_max(&self) -> f64 {
        self.output.diagnostics.rhat_max
    }

    #[wasm_bindgen(getter)]
    pub fn ess_bulk_min(&self) -> f64 {
        self.output.diagnostics.ess_bulk_min
    }

    #[wasm_bindgen(getter)]
    pub fn energy_error_mean(&self) -> f64 {
        self.output.energy_error_mean
    }

    #[wasm_bindgen(getter)]
    pub fn divergences(&self) -> u32 {
        self.output.diagnostics.divergences as u32
    }

    #[wasm_bindgen(getter)]
    pub fn passes(&self) -> bool {
        self.output.diagnostics.passes
    }

    #[wasm_bindgen(getter)]
    pub fn acceptance_rate(&self) -> f64 {
        self.output.acceptance_rate
    }

    #[wasm_bindgen(getter)]
    pub fn step_size(&self) -> f64 {
        self.output.step_size
    }
}

/// Diagnostics for chains sampled independently in different workers.
///
/// `draws` is chain-major and, within each chain, parameter-major:
/// `[chain][parameter][draw]`. R-hat and bulk ESS are computed in Rust so the
/// browser cannot substitute its own convergence verdict.
#[wasm_bindgen]
pub struct DiagnosticsOutput {
    diagnostics: Diagnostics,
}

#[wasm_bindgen]
impl DiagnosticsOutput {
    #[wasm_bindgen(getter)]
    pub fn rhat(&self) -> Vec<f64> {
        self.diagnostics.rhat.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn ess_bulk(&self) -> Vec<f64> {
        self.diagnostics.ess_bulk.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn rhat_max(&self) -> f64 {
        self.diagnostics.rhat_max
    }

    #[wasm_bindgen(getter)]
    pub fn ess_bulk_min(&self) -> f64 {
        self.diagnostics.ess_bulk_min
    }

    #[wasm_bindgen(getter)]
    pub fn energy_error_mean(&self) -> f64 {
        self.diagnostics.energy_error_mean
    }

    #[wasm_bindgen(getter)]
    pub fn divergences(&self) -> u32 {
        self.diagnostics.divergences as u32
    }

    #[wasm_bindgen(getter)]
    pub fn passes(&self) -> bool {
        self.diagnostics.passes
    }
}

#[wasm_bindgen]
pub fn diagnose_chains(
    chains: u32,
    parameter_count: u32,
    draws_per_chain: u32,
    draws: &[f64],
    energy_error_mean: f64,
    divergences: u32,
) -> Result<DiagnosticsOutput, JsValue> {
    let chains = chains as usize;
    let parameter_count = parameter_count as usize;
    let draws_per_chain = draws_per_chain as usize;
    if chains == 0 || parameter_count == 0 || draws_per_chain < 2 {
        return Err(JsValue::from_str("invalid chain dimensions"));
    }
    let expected = chains
        .checked_mul(parameter_count)
        .and_then(|value| value.checked_mul(draws_per_chain))
        .ok_or_else(|| JsValue::from_str("chain dimensions overflow"))?;
    if draws.len() != expected {
        return Err(JsValue::from_str(
            "chain draw count does not match dimensions",
        ));
    }
    let mut parameters = vec![vec![Vec::with_capacity(draws_per_chain); chains]; parameter_count];
    let chain_stride = parameter_count * draws_per_chain;
    for (chain, chain_draws) in draws.chunks_exact(chain_stride).enumerate() {
        for (parameter, values) in parameters.iter_mut().enumerate() {
            let start = parameter * draws_per_chain;
            values[chain].extend_from_slice(&chain_draws[start..start + draws_per_chain]);
        }
    }

    let rhat = parameters.iter().map(|values| split_rhat(values)).collect();
    let ess_bulk = parameters.iter().map(|values| bulk_ess(values)).collect();
    Ok(DiagnosticsOutput {
        diagnostics: Diagnostics::from_parameters(
            rhat,
            ess_bulk,
            energy_error_mean,
            divergences as usize,
        ),
    })
}

/// Fisher information and its sloppy spectrum at one reported parameter point.
///
/// The model, observations and Jacobian stay in Rust; the browser receives the
/// covariance, eigenvectors and two-dimensional covariance ellipses.
#[wasm_bindgen]
pub struct FisherOutput {
    parameter_names: String,
    parameter_count: u32,
    covariance: Vec<f64>,
    eigenvalues: Vec<f64>,
    eigenvectors: Vec<f64>,
    condition_number: f64,
    stiffest_index: u32,
    sloppiest_index: u32,
    ellipse_1: Vec<f64>,
    ellipse_2: Vec<f64>,
}

#[wasm_bindgen]
impl FisherOutput {
    #[wasm_bindgen(getter)]
    pub fn parameter_names(&self) -> String {
        self.parameter_names.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn parameter_count(&self) -> u32 {
        self.parameter_count
    }

    /// Row-major covariance in reported-parameter coordinates.
    #[wasm_bindgen(getter)]
    pub fn covariance(&self) -> Vec<f64> {
        self.covariance.clone()
    }

    /// Descending Fisher eigenvalues: stiffest first, sloppiest last.
    #[wasm_bindgen(getter)]
    pub fn eigenvalues(&self) -> Vec<f64> {
        self.eigenvalues.clone()
    }

    /// Eigenvectors in the same order, flattened vector-major.
    #[wasm_bindgen(getter)]
    pub fn eigenvectors(&self) -> Vec<f64> {
        self.eigenvectors.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn condition_number(&self) -> f64 {
        self.condition_number
    }

    #[wasm_bindgen(getter)]
    pub fn stiffest_index(&self) -> u32 {
        self.stiffest_index
    }

    #[wasm_bindgen(getter)]
    pub fn sloppiest_index(&self) -> u32 {
        self.sloppiest_index
    }

    /// `[semi-major, semi-minor, angle]` for the 1-sigma ellipse in the first
    /// two reported parameters.
    #[wasm_bindgen(getter)]
    pub fn ellipse_1(&self) -> Vec<f64> {
        self.ellipse_1.clone()
    }

    /// `[semi-major, semi-minor, angle]` for the 2-sigma ellipse.
    #[wasm_bindgen(getter)]
    pub fn ellipse_2(&self) -> Vec<f64> {
        self.ellipse_2.clone()
    }
}

#[wasm_bindgen]
pub fn fisher_report(
    model: &str,
    temperature_k: &[f64],
    current_a: f64,
    sigma_v: f64,
    reported: &[f64],
) -> Result<FisherOutput, JsValue> {
    if temperature_k.len() < 2 {
        return Err(JsValue::from_str("at least two temperatures are required"));
    }
    let case = Case::new(
        model_from_name(model).map_err(|error| JsValue::from_str(&error))?,
        temperature_k.to_vec(),
        vec![0.0; temperature_k.len()],
        current_a,
        sigma_v,
    )
    .map_err(|error| JsValue::from_str(&error.to_string()))?;
    let jacobian = case
        .observation_jacobian_reported(reported)
        .map_err(|error| JsValue::from_str(&error.to_string()))?;
    let fisher = fisher_from_jacobian(&jacobian, sigma_v)
        .map_err(|error| JsValue::from_str(&error.to_string()))?;
    let report = analyze_fisher(&fisher).map_err(|error| JsValue::from_str(&error.to_string()))?;
    let ellipse_1 = covariance_ellipse(&report.covariance, 0, 1, 1.0)
        .map_err(|error| JsValue::from_str(&error.to_string()))?;
    let ellipse_2 = covariance_ellipse(&report.covariance, 0, 1, 2.0)
        .map_err(|error| JsValue::from_str(&error.to_string()))?;
    Ok(FisherOutput {
        parameter_names: case.parameter_names().join(","),
        parameter_count: case.parameter_names().len() as u32,
        covariance: report.covariance.data().to_vec(),
        eigenvalues: report.spectrum.eigenvalues.clone(),
        eigenvectors: report
            .spectrum
            .eigenvectors
            .iter()
            .flatten()
            .copied()
            .collect(),
        condition_number: report.condition_number,
        stiffest_index: report.stiffest_index as u32,
        sloppiest_index: report.sloppiest_index as u32,
        ellipse_1: vec![
            ellipse_1.semi_major,
            ellipse_1.semi_minor,
            ellipse_1.angle_rad,
        ],
        ellipse_2: vec![
            ellipse_2.semi_major,
            ellipse_2.semi_minor,
            ellipse_2.angle_rad,
        ],
    })
}

/// Synthetic 2D Gaussian calibration fixture for S2. The unit-cube prior is
/// mapped to a labelled `(E_g, ln B)` window; the evidence is compared with
/// the closed-form value from the same mapping.
const EVIDENCE_LOW: [f64; 2] = [0.8, 5.0];
const EVIDENCE_HIGH: [f64; 2] = [1.2, 6.0];
const EVIDENCE_MEAN: [f64; 2] = [1.002, 5.504_239_846];
const EVIDENCE_SIGMA: [f64; 2] = [0.003, 0.02];

struct EvidenceGaussian;

impl LogLikePrior for EvidenceGaussian {
    fn dimension(&self) -> usize {
        2
    }

    fn log_like_prior(&self, theta: &[f64]) -> f64 {
        if theta.len() != 2 {
            return f64::NEG_INFINITY;
        }
        let eg = EVIDENCE_LOW[0] + theta[0] * (EVIDENCE_HIGH[0] - EVIDENCE_LOW[0]);
        let ln_b = EVIDENCE_LOW[1] + theta[1] * (EVIDENCE_HIGH[1] - EVIDENCE_LOW[1]);
        let first = (eg - EVIDENCE_MEAN[0]) / EVIDENCE_SIGMA[0];
        let second = (ln_b - EVIDENCE_MEAN[1]) / EVIDENCE_SIGMA[1];
        -0.5 * (first * first + second * second)
    }
}

/// Nested-sampling event trace for S2, including live-point snapshots.
#[wasm_bindgen]
pub struct NestedTraceOutput {
    log_evidence: f64,
    log_evidence_error: f64,
    expected_log_evidence: f64,
    information: f64,
    iterations: u32,
    converged: bool,
    live_points: u32,
    frame_count: u32,
    parameter_names: String,
    event_iterations: Vec<u32>,
    event_log_evidence: Vec<f64>,
    event_thresholds: Vec<f64>,
    event_log_prior_volume: Vec<f64>,
    live_positions: Vec<f64>,
    prior_low: Vec<f64>,
    prior_high: Vec<f64>,
}

#[wasm_bindgen]
impl NestedTraceOutput {
    #[wasm_bindgen(getter)]
    pub fn log_evidence(&self) -> f64 {
        self.log_evidence
    }

    #[wasm_bindgen(getter)]
    pub fn log_evidence_error(&self) -> f64 {
        self.log_evidence_error
    }

    #[wasm_bindgen(getter)]
    pub fn expected_log_evidence(&self) -> f64 {
        self.expected_log_evidence
    }

    #[wasm_bindgen(getter)]
    pub fn information(&self) -> f64 {
        self.information
    }

    #[wasm_bindgen(getter)]
    pub fn iterations(&self) -> u32 {
        self.iterations
    }

    #[wasm_bindgen(getter)]
    pub fn converged(&self) -> bool {
        self.converged
    }

    #[wasm_bindgen(getter)]
    pub fn live_points(&self) -> u32 {
        self.live_points
    }

    #[wasm_bindgen(getter)]
    pub fn frame_count(&self) -> u32 {
        self.frame_count
    }

    #[wasm_bindgen(getter)]
    pub fn parameter_names(&self) -> String {
        self.parameter_names.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn event_iterations(&self) -> Vec<u32> {
        self.event_iterations.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn event_log_evidence(&self) -> Vec<f64> {
        self.event_log_evidence.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn event_thresholds(&self) -> Vec<f64> {
        self.event_thresholds.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn event_log_prior_volume(&self) -> Vec<f64> {
        self.event_log_prior_volume.clone()
    }

    /// Frame-major, then point-major, then two physical coordinates.
    #[wasm_bindgen(getter)]
    pub fn live_positions(&self) -> Vec<f64> {
        self.live_positions.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn prior_low(&self) -> Vec<f64> {
        self.prior_low.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn prior_high(&self) -> Vec<f64> {
        self.prior_high.clone()
    }
}

fn run_nested_gaussian_impl(live_points: u32, seed: u32) -> Result<NestedTraceOutput, String> {
    let live_points = (live_points.max(32) as usize).min(400);
    let config = NestedConfig {
        live_points,
        max_iterations: 4_000,
        remaining_evidence: 1.0e-3,
        seed: u64::from(seed),
        slice_steps: 30,
        trace_stride: 1,
        ..NestedConfig::default()
    };
    let mut events = Vec::new();
    let output = run_nested(&EvidenceGaussian, &config, |event| events.push(event))
        .map_err(|error| error.to_string())?;
    if events.is_empty() || events.iter().any(|event| event.live_positions.is_empty()) {
        return Err("nested sampling emitted no live-point trace".into());
    }

    let mut live_positions = Vec::with_capacity(events.len() * live_points * 2);
    for event in &events {
        for point in event.live_positions.chunks_exact(2) {
            live_positions.push(EVIDENCE_LOW[0] + point[0] * (EVIDENCE_HIGH[0] - EVIDENCE_LOW[0]));
            live_positions.push(EVIDENCE_LOW[1] + point[1] * (EVIDENCE_HIGH[1] - EVIDENCE_LOW[1]));
        }
    }
    let expected_log_evidence =
        (2.0 * std::f64::consts::PI * EVIDENCE_SIGMA[0] * EVIDENCE_SIGMA[1]
            / ((EVIDENCE_HIGH[0] - EVIDENCE_LOW[0]) * (EVIDENCE_HIGH[1] - EVIDENCE_LOW[1])))
            .ln();

    Ok(NestedTraceOutput {
        log_evidence: output.log_evidence,
        log_evidence_error: output.log_evidence_error,
        expected_log_evidence,
        information: output.information,
        iterations: output.iterations as u32,
        converged: output.converged,
        live_points: live_points as u32,
        frame_count: events.len() as u32,
        parameter_names: "eg_ev,ln_b".into(),
        event_iterations: events.iter().map(|event| event.iteration as u32).collect(),
        event_log_evidence: events.iter().map(|event| event.log_evidence).collect(),
        event_thresholds: events
            .iter()
            .map(|event| event.log_likelihood_threshold)
            .collect(),
        event_log_prior_volume: events.iter().map(|event| event.log_prior_volume).collect(),
        live_positions,
        prior_low: EVIDENCE_LOW.to_vec(),
        prior_high: EVIDENCE_HIGH.to_vec(),
    })
}

/// Run the S2 calibration fixture and return the validated event stream.
#[wasm_bindgen]
pub fn run_nested_gaussian(live_points: u32, seed: u32) -> Result<NestedTraceOutput, JsValue> {
    run_nested_gaussian_impl(live_points, seed).map_err(|error| JsValue::from_str(&error))
}

fn model_from_name(name: &str) -> Result<Model, String> {
    match name.to_ascii_uppercase().as_str() {
        "M0" => Ok(Model::M0),
        "M1" => Ok(Model::M1),
        "M2" => Ok(Model::M2),
        "M3" => Ok(Model::M3),
        "M4" => Ok(Model::M4),
        other => Err(format!("unknown model {other:?}")),
    }
}

/// Posterior predictive summaries for the M0-M4 model family.
///
/// The input draws are parameter-major, matching `SamplerOutput.draws`. Each
/// draw is converted back to the model's latent coordinates before prediction.
/// The band includes the likelihood noise, while `lines` are noiseless curves
/// sampled from the same posterior for the S1 scene.
#[wasm_bindgen]
pub struct PredictiveOutput {
    mean: Vec<f64>,
    q05: Vec<f64>,
    q50: Vec<f64>,
    q95: Vec<f64>,
    lines: Vec<f64>,
    line_count: u32,
    point_count: u32,
}

#[wasm_bindgen]
impl PredictiveOutput {
    #[wasm_bindgen(getter)]
    pub fn mean(&self) -> Vec<f64> {
        self.mean.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn q05(&self) -> Vec<f64> {
        self.q05.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn q50(&self) -> Vec<f64> {
        self.q50.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn q95(&self) -> Vec<f64> {
        self.q95.clone()
    }

    /// Line-major noiseless posterior curves: `line_count * point_count`.
    #[wasm_bindgen(getter)]
    pub fn lines(&self) -> Vec<f64> {
        self.lines.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn line_count(&self) -> u32 {
        self.line_count
    }

    #[wasm_bindgen(getter)]
    pub fn point_count(&self) -> u32 {
        self.point_count
    }
}

struct PredictiveRng {
    state: u64,
}

impl PredictiveRng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9e37_79b9_7f4a_7c15,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / 9_007_199_254_740_992.0
    }

    fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(f64::MIN_POSITIVE);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

fn quantile(sorted: &[f64], probability: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let position = probability.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    let fraction = position - lower as f64;
    sorted[lower] * (1.0 - fraction) + sorted[upper] * fraction
}

#[allow(clippy::too_many_arguments)]
fn posterior_predictive_impl(
    model: &str,
    temperature_k: &[f64],
    current_a: f64,
    sigma_v: f64,
    draws: &[f64],
    parameter_count: u32,
    draws_per_parameter: u32,
    seed: u32,
    line_count: u32,
) -> Result<PredictiveOutput, String> {
    if temperature_k.is_empty() {
        return Err("at least one temperature is required".into());
    }
    if parameter_count == 0 || draws_per_parameter < 1 {
        return Err("invalid predictive dimensions".into());
    }
    if !current_a.is_finite() || current_a <= 0.0 {
        return Err("current must be positive".into());
    }
    if !sigma_v.is_finite() || sigma_v <= 0.0 {
        return Err("likelihood sigma must be positive".into());
    }
    let parameter_count = parameter_count as usize;
    let draws_per_parameter = draws_per_parameter as usize;
    let expected = parameter_count
        .checked_mul(draws_per_parameter)
        .ok_or_else(|| "predictive dimensions overflow".to_string())?;
    if draws.len() != expected {
        return Err("predictive draw count does not match dimensions".into());
    }

    let model = model_from_name(model)?;
    let case = Case::new(
        model,
        temperature_k.to_vec(),
        vec![0.0; temperature_k.len()],
        current_a,
        sigma_v,
    )
    .map_err(|error| error.to_string())?;
    if parameter_count != case.parameter_names().len() {
        return Err("predictive parameter count does not match model".into());
    }

    let line_count = (line_count.max(1) as usize)
        .min(draws_per_parameter)
        .min(1_000);
    let point_count = temperature_k.len();
    let mut samples = vec![Vec::with_capacity(draws_per_parameter); point_count];
    let mut lines = vec![Vec::with_capacity(point_count); line_count];
    let mut line_cursor = 0usize;
    let mut rng = PredictiveRng::new(u64::from(seed));

    for draw_index in 0..draws_per_parameter {
        let mut reported = Vec::with_capacity(parameter_count);
        for parameter in 0..parameter_count {
            reported.push(draws[parameter * draws_per_parameter + draw_index]);
        }
        let latent = case.latent_from_reported(&reported);
        if latent.iter().any(|value| !value.is_finite()) {
            return Err("posterior draw could not be mapped to latent coordinates".into());
        }
        let curve = case.predicted_voltage(&latent);
        let is_line = line_cursor < line_count
            && draw_index == line_cursor * draws_per_parameter / line_count;
        for (point, base) in curve.iter().enumerate() {
            if !base.is_finite() {
                return Err("posterior predictive voltage is not finite".into());
            }
            samples[point].push(*base + sigma_v * rng.normal());
            if is_line {
                lines[line_cursor].push(*base);
            }
        }
        if is_line {
            line_cursor += 1;
        }
    }

    let mut mean = Vec::with_capacity(point_count);
    let mut q05 = Vec::with_capacity(point_count);
    let mut q50 = Vec::with_capacity(point_count);
    let mut q95 = Vec::with_capacity(point_count);
    for values in &mut samples {
        values.sort_by(f64::total_cmp);
        mean.push(values.iter().sum::<f64>() / values.len() as f64);
        q05.push(quantile(values, 0.05));
        q50.push(quantile(values, 0.5));
        q95.push(quantile(values, 0.95));
    }

    Ok(PredictiveOutput {
        mean,
        q05,
        q50,
        q95,
        lines: lines.into_iter().flatten().collect(),
        line_count: line_count as u32,
        point_count: point_count as u32,
    })
}

/// Generate predictive intervals and S1 posterior lines from a completed run.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn posterior_predictive(
    model: &str,
    temperature_k: &[f64],
    current_a: f64,
    sigma_v: f64,
    draws: &[f64],
    parameter_count: u32,
    draws_per_parameter: u32,
    seed: u32,
    line_count: u32,
) -> Result<PredictiveOutput, JsValue> {
    posterior_predictive_impl(
        model,
        temperature_k,
        current_a,
        sigma_v,
        draws,
        parameter_count,
        draws_per_parameter,
        seed,
        line_count,
    )
    .map_err(|error| JsValue::from_str(&error))
}

#[allow(clippy::too_many_arguments)]
fn run_sampler_impl(
    model: &str,
    temperature_k: &[f64],
    voltage_v: &[f64],
    current_a: f64,
    sigma_v: f64,
    chains: u32,
    warmup: u32,
    draws: u32,
    seed: u32,
    pilot_seed: u32,
    target_accept: f64,
    initial_step: f64,
    mean_trajectory_steps: f64,
    energy_error_limit: f64,
) -> Result<SamplerOutput, String> {
    let case = Case::new(
        model_from_name(model)?,
        temperature_k.to_vec(),
        voltage_v.to_vec(),
        current_a,
        sigma_v,
    )
    .map_err(|error| error.to_string())?;
    let config = MclmcConfig {
        chains: chains as usize,
        warmup: warmup as usize,
        draws: draws as usize,
        seed: u64::from(seed),
        pilot_seed: u64::from(pilot_seed),
        target_accept,
        initial_step,
        mean_trajectory_steps,
        energy_error_limit,
    };
    bgo_infer::run_mclmc(&case, &config)
        .map(SamplerOutput::new)
        .map_err(|error| error.to_string())
}

/// Run the browser sampler on a synthetic case.
///
/// `passes` is the fail-closed diagnostic gate. Callers must not render a
/// converged state when it is false.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn run_sampler(
    model: &str,
    temperature_k: &[f64],
    voltage_v: &[f64],
    current_a: f64,
    sigma_v: f64,
    chains: u32,
    warmup: u32,
    draws: u32,
    seed: u32,
    pilot_seed: u32,
    target_accept: f64,
    initial_step: f64,
    mean_trajectory_steps: f64,
    energy_error_limit: f64,
) -> Result<SamplerOutput, JsValue> {
    run_sampler_impl(
        model,
        temperature_k,
        voltage_v,
        current_a,
        sigma_v,
        chains,
        warmup,
        draws,
        seed,
        pilot_seed,
        target_accept,
        initial_step,
        mean_trajectory_steps,
        energy_error_limit,
    )
    .map_err(|error| JsValue::from_str(&error))
}

/// Standardise a model target so one isotropic RBF bandwidth is meaningful
/// across parameters with very different prior scales.
struct StandardizedCaseTarget<'a> {
    case: &'a Case,
    center: Vec<f64>,
    scale: Vec<f64>,
}

impl SvgdTarget for StandardizedCaseTarget<'_> {
    fn dimension(&self) -> usize {
        self.case.latent_len()
    }

    fn logp_and_grad(&self, standardised: &[f64]) -> (f64, Vec<f64>) {
        if standardised.len() != self.center.len() {
            return (f64::NEG_INFINITY, vec![0.0; self.center.len()]);
        }
        let theta = self
            .center
            .iter()
            .zip(&self.scale)
            .zip(standardised)
            .map(|((center, scale), value)| center + scale * value)
            .collect::<Vec<_>>();
        let (logp, gradient) = self.case.logp_and_grad(&theta);
        let gradient = gradient
            .iter()
            .zip(&self.scale)
            .map(|(value, scale)| value * scale)
            .collect();
        (logp, gradient)
    }
}

struct SvgdRng(u64);

impl SvgdRng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
    }

    fn normal(&mut self) -> f64 {
        let first = self.uniform();
        let second = self.uniform();
        (-2.0 * first.ln()).sqrt() * (2.0 * std::f64::consts::PI * second).cos()
    }
}

/// SVGD particle trajectory and the MCLMC/W2 comparison for S3.
#[wasm_bindgen]
pub struct SvgdOutput {
    parameter_names: String,
    parameter_count: u32,
    particle_count: u32,
    frame_count: u32,
    iterations: u32,
    trajectory: Vec<f64>,
    particles: Vec<f64>,
    svgd_mean: Vec<f64>,
    svgd_variance: Vec<f64>,
    mclmc_mean: Vec<f64>,
    mclmc_variance: Vec<f64>,
    mclmc_particles: Vec<f64>,
    mclmc_particle_count: u32,
    w2_distance: f64,
    w2_bootstrap_se: f64,
    bandwidth: f64,
    step_size: f64,
    final_logp_mean: f64,
}

#[wasm_bindgen]
impl SvgdOutput {
    #[wasm_bindgen(getter)]
    pub fn parameter_names(&self) -> String {
        self.parameter_names.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn parameter_count(&self) -> u32 {
        self.parameter_count
    }

    #[wasm_bindgen(getter)]
    pub fn particle_count(&self) -> u32 {
        self.particle_count
    }

    #[wasm_bindgen(getter)]
    pub fn frame_count(&self) -> u32 {
        self.frame_count
    }

    #[wasm_bindgen(getter)]
    pub fn iterations(&self) -> u32 {
        self.iterations
    }

    /// Frame-major, particle-major, parameter-major reported coordinates.
    #[wasm_bindgen(getter)]
    pub fn trajectory(&self) -> Vec<f64> {
        self.trajectory.clone()
    }

    /// Final particles, particle-major, reported coordinates.
    #[wasm_bindgen(getter)]
    pub fn particles(&self) -> Vec<f64> {
        self.particles.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn svgd_mean(&self) -> Vec<f64> {
        self.svgd_mean.clone()
    }

    /// Population variance of the SVGD cloud, in reported units.
    #[wasm_bindgen(getter)]
    pub fn svgd_variance(&self) -> Vec<f64> {
        self.svgd_variance.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn mclmc_mean(&self) -> Vec<f64> {
        self.mclmc_mean.clone()
    }

    /// Population variance of the MCLMC draws, in reported units.
    #[wasm_bindgen(getter)]
    pub fn mclmc_variance(&self) -> Vec<f64> {
        self.mclmc_variance.clone()
    }

    /// Evenly subsampled MCLMC draws used for the visual overlay and W2.
    #[wasm_bindgen(getter)]
    pub fn mclmc_particles(&self) -> Vec<f64> {
        self.mclmc_particles.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn mclmc_particle_count(&self) -> u32 {
        self.mclmc_particle_count
    }

    /// Sliced-W2 in prior-standardised units.
    #[wasm_bindgen(getter)]
    pub fn w2_distance(&self) -> f64 {
        self.w2_distance
    }

    #[wasm_bindgen(getter)]
    pub fn w2_bootstrap_se(&self) -> f64 {
        self.w2_bootstrap_se
    }

    #[wasm_bindgen(getter)]
    pub fn bandwidth(&self) -> f64 {
        self.bandwidth
    }

    #[wasm_bindgen(getter)]
    pub fn step_size(&self) -> f64 {
        self.step_size
    }

    #[wasm_bindgen(getter)]
    pub fn final_logp_mean(&self) -> f64 {
        self.final_logp_mean
    }
}

#[allow(clippy::too_many_arguments)]
fn run_svgd_comparison_impl(
    model: &str,
    temperature_k: &[f64],
    voltage_v: &[f64],
    current_a: f64,
    sigma_v: f64,
    mclmc_draws: &[f64],
    parameter_count: u32,
    draws_per_parameter: u32,
    particles: u32,
    iterations: u32,
    step_size: f64,
    bandwidth: f64,
    seed: u32,
    trace_frames: u32,
) -> Result<SvgdOutput, String> {
    let case = Case::new(
        model_from_name(model)?,
        temperature_k.to_vec(),
        voltage_v.to_vec(),
        current_a,
        sigma_v,
    )
    .map_err(|error| error.to_string())?;
    if case.model != Model::M0 {
        return Err("S3 currently uses the two-parameter M0 target".into());
    }
    let dimension = case.latent_len();
    let parameter_count = parameter_count as usize;
    let draws_per_parameter = draws_per_parameter as usize;
    if parameter_count != dimension {
        return Err("MCLMC parameter count does not match the S3 target".into());
    }
    if draws_per_parameter < 2
        || mclmc_draws.len() != parameter_count.saturating_mul(draws_per_parameter)
    {
        return Err("MCLMC draw dimensions do not match the S3 target".into());
    }
    if !(8..=512).contains(&particles) {
        return Err("S3 particle count must be between 8 and 512".into());
    }
    if !(1..=2_000).contains(&iterations) {
        return Err("S3 iterations must be between 1 and 2000".into());
    }
    if !(2..=iterations).contains(&trace_frames) {
        return Err("S3 trace frames must be between 2 and the iteration count".into());
    }
    if !step_size.is_finite() || step_size <= 0.0 || !bandwidth.is_finite() || bandwidth <= 0.0 {
        return Err("S3 step size and bandwidth must be positive and finite".into());
    }

    let center = case.prior_center();
    let scale = case.prior_scales();
    let target = StandardizedCaseTarget {
        case: &case,
        center: center.clone(),
        scale: scale.clone(),
    };
    let mut rng = SvgdRng::new(u64::from(seed));
    let mut initial = Vec::with_capacity(particles as usize);
    for _ in 0..particles {
        let mut particle = Vec::with_capacity(dimension);
        for _ in 0..dimension {
            particle.push(rng.normal().clamp(-2.5, 2.5));
        }
        initial.push(particle);
    }
    let trace_every = (iterations as usize / trace_frames as usize).max(1);
    let svgd = run_svgd(
        &target,
        &initial,
        &SvgdConfig {
            iterations: iterations as usize,
            step_size,
            bandwidth,
            trace_every,
        },
    )
    .map_err(|error| error.to_string())?;

    let mut trajectory = Vec::with_capacity(svgd.trajectory.len() * particles as usize * dimension);
    for frame in &svgd.trajectory {
        for particle in frame {
            for (coordinate, value) in particle.iter().enumerate() {
                trajectory.push(center[coordinate] + scale[coordinate] * value);
            }
        }
    }
    let particles_flat = svgd
        .particles
        .iter()
        .flat_map(|particle| {
            particle
                .iter()
                .enumerate()
                .map(|(coordinate, value)| center[coordinate] + scale[coordinate] * value)
        })
        .collect::<Vec<_>>();
    let svgd_mean = center
        .iter()
        .zip(&scale)
        .zip(&svgd.mean)
        .map(|((center, scale), value)| center + scale * value)
        .collect::<Vec<_>>();
    let svgd_variance = scale
        .iter()
        .zip(&svgd.variance)
        .map(|(scale, value)| scale * scale * value)
        .collect::<Vec<_>>();

    let mut mclmc_mean = vec![0.0; parameter_count];
    let mut mclmc_variance = vec![0.0; parameter_count];
    for parameter in 0..parameter_count {
        let values = (0..draws_per_parameter)
            .map(|draw| mclmc_draws[parameter * draws_per_parameter + draw])
            .collect::<Vec<_>>();
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        let variance = values
            .iter()
            .map(|value| {
                let difference = value - mean;
                difference * difference
            })
            .sum::<f64>()
            / values.len() as f64;
        mclmc_mean[parameter] = mean;
        mclmc_variance[parameter] = variance;
    }

    let comparison_count = (particles as usize).min(draws_per_parameter);
    let mut mclmc_particles = Vec::with_capacity(comparison_count * parameter_count);
    let mut mclmc_standardised = Vec::with_capacity(comparison_count);
    for index in 0..comparison_count {
        let draw = index * draws_per_parameter / comparison_count;
        let mut point = Vec::with_capacity(parameter_count);
        let mut standardised = Vec::with_capacity(parameter_count);
        for parameter in 0..parameter_count {
            let value = mclmc_draws[parameter * draws_per_parameter + draw];
            point.push(value);
            standardised.push((value - center[parameter]) / scale[parameter]);
        }
        mclmc_particles.extend(point);
        mclmc_standardised.push(standardised);
    }

    let w2 = sliced_wasserstein_2(
        &svgd.particles,
        &mclmc_standardised,
        96,
        128,
        u64::from(seed) ^ 0x9e37_79b9_7f4a_7c15,
    )
    .map_err(|error| error.to_string())?;

    Ok(SvgdOutput {
        parameter_names: case.parameter_names().join(","),
        parameter_count: parameter_count as u32,
        particle_count: particles,
        frame_count: svgd.trajectory.len() as u32,
        iterations,
        trajectory,
        particles: particles_flat,
        svgd_mean,
        svgd_variance,
        mclmc_mean,
        mclmc_variance,
        mclmc_particles,
        mclmc_particle_count: comparison_count as u32,
        w2_distance: w2.distance,
        w2_bootstrap_se: w2.bootstrap_standard_error,
        bandwidth,
        step_size,
        final_logp_mean: svgd.final_logp_mean,
    })
}

/// Run SVGD on the M0 target and compare its final cloud with MCLMC draws.
///
/// The W2 distance is computed in prior-standardised coordinates so the
/// `E_g` and `ln B` scales cannot dominate the comparison arbitrarily.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn run_svgd_comparison(
    model: &str,
    temperature_k: &[f64],
    voltage_v: &[f64],
    current_a: f64,
    sigma_v: f64,
    mclmc_draws: &[f64],
    parameter_count: u32,
    draws_per_parameter: u32,
    particles: u32,
    iterations: u32,
    step_size: f64,
    bandwidth: f64,
    seed: u32,
    trace_frames: u32,
) -> Result<SvgdOutput, JsValue> {
    run_svgd_comparison_impl(
        model,
        temperature_k,
        voltage_v,
        current_a,
        sigma_v,
        mclmc_draws,
        parameter_count,
        draws_per_parameter,
        particles,
        iterations,
        step_size,
        bandwidth,
        seed,
        trace_frames,
    )
    .map_err(|error| JsValue::from_str(&error))
}

/// Amortised M0 posterior draws from the exported conditional spline flow.
#[wasm_bindgen]
pub struct NpeOutput {
    parameter_names: String,
    parameter_count: u32,
    sample_count: u32,
    draws: Vec<f64>,
    mean: Vec<f64>,
    variance: Vec<f64>,
    q05: Vec<f64>,
    q50: Vec<f64>,
    q95: Vec<f64>,
    ood_distance: f64,
    ood_threshold: f64,
    ood: bool,
    weights_sha256: String,
}

#[wasm_bindgen]
impl NpeOutput {
    #[wasm_bindgen(getter)]
    pub fn parameter_names(&self) -> String {
        self.parameter_names.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn parameter_count(&self) -> u32 {
        self.parameter_count
    }

    #[wasm_bindgen(getter)]
    pub fn sample_count(&self) -> u32 {
        self.sample_count
    }

    /// Parameter-major draws: `parameter_count * sample_count` values.
    #[wasm_bindgen(getter)]
    pub fn draws(&self) -> Vec<f64> {
        self.draws.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn mean(&self) -> Vec<f64> {
        self.mean.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn variance(&self) -> Vec<f64> {
        self.variance.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn q05(&self) -> Vec<f64> {
        self.q05.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn q50(&self) -> Vec<f64> {
        self.q50.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn q95(&self) -> Vec<f64> {
        self.q95.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn ood_distance(&self) -> f64 {
        self.ood_distance
    }

    #[wasm_bindgen(getter)]
    pub fn ood_threshold(&self) -> f64 {
        self.ood_threshold
    }

    #[wasm_bindgen(getter)]
    pub fn ood(&self) -> bool {
        self.ood
    }

    #[wasm_bindgen(getter)]
    pub fn weights_sha256(&self) -> String {
        self.weights_sha256.clone()
    }
}

fn run_npe_impl(
    manifest_json: &str,
    weights: &[u8],
    condition: &[f64],
    samples: u32,
    seed: u32,
) -> Result<NpeOutput, String> {
    if !(1..=20_000).contains(&samples) {
        return Err("NPE sample count must be between 1 and 20,000".into());
    }
    let flow = Flow::from_json(manifest_json, weights).map_err(|error| error.to_string())?;
    let parameter_count = flow.parameter_dim();
    if condition.len() != flow.condition_dim() {
        return Err("NPE condition length does not match the manifest".into());
    }
    let sample_count = samples as usize;
    let sample_major = flow
        .sample(condition, sample_count, u64::from(seed))
        .map_err(|error| error.to_string())?;
    let mut draws = vec![0.0; parameter_count * sample_count];
    for sample in 0..sample_count {
        for parameter in 0..parameter_count {
            draws[parameter * sample_count + sample] =
                sample_major[sample * parameter_count + parameter];
        }
    }

    let mut mean = Vec::with_capacity(parameter_count);
    let mut variance = Vec::with_capacity(parameter_count);
    let mut q05 = Vec::with_capacity(parameter_count);
    let mut q50 = Vec::with_capacity(parameter_count);
    let mut q95 = Vec::with_capacity(parameter_count);
    for parameter in 0..parameter_count {
        let values = draws[parameter * sample_count..(parameter + 1) * sample_count].to_vec();
        let average = values.iter().sum::<f64>() / sample_count as f64;
        let spread = values
            .iter()
            .map(|value| {
                let difference = value - average;
                difference * difference
            })
            .sum::<f64>()
            / sample_count as f64;
        let mut sorted = values;
        sorted.sort_by(f64::total_cmp);
        mean.push(average);
        variance.push(spread);
        q05.push(quantile(&sorted, 0.05));
        q50.push(quantile(&sorted, 0.5));
        q95.push(quantile(&sorted, 0.95));
    }

    let ood_distance = flow
        .ood_distance(condition)
        .map_err(|error| error.to_string())?;
    let ood_threshold = flow.ood_threshold();
    Ok(NpeOutput {
        parameter_names: flow.parameter_names().join(","),
        parameter_count: parameter_count as u32,
        sample_count: samples,
        draws,
        mean,
        variance,
        q05,
        q50,
        q95,
        ood_distance,
        ood_threshold,
        ood: ood_distance > ood_threshold,
        weights_sha256: flow.weights_sha256().to_owned(),
    })
}

/// Run the frozen M0 conditional spline flow. Weights and manifest are fetched
/// lazily by the app and passed as bytes, so the core WASM stays architecture
/// only.
#[wasm_bindgen]
pub fn run_npe(
    manifest_json: &str,
    weights: &[u8],
    condition: &[f64],
    samples: u32,
    seed: u32,
) -> Result<NpeOutput, JsValue> {
    run_npe_impl(manifest_json, weights, condition, samples, seed)
        .map_err(|error| JsValue::from_str(&error))
}

/// First slice of the S6 thermal twin: plate, junction and sensor trajectories
/// with a recovered sensor lag.
#[wasm_bindgen]
pub struct ThermalTwinOutput {
    time_s: Vec<f64>,
    plate_k: Vec<f64>,
    junction_k: Vec<f64>,
    sensor_k: Vec<f64>,
    observed_k: Vec<f64>,
    ukf_junction_k: Vec<f64>,
    rts_junction_k: Vec<f64>,
    rts_sensor_k: Vec<f64>,
    rts_sd_k: Vec<f64>,
    gp_mean_k: Vec<f64>,
    gp_sd_k: Vec<f64>,
    matern_mean_k: Vec<f64>,
    matern_sd_k: Vec<f64>,
    matern_rms_k: f64,
    matern_length_scale_s: f64,
    matern_signal_sd_k: f64,
    matern_coverage_95: f64,
    matern_at_grid_edge: bool,
    junction_rmse_k: f64,
    sensor_rmse_k: f64,
    gp_rms_k: f64,
    kalman_log_likelihood: f64,
    dmd_tau_s: Vec<f64>,
    dmd_tau_low_s: Vec<f64>,
    dmd_tau_high_s: Vec<f64>,
    dmd_bootstrap_replicates: u32,
    dmd_frequency_rad_s: Vec<f64>,
    dmd_relative_residual: f64,
    dmd_max_relative_error: f64,
    greybox_tau_s: Vec<f64>,
    greybox_tau_low_s: Vec<f64>,
    greybox_tau_high_s: Vec<f64>,
    greybox_bootstrap_replicates: u32,
    greybox_max_relative_error: f64,
    greybox_output_rms_k: f64,
    rc_tau_s: Vec<f64>,
    rc_dmd_relative_error: Vec<f64>,
    rc_greybox_relative_error: Vec<f64>,
    rc_disagreement_modes: Vec<u32>,
    rc_tolerance: f64,
    gap_reference_temperature_k: f64,
    gap_raw_offset_ev: f64,
    gap_raw_sd_ev: f64,
    gap_corrected_offset_ev: f64,
    gap_corrected_sd_ev: f64,
    gap_shift_ev: f64,
    gap_shift_sd_ev: f64,
    gap_shift_low_ev: f64,
    gap_shift_high_ev: f64,
    gap_mean_lag_k: f64,
    gap_points: u32,
    gap_readout_noise_ev: f64,
    control_time_s: Vec<f64>,
    control_setpoint_k: Vec<f64>,
    control_pid_k: Vec<f64>,
    control_mpc_k: Vec<f64>,
    control_step_k: f64,
    control_band_k: f64,
    control_horizon_steps: u32,
    control_horizon_s: f64,
    control_error_weight: f64,
    control_move_weight: f64,
    control_max_command_k: f64,
    control_pid_gains: Vec<f64>,
    control_pid_settling_s: f64,
    control_pid_overshoot_percent: f64,
    control_pid_steady_state_k: f64,
    control_mpc_settling_s: f64,
    control_mpc_overshoot_percent: f64,
    control_mpc_steady_state_k: f64,
    sample_count: u32,
    lag_tau_s: f64,
    true_tau_s: f64,
    max_lag_k: f64,
    ambient_k: f64,
    heater_k: f64,
}

#[wasm_bindgen]
impl ThermalTwinOutput {
    #[wasm_bindgen(getter)]
    pub fn time_s(&self) -> Vec<f64> {
        self.time_s.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn plate_k(&self) -> Vec<f64> {
        self.plate_k.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn junction_k(&self) -> Vec<f64> {
        self.junction_k.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn sensor_k(&self) -> Vec<f64> {
        self.sensor_k.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn observed_k(&self) -> Vec<f64> {
        self.observed_k.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn ukf_junction_k(&self) -> Vec<f64> {
        self.ukf_junction_k.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn rts_junction_k(&self) -> Vec<f64> {
        self.rts_junction_k.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn rts_sensor_k(&self) -> Vec<f64> {
        self.rts_sensor_k.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn rts_sd_k(&self) -> Vec<f64> {
        self.rts_sd_k.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn gp_mean_k(&self) -> Vec<f64> {
        self.gp_mean_k.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn gp_sd_k(&self) -> Vec<f64> {
        self.gp_sd_k.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn matern_mean_k(&self) -> Vec<f64> {
        self.matern_mean_k.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn matern_sd_k(&self) -> Vec<f64> {
        self.matern_sd_k.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn matern_rms_k(&self) -> f64 {
        self.matern_rms_k
    }

    #[wasm_bindgen(getter)]
    pub fn matern_length_scale_s(&self) -> f64 {
        self.matern_length_scale_s
    }

    #[wasm_bindgen(getter)]
    pub fn matern_signal_sd_k(&self) -> f64 {
        self.matern_signal_sd_k
    }

    #[wasm_bindgen(getter)]
    pub fn matern_coverage_95(&self) -> f64 {
        self.matern_coverage_95
    }

    #[wasm_bindgen(getter)]
    pub fn matern_at_grid_edge(&self) -> bool {
        self.matern_at_grid_edge
    }

    #[wasm_bindgen(getter)]
    pub fn junction_rmse_k(&self) -> f64 {
        self.junction_rmse_k
    }

    #[wasm_bindgen(getter)]
    pub fn sensor_rmse_k(&self) -> f64 {
        self.sensor_rmse_k
    }

    #[wasm_bindgen(getter)]
    pub fn gp_rms_k(&self) -> f64 {
        self.gp_rms_k
    }

    #[wasm_bindgen(getter)]
    pub fn kalman_log_likelihood(&self) -> f64 {
        self.kalman_log_likelihood
    }

    #[wasm_bindgen(getter)]
    pub fn dmd_tau_s(&self) -> Vec<f64> {
        self.dmd_tau_s.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn dmd_tau_low_s(&self) -> Vec<f64> {
        self.dmd_tau_low_s.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn dmd_tau_high_s(&self) -> Vec<f64> {
        self.dmd_tau_high_s.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn dmd_bootstrap_replicates(&self) -> u32 {
        self.dmd_bootstrap_replicates
    }

    #[wasm_bindgen(getter)]
    pub fn dmd_frequency_rad_s(&self) -> Vec<f64> {
        self.dmd_frequency_rad_s.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn dmd_relative_residual(&self) -> f64 {
        self.dmd_relative_residual
    }

    #[wasm_bindgen(getter)]
    pub fn dmd_max_relative_error(&self) -> f64 {
        self.dmd_max_relative_error
    }

    #[wasm_bindgen(getter)]
    pub fn greybox_tau_s(&self) -> Vec<f64> {
        self.greybox_tau_s.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn greybox_tau_low_s(&self) -> Vec<f64> {
        self.greybox_tau_low_s.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn greybox_tau_high_s(&self) -> Vec<f64> {
        self.greybox_tau_high_s.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn greybox_bootstrap_replicates(&self) -> u32 {
        self.greybox_bootstrap_replicates
    }

    #[wasm_bindgen(getter)]
    pub fn greybox_max_relative_error(&self) -> f64 {
        self.greybox_max_relative_error
    }

    #[wasm_bindgen(getter)]
    pub fn greybox_output_rms_k(&self) -> f64 {
        self.greybox_output_rms_k
    }

    #[wasm_bindgen(getter)]
    pub fn sample_count(&self) -> u32 {
        self.sample_count
    }

    #[wasm_bindgen(getter)]
    pub fn lag_tau_s(&self) -> f64 {
        self.lag_tau_s
    }

    #[wasm_bindgen(getter)]
    pub fn true_tau_s(&self) -> f64 {
        self.true_tau_s
    }

    #[wasm_bindgen(getter)]
    pub fn max_lag_k(&self) -> f64 {
        self.max_lag_k
    }

    #[wasm_bindgen(getter)]
    pub fn ambient_k(&self) -> f64 {
        self.ambient_k
    }

    #[wasm_bindgen(getter)]
    pub fn heater_k(&self) -> f64 {
        self.heater_k
    }

    #[wasm_bindgen(getter)]
    pub fn rc_tau_s(&self) -> Vec<f64> {
        self.rc_tau_s.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn rc_dmd_relative_error(&self) -> Vec<f64> {
        self.rc_dmd_relative_error.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn rc_greybox_relative_error(&self) -> Vec<f64> {
        self.rc_greybox_relative_error.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn rc_disagreement_modes(&self) -> Vec<u32> {
        self.rc_disagreement_modes.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn rc_tolerance(&self) -> f64 {
        self.rc_tolerance
    }

    #[wasm_bindgen(getter)]
    pub fn gap_reference_temperature_k(&self) -> f64 {
        self.gap_reference_temperature_k
    }

    #[wasm_bindgen(getter)]
    pub fn gap_raw_offset_ev(&self) -> f64 {
        self.gap_raw_offset_ev
    }

    #[wasm_bindgen(getter)]
    pub fn gap_raw_sd_ev(&self) -> f64 {
        self.gap_raw_sd_ev
    }

    #[wasm_bindgen(getter)]
    pub fn gap_corrected_offset_ev(&self) -> f64 {
        self.gap_corrected_offset_ev
    }

    #[wasm_bindgen(getter)]
    pub fn gap_corrected_sd_ev(&self) -> f64 {
        self.gap_corrected_sd_ev
    }

    #[wasm_bindgen(getter)]
    pub fn gap_shift_ev(&self) -> f64 {
        self.gap_shift_ev
    }

    #[wasm_bindgen(getter)]
    pub fn gap_shift_sd_ev(&self) -> f64 {
        self.gap_shift_sd_ev
    }

    #[wasm_bindgen(getter)]
    pub fn gap_shift_low_ev(&self) -> f64 {
        self.gap_shift_low_ev
    }

    #[wasm_bindgen(getter)]
    pub fn gap_shift_high_ev(&self) -> f64 {
        self.gap_shift_high_ev
    }

    #[wasm_bindgen(getter)]
    pub fn gap_mean_lag_k(&self) -> f64 {
        self.gap_mean_lag_k
    }

    #[wasm_bindgen(getter)]
    pub fn gap_points(&self) -> u32 {
        self.gap_points
    }

    #[wasm_bindgen(getter)]
    pub fn gap_readout_noise_ev(&self) -> f64 {
        self.gap_readout_noise_ev
    }

    #[wasm_bindgen(getter)]
    pub fn control_time_s(&self) -> Vec<f64> {
        self.control_time_s.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn control_setpoint_k(&self) -> Vec<f64> {
        self.control_setpoint_k.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn control_pid_k(&self) -> Vec<f64> {
        self.control_pid_k.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn control_mpc_k(&self) -> Vec<f64> {
        self.control_mpc_k.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn control_step_k(&self) -> f64 {
        self.control_step_k
    }

    #[wasm_bindgen(getter)]
    pub fn control_band_k(&self) -> f64 {
        self.control_band_k
    }

    #[wasm_bindgen(getter)]
    pub fn control_horizon_steps(&self) -> u32 {
        self.control_horizon_steps
    }

    #[wasm_bindgen(getter)]
    pub fn control_horizon_s(&self) -> f64 {
        self.control_horizon_s
    }

    #[wasm_bindgen(getter)]
    pub fn control_error_weight(&self) -> f64 {
        self.control_error_weight
    }

    #[wasm_bindgen(getter)]
    pub fn control_move_weight(&self) -> f64 {
        self.control_move_weight
    }

    #[wasm_bindgen(getter)]
    pub fn control_max_command_k(&self) -> f64 {
        self.control_max_command_k
    }

    #[wasm_bindgen(getter)]
    pub fn control_pid_gains(&self) -> Vec<f64> {
        self.control_pid_gains.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn control_pid_settling_s(&self) -> f64 {
        self.control_pid_settling_s
    }

    #[wasm_bindgen(getter)]
    pub fn control_pid_overshoot_percent(&self) -> f64 {
        self.control_pid_overshoot_percent
    }

    #[wasm_bindgen(getter)]
    pub fn control_pid_steady_state_k(&self) -> f64 {
        self.control_pid_steady_state_k
    }

    #[wasm_bindgen(getter)]
    pub fn control_mpc_settling_s(&self) -> f64 {
        self.control_mpc_settling_s
    }

    #[wasm_bindgen(getter)]
    pub fn control_mpc_overshoot_percent(&self) -> f64 {
        self.control_mpc_overshoot_percent
    }

    #[wasm_bindgen(getter)]
    pub fn control_mpc_steady_state_k(&self) -> f64 {
        self.control_mpc_steady_state_k
    }
}

fn run_thermal_twin_impl(seed: u32) -> Result<ThermalTwinOutput, String> {
    let config = ThermalConfig {
        seed: u64::from(seed),
        ..ThermalConfig::default()
    };
    let run = simulate_thermal(&config)?;
    let estimate = smooth_thermal(&config, &run)?;
    let modes = estimate_thermal_modes(&config, &run.time_s, &run.observed_k)?;
    let greybox = fit_output_error(&config, &run.time_s, &run.observed_k)?;
    let rc = compare_estimators(&config, &modes, &greybox)?;
    let gap = estimate_gap_shift(
        &config,
        &run.time_s,
        &run.junction_k,
        &run.sensor_k,
        &estimate.smoothed_junction_k,
        REFERENCE_TEMPERATURE_K,
    )?;
    let control = simulate_control(&config, u64::from(seed))?;
    Ok(ThermalTwinOutput {
        sample_count: run.time_s.len() as u32,
        time_s: run.time_s,
        plate_k: run.plate_k,
        junction_k: run.junction_k,
        sensor_k: run.sensor_k,
        observed_k: run.observed_k,
        ukf_junction_k: estimate.filtered_junction_k,
        rts_junction_k: estimate.smoothed_junction_k,
        rts_sensor_k: estimate.smoothed_sensor_k,
        rts_sd_k: estimate.smoothed_junction_sd_k,
        gp_mean_k: estimate.gp_mean_k,
        gp_sd_k: estimate.gp_sd_k,
        matern_mean_k: estimate.matern_mean_k,
        matern_sd_k: estimate.matern_sd_k,
        matern_rms_k: estimate.matern_rms_k,
        matern_length_scale_s: estimate.matern_length_scale_s,
        matern_signal_sd_k: estimate.matern_signal_sd_k,
        matern_coverage_95: estimate.matern_coverage_95,
        matern_at_grid_edge: estimate.matern_at_grid_edge,
        junction_rmse_k: estimate.junction_rmse_k,
        sensor_rmse_k: estimate.sensor_rmse_k,
        gp_rms_k: estimate.gp_rms_k,
        kalman_log_likelihood: estimate.log_likelihood,
        dmd_tau_s: modes.time_constants_s,
        dmd_tau_low_s: modes.time_constant_low_s,
        dmd_tau_high_s: modes.time_constant_high_s,
        dmd_bootstrap_replicates: modes.bootstrap_replicates as u32,
        dmd_frequency_rad_s: modes.frequencies_rad_s,
        dmd_relative_residual: modes.relative_residual,
        dmd_max_relative_error: modes.max_relative_error,
        greybox_tau_s: greybox.time_constants_s,
        greybox_tau_low_s: greybox.time_constant_low_s,
        greybox_tau_high_s: greybox.time_constant_high_s,
        greybox_bootstrap_replicates: greybox.bootstrap_replicates as u32,
        greybox_max_relative_error: greybox.max_relative_error,
        greybox_output_rms_k: greybox.output_rms_k,
        rc_tau_s: rc.rc_time_constants_s,
        rc_dmd_relative_error: rc.dmd_relative_error,
        rc_greybox_relative_error: rc.greybox_relative_error,
        rc_disagreement_modes: rc
            .disagreement_modes
            .into_iter()
            .map(|index| index as u32)
            .collect(),
        rc_tolerance: rc.tolerance,
        gap_reference_temperature_k: gap.reference_temperature_k,
        gap_raw_offset_ev: gap.raw.intercept_ev,
        gap_raw_sd_ev: gap.raw.intercept_sd_ev,
        gap_corrected_offset_ev: gap.corrected.intercept_ev,
        gap_corrected_sd_ev: gap.corrected.intercept_sd_ev,
        gap_shift_ev: gap.shift_ev,
        gap_shift_sd_ev: gap.shift_sd_ev,
        gap_shift_low_ev: gap.shift_low_ev,
        gap_shift_high_ev: gap.shift_high_ev,
        gap_mean_lag_k: gap.mean_lag_k,
        gap_points: gap.points as u32,
        gap_readout_noise_ev: gap.readout_noise_ev,
        control_time_s: control.time_s,
        control_setpoint_k: control.setpoint_k,
        control_pid_k: control.pid_k,
        control_mpc_k: control.mpc_k,
        control_step_k: control.step_k,
        control_band_k: control.settling_band_k,
        control_horizon_steps: control.horizon_steps as u32,
        control_horizon_s: control.horizon_s,
        control_error_weight: control.error_weight,
        control_move_weight: control.move_weight,
        control_max_command_k: control.max_command_k,
        control_pid_gains: control.pid_gains.to_vec(),
        control_pid_settling_s: control.pid.settling_s,
        control_pid_overshoot_percent: control.pid.overshoot_percent,
        control_pid_steady_state_k: control.pid.steady_state_error_k,
        control_mpc_settling_s: control.mpc.settling_s,
        control_mpc_overshoot_percent: control.mpc.overshoot_percent,
        control_mpc_steady_state_k: control.mpc.steady_state_error_k,
        lag_tau_s: run.lag_tau_s,
        true_tau_s: run.true_tau_s,
        max_lag_k: run.max_lag_k,
        ambient_k: run.ambient_k,
        heater_k: run.heater_k,
    })
}

/// Run the synthetic thermal twin. The returned series and recovered lag are
/// computed in Rust; the page only draws them.
#[wasm_bindgen]
pub fn run_thermal_twin(seed: u32) -> Result<ThermalTwinOutput, JsValue> {
    run_thermal_twin_impl(seed).map_err(|error| JsValue::from_str(&error))
}

// --- S8 Next Measurement ---------------------------------------------------
//
// The design grid is the linearised M0 forward model at the reported
// parameters, the same rows the EIG benchmark and the D-optimal benchmark use.
// The belief is the posterior covariance after the shared five-point start
// design, so every candidate is scored by what it adds to what is already
// known. Both criteria are evaluable from the one grid, which is what makes the
// terrain and the recommendation visibly comparable.

/// Temperatures of the candidate grid, in kelvin.
const DESIGN_GRID_K: [f64; 4] = [280.0, 300.0, 340.0, 400.0];
/// Temperatures the forward model is evaluated at: the candidates plus the
/// start design's 320, 360 and 380 K points that condition the belief.
const DESIGN_ROW_K: [f64; 7] = [280.0, 300.0, 320.0, 340.0, 360.0, 380.0, 400.0];
/// Currents of the candidate grid, in amperes.
const DESIGN_GRID_A: [f64; 3] = [1.0e-4, 3.0e-4, 1.0e-3];
/// The five-point design the belief is conditioned on.
const DESIGN_START_K: [f64; 5] = [300.0, 320.0, 340.0, 360.0, 380.0];
/// Current of the start design.
const DESIGN_BASE_CURRENT_A: f64 = 3.0e-4;
/// Nominal reported parameters the Jacobian is evaluated at.
const DESIGN_NOMINAL: [f64; 2] = [1.05, 5.5];
/// Likelihood sigma of the committed synthetic M0 case.
const DESIGN_SIGMA_V: f64 = 1.253e-4;
/// Rounds the reader-versus-designer game allows.
const DESIGN_ROUNDS: usize = 5;

/// Every candidate row on the grid, from one forward model per current.
fn design_candidates() -> Result<Vec<DesignCandidate>, String> {
    let mut candidates = Vec::with_capacity(DESIGN_GRID_K.len() * DESIGN_GRID_A.len());
    for current in DESIGN_GRID_A {
        let case = Case::new(
            Model::M0,
            DESIGN_ROW_K.to_vec(),
            DESIGN_ROW_K.iter().map(|_| 0.7).collect(),
            current,
            DESIGN_SIGMA_V,
        )
        .map_err(|error| error.to_string())?;
        let rows = case
            .observation_jacobian_reported(&DESIGN_NOMINAL)
            .map_err(|error| error.to_string())?;
        for temperature in DESIGN_GRID_K {
            let index = DESIGN_ROW_K
                .iter()
                .position(|value| (*value - temperature).abs() < 1.0e-9)
                .ok_or_else(|| format!("{temperature} K is not on the evaluation grid"))?;
            candidates.push(DesignCandidate {
                temperature_k: temperature,
                current_a: current,
                jacobian_row: rows[index].clone(),
            });
        }
    }
    Ok(candidates)
}

/// Information matrix of the five-point start design.
///
/// Two of the start temperatures are not candidates, so the start design is
/// evaluated from its own forward model rather than from the candidate grid.
fn design_start_fisher() -> Result<Matrix, String> {
    let case = Case::new(
        Model::M0,
        DESIGN_START_K.to_vec(),
        DESIGN_START_K.iter().map(|_| 0.7).collect(),
        DESIGN_BASE_CURRENT_A,
        DESIGN_SIGMA_V,
    )
    .map_err(|error| error.to_string())?;
    let rows = case
        .observation_jacobian_reported(&DESIGN_NOMINAL)
        .map_err(|error| error.to_string())?;
    let mut fisher = Matrix::zeros(2, 2).map_err(|error| error.to_string())?;
    for row in rows {
        let point =
            fisher_from_jacobian(&[row], DESIGN_SIGMA_V).map_err(|error| error.to_string())?;
        fisher = fisher.add(&point).map_err(|error| error.to_string())?;
    }
    Ok(fisher)
}

fn design_width_eg_ev(fisher: &Matrix) -> Result<f64, String> {
    analyze_fisher(fisher)
        .map_err(|error| error.to_string())?
        .covariance
        .get(0, 0)
        .map(f64::sqrt)
        .map_err(|error| error.to_string())
}

fn is_start_point(candidate: &DesignCandidate) -> bool {
    (candidate.current_a - DESIGN_BASE_CURRENT_A).abs() <= 1.0e-12
        && DESIGN_START_K
            .iter()
            .any(|temperature| (*temperature - candidate.temperature_k).abs() <= 1.0e-9)
}

/// EIG terrain, the D-optimal and EIG picks, and the belief they were scored at.
#[wasm_bindgen]
pub struct DesignReportOutput {
    candidate_temperature_k: Vec<f64>,
    candidate_current_a: Vec<f64>,
    candidate_bits: Vec<f64>,
    candidate_standard_error_bits: Vec<f64>,
    candidate_duplicate: Vec<u8>,
    candidate_d_optimal_score: Vec<f64>,
    d_optimal_index: u32,
    eig_optimal_index: u32,
    d_optimal_score: f64,
    belief_sd_eg_ev: f64,
    belief_sd_ln_b: f64,
    start_temperature_k: Vec<f64>,
    base_current_a: f64,
    sigma_v: f64,
    outer: u32,
    inner: u32,
    inner_prior: u32,
    seed: u32,
    candidates: u32,
}

#[wasm_bindgen]
impl DesignReportOutput {
    #[wasm_bindgen(getter)]
    pub fn candidate_temperature_k(&self) -> Vec<f64> {
        self.candidate_temperature_k.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn candidate_current_a(&self) -> Vec<f64> {
        self.candidate_current_a.clone()
    }

    /// Expected information gain per candidate, in bits.
    #[wasm_bindgen(getter)]
    pub fn candidate_bits(&self) -> Vec<f64> {
        self.candidate_bits.clone()
    }

    /// Monte Carlo standard error of each candidate's bits.
    #[wasm_bindgen(getter)]
    pub fn candidate_standard_error_bits(&self) -> Vec<f64> {
        self.candidate_standard_error_bits.clone()
    }

    /// 1 where the candidate is already in the start design (zero bits).
    #[wasm_bindgen(getter)]
    pub fn candidate_duplicate(&self) -> Vec<u8> {
        self.candidate_duplicate.clone()
    }

    /// `ln det(F_0 + F_candidate)` per candidate, the D-optimal score.
    #[wasm_bindgen(getter)]
    pub fn candidate_d_optimal_score(&self) -> Vec<f64> {
        self.candidate_d_optimal_score.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn d_optimal_index(&self) -> u32 {
        self.d_optimal_index
    }

    #[wasm_bindgen(getter)]
    pub fn eig_optimal_index(&self) -> u32 {
        self.eig_optimal_index
    }

    #[wasm_bindgen(getter)]
    pub fn d_optimal_score(&self) -> f64 {
        self.d_optimal_score
    }

    #[wasm_bindgen(getter)]
    pub fn belief_sd_eg_ev(&self) -> f64 {
        self.belief_sd_eg_ev
    }

    #[wasm_bindgen(getter)]
    pub fn belief_sd_ln_b(&self) -> f64 {
        self.belief_sd_ln_b
    }

    #[wasm_bindgen(getter)]
    pub fn start_temperature_k(&self) -> Vec<f64> {
        self.start_temperature_k.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn base_current_a(&self) -> f64 {
        self.base_current_a
    }

    #[wasm_bindgen(getter)]
    pub fn sigma_v(&self) -> f64 {
        self.sigma_v
    }

    #[wasm_bindgen(getter)]
    pub fn outer(&self) -> u32 {
        self.outer
    }

    #[wasm_bindgen(getter)]
    pub fn inner(&self) -> u32 {
        self.inner
    }

    #[wasm_bindgen(getter)]
    pub fn inner_prior(&self) -> u32 {
        self.inner_prior
    }

    #[wasm_bindgen(getter)]
    pub fn seed(&self) -> u32 {
        self.seed
    }

    #[wasm_bindgen(getter)]
    pub fn candidates(&self) -> u32 {
        self.candidates
    }
}

/// Evaluate the EIG terrain and both design criteria for the M0 grid.
#[wasm_bindgen]
pub fn run_design_report(seed: u32) -> Result<DesignReportOutput, JsValue> {
    run_design_report_impl(seed).map_err(|error| JsValue::from_str(&error))
}

fn run_design_report_impl(seed: u32) -> Result<DesignReportOutput, String> {
    let candidates = design_candidates()?;
    let start = design_start_fisher()?;
    let belief = GaussianBelief::new(
        DESIGN_NOMINAL.to_vec(),
        analyze_fisher(&start)
            .map_err(|error| error.to_string())?
            .covariance,
    )
    .map_err(|error| error.to_string())?;
    let measured = DESIGN_START_K
        .iter()
        .map(|temperature| (*temperature, DESIGN_BASE_CURRENT_A))
        .collect::<Vec<_>>();
    let settings = EigSettings {
        seed: u64::from(seed),
        ..EigSettings::default()
    };
    let grid = nested_eig(&belief, &measured, &candidates, DESIGN_SIGMA_V, &settings)
        .map_err(|error| error.to_string())?;
    // A point already in the start design cannot be recommended again, so the
    // D-optimal search runs over the unmeasured candidates and the scores are
    // mapped back onto the full grid for the table.
    let eligible = candidates
        .iter()
        .enumerate()
        .filter(|(_, candidate)| !is_start_point(candidate))
        .collect::<Vec<_>>();
    let pool = eligible
        .iter()
        .map(|(_, candidate)| (*candidate).clone())
        .collect::<Vec<_>>();
    let choice = d_optimal_next(&start, &pool, DESIGN_SIGMA_V)
        .map_err(|error| error.to_string())?
        .ok_or_else(|| "no candidate leaves the information matrix nonsingular".to_owned())?;
    let d_optimal_index = eligible[choice.index].0;
    let mut d_optimal_scores = vec![f64::NEG_INFINITY; candidates.len()];
    for (slot, (index, _)) in eligible.iter().enumerate() {
        d_optimal_scores[*index] = choice.scores[slot];
    }
    let eig_optimal = grid
        .estimates
        .iter()
        .filter(|estimate| !estimate.duplicate)
        .max_by(|left, right| left.bits.total_cmp(&right.bits))
        .ok_or_else(|| "every candidate is already measured".to_owned())?;

    Ok(DesignReportOutput {
        candidate_temperature_k: candidates
            .iter()
            .map(|candidate| candidate.temperature_k)
            .collect(),
        candidate_current_a: candidates
            .iter()
            .map(|candidate| candidate.current_a)
            .collect(),
        candidate_bits: grid
            .estimates
            .iter()
            .map(|estimate| estimate.bits)
            .collect(),
        candidate_standard_error_bits: grid
            .estimates
            .iter()
            .map(|estimate| estimate.standard_error_bits)
            .collect(),
        candidate_duplicate: candidates
            .iter()
            .map(|candidate| u8::from(is_start_point(candidate)))
            .collect(),
        candidate_d_optimal_score: d_optimal_scores,
        d_optimal_index: d_optimal_index as u32,
        eig_optimal_index: eig_optimal.index as u32,
        d_optimal_score: choice.score,
        belief_sd_eg_ev: belief
            .covariance
            .get(0, 0)
            .map_err(|error| error.to_string())?
            .sqrt(),
        belief_sd_ln_b: belief
            .covariance
            .get(1, 1)
            .map_err(|error| error.to_string())?
            .sqrt(),
        start_temperature_k: DESIGN_START_K.to_vec(),
        base_current_a: DESIGN_BASE_CURRENT_A,
        sigma_v: DESIGN_SIGMA_V,
        outer: settings.outer as u32,
        inner: settings.inner as u32,
        inner_prior: settings.inner_prior as u32,
        seed,
        candidates: candidates.len() as u32,
    })
}

/// One reader-versus-designer replay. Both paths start from the same belief;
/// the designer takes the D-optimal point for its own current belief each round
/// and the reader's picks are replayed in order.
#[wasm_bindgen]
pub struct DesignGameOutput {
    round_index: Vec<u32>,
    reader_pick: Vec<u32>,
    designer_pick: Vec<u32>,
    reader_sd_eg_ev: Vec<f64>,
    designer_sd_eg_ev: Vec<f64>,
    matched: Vec<u8>,
    initial_sd_eg_ev: f64,
    reader_final_sd_eg_ev: f64,
    designer_final_sd_eg_ev: f64,
    matched_rounds: u32,
    max_rounds: u32,
}

#[wasm_bindgen]
impl DesignGameOutput {
    #[wasm_bindgen(getter)]
    pub fn round_index(&self) -> Vec<u32> {
        self.round_index.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn reader_pick(&self) -> Vec<u32> {
        self.reader_pick.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn designer_pick(&self) -> Vec<u32> {
        self.designer_pick.clone()
    }

    /// Posterior sd of `E_g` after the reader's pick, in eV.
    #[wasm_bindgen(getter)]
    pub fn reader_sd_eg_ev(&self) -> Vec<f64> {
        self.reader_sd_eg_ev.clone()
    }

    /// Posterior sd of `E_g` after the designer's pick, in eV.
    #[wasm_bindgen(getter)]
    pub fn designer_sd_eg_ev(&self) -> Vec<f64> {
        self.designer_sd_eg_ev.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn matched(&self) -> Vec<u8> {
        self.matched.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn initial_sd_eg_ev(&self) -> f64 {
        self.initial_sd_eg_ev
    }

    #[wasm_bindgen(getter)]
    pub fn reader_final_sd_eg_ev(&self) -> f64 {
        self.reader_final_sd_eg_ev
    }

    #[wasm_bindgen(getter)]
    pub fn designer_final_sd_eg_ev(&self) -> f64 {
        self.designer_final_sd_eg_ev
    }

    #[wasm_bindgen(getter)]
    pub fn matched_rounds(&self) -> u32 {
        self.matched_rounds
    }

    #[wasm_bindgen(getter)]
    pub fn max_rounds(&self) -> u32 {
        self.max_rounds
    }
}

/// Replay the reader's picks against the D-optimal designer.
#[wasm_bindgen]
pub fn run_design_game(reader_picks: &[u32]) -> Result<DesignGameOutput, JsValue> {
    run_design_game_impl(reader_picks).map_err(|error| JsValue::from_str(&error))
}

fn run_design_game_impl(reader_picks: &[u32]) -> Result<DesignGameOutput, String> {
    if reader_picks.len() > DESIGN_ROUNDS {
        return Err(format!(
            "the game has {DESIGN_ROUNDS} rounds; {} picks were supplied",
            reader_picks.len()
        ));
    }
    let candidates = design_candidates()?;
    let start = design_start_fisher()?;
    let mut reader_fisher = start.clone();
    let mut designer_fisher = start;
    let mut reader_measured: Vec<(f64, f64)> = Vec::new();
    let mut designer_measured: Vec<(f64, f64)> = Vec::new();
    let initial = design_width_eg_ev(&reader_fisher)?;
    let mut round_index = Vec::with_capacity(reader_picks.len());
    let mut reader_pick = Vec::with_capacity(reader_picks.len());
    let mut designer_pick = Vec::with_capacity(reader_picks.len());
    let mut reader_sd = Vec::with_capacity(reader_picks.len());
    let mut designer_sd = Vec::with_capacity(reader_picks.len());
    let mut matched = Vec::with_capacity(reader_picks.len());
    let mut matched_rounds = 0;

    for (round, pick) in reader_picks.iter().map(|index| *index as usize).enumerate() {
        let candidate = candidates
            .get(pick)
            .ok_or_else(|| format!("candidate {pick} is not on the grid"))?;
        if reader_measured.iter().any(|(temperature, current)| {
            (*temperature - candidate.temperature_k).abs() <= 1.0e-9
                && (*current - candidate.current_a).abs() <= 1.0e-12
        }) {
            return Err(format!(
                "round {}: {:.0} K at {:.1} mA is already in your design",
                round + 1,
                candidate.temperature_k,
                candidate.current_a * 1.0e3
            ));
        }
        let available = candidates
            .iter()
            .enumerate()
            .filter(|(_, candidate)| {
                !designer_measured.iter().any(|(temperature, current)| {
                    (*temperature - candidate.temperature_k).abs() <= 1.0e-9
                        && (*current - candidate.current_a).abs() <= 1.0e-12
                })
            })
            .map(|(index, candidate)| (index, candidate.clone()))
            .collect::<Vec<_>>();
        let choice = d_optimal_next(
            &designer_fisher,
            &available
                .iter()
                .map(|(_, candidate)| candidate.clone())
                .collect::<Vec<_>>(),
            DESIGN_SIGMA_V,
        )
        .map_err(|error| error.to_string())?
        .ok_or_else(|| "the designer has no nonsingular candidate left".to_owned())?;
        let designer_index = available[choice.index].0;
        let designer_choice = &candidates[designer_index];

        let reader_point = fisher_from_jacobian(
            std::slice::from_ref(&candidate.jacobian_row),
            DESIGN_SIGMA_V,
        )
        .map_err(|error| error.to_string())?;
        reader_fisher = reader_fisher
            .add(&reader_point)
            .map_err(|error| error.to_string())?;
        reader_measured.push((candidate.temperature_k, candidate.current_a));

        let designer_point = fisher_from_jacobian(
            std::slice::from_ref(&designer_choice.jacobian_row),
            DESIGN_SIGMA_V,
        )
        .map_err(|error| error.to_string())?;
        designer_fisher = designer_fisher
            .add(&designer_point)
            .map_err(|error| error.to_string())?;
        designer_measured.push((designer_choice.temperature_k, designer_choice.current_a));

        round_index.push(round as u32);
        reader_pick.push(pick as u32);
        designer_pick.push(designer_index as u32);
        reader_sd.push(design_width_eg_ev(&reader_fisher)?);
        designer_sd.push(design_width_eg_ev(&designer_fisher)?);
        let same = pick == designer_index;
        matched.push(u8::from(same));
        if same {
            matched_rounds += 1;
        }
    }

    Ok(DesignGameOutput {
        initial_sd_eg_ev: initial,
        reader_final_sd_eg_ev: design_width_eg_ev(&reader_fisher)?,
        designer_final_sd_eg_ev: design_width_eg_ev(&designer_fisher)?,
        reader_sd_eg_ev: reader_sd,
        designer_sd_eg_ev: designer_sd,
        matched_rounds,
        max_rounds: DESIGN_ROUNDS as u32,
        round_index,
        reader_pick,
        designer_pick,
        matched,
    })
}

// --- S5 Morph --------------------------------------------------------------
//
// Two synthetic Gaussian beliefs over (E_g, ln B) on the same seven-point
// design: M0, the lab's linear diode, and M1, which adds the T^eta prefactor
// and lets the gap trade against the prefactor. M1's cloud is its marginal over
// (E_g, ln B) after marginalising eta, so both clouds live on the same two
// axes. Both are linearised at the same seven points and the same nominal
// parameters, so the only difference the animation shows is the assumption.
//
// The target model is M1, not M4: `observation_jacobian_reported` supports only
// M0 and M1 because M2-M4 parameterise their latent vectors through a transform,
// and a scene is no reason to mix latent and reported derivatives. The issue's
// S5 text names M4; `docs/validation.md` and the page say M1 and why.

/// Particles per cloud. The design's range is 500-1,000; 500 is the floor and
/// the measured coupling cost is recorded in `docs/validation.md`.
const MORPH_PARTICLES: u32 = 500;
/// Animation frames, evenly spaced on t in [0, 1] by the Rust interpolation.
const MORPH_FRAMES: u32 = 41;
/// Entropic weight, in pooled posterior standard deviations.
const MORPH_EPSILON: f64 = 5.0e-2;
/// Marginal tolerance the coupling must reach before the scene will report it.
const MORPH_TOLERANCE: f64 = 1.0e-6;
/// Hard sweep budget for the coupling.
const MORPH_MAX_SWEEPS: u32 = 4_000;
/// Temperature the E_g and ln B axes are reported at, in kelvin.
const MORPH_REFERENCE_K: f64 = 340.0;
/// The prefactor exponent of the synthetic M1 belief.
const MORPH_ETA: f64 = 3.0;
/// The shared nominal point the two beliefs are linearised at.
const MORPH_NOMINAL_EG_EV: f64 = 1.05;
const MORPH_NOMINAL_LN_B: f64 = 5.5;

struct MorphBeliefs {
    /// Covariance of (E_g at the reference temperature, ln B) under M0.
    source: [[f64; 2]; 2],
    /// The same block under M1, after marginalising eta.
    target: [[f64; 2]; 2],
    /// Stiffest Fisher direction of M0 in raw parameter units.
    stiff: [f64; 2],
    /// Condition number of the M0 information matrix.
    condition: f64,
}

fn morph_beliefs() -> Result<MorphBeliefs, String> {
    let case = Case::new(
        Model::M0,
        DESIGN_ROW_K.to_vec(),
        vec![0.7; DESIGN_ROW_K.len()],
        DESIGN_BASE_CURRENT_A,
        DESIGN_SIGMA_V,
    )
    .map_err(|error| error.to_string())?;
    let rows = case
        .observation_jacobian_reported(&[MORPH_NOMINAL_EG_EV, MORPH_NOMINAL_LN_B])
        .map_err(|error| error.to_string())?;
    let fisher = fisher_from_jacobian(&rows, DESIGN_SIGMA_V).map_err(|error| error.to_string())?;
    let report = analyze_fisher(&fisher).map_err(|error| error.to_string())?;
    let source = [
        [
            report
                .covariance
                .get(0, 0)
                .map_err(|error| error.to_string())?,
            report
                .covariance
                .get(0, 1)
                .map_err(|error| error.to_string())?,
        ],
        [
            report
                .covariance
                .get(1, 0)
                .map_err(|error| error.to_string())?,
            report
                .covariance
                .get(1, 1)
                .map_err(|error| error.to_string())?,
        ],
    ];
    let stiff = report
        .spectrum
        .eigenvectors
        .first()
        .ok_or_else(|| "the M0 information matrix has no eigenvectors".to_owned())?;
    if stiff.len() != 2 {
        return Err("the M0 information matrix is not two-dimensional".to_owned());
    }

    // The same seven points and the same nominal gap and prefactor, with eta
    // free. Its (E_g, ln B) block is the marginal after marginalising eta.
    let reported = [MORPH_NOMINAL_EG_EV, MORPH_NOMINAL_LN_B, MORPH_ETA];
    let case1 = Case::new(
        Model::M1,
        DESIGN_ROW_K.to_vec(),
        vec![0.7; DESIGN_ROW_K.len()],
        DESIGN_BASE_CURRENT_A,
        DESIGN_SIGMA_V,
    )
    .map_err(|error| error.to_string())?;
    let rows1 = case1
        .observation_jacobian_reported(&reported)
        .map_err(|error| error.to_string())?;
    let fisher1 =
        fisher_from_jacobian(&rows1, DESIGN_SIGMA_V).map_err(|error| error.to_string())?;
    let report1 = analyze_fisher(&fisher1).map_err(|error| error.to_string())?;
    let target = [
        [
            report1
                .covariance
                .get(0, 0)
                .map_err(|error| error.to_string())?,
            report1
                .covariance
                .get(0, 1)
                .map_err(|error| error.to_string())?,
        ],
        [
            report1
                .covariance
                .get(1, 0)
                .map_err(|error| error.to_string())?,
            report1
                .covariance
                .get(1, 1)
                .map_err(|error| error.to_string())?,
        ],
    ];
    if target[0][0].is_nan() || target[0][0] <= source[0][0] {
        return Err(format!(
            "M1's marginal E_g variance {:e} is not wider than M0's {:e}",
            target[0][0], source[0][0]
        ));
    }

    Ok(MorphBeliefs {
        source,
        target,
        stiff: [stiff[0], stiff[1]],
        condition: report.condition_number,
    })
}

/// Deterministic 2x2 Gaussian draws; the scene is a function of the seed.
struct MorphRng(u64);

impl MorphRng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x6d6f_7270_685f_3531)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
    }

    fn normal(&mut self) -> f64 {
        let first = self.uniform();
        let second = self.uniform();
        (-2.0 * first.ln()).sqrt() * (2.0 * std::f64::consts::PI * second).cos()
    }
}

fn cholesky(covariance: [[f64; 2]; 2]) -> Result<[[f64; 2]; 2], String> {
    if !covariance[0][0].is_finite() || covariance[0][0] <= 0.0 {
        return Err("the belief is not positive definite".to_owned());
    }
    let first = covariance[0][0].sqrt();
    let lower = covariance[1][0] / first;
    let second = covariance[1][1] - lower * lower;
    if !second.is_finite() || second <= 0.0 {
        return Err("the belief is not positive definite".to_owned());
    }
    Ok([[first, 0.0], [lower, second.sqrt()]])
}

fn draw_centred(count: usize, factor: [[f64; 2]; 2], rng: &mut MorphRng) -> Vec<Vec<f64>> {
    (0..count)
        .map(|_| {
            let first = rng.normal();
            let second = rng.normal();
            vec![
                factor[0][0] * first,
                factor[1][0] * first + factor[1][1] * second,
            ]
        })
        .collect()
}

/// Posterior particles of M0 and M4, the coupling between them, and the
/// displacement paths the S5 scene animates.
#[wasm_bindgen]
pub struct MorphReportOutput {
    particle_count: u32,
    frame_count: u32,
    dimension: u32,
    source: Vec<f64>,
    target: Vec<f64>,
    trajectory: Vec<f64>,
    displacement: Vec<f64>,
    stiff_share: Vec<f64>,
    source_mean: Vec<f64>,
    source_sd: Vec<f64>,
    target_mean: Vec<f64>,
    target_sd: Vec<f64>,
    w2_plan: f64,
    w2_matched: f64,
    max_displacement: f64,
    sinkhorn_epsilon: f64,
    sinkhorn_iterations: u32,
    sinkhorn_converged: bool,
    sinkhorn_marginal_error: f64,
    reference_temperature_k: f64,
    nominal_eg_ev: f64,
    nominal_ln_b: f64,
    stiff_direction: Vec<f64>,
    condition_number: f64,
    seed: u32,
}

#[wasm_bindgen]
impl MorphReportOutput {
    #[wasm_bindgen(getter)]
    pub fn particle_count(&self) -> u32 {
        self.particle_count
    }

    #[wasm_bindgen(getter)]
    pub fn frame_count(&self) -> u32 {
        self.frame_count
    }

    #[wasm_bindgen(getter)]
    pub fn dimension(&self) -> u32 {
        self.dimension
    }

    /// M0 particles, particle-major `(E_g[eV], ln B)`.
    #[wasm_bindgen(getter)]
    pub fn source(&self) -> Vec<f64> {
        self.source.clone()
    }

    /// M4 particles, particle-major `(E_g[eV], ln B)`.
    #[wasm_bindgen(getter)]
    pub fn target(&self) -> Vec<f64> {
        self.target.clone()
    }

    /// Frame-major, particle-major, parameter-major path from the Rust
    /// interpolation. Frame 0 is the source set; the last frame is the target.
    #[wasm_bindgen(getter)]
    pub fn trajectory(&self) -> Vec<f64> {
        self.trajectory.clone()
    }

    /// Each source particle's total displacement, particle-major.
    #[wasm_bindgen(getter)]
    pub fn displacement(&self) -> Vec<f64> {
        self.displacement.clone()
    }

    /// Share of each displacement along the stiffest M0 Fisher direction.
    #[wasm_bindgen(getter)]
    pub fn stiff_share(&self) -> Vec<f64> {
        self.stiff_share.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn source_mean(&self) -> Vec<f64> {
        self.source_mean.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn source_sd(&self) -> Vec<f64> {
        self.source_sd.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn target_mean(&self) -> Vec<f64> {
        self.target_mean.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn target_sd(&self) -> Vec<f64> {
        self.target_sd.clone()
    }

    /// `sqrt(<plan, cost>)` in pooled posterior standard deviations, the same
    /// number the coupling test validates.
    #[wasm_bindgen(getter)]
    pub fn w2_plan(&self) -> f64 {
        self.w2_plan
    }

    /// The assignment's own distance at `t = 0`, for comparison only.
    #[wasm_bindgen(getter)]
    pub fn w2_matched(&self) -> f64 {
        self.w2_matched
    }

    #[wasm_bindgen(getter)]
    pub fn max_displacement(&self) -> f64 {
        self.max_displacement
    }

    #[wasm_bindgen(getter)]
    pub fn sinkhorn_epsilon(&self) -> f64 {
        self.sinkhorn_epsilon
    }

    #[wasm_bindgen(getter)]
    pub fn sinkhorn_iterations(&self) -> u32 {
        self.sinkhorn_iterations
    }

    #[wasm_bindgen(getter)]
    pub fn sinkhorn_converged(&self) -> bool {
        self.sinkhorn_converged
    }

    #[wasm_bindgen(getter)]
    pub fn sinkhorn_marginal_error(&self) -> f64 {
        self.sinkhorn_marginal_error
    }

    #[wasm_bindgen(getter)]
    pub fn reference_temperature_k(&self) -> f64 {
        self.reference_temperature_k
    }

    #[wasm_bindgen(getter)]
    pub fn nominal_eg_ev(&self) -> f64 {
        self.nominal_eg_ev
    }

    #[wasm_bindgen(getter)]
    pub fn nominal_ln_b(&self) -> f64 {
        self.nominal_ln_b
    }

    /// Stiffest M0 Fisher direction, in the two reported parameters.
    #[wasm_bindgen(getter)]
    pub fn stiff_direction(&self) -> Vec<f64> {
        self.stiff_direction.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn condition_number(&self) -> f64 {
        self.condition_number
    }

    #[wasm_bindgen(getter)]
    pub fn seed(&self) -> u32 {
        self.seed
    }
}

/// Compute the M0-to-M1 particle transport for S5. `particles = 0` uses the
/// scene default of 500.
#[wasm_bindgen]
pub fn run_morph_report(particles: u32, seed: u32) -> Result<MorphReportOutput, JsValue> {
    run_morph_report_impl(particles, seed).map_err(|error| JsValue::from_str(&error))
}

fn run_morph_report_impl(particles: u32, seed: u32) -> Result<MorphReportOutput, String> {
    let count = if particles == 0 {
        MORPH_PARTICLES as usize
    } else {
        particles.clamp(2, 2_000) as usize
    };
    let beliefs = morph_beliefs()?;
    let source_factor = cholesky(beliefs.source)?;
    let target_factor = cholesky(beliefs.target)?;
    let mut rng = MorphRng::new(u64::from(seed));
    let source = draw_centred(count, source_factor, &mut rng);
    let target = draw_centred(count, target_factor, &mut rng);

    // Work in pooled posterior standard deviations so neither parameter's units
    // dominate a Euclidean cost.
    let pooled = [
        ((beliefs.source[0][0] + beliefs.target[0][0]) * 0.5).sqrt(),
        ((beliefs.source[1][1] + beliefs.target[1][1]) * 0.5).sqrt(),
    ];
    if pooled.iter().any(|value| value.is_nan() || *value <= 0.0) {
        return Err("a pooled posterior scale is not positive".to_owned());
    }
    let standardise = |points: &[Vec<f64>]| -> Vec<Vec<f64>> {
        points
            .iter()
            .map(|point| vec![point[0] / pooled[0], point[1] / pooled[1]])
            .collect()
    };
    let source_z = standardise(&source);
    let target_z = standardise(&target);

    let mut cost = Vec::with_capacity(count * count);
    for first in &source_z {
        for second in &target_z {
            let dx = first[0] - second[0];
            let dy = first[1] - second[1];
            cost.push(dx * dx + dy * dy);
        }
    }
    let weights = vec![1.0 / count as f64; count];
    let coupling = sinkhorn_coupling(
        &weights,
        &weights,
        &cost,
        MORPH_EPSILON,
        MORPH_TOLERANCE,
        MORPH_MAX_SWEEPS as usize,
    )
    .map_err(|error| error.to_string())?;
    let displacement = Displacement::from_coupling(&source_z, &target_z, &coupling.plan)
        .map_err(|error| error.to_string())?;
    let frames = displacement
        .frames(MORPH_FRAMES as usize)
        .map_err(|error| error.to_string())?;
    // The Fisher eigenvector is a raw-parameter direction; in standardised
    // coordinates it is rescaled axis by axis.
    let direction = [beliefs.stiff[0] / pooled[0], beliefs.stiff[1] / pooled[1]];
    let stiff_share = displacement
        .direction_share(&direction)
        .map_err(|error| error.to_string())?;

    // Back to the reported units the page draws. The affine map is applied to
    // the returned path, not re-interpolated, so frame 0 and the last frame are
    // still the endpoint sets.
    let to_reported = |flat: &[f64]| -> Vec<f64> {
        let mut reported = Vec::with_capacity(flat.len());
        for point in flat.chunks_exact(2) {
            reported.push(MORPH_NOMINAL_EG_EV + point[0] * pooled[0]);
            reported.push(MORPH_NOMINAL_LN_B + point[1] * pooled[1]);
        }
        reported
    };
    let source_reported = to_reported(displacement.source());
    let target_reported = to_reported(displacement.target());
    let trajectory = to_reported(&frames);
    let displacement_reported = to_reported(&displacement.displacement());

    let (source_mean_eg, source_sd_eg) = column_sd(&source_reported, 0, pooled[0]);
    let (source_mean_ln, source_sd_ln) = column_sd(&source_reported, 1, pooled[1]);
    let (target_mean_eg, target_sd_eg) = column_sd(&target_reported, 0, pooled[0]);
    let (target_mean_ln, target_sd_ln) = column_sd(&target_reported, 1, pooled[1]);

    Ok(MorphReportOutput {
        particle_count: count as u32,
        frame_count: MORPH_FRAMES,
        dimension: 2,
        source: source_reported,
        target: target_reported,
        trajectory,
        displacement: displacement_reported,
        stiff_share,
        source_mean: vec![source_mean_eg, source_mean_ln],
        source_sd: vec![source_sd_eg, source_sd_ln],
        target_mean: vec![target_mean_eg, target_mean_ln],
        target_sd: vec![target_sd_eg, target_sd_ln],
        w2_plan: coupling.cost.max(0.0).sqrt(),
        w2_matched: displacement.w2(),
        max_displacement: displacement.max_displacement(),
        sinkhorn_epsilon: coupling.epsilon,
        sinkhorn_iterations: coupling.iterations as u32,
        sinkhorn_converged: coupling.converged,
        sinkhorn_marginal_error: coupling.marginal_error,
        reference_temperature_k: MORPH_REFERENCE_K,
        nominal_eg_ev: MORPH_NOMINAL_EG_EV,
        nominal_ln_b: MORPH_NOMINAL_LN_B,
        stiff_direction: beliefs.stiff.to_vec(),
        condition_number: beliefs.condition,
        seed,
    })
}

/// Emission colour for S7: CIE 1931 chromaticity, sRGB and the spectral locus.
#[wasm_bindgen]
pub struct ColourReportOutput {
    x: f64,
    y: f64,
    visible: bool,
    r: f64,
    g: f64,
    b: f64,
    wavelength_nm: f64,
    locus_xy: Vec<f64>,
}

#[wasm_bindgen]
impl ColourReportOutput {
    #[wasm_bindgen(getter)]
    pub fn x(&self) -> f64 {
        self.x
    }
    #[wasm_bindgen(getter)]
    pub fn y(&self) -> f64 {
        self.y
    }
    #[wasm_bindgen(getter)]
    pub fn visible(&self) -> bool {
        self.visible
    }
    #[wasm_bindgen(getter)]
    pub fn r(&self) -> f64 {
        self.r
    }
    #[wasm_bindgen(getter)]
    pub fn g(&self) -> f64 {
        self.g
    }
    #[wasm_bindgen(getter)]
    pub fn b(&self) -> f64 {
        self.b
    }
    #[wasm_bindgen(getter)]
    pub fn wavelength_nm(&self) -> f64 {
        self.wavelength_nm
    }
    /// Flattened CIE 1931 spectral locus `x, y` pairs from 380 to 700 nm.
    #[wasm_bindgen(getter)]
    pub fn locus_xy(&self) -> Vec<f64> {
        self.locus_xy.clone()
    }
}

fn emission_xyz(gap_ev: f64, temperature_k: f64) -> bgo_physics::Xyz {
    use bgo_physics::units::{BOLTZMANN, ELEMENTARY_CHARGE};
    let fwhm_ev = 1.8 * BOLTZMANN * temperature_k.max(1.0) / ELEMENTARY_CHARGE;
    let sigma_ev = fwhm_ev / 2.354_820_043_16;
    let mut xyz = bgo_physics::Xyz {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };
    if !gap_ev.is_finite() || !sigma_ev.is_finite() || sigma_ev <= 0.0 {
        return xyz;
    }
    for wavelength in 380..=780 {
        let energy_ev = 1239.84 / wavelength as f64;
        let z = (energy_ev - gap_ev) / sigma_ev;
        let weight = (-0.5 * z * z).exp();
        let matching = bgo_physics::cie_xyz(wavelength as f64);
        xyz.x += weight * matching.x;
        xyz.y += weight * matching.y;
        xyz.z += weight * matching.z;
    }
    xyz
}

/// Run the S7 colour calculation for a gap and temperature.
///
/// The spectrum is a Gaussian in energy with FWHM `1.8 k_B T`; the colour
/// uses the analytic CIE 1931 fit. An infrared emission (zero visible
/// tristimulus) is reported with `visible = false` and a fixed false colour,
/// never as a visible colour.
#[wasm_bindgen]
pub fn run_colour_report(gap_ev: f64, temperature_k: f64) -> Result<ColourReportOutput, JsValue> {
    if !gap_ev.is_finite() || gap_ev <= 0.0 || !temperature_k.is_finite() || temperature_k <= 0.0 {
        return Err(JsValue::from_str(
            "gap and temperature must be finite and positive",
        ));
    }
    let xyz = emission_xyz(gap_ev, temperature_k);
    let chromaticity = bgo_physics::chromaticity(xyz);
    let (visible, x, y, r, g, b) = match chromaticity {
        Some(point) if xyz.y > 1e-12 => {
            let srgb = bgo_physics::encode_srgb(bgo_physics::linear_srgb_from_xyz(xyz));
            (true, point.x, point.y, srgb.r, srgb.g, srgb.b)
        }
        _ => (false, f64::NAN, f64::NAN, 0.93, 0.24, 0.46),
    };
    let mut locus_xy = Vec::new();
    for wavelength in (380..=700).step_by(2) {
        let point = bgo_physics::cie_xyz(wavelength as f64);
        if let Some(value) = bgo_physics::chromaticity(point) {
            locus_xy.push(value.x);
            locus_xy.push(value.y);
        }
    }
    let wavelength_nm = bgo_physics::energy_to_wavelength_nm(gap_ev);
    Ok(ColourReportOutput {
        x,
        y,
        visible,
        r,
        g,
        b,
        wavelength_nm,
        locus_xy,
    })
}

/// Empirical pseudopotential report for S7: bands along the k-path, band
/// edges, emission wavelength and the normalised density of states.
#[wasm_bindgen]
pub struct EpmReportOutput {
    material: String,
    lattice_constant_angstrom: f64,
    path_distance: Vec<f64>,
    path_label_indices: Vec<u32>,
    path_label_names: String,
    bands_ev: Vec<f64>,
    point_count: u32,
    band_count: u32,
    plane_wave_count: u32,
    indirect_gap_ev: f64,
    direct_gap_gamma_ev: f64,
    gamma_l_gap_ev: f64,
    gamma_x_gap_ev: f64,
    cbm_label: String,
    cbm_k_fractional: Vec<f64>,
    cbm_t: f64,
    l_minus_delta_ev: f64,
    wavelength_nm: f64,
    infrared: bool,
    dos_energies_ev: Vec<f64>,
    dos_density_per_ev: Vec<f64>,
    dos_integral: f64,
    dos_mean_energy_ev: f64,
    dos_grid: u32,
    dos_k_points: u32,
    dos_plane_wave_count: u32,
    dos_broadening_ev: f64,
}

#[wasm_bindgen]
impl EpmReportOutput {
    #[wasm_bindgen(getter)]
    pub fn material(&self) -> String {
        self.material.clone()
    }
    #[wasm_bindgen(getter)]
    pub fn lattice_constant_angstrom(&self) -> f64 {
        self.lattice_constant_angstrom
    }
    #[wasm_bindgen(getter)]
    pub fn path_distance(&self) -> Vec<f64> {
        self.path_distance.clone()
    }
    #[wasm_bindgen(getter)]
    pub fn path_label_indices(&self) -> Vec<u32> {
        self.path_label_indices.clone()
    }
    #[wasm_bindgen(getter)]
    pub fn path_label_names(&self) -> String {
        self.path_label_names.clone()
    }
    /// Point-major band energies in eV relative to the valence-band maximum.
    #[wasm_bindgen(getter)]
    pub fn bands_ev(&self) -> Vec<f64> {
        self.bands_ev.clone()
    }
    #[wasm_bindgen(getter)]
    pub fn point_count(&self) -> u32 {
        self.point_count
    }
    #[wasm_bindgen(getter)]
    pub fn band_count(&self) -> u32 {
        self.band_count
    }
    #[wasm_bindgen(getter)]
    pub fn plane_wave_count(&self) -> u32 {
        self.plane_wave_count
    }
    #[wasm_bindgen(getter)]
    pub fn indirect_gap_ev(&self) -> f64 {
        self.indirect_gap_ev
    }
    #[wasm_bindgen(getter)]
    pub fn direct_gap_gamma_ev(&self) -> f64 {
        self.direct_gap_gamma_ev
    }
    #[wasm_bindgen(getter)]
    pub fn gamma_l_gap_ev(&self) -> f64 {
        self.gamma_l_gap_ev
    }
    #[wasm_bindgen(getter)]
    pub fn gamma_x_gap_ev(&self) -> f64 {
        self.gamma_x_gap_ev
    }
    #[wasm_bindgen(getter)]
    pub fn cbm_label(&self) -> String {
        self.cbm_label.clone()
    }
    #[wasm_bindgen(getter)]
    pub fn cbm_k_fractional(&self) -> Vec<f64> {
        self.cbm_k_fractional.clone()
    }
    #[wasm_bindgen(getter)]
    pub fn cbm_t(&self) -> f64 {
        self.cbm_t
    }
    #[wasm_bindgen(getter)]
    pub fn l_minus_delta_ev(&self) -> f64 {
        self.l_minus_delta_ev
    }
    #[wasm_bindgen(getter)]
    pub fn wavelength_nm(&self) -> f64 {
        self.wavelength_nm
    }
    #[wasm_bindgen(getter)]
    pub fn infrared(&self) -> bool {
        self.infrared
    }
    #[wasm_bindgen(getter)]
    pub fn dos_energies_ev(&self) -> Vec<f64> {
        self.dos_energies_ev.clone()
    }
    #[wasm_bindgen(getter)]
    pub fn dos_density_per_ev(&self) -> Vec<f64> {
        self.dos_density_per_ev.clone()
    }
    #[wasm_bindgen(getter)]
    pub fn dos_integral(&self) -> f64 {
        self.dos_integral
    }
    #[wasm_bindgen(getter)]
    pub fn dos_mean_energy_ev(&self) -> f64 {
        self.dos_mean_energy_ev
    }
    #[wasm_bindgen(getter)]
    pub fn dos_grid(&self) -> u32 {
        self.dos_grid
    }
    #[wasm_bindgen(getter)]
    pub fn dos_k_points(&self) -> u32 {
        self.dos_k_points
    }
    #[wasm_bindgen(getter)]
    pub fn dos_plane_wave_count(&self) -> u32 {
        self.dos_plane_wave_count
    }
    #[wasm_bindgen(getter)]
    pub fn dos_broadening_ev(&self) -> f64 {
        self.dos_broadening_ev
    }
}

/// Run the EPM calculation for one material.
///
/// `material` is `Si` or `Ge`. `points_per_segment` sets the k-path sampling,
/// `dos_grid` the k-mesh per axis, and `refine` the band-edge search samples
/// along Gamma-X and Gamma-L. Lower values are the reduced fallback path; the
/// result is deterministic for fixed inputs.
#[wasm_bindgen]
pub fn run_epm_report(
    material: &str,
    points_per_segment: u32,
    dos_grid: u32,
    refine: u32,
) -> Result<EpmReportOutput, JsValue> {
    run_epm_report_impl(material, points_per_segment, dos_grid, refine)
        .map_err(|error| JsValue::from_str(&error))
}

fn run_epm_report_impl(
    material_name: &str,
    points_per_segment: u32,
    dos_grid: u32,
    refine: u32,
) -> Result<EpmReportOutput, String> {
    use bgo_epm::{
        band_edges, bands_along_path, compute_dos, sample_k_path, vbm_at_gamma_ev, Material,
        PlaneWaveBasis, CONVERGED_CUTOFF_SQUARED, DOS_CUTOFF_SQUARED, K_PATH_LABELS,
    };
    let material = Material::from_name(material_name)
        .ok_or_else(|| format!("unknown EPM material {material_name:?}"))?;
    let basis = PlaneWaveBasis::new(material, CONVERGED_CUTOFF_SQUARED);
    let points = sample_k_path(points_per_segment.max(1) as usize);
    let vbm_ev = vbm_at_gamma_ev(material, &basis);
    let band_count = 8u32;
    let bands = bands_along_path(material, &basis, &points, band_count as usize, vbm_ev);
    let path_distance: Vec<f64> = points.iter().map(|point| point.distance).collect();
    let mut path_label_indices = Vec::new();
    for (index, point) in points.iter().enumerate() {
        if point.label_index.is_some() {
            path_label_indices.push(index as u32);
        }
    }
    let edges = band_edges(material, &basis, refine.max(4) as usize);
    let wavelength_nm = Material::wavelength_nm(edges.indirect_gap_ev);
    let dos_basis = PlaneWaveBasis::new(material, DOS_CUTOFF_SQUARED);
    let dos = compute_dos(
        material,
        &dos_basis,
        dos_grid.clamp(2, 12),
        band_count as usize,
        0.35,
        180,
    );
    let dos_energies_ev: Vec<f64> = dos
        .energies_ev
        .iter()
        .map(|energy| energy - vbm_ev)
        .collect();
    Ok(EpmReportOutput {
        material: material.name().to_string(),
        lattice_constant_angstrom: material.parameters().lattice_constant_angstrom,
        path_distance,
        path_label_indices,
        path_label_names: K_PATH_LABELS.join(","),
        bands_ev: bands,
        point_count: points.len() as u32,
        band_count,
        plane_wave_count: basis.len() as u32,
        indirect_gap_ev: edges.indirect_gap_ev,
        direct_gap_gamma_ev: edges.direct_gap_gamma_ev,
        gamma_l_gap_ev: edges.gamma_l_gap_ev,
        gamma_x_gap_ev: edges.gamma_x_gap_ev,
        cbm_label: edges.cbm_label.to_string(),
        cbm_k_fractional: edges.cbm_k_fractional.to_vec(),
        cbm_t: edges.cbm_t,
        l_minus_delta_ev: edges.l_minus_delta_ev,
        wavelength_nm,
        infrared: wavelength_nm > 780.0,
        dos_energies_ev,
        dos_density_per_ev: dos.density_per_ev,
        dos_integral: dos.integral,
        dos_mean_energy_ev: dos.mean_energy_ev - vbm_ev,
        dos_grid: dos.grid,
        dos_k_points: dos.k_points,
        dos_plane_wave_count: dos_basis.len() as u32,
        dos_broadening_ev: dos.broadening_ev,
    })
}

/// Column mean and standard deviation of a flat, particle-major cloud.
fn column_sd(flat: &[f64], axis: usize, fallback: f64) -> (f64, f64) {
    let count = flat.len() / 2;
    if count == 0 {
        return (0.0, fallback);
    }
    let mean = (0..count).map(|index| flat[index * 2 + axis]).sum::<f64>() / count as f64;
    let variance = (0..count)
        .map(|index| {
            let difference = flat[index * 2 + axis] - mean;
            difference * difference
        })
        .sum::<f64>()
        / count as f64;
    (mean, variance.sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_morph_paths_are_the_engine_interpolation() {
        let started = std::time::Instant::now();
        let output = run_morph_report_impl(MORPH_PARTICLES, 0x0e16_0e16).expect("morph report");
        let elapsed = started.elapsed();
        let count = output.particle_count() as usize;
        assert_eq!(output.frame_count(), 41);
        assert_eq!(output.source().len(), count * 2);
        assert_eq!(output.trajectory().len(), 41 * count * 2);
        assert!(
            output.sinkhorn_converged(),
            "marginal error {:e}",
            output.sinkhorn_marginal_error()
        );
        assert!(output.sinkhorn_marginal_error() <= MORPH_TOLERANCE);
        assert!(output.w2_plan().is_finite() && output.w2_plan() > 0.0);
        assert!(output.source_sd()[0] > 0.0 && output.target_sd()[0] > 0.0);
        assert!(output
            .stiff_share()
            .iter()
            .all(|share| (0.0..=1.0).contains(share)));
        assert!(output.trajectory().iter().all(|value| value.is_finite()));

        // Frame 0 is the source cloud bit for bit.
        assert_eq!(&output.trajectory()[..count * 2], &output.source()[..]);

        // Every particle in the last frame sits on a target particle to the
        // last bit. The assignment can be many-to-one, so the last frame is not
        // the whole target set; it is a subset of it.
        let last = &output.trajectory()[output.trajectory().len() - count * 2..];
        for index in 0..count {
            let (x, y) = (last[index * 2], last[index * 2 + 1]);
            let landed = (0..count).any(|target| {
                output.target()[target * 2] == x && output.target()[target * 2 + 1] == y
            });
            assert!(landed, "particle {index} lands off the target cloud");
        }

        println!(
            "S5 morph: {count} particles, {} sweeps, marginal {:e}, W2 {:.4} (matched {:.4}), sd E_g {:.4} -> {:.4} meV, sd lnB {:.4} -> {:.4}, {} in {:.1} ms",
            output.sinkhorn_iterations(),
            output.sinkhorn_marginal_error(),
            output.w2_plan(),
            output.w2_matched(),
            output.source_sd()[0] * 1.0e3,
            output.target_sd()[0] * 1.0e3,
            output.source_sd()[1],
            output.target_sd()[1],
            output.sinkhorn_converged(),
            elapsed.as_secs_f64() * 1.0e3
        );
    }

    #[test]
    fn colour_report_marks_silicon_infrared_and_a_visible_led_visible() {
        let si = run_colour_report(1.11, 300.0).expect("si colour");
        assert!(!si.visible());
        assert!(si.r() > 0.0 && si.g() > 0.0 && si.b() > 0.0);
        assert!(si.locus_xy().len() >= 200);

        let visible = run_colour_report(2.0, 300.0).expect("visible colour");
        assert!(visible.visible());
        assert!(visible.x() > 0.4 && visible.x() < 0.75);
        assert!(visible.y() > 0.2 && visible.y() < 0.5);
        let shifted = run_colour_report(1.85, 400.0).expect("redder colour");
        assert!(shifted.visible());
        assert!(shifted.x() > visible.x());
    }

    #[test]
    fn bose_einstein_gap_matches_the_oc91_si_reference() {
        assert_eq!(bose_einstein_gap(1.170, 0.037_995, 295.916_16, 0.0), 1.170);
        let at_300 = bose_einstein_gap(1.170, 0.037_995, 295.916_16, 300.0);
        assert!((at_300 - 1.124_773).abs() <= 5e-5, "300 K gap {at_300}");
    }

    #[test]
    fn epm_report_returns_si_and_ge_band_edges_and_dos() {
        let si = run_epm_report_impl("Si", 4, 4, 24).expect("Si report");
        assert_eq!(si.material(), "Si");
        assert_eq!(si.plane_wave_count(), 113);
        assert_eq!(si.point_count(), 21);
        assert_eq!(si.bands_ev().len(), 21 * 8);
        assert_eq!(si.cbm_label(), "Δ");
        assert!((si.indirect_gap_ev() - 0.824).abs() <= 0.1);
        assert!(si.infrared());
        assert!(si.wavelength_nm() > 780.0 && si.wavelength_nm().is_finite());
        assert_eq!(si.dos_k_points(), 64);
        assert!((si.dos_integral() - 1.0).abs() <= 0.01);
        assert!(si
            .dos_density_per_ev()
            .iter()
            .all(|value| value.is_finite() && *value >= 0.0));
        assert!(si.bands_ev().iter().all(|value| value.is_finite()));

        let ge = run_epm_report_impl("Ge", 4, 4, 24).expect("Ge report");
        assert_eq!(ge.material(), "Ge");
        assert_eq!(ge.cbm_label(), "L");
        assert!((ge.indirect_gap_ev() - 0.956).abs() <= 0.1);
        assert!(ge.infrared());
        assert!((ge.dos_integral() - 1.0).abs() <= 0.01);
        assert!(run_epm_report_impl("Sn", 4, 4, 24).is_err());
    }

    #[test]
    fn version_is_reported() {
        assert!(core_version().starts_with("bgo-wasm"));
    }

    #[test]
    fn diagnostics_accept_chain_major_parameter_major_draws() {
        // Two chains, one parameter, four draws per chain. The exact pass/fail
        // value is not the point here; the layout and lengths are.
        let draws = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let output = diagnose_chains(2, 1, 4, &draws, 0.01, 0).expect("diagnostics");
        assert_eq!(output.rhat().len(), 1);
        assert_eq!(output.ess_bulk().len(), 1);
        assert_eq!(output.energy_error_mean(), 0.01);
        assert_eq!(output.divergences(), 0);

        let broken = diagnose_chains(2, 1, 4, &draws, 0.01, 1).expect("diagnostics");
        assert!(!broken.passes());
    }

    #[test]
    fn sampler_returns_flat_parameter_major_draws() {
        let temperature = [300.0, 320.0, 340.0];
        let voltage = [0.650, 0.630, 0.610];
        let output = run_sampler_impl(
            "M0",
            &temperature,
            &voltage,
            3.0e-4,
            1.2e-4,
            2,
            20,
            20,
            7,
            7,
            0.995,
            0.4,
            16.0,
            0.1,
        )
        .expect("sampler");
        assert_eq!(output.parameter_names(), "eg_ev,ln_b");
        assert_eq!(output.parameter_count(), 2);
        assert_eq!(output.draws_per_parameter(), 40);
        assert_eq!(output.draws().len(), 80);
        assert_eq!(output.chain_count(), 2);
        assert_eq!(output.draws_per_chain(), 20);
        assert_eq!(output.energy_error_trace().len(), 40);
        assert!(output.draws().iter().all(|value| value.is_finite()));
        assert!(output
            .energy_error_trace()
            .iter()
            .all(|value| value.is_finite()));
        assert_eq!(output.rhat().len(), 2);
        assert_eq!(output.ess_bulk().len(), 2);
    }

    #[test]
    fn fisher_report_recovers_the_m0_ridge() {
        let output = fisher_report(
            "M0",
            &[293.15, 320.0, 350.0, 383.15],
            3.0e-4,
            1.253e-4,
            &[1.002, 5.504],
        )
        .expect("fisher report");
        assert_eq!(output.parameter_count(), 2);
        assert_eq!(output.eigenvalues().len(), 2);
        assert!(output.eigenvalues()[0] > output.eigenvalues()[1]);
        assert!(output.condition_number() > 1.0);
        assert!(output.ellipse_1()[0] >= output.ellipse_1()[1]);
    }

    #[test]
    fn nested_trace_has_one_frame_per_iteration() {
        let output = run_nested_gaussian_impl(64, 0x5eed).expect("nested trace");
        assert_eq!(
            output.event_iterations().len(),
            output.iterations() as usize
        );
        assert_eq!(
            output.event_log_evidence().len(),
            output.iterations() as usize
        );
        assert_eq!(
            output.live_positions().len(),
            output.frame_count() as usize * output.live_points() as usize * 2
        );
        assert!(output.log_evidence().is_finite());
        assert!((output.log_evidence() - output.expected_log_evidence()).abs() < 0.5);
    }

    #[test]
    fn svgd_comparison_returns_a_finite_w2() {
        let temperature = [293.15, 320.0, 350.0, 383.15];
        let voltage = [0.65775, 0.65025, 0.6409, 0.6298];
        let draws_per_parameter = 64usize;
        let mut draws = Vec::with_capacity(2 * draws_per_parameter);
        for parameter in 0..2 {
            for draw in 0..draws_per_parameter {
                let offset = (draw as f64 - 32.0) * 0.0005;
                draws.push(if parameter == 0 {
                    1.002 + offset
                } else {
                    5.504 + offset * 4.0
                });
            }
        }
        let output = run_svgd_comparison_impl(
            "M0",
            &temperature,
            &voltage,
            3.0e-4,
            1.253_079_539_906_918e-4,
            &draws,
            2,
            draws_per_parameter as u32,
            64,
            120,
            0.08,
            0.5,
            7,
            24,
        )
        .expect("SVGD comparison");
        assert_eq!(output.parameter_count(), 2);
        assert_eq!(output.particle_count(), 64);
        assert_eq!(output.mclmc_particle_count(), 64);
        assert_eq!(output.frame_count(), 25);
        assert!(output.trajectory().iter().all(|value| value.is_finite()));
        assert!(output.svgd_mean().iter().all(|value| value.is_finite()));
        assert!(output.svgd_variance().iter().all(|value| value.is_finite()));
        assert!(output.mclmc_mean().iter().all(|value| value.is_finite()));
        assert!(output
            .mclmc_variance()
            .iter()
            .all(|value| value.is_finite()));
        assert!(output.w2_distance().is_finite());
        assert!(output.w2_bootstrap_se().is_finite());
    }

    #[test]
    fn thermal_twin_returns_a_lagged_series() {
        let output = run_thermal_twin_impl(7).expect("thermal twin");
        assert_eq!(output.sample_count(), 181);
        assert_eq!(output.time_s().len(), 181);
        assert_eq!(output.observed_k().len(), 181);
        assert!(output.max_lag_k() > 0.0);
        assert!((output.lag_tau_s() - output.true_tau_s()).abs() < 0.5);
        assert_eq!(output.rts_junction_k().len(), 181);
        assert_eq!(output.rts_sd_k().len(), 181);
        assert_eq!(output.gp_sd_k().len(), 181);
        assert_eq!(output.matern_mean_k().len(), 181);
        assert_eq!(output.matern_sd_k().len(), 181);
        assert_eq!(output.rts_sensor_k().len(), 181);
        assert!(output.matern_rms_k().is_finite() && output.matern_rms_k() >= 0.0);
        assert!(output.matern_length_scale_s() > 0.0);
        assert!(output.matern_signal_sd_k() > 0.0);
        assert!((0.0..=1.0).contains(&output.matern_coverage_95()));
        assert!(output.junction_rmse_k() < 0.1);
        assert!(output.gp_rms_k().is_finite());
        assert!(output.kalman_log_likelihood().is_finite());
        assert_eq!(output.dmd_tau_s().len(), 3);
        assert_eq!(output.dmd_tau_low_s().len(), 3);
        assert_eq!(output.dmd_tau_high_s().len(), 3);
        assert!(output.dmd_bootstrap_replicates() >= 32);
        assert_eq!(output.dmd_frequency_rad_s().len(), 3);
        assert!(output.dmd_tau_s().iter().all(|tau| *tau > 0.0));
        assert!(output.dmd_max_relative_error() < 0.2);
        assert!(output.dmd_relative_residual() < 0.1);
        assert_eq!(output.greybox_tau_s().len(), 3);
        assert_eq!(output.greybox_tau_low_s().len(), 3);
        assert_eq!(output.greybox_tau_high_s().len(), 3);
        assert!(output.greybox_bootstrap_replicates() >= 32);
        assert!(output.greybox_tau_s().iter().all(|tau| *tau > 0.0));
        for ((low, high), tau) in output
            .greybox_tau_low_s()
            .iter()
            .zip(output.greybox_tau_high_s())
            .zip(output.greybox_tau_s())
        {
            assert!(low.is_finite() && high.is_finite());
            assert!(*low <= tau && tau <= high);
        }
        assert!(output.greybox_max_relative_error() < 0.05);
        assert!(output.greybox_output_rms_k() < 0.1);
        assert_eq!(output.rc_tau_s().len(), 3);
        assert!(output.rc_tau_s().iter().all(|tau| *tau > 0.0));
        assert!((output.rc_tolerance() - 0.05).abs() < 1e-12);
        assert!(output.rc_disagreement_modes().contains(&2));
        assert_eq!(output.rc_dmd_relative_error().len(), 3);
        assert_eq!(output.rc_greybox_relative_error().len(), 3);
        assert!(output.gap_shift_ev() < 0.0);
        assert!(output.gap_shift_high_ev() < 0.0);
        assert!(output.gap_shift_sd_ev() > 0.0);
        assert!(output.gap_points() >= 8);
        assert!((output.gap_reference_temperature_k() - 300.0).abs() < 1e-9);
        assert!(output.gap_corrected_offset_ev() > output.gap_raw_offset_ev());

        assert_eq!(output.control_pid_k().len(), output.control_time_s().len());
        assert_eq!(output.control_mpc_k().len(), output.control_time_s().len());
        assert!(output.control_pid_k().iter().all(|value| value.is_finite()));
        assert!(output.control_mpc_k().iter().all(|value| value.is_finite()));
        assert!(output.control_pid_settling_s() > 0.0);
        assert!(output.control_mpc_settling_s() > 0.0);
        assert!(output.control_mpc_settling_s() < output.control_pid_settling_s());
        assert!(output.control_mpc_overshoot_percent() < output.control_pid_overshoot_percent());
        assert!(output.control_mpc_steady_state_k() <= output.control_band_k());
        assert!(output.control_step_k() > 0.0);
        assert_eq!(output.control_pid_gains().len(), 3);
        assert_eq!(output.control_horizon_steps(), 30);
        assert!((output.control_horizon_s() - 300.0).abs() < 1e-9);
        assert!(output.control_max_command_k() > 0.0);
    }

    #[test]
    fn posterior_predictive_returns_intervals_and_lines() {
        let draws = [
            1.00, 1.01, 0.99, 1.02, // eg_ev, parameter-major
            5.00, 5.01, 4.99, 5.02, // ln_b
        ];
        let output =
            posterior_predictive_impl("M0", &[300.0, 340.0], 3.0e-4, 1.253e-4, &draws, 2, 4, 7, 2)
                .expect("predictive");
        assert_eq!(output.point_count(), 2);
        assert_eq!(output.line_count(), 2);
        assert_eq!(output.lines().len(), 4);
        assert!(output
            .mean()
            .iter()
            .chain(output.q05().iter())
            .chain(output.q50().iter())
            .chain(output.q95().iter())
            .chain(output.lines().iter())
            .all(|value| value.is_finite()));
        for index in 0..output.point_count() as usize {
            assert!(output.q05()[index] <= output.q50()[index]);
            assert!(output.q50()[index] <= output.q95()[index]);
        }
    }

    #[test]
    fn design_report_scores_every_candidate_and_skips_measured_points() {
        let report = run_design_report_impl(0x0e16_0e16).expect("design report");
        assert_eq!(report.candidates(), 12);
        assert_eq!(report.candidate_bits().len(), 12);
        assert_eq!(report.candidate_d_optimal_score().len(), 12);
        let duplicates = report
            .candidate_duplicate()
            .iter()
            .filter(|value| **value == 1)
            .count();
        assert_eq!(duplicates, 2, "300 and 340 K at the base current");
        for (index, duplicate) in report.candidate_duplicate().iter().enumerate() {
            if *duplicate == 1 {
                assert_eq!(report.candidate_bits()[index], 0.0);
                assert!(report.candidate_d_optimal_score()[index].is_infinite());
            } else {
                assert!(report.candidate_bits()[index] > 0.0);
                assert!(report.candidate_standard_error_bits()[index] > 0.0);
            }
        }
        let eig_index = report.eig_optimal_index() as usize;
        let best = (0..report.candidates() as usize)
            .filter(|index| report.candidate_duplicate()[*index] == 0)
            .max_by(|left, right| {
                report.candidate_bits()[*left].total_cmp(&report.candidate_bits()[*right])
            })
            .expect("an unmeasured candidate");
        assert_eq!(eig_index, best);
        assert_eq!(
            report.candidate_duplicate()[report.d_optimal_index() as usize],
            0
        );
        assert!(report.belief_sd_eg_ev() > 0.0);
        assert!(report.belief_sd_ln_b() > 0.0);

        // A fixed seed reproduces the whole terrain; the benchmark covers the
        // estimator's accuracy, this only covers the binding's determinism.
        let again = run_design_report_impl(0x0e16_0e16).expect("design report");
        assert_eq!(again.candidate_bits(), report.candidate_bits());
        println!(
            "S8: d-optimal {:.0} K {:.1} mA, EIG optimum {:.0} K {:.1} mA, belief sd E_g {:.4} eV, bits {:.3}..{:.3}",
            report.candidate_temperature_k()[report.d_optimal_index() as usize],
            report.candidate_current_a()[report.d_optimal_index() as usize] * 1.0e3,
            report.candidate_temperature_k()[eig_index],
            report.candidate_current_a()[eig_index] * 1.0e3,
            report.belief_sd_eg_ev(),
            report.candidate_bits().iter().copied().fold(f64::INFINITY, f64::min),
            report.candidate_bits().iter().copied().fold(f64::NEG_INFINITY, f64::max),
        );
    }

    #[test]
    fn the_game_flags_a_match_with_the_designer_and_narrows_the_width() {
        let report = run_design_report_impl(0x0e16_0e16).expect("design report");
        let first = report.d_optimal_index();
        let game = run_design_game_impl(&[first]).expect("one round");
        assert_eq!(game.reader_pick(), vec![first]);
        assert_eq!(game.designer_pick(), vec![first]);
        assert_eq!(game.matched(), vec![1]);
        assert_eq!(game.matched_rounds(), 1);
        assert!(game.reader_sd_eg_ev()[0] < game.initial_sd_eg_ev());
        assert!((game.reader_sd_eg_ev()[0] - game.designer_sd_eg_ev()[0]).abs() < 1.0e-15);
        assert_eq!(game.reader_final_sd_eg_ev(), game.reader_sd_eg_ev()[0]);

        let replay = run_design_game_impl(&[first, 2, 3, 4, 5]).expect("five rounds");
        assert_eq!(replay.round_index(), vec![0, 1, 2, 3, 4]);
        assert_eq!(replay.reader_sd_eg_ev().len(), 5);
        assert_eq!(replay.max_rounds(), 5);
        assert!(replay.reader_final_sd_eg_ev() <= game.initial_sd_eg_ev());
        assert!(replay.designer_final_sd_eg_ev() <= game.initial_sd_eg_ev());
        assert!(replay
            .reader_sd_eg_ev()
            .windows(2)
            .all(|pair| pair[1] <= pair[0]));
    }

    #[test]
    fn the_game_rejects_duplicate_and_out_of_range_picks() {
        let first = run_design_report_impl(0x0e16_0e16)
            .expect("design report")
            .d_optimal_index();
        assert!(run_design_game_impl(&[first, first]).is_err());
        assert!(run_design_game_impl(&[99]).is_err());
        assert!(run_design_game_impl(&[0, 0, 0, 0, 0, 0]).is_err());
    }
}
