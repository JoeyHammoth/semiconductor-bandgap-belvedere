/** Worker protocol. Mirrored by the exports in `crates/bgo-wasm`. */

export interface SamplerConfig {
  chains: number;
  warmup: number;
  draws: number;
  seed: number;
  /** Shared base seed for the covariance pilot; workers keep their own `seed`. */
  pilotSeed: number;
  targetAccept: number;
  initialStep: number;
  meanTrajectorySteps: number;
  energyErrorLimit: number;
}

export interface SamplerRequest {
  model: string;
  temperatureK: Float64Array;
  voltageV: Float64Array;
  currentA: number;
  sigmaV: number;
  config: SamplerConfig;
}

export interface SamplerResult {
  parameterNames: string[];
  /** Parameter-major flattened draws. */
  draws: Float64Array;
  parameterCount: number;
  drawsPerParameter: number;
  chainCount: number;
  drawsPerChain: number;
  /** Chain-major absolute energy error, one value per post-warmup draw. */
  energyErrorTrace: Float64Array;
  rhat: Float64Array;
  essBulk: Float64Array;
  rhatMax: number;
  essBulkMin: number;
  energyErrorMean: number;
  divergences: number;
  /** Fail-closed gate. Never render a converged badge when this is false. */
  passes: boolean;
  acceptanceRate: number;
  stepSize: number;
}

export interface DiagnosticsRequest {
  chains: number;
  parameterCount: number;
  drawsPerChain: number;
  /** Chain-major; within each chain, parameter-major. */
  draws: Float64Array;
  energyErrorMean: number;
  divergences: number;
}

export interface PredictiveRequest {
  model: string;
  temperatureK: Float64Array;
  currentA: number;
  sigmaV: number;
  /** Parameter-major draws, matching `SamplerResult.draws`. */
  draws: Float64Array;
  parameterCount: number;
  drawsPerParameter: number;
  seed: number;
  lineCount: number;
}

export interface PredictiveResult {
  mean: Float64Array;
  q05: Float64Array;
  q50: Float64Array;
  q95: Float64Array;
  /** Line-major noiseless posterior curves: `lineCount * pointCount`. */
  lines: Float64Array;
  lineCount: number;
  pointCount: number;
}

export interface DiagnosticsResult {
  rhat: Float64Array;
  essBulk: Float64Array;
  rhatMax: number;
  essBulkMin: number;
  energyErrorMean: number;
  divergences: number;
  passes: boolean;
}

export interface FisherResult {
  parameterNames: string[];
  parameterCount: number;
  /** Row-major covariance in reported-parameter coordinates. */
  covariance: Float64Array;
  /** Descending: stiffest first, sloppiest last. */
  eigenvalues: Float64Array;
  /** Eigenvectors in eigenvalue order, flattened vector-major. */
  eigenvectors: Float64Array;
  conditionNumber: number;
  stiffestIndex: number;
  sloppiestIndex: number;
  /** `[semi-major, semi-minor, angle]` for the 1-sigma ellipse. */
  ellipse1: Float64Array;
  /** `[semi-major, semi-minor, angle]` for the 2-sigma ellipse. */
  ellipse2: Float64Array;
}

export interface NestedTraceResult {
  logEvidence: number;
  logEvidenceError: number;
  expectedLogEvidence: number;
  information: number;
  iterations: number;
  converged: boolean;
  livePoints: number;
  frameCount: number;
  parameterNames: string[];
  eventIterations: Uint32Array;
  eventLogEvidence: Float64Array;
  eventThresholds: Float64Array;
  eventLogPriorVolume: Float64Array;
  /** Frame-major, point-major, parameter-major physical positions. */
  livePositions: Float64Array;
  priorLow: Float64Array;
  priorHigh: Float64Array;
}

export interface ThermalTwinRequest {
  seed: number;
}

export interface ThermalTwinResult {
  timeS: Float64Array;
  plateK: Float64Array;
  junctionK: Float64Array;
  sensorK: Float64Array;
  observedK: Float64Array;
  ukfJunctionK: Float64Array;
  rtsJunctionK: Float64Array;
  /** RTS-smoothed sensor state, the reference for the residual. */
  rtsSensorK: Float64Array;
  rtsSdK: Float64Array;
  gpMeanK: Float64Array;
  gpSdK: Float64Array;
  /** Post-smoother residual as a latent Matern-3/2 state. */
  maternMeanK: Float64Array;
  maternSdK: Float64Array;
  maternRmsK: number;
  maternLengthScaleS: number;
  maternSignalSdK: number;
  maternCoverage95: number;
  maternAtGridEdge: boolean;
  junctionRmseK: number;
  sensorRmseK: number;
  gpRmsK: number;
  kalmanLogLikelihood: number;
  dmdTauS: Float64Array;
  /** 5th and 95th percentile of a parametric bootstrap, per mode. */
  dmdTauLowS: Float64Array;
  dmdTauHighS: Float64Array;
  dmdBootstrapReplicates: number;
  dmdFrequencyRadS: Float64Array;
  dmdRelativeResidual: number;
  dmdMaxRelativeError: number;
  /** Time constants from a grey-box output-error fit of the same chain. */
  greyboxTauS: Float64Array;
  /** 5th and 95th percentile of a residual bootstrap, per mode. */
  greyboxTauLowS: Float64Array;
  greyboxTauHighS: Float64Array;
  greyboxBootstrapReplicates: number;
  greyboxMaxRelativeError: number;
  greyboxOutputRmsK: number;
  /** Exact RC time constants of the configured chain, slowest first. */
  rcTauS: Float64Array;
  rcDmdRelativeError: Float64Array;
  rcGreyboxRelativeError: Float64Array;
  /** Zero-based modes where an estimator is outside the tolerance. */
  rcDisagreementModes: Uint32Array;
  rcTolerance: number;
  /** Lag-aware E_g readout: raw (sensor-labelled) and RTS-corrected fits. */
  gapReferenceTemperatureK: number;
  gapRawOffsetEv: number;
  gapRawSdEv: number;
  gapCorrectedOffsetEv: number;
  gapCorrectedSdEv: number;
  gapShiftEv: number;
  gapShiftSdEv: number;
  gapShiftLowEv: number;
  gapShiftHighEv: number;
  gapMeanLagK: number;
  gapPoints: number;
  gapReadoutNoiseEv: number;
  /** Simulated PID-versus-MPC race on the same chain, in kelvin above ambient. */
  controlTimeS: Float64Array;
  controlSetpointK: Float64Array;
  controlPidK: Float64Array;
  controlMpcK: Float64Array;
  controlStepK: number;
  controlBandK: number;
  controlHorizonSteps: number;
  controlHorizonS: number;
  controlErrorWeight: number;
  controlMoveWeight: number;
  /** Largest heater target the actuator accepts, in kelvin above ambient. */
  controlMaxCommandK: number;
  controlPidGains: Float64Array;
  controlPidSettlingS: number;
  controlPidOvershootPercent: number;
  controlPidSteadyStateK: number;
  controlMpcSettlingS: number;
  controlMpcOvershootPercent: number;
  controlMpcSteadyStateK: number;
  sampleCount: number;
  lagTauS: number;
  trueTauS: number;
  maxLagK: number;
  ambientK: number;
  heaterK: number;
}

export interface DesignReportRequest {
  seed: number;
}

export interface DesignGameRequest {
  /** Zero-based candidate indices, in round order (at most five). */
  picks: Uint32Array;
}

export interface DesignReportResult {
  candidateTemperatureK: Float64Array;
  candidateCurrentA: Float64Array;
  /** Expected information gain in bits, per candidate. */
  candidateBits: Float64Array;
  candidateStandardErrorBits: Float64Array;
  /** 1 where the candidate is already in the five-point start design. */
  candidateDuplicate: Uint8Array;
  candidateDOptimalScore: Float64Array;
  dOptimalIndex: number;
  eigOptimalIndex: number;
  dOptimalScore: number;
  beliefSdEgEv: number;
  beliefSdLnB: number;
  startTemperatureK: Float64Array;
  baseCurrentA: number;
  sigmaV: number;
  outer: number;
  inner: number;
  innerPrior: number;
  seed: number;
  candidates: number;
}

export interface DesignGameResult {
  roundIndex: Uint32Array;
  readerPick: Uint32Array;
  designerPick: Uint32Array;
  /** Posterior sd of E_g after the reader's pick, in eV. */
  readerSdEgEv: Float64Array;
  /** Posterior sd of E_g after the designer's pick, in eV. */
  designerSdEgEv: Float64Array;
  matched: Uint8Array;
  initialSdEgEv: number;
  readerFinalSdEgEv: number;
  designerFinalSdEgEv: number;
  matchedRounds: number;
  maxRounds: number;
}

export interface MorphReportRequest {
  /** Particles per cloud; 0 uses the scene default of 500, otherwise 2..2000. */
  particles: number;
  seed: number;
}

export interface MorphReportResult {
  particleCount: number;
  frameCount: number;
  dimension: number;
  /** M0 particles, particle-major `(E_g[eV], ln B)`. */
  source: Float64Array;
  /** M1 particles, same layout. */
  target: Float64Array;
  /** Frame-major, particle-major, parameter-major path from the Rust interpolation. */
  trajectory: Float64Array;
  displacement: Float64Array;
  /** Share of each displacement along the stiffest M0 Fisher direction. */
  stiffShare: Float64Array;
  sourceMean: Float64Array;
  sourceSd: Float64Array;
  targetMean: Float64Array;
  targetSd: Float64Array;
  /** `sqrt(<plan, cost>)` in pooled posterior standard deviations. */
  w2Plan: number;
  w2Matched: number;
  maxDisplacement: number;
  sinkhornEpsilon: number;
  sinkhornIterations: number;
  sinkhornConverged: boolean;
  sinkhornMarginalError: number;
  referenceTemperatureK: number;
  nominalEgEv: number;
  nominalLnB: number;
  stiffDirection: Float64Array;
  conditionNumber: number;
  seed: number;
}

export interface NpeRequest {
  /** JSON architecture manifest for the frozen synthetic M0 flow. */
  manifestJson: string;
  /** Little-endian float64 weights, fetched lazily. */
  weights: Uint8Array;
  /** Raw voltage sweep, 41 points for the committed M0 case. */
  condition: Float64Array;
  samples: number;
  seed: number;
}

export interface NpeResult {
  parameterNames: string[];
  parameterCount: number;
  sampleCount: number;
  /** Parameter-major draws. */
  draws: Float64Array;
  mean: Float64Array;
  variance: Float64Array;
  q05: Float64Array;
  q50: Float64Array;
  q95: Float64Array;
  oodDistance: number;
  oodThreshold: number;
  ood: boolean;
  weightsSha256: string;
}

export interface EpmRequest {
  material: string;
  pointsPerSegment: number;
  dosGrid: number;
  refine: number;
}

export interface EpmResult {
  material: string;
  latticeConstantAngstrom: number;
  pathDistance: Float64Array;
  pathLabelIndices: Uint32Array;
  pathLabelNames: string[];
  bandsEv: Float64Array;
  pointCount: number;
  bandCount: number;
  planeWaveCount: number;
  indirectGapEv: number;
  directGapGammaEv: number;
  gammaLGapEv: number;
  gammaXGapEv: number;
  cbmLabel: string;
  cbmKFractional: Float64Array;
  cbmT: number;
  lMinusDeltaEv: number;
  wavelengthNm: number;
  infrared: boolean;
  dosEnergiesEv: Float64Array;
  dosDensityPerEv: Float64Array;
  dosIntegral: number;
  dosMeanEnergyEv: number;
  dosGrid: number;
  dosKPoints: number;
  dosPlaneWaveCount: number;
  dosBroadeningEv: number;
}

export interface ColourReportRequest {
  gapEv: number;
  temperatureK: number;
}

export interface ColourReportResult {
  x: number;
  y: number;
  visible: boolean;
  r: number;
  g: number;
  b: number;
  wavelengthNm: number;
  /** Flattened spectral locus `x, y` pairs. */
  locusXy: Float64Array;
}

export interface SvgdComparisonRequest {
  model: string;
  temperatureK: Float64Array;
  voltageV: Float64Array;
  currentA: number;
  sigmaV: number;
  /** Parameter-major MCLMC draws. */
  mclmcDraws: Float64Array;
  parameterCount: number;
  drawsPerParameter: number;
  particles: number;
  iterations: number;
  /** Step size in prior-standardised coordinates. */
  stepSize: number;
  /** RBF bandwidth in prior-standardised coordinates. */
  bandwidth: number;
  seed: number;
  traceFrames: number;
}

export interface SvgdComparisonResult {
  parameterNames: string[];
  parameterCount: number;
  particleCount: number;
  frameCount: number;
  iterations: number;
  /** Frame-major, particle-major, parameter-major reported coordinates. */
  trajectory: Float64Array;
  /** Final particles, particle-major, reported coordinates. */
  particles: Float64Array;
  svgdMean: Float64Array;
  svgdVariance: Float64Array;
  mclmcMean: Float64Array;
  mclmcVariance: Float64Array;
  /** Evenly subsampled MCLMC draws used for the overlay and W2. */
  mclmcParticles: Float64Array;
  mclmcParticleCount: number;
  /** Sliced-W2 in prior-standardised units. */
  w2Distance: number;
  w2BootstrapSe: number;
  bandwidth: number;
  stepSize: number;
  finalLogpMean: number;
}

export type Request =
  | { id: number; kind: 'init'; base: string; module?: WebAssembly.Module }
  | { id: number; kind: 'version' }
  | {
      id: number;
      kind: 'varshni';
      eg0: number;
      alpha: number;
      beta: number;
      temperature: number;
    }
  | ({ id: number; kind: 'sampler' } & SamplerRequest)
  | ({ id: number; kind: 'predictive' } & PredictiveRequest)
  | ({ id: number; kind: 'diagnostics' } & DiagnosticsRequest)
  | {
      id: number;
      kind: 'fisher';
      model: string;
      temperatureK: Float64Array;
      currentA: number;
      sigmaV: number;
      reported: Float64Array;
    }
  | { id: number; kind: 'nested'; livePoints: number; seed: number }
  | ({ id: number; kind: 'thermal' } & ThermalTwinRequest)
  | ({ id: number; kind: 'design' } & DesignReportRequest)
  | ({ id: number; kind: 'designGame' } & DesignGameRequest)
  | ({ id: number; kind: 'morph' } & MorphReportRequest)
  | ({ id: number; kind: 'npe' } & NpeRequest)
  | ({ id: number; kind: 'epm' } & EpmRequest)
  | ({ id: number; kind: 'colour' } & ColourReportRequest)
  | ({ id: number; kind: 'svgd' } & SvgdComparisonRequest);

export type Response =
  | { id: number; ok: true; kind: 'ready' }
  | { id: number; ok: true; kind: 'version'; value: string }
  | { id: number; ok: true; kind: 'varshni'; value: number }
  | { id: number; ok: true; kind: 'sampler'; value: SamplerResult }
  | { id: number; ok: true; kind: 'predictive'; value: PredictiveResult }
  | { id: number; ok: true; kind: 'diagnostics'; value: DiagnosticsResult }
  | { id: number; ok: true; kind: 'fisher'; value: FisherResult }
  | { id: number; ok: true; kind: 'nested'; value: NestedTraceResult }
  | { id: number; ok: true; kind: 'thermal'; value: ThermalTwinResult }
  | { id: number; ok: true; kind: 'design'; value: DesignReportResult }
  | { id: number; ok: true; kind: 'designGame'; value: DesignGameResult }
  | { id: number; ok: true; kind: 'morph'; value: MorphReportResult }
  | { id: number; ok: true; kind: 'npe'; value: NpeResult }
  | { id: number; ok: true; kind: 'epm'; value: EpmResult }
  | { id: number; ok: true; kind: 'colour'; value: ColourReportResult }
  | { id: number; ok: true; kind: 'svgd'; value: SvgdComparisonResult }
  | { id: number; ok: false; error: string };

/** The wasm-bindgen class shape, including its snake_case getters. */
export interface WasmSamplerOutput {
  readonly parameter_names: string;
  readonly draws: Float64Array;
  readonly parameter_count: number;
  readonly draws_per_parameter: number;
  readonly chain_count: number;
  readonly draws_per_chain: number;
  readonly energy_error_trace: Float64Array;
  readonly rhat: Float64Array;
  readonly ess_bulk: Float64Array;
  readonly rhat_max: number;
  readonly ess_bulk_min: number;
  readonly energy_error_mean: number;
  readonly divergences: number;
  readonly passes: boolean;
  readonly acceptance_rate: number;
  readonly step_size: number;
  free: () => void;
}

export interface WasmPredictiveOutput {
  readonly mean: Float64Array;
  readonly q05: Float64Array;
  readonly q50: Float64Array;
  readonly q95: Float64Array;
  readonly lines: Float64Array;
  readonly line_count: number;
  readonly point_count: number;
  free: () => void;
}

export interface WasmDiagnosticsOutput {
  readonly rhat: Float64Array;
  readonly ess_bulk: Float64Array;
  readonly rhat_max: number;
  readonly ess_bulk_min: number;
  readonly energy_error_mean: number;
  readonly divergences: number;
  readonly passes: boolean;
  free: () => void;
}

export interface WasmFisherOutput {
  readonly parameter_names: string;
  readonly parameter_count: number;
  readonly covariance: Float64Array;
  readonly eigenvalues: Float64Array;
  readonly eigenvectors: Float64Array;
  readonly condition_number: number;
  readonly stiffest_index: number;
  readonly sloppiest_index: number;
  readonly ellipse_1: Float64Array;
  readonly ellipse_2: Float64Array;
  free: () => void;
}

export interface WasmNestedTraceOutput {
  readonly log_evidence: number;
  readonly log_evidence_error: number;
  readonly expected_log_evidence: number;
  readonly information: number;
  readonly iterations: number;
  readonly converged: boolean;
  readonly live_points: number;
  readonly frame_count: number;
  readonly parameter_names: string;
  readonly event_iterations: Uint32Array;
  readonly event_log_evidence: Float64Array;
  readonly event_thresholds: Float64Array;
  readonly event_log_prior_volume: Float64Array;
  readonly live_positions: Float64Array;
  readonly prior_low: Float64Array;
  readonly prior_high: Float64Array;
  free: () => void;
}

export interface WasmThermalTwinOutput {
  readonly time_s: Float64Array;
  readonly plate_k: Float64Array;
  readonly junction_k: Float64Array;
  readonly sensor_k: Float64Array;
  readonly observed_k: Float64Array;
  readonly ukf_junction_k: Float64Array;
  readonly rts_junction_k: Float64Array;
  readonly rts_sensor_k: Float64Array;
  readonly rts_sd_k: Float64Array;
  readonly gp_mean_k: Float64Array;
  readonly gp_sd_k: Float64Array;
  readonly matern_mean_k: Float64Array;
  readonly matern_sd_k: Float64Array;
  readonly matern_rms_k: number;
  readonly matern_length_scale_s: number;
  readonly matern_signal_sd_k: number;
  readonly matern_coverage_95: number;
  readonly matern_at_grid_edge: boolean;
  readonly junction_rmse_k: number;
  readonly sensor_rmse_k: number;
  readonly gp_rms_k: number;
  readonly kalman_log_likelihood: number;
  readonly dmd_tau_s: Float64Array;
  readonly dmd_tau_low_s: Float64Array;
  readonly dmd_tau_high_s: Float64Array;
  readonly dmd_bootstrap_replicates: number;
  readonly dmd_frequency_rad_s: Float64Array;
  readonly dmd_relative_residual: number;
  readonly dmd_max_relative_error: number;
  readonly greybox_tau_s: Float64Array;
  readonly greybox_tau_low_s: Float64Array;
  readonly greybox_tau_high_s: Float64Array;
  readonly greybox_bootstrap_replicates: number;
  readonly greybox_max_relative_error: number;
  readonly greybox_output_rms_k: number;
  readonly rc_tau_s: Float64Array;
  readonly rc_dmd_relative_error: Float64Array;
  readonly rc_greybox_relative_error: Float64Array;
  readonly rc_disagreement_modes: Uint32Array;
  readonly rc_tolerance: number;
  readonly gap_reference_temperature_k: number;
  readonly gap_raw_offset_ev: number;
  readonly gap_raw_sd_ev: number;
  readonly gap_corrected_offset_ev: number;
  readonly gap_corrected_sd_ev: number;
  readonly gap_shift_ev: number;
  readonly gap_shift_sd_ev: number;
  readonly gap_shift_low_ev: number;
  readonly gap_shift_high_ev: number;
  readonly gap_mean_lag_k: number;
  readonly gap_points: number;
  readonly gap_readout_noise_ev: number;
  readonly sample_count: number;
  readonly lag_tau_s: number;
  readonly true_tau_s: number;
  readonly max_lag_k: number;
  readonly ambient_k: number;
  readonly heater_k: number;
  readonly control_time_s: Float64Array;
  readonly control_setpoint_k: Float64Array;
  readonly control_pid_k: Float64Array;
  readonly control_mpc_k: Float64Array;
  readonly control_step_k: number;
  readonly control_band_k: number;
  readonly control_horizon_steps: number;
  readonly control_horizon_s: number;
  readonly control_error_weight: number;
  readonly control_move_weight: number;
  readonly control_max_command_k: number;
  readonly control_pid_gains: Float64Array;
  readonly control_pid_settling_s: number;
  readonly control_pid_overshoot_percent: number;
  readonly control_pid_steady_state_k: number;
  readonly control_mpc_settling_s: number;
  readonly control_mpc_overshoot_percent: number;
  readonly control_mpc_steady_state_k: number;
  free: () => void;
}

export interface WasmDesignReportOutput {
  readonly candidate_temperature_k: Float64Array;
  readonly candidate_current_a: Float64Array;
  readonly candidate_bits: Float64Array;
  readonly candidate_standard_error_bits: Float64Array;
  readonly candidate_duplicate: Uint8Array;
  readonly candidate_d_optimal_score: Float64Array;
  readonly d_optimal_index: number;
  readonly eig_optimal_index: number;
  readonly d_optimal_score: number;
  readonly belief_sd_eg_ev: number;
  readonly belief_sd_ln_b: number;
  readonly start_temperature_k: Float64Array;
  readonly base_current_a: number;
  readonly sigma_v: number;
  readonly outer: number;
  readonly inner: number;
  readonly inner_prior: number;
  readonly seed: number;
  readonly candidates: number;
  free: () => void;
}

export interface WasmDesignGameOutput {
  readonly round_index: Uint32Array;
  readonly reader_pick: Uint32Array;
  readonly designer_pick: Uint32Array;
  readonly reader_sd_eg_ev: Float64Array;
  readonly designer_sd_eg_ev: Float64Array;
  readonly matched: Uint8Array;
  readonly initial_sd_eg_ev: number;
  readonly reader_final_sd_eg_ev: number;
  readonly designer_final_sd_eg_ev: number;
  readonly matched_rounds: number;
  readonly max_rounds: number;
  free: () => void;
}

export interface WasmMorphOutput {
  readonly particle_count: number;
  readonly frame_count: number;
  readonly dimension: number;
  readonly source: Float64Array;
  readonly target: Float64Array;
  readonly trajectory: Float64Array;
  readonly displacement: Float64Array;
  readonly stiff_share: Float64Array;
  readonly source_mean: Float64Array;
  readonly source_sd: Float64Array;
  readonly target_mean: Float64Array;
  readonly target_sd: Float64Array;
  readonly w2_plan: number;
  readonly w2_matched: number;
  readonly max_displacement: number;
  readonly sinkhorn_epsilon: number;
  readonly sinkhorn_iterations: number;
  readonly sinkhorn_converged: boolean;
  readonly sinkhorn_marginal_error: number;
  readonly reference_temperature_k: number;
  readonly nominal_eg_ev: number;
  readonly nominal_ln_b: number;
  readonly stiff_direction: Float64Array;
  readonly condition_number: number;
  readonly seed: number;
  free: () => void;
}

export interface WasmNpeOutput {
  readonly parameter_names: string;
  readonly parameter_count: number;
  readonly sample_count: number;
  readonly draws: Float64Array;
  readonly mean: Float64Array;
  readonly variance: Float64Array;
  readonly q05: Float64Array;
  readonly q50: Float64Array;
  readonly q95: Float64Array;
  readonly ood_distance: number;
  readonly ood_threshold: number;
  readonly ood: boolean;
  readonly weights_sha256: string;
  free: () => void;
}

export interface WasmColourReportOutput {
  readonly x: number;
  readonly y: number;
  readonly visible: boolean;
  readonly r: number;
  readonly g: number;
  readonly b: number;
  readonly wavelength_nm: number;
  readonly locus_xy: Float64Array;
  free: () => void;
}

export interface WasmEpmOutput {
  readonly material: string;
  readonly lattice_constant_angstrom: number;
  readonly path_distance: Float64Array;
  readonly path_label_indices: Uint32Array;
  readonly path_label_names: string;
  readonly bands_ev: Float64Array;
  readonly point_count: number;
  readonly band_count: number;
  readonly plane_wave_count: number;
  readonly indirect_gap_ev: number;
  readonly direct_gap_gamma_ev: number;
  readonly gamma_l_gap_ev: number;
  readonly gamma_x_gap_ev: number;
  readonly cbm_label: string;
  readonly cbm_k_fractional: Float64Array;
  readonly cbm_t: number;
  readonly l_minus_delta_ev: number;
  readonly wavelength_nm: number;
  readonly infrared: boolean;
  readonly dos_energies_ev: Float64Array;
  readonly dos_density_per_ev: Float64Array;
  readonly dos_integral: number;
  readonly dos_mean_energy_ev: number;
  readonly dos_grid: number;
  readonly dos_k_points: number;
  readonly dos_plane_wave_count: number;
  readonly dos_broadening_ev: number;
  free: () => void;
}

export interface WasmSvgdOutput {
  readonly parameter_names: string;
  readonly parameter_count: number;
  readonly particle_count: number;
  readonly frame_count: number;
  readonly iterations: number;
  readonly trajectory: Float64Array;
  readonly particles: Float64Array;
  readonly svgd_mean: Float64Array;
  readonly svgd_variance: Float64Array;
  readonly mclmc_mean: Float64Array;
  readonly mclmc_variance: Float64Array;
  readonly mclmc_particles: Float64Array;
  readonly mclmc_particle_count: number;
  readonly w2_distance: number;
  readonly w2_bootstrap_se: number;
  readonly bandwidth: number;
  readonly step_size: number;
  readonly final_logp_mean: number;
  free: () => void;
}

export interface CoreModule {
  default: (init: unknown) => Promise<unknown>;
  initSync?: (init: { module: WebAssembly.Module }) => unknown;
  core_version: () => string;
  varshni_gap: (eg0: number, alpha: number, beta: number, temperature: number) => number;
  run_epm_report: (
    material: string,
    pointsPerSegment: number,
    dosGrid: number,
    refine: number,
  ) => WasmEpmOutput;
  run_colour_report: (gapEv: number, temperatureK: number) => WasmColourReportOutput;
  ideal_diode_voltage: (
    current: number,
    temperature: number,
    lnB: number,
    eta: number,
    egEv: number,
  ) => number;
  diagnose_chains: (
    chains: number,
    parameterCount: number,
    drawsPerChain: number,
    draws: Float64Array,
    energyErrorMean: number,
    divergences: number,
  ) => WasmDiagnosticsOutput;
  posterior_predictive: (
    model: string,
    temperatureK: Float64Array,
    currentA: number,
    sigmaV: number,
    draws: Float64Array,
    parameterCount: number,
    drawsPerParameter: number,
    seed: number,
    lineCount: number,
  ) => WasmPredictiveOutput;
  run_sampler: (
    model: string,
    temperatureK: Float64Array,
    voltageV: Float64Array,
    currentA: number,
    sigmaV: number,
    chains: number,
    warmup: number,
    draws: number,
    seed: number,
    pilotSeed: number,
    targetAccept: number,
    initialStep: number,
    meanTrajectorySteps: number,
    energyErrorLimit: number,
  ) => WasmSamplerOutput;
  fisher_report: (
    model: string,
    temperatureK: Float64Array,
    currentA: number,
    sigmaV: number,
    reported: Float64Array,
  ) => WasmFisherOutput;
  run_nested_gaussian: (livePoints: number, seed: number) => WasmNestedTraceOutput;
  run_thermal_twin: (seed: number) => WasmThermalTwinOutput;
  run_design_report: (seed: number) => WasmDesignReportOutput;
  run_design_game: (picks: Uint32Array) => WasmDesignGameOutput;
  run_morph_report: (particles: number, seed: number) => WasmMorphOutput;
  run_npe: (
    manifestJson: string,
    weights: Uint8Array,
    condition: Float64Array,
    samples: number,
    seed: number,
  ) => WasmNpeOutput;
  run_svgd_comparison: (
    model: string,
    temperatureK: Float64Array,
    voltageV: Float64Array,
    currentA: number,
    sigmaV: number,
    mclmcDraws: Float64Array,
    parameterCount: number,
    drawsPerParameter: number,
    particles: number,
    iterations: number,
    stepSize: number,
    bandwidth: number,
    seed: number,
    traceFrames: number,
  ) => WasmSvgdOutput;
}
