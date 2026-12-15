/// <reference lib="webworker" />
import { loadCore } from './core';
import type {
  CoreModule,
  DesignGameResult,
  DesignReportResult,
  ColourReportResult,
  DiagnosticsResult,
  EpmResult,
  FisherResult,
  MorphReportResult,
  NestedTraceResult,
  NpeResult,
  PredictiveResult,
  Request,
  Response,
  SamplerResult,
  SvgdComparisonResult,
  ThermalTwinResult,
} from './protocol';

const ctx = self as unknown as DedicatedWorkerGlobalScope;

let core: CoreModule | null = null;
let base = '';

function reply(message: Response, transfer: Transferable[] = []) {
  ctx.postMessage(message, transfer);
}

let transferred: WebAssembly.Module | undefined;

async function ensureCore(): Promise<CoreModule> {
  if (!core) core = await loadCore(base, transferred);
  return core;
}

ctx.onmessage = async (event: MessageEvent<Request>) => {
  const request = event.data;
  try {
    if (request.kind === 'init') {
      base = request.base;
      transferred = request.module;
      core = null;
      core = await ensureCore();
      reply({ id: request.id, ok: true, kind: 'ready' });
      return;
    }

    const module = await ensureCore();

    switch (request.kind) {
      case 'version':
        reply({ id: request.id, ok: true, kind: 'version', value: module.core_version() });
        break;
      case 'varshni':
        reply({
          id: request.id,
          ok: true,
          kind: 'varshni',
          value: module.varshni_gap(request.eg0, request.alpha, request.beta, request.temperature),
        });
        break;
      case 'epm': {
        const output = module.run_epm_report(
          request.material,
          request.pointsPerSegment,
          request.dosGrid,
          request.refine,
        );
        try {
          const value: EpmResult = {
            material: output.material,
            latticeConstantAngstrom: output.lattice_constant_angstrom,
            pathDistance: output.path_distance,
            pathLabelIndices: output.path_label_indices,
            pathLabelNames: output.path_label_names.split(',').filter(Boolean),
            bandsEv: output.bands_ev,
            pointCount: output.point_count,
            bandCount: output.band_count,
            planeWaveCount: output.plane_wave_count,
            indirectGapEv: output.indirect_gap_ev,
            directGapGammaEv: output.direct_gap_gamma_ev,
            gammaLGapEv: output.gamma_l_gap_ev,
            gammaXGapEv: output.gamma_x_gap_ev,
            cbmLabel: output.cbm_label,
            cbmKFractional: output.cbm_k_fractional,
            cbmT: output.cbm_t,
            lMinusDeltaEv: output.l_minus_delta_ev,
            wavelengthNm: output.wavelength_nm,
            infrared: output.infrared,
            dosEnergiesEv: output.dos_energies_ev,
            dosDensityPerEv: output.dos_density_per_ev,
            dosIntegral: output.dos_integral,
            dosMeanEnergyEv: output.dos_mean_energy_ev,
            dosGrid: output.dos_grid,
            dosKPoints: output.dos_k_points,
            dosPlaneWaveCount: output.dos_plane_wave_count,
            dosBroadeningEv: output.dos_broadening_ev,
          };
          reply({ id: request.id, ok: true, kind: 'epm', value }, [
            value.pathDistance.buffer as ArrayBuffer,
            value.pathLabelIndices.buffer as ArrayBuffer,
            value.bandsEv.buffer as ArrayBuffer,
            value.cbmKFractional.buffer as ArrayBuffer,
            value.dosEnergiesEv.buffer as ArrayBuffer,
            value.dosDensityPerEv.buffer as ArrayBuffer,
          ]);
        } finally {
          output.free();
        }
        break;
      }
      case 'colour': {
        const output = module.run_colour_report(request.gapEv, request.temperatureK);
        try {
          const value: ColourReportResult = {
            x: output.x,
            y: output.y,
            visible: output.visible,
            r: output.r,
            g: output.g,
            b: output.b,
            wavelengthNm: output.wavelength_nm,
            locusXy: output.locus_xy,
          };
          reply({ id: request.id, ok: true, kind: 'colour', value }, [
            value.locusXy.buffer as ArrayBuffer,
          ]);
        } finally {
          output.free();
        }
        break;
      }
      case 'diagnostics': {
        const output = module.diagnose_chains(
          request.chains,
          request.parameterCount,
          request.drawsPerChain,
          request.draws,
          request.energyErrorMean,
          request.divergences,
        );
        try {
          const value: DiagnosticsResult = {
            rhat: output.rhat,
            essBulk: output.ess_bulk,
            rhatMax: output.rhat_max,
            essBulkMin: output.ess_bulk_min,
            energyErrorMean: output.energy_error_mean,
            divergences: output.divergences,
            passes: output.passes,
          };
          reply({ id: request.id, ok: true, kind: 'diagnostics', value }, [
            value.rhat.buffer as ArrayBuffer,
            value.essBulk.buffer as ArrayBuffer,
          ]);
        } finally {
          output.free();
        }
        break;
      }
      case 'predictive': {
        const output = module.posterior_predictive(
          request.model,
          request.temperatureK,
          request.currentA,
          request.sigmaV,
          request.draws,
          request.parameterCount,
          request.drawsPerParameter,
          request.seed,
          request.lineCount,
        );
        try {
          const value: PredictiveResult = {
            mean: output.mean,
            q05: output.q05,
            q50: output.q50,
            q95: output.q95,
            lines: output.lines,
            lineCount: output.line_count,
            pointCount: output.point_count,
          };
          reply({ id: request.id, ok: true, kind: 'predictive', value }, [
            value.mean.buffer as ArrayBuffer,
            value.q05.buffer as ArrayBuffer,
            value.q50.buffer as ArrayBuffer,
            value.q95.buffer as ArrayBuffer,
            value.lines.buffer as ArrayBuffer,
          ]);
        } finally {
          output.free();
        }
        break;
      }
      case 'fisher': {
        const output = module.fisher_report(
          request.model,
          request.temperatureK,
          request.currentA,
          request.sigmaV,
          request.reported,
        );
        try {
          const value: FisherResult = {
            parameterNames: output.parameter_names.split(',').filter(Boolean),
            parameterCount: output.parameter_count,
            covariance: output.covariance,
            eigenvalues: output.eigenvalues,
            eigenvectors: output.eigenvectors,
            conditionNumber: output.condition_number,
            stiffestIndex: output.stiffest_index,
            sloppiestIndex: output.sloppiest_index,
            ellipse1: output.ellipse_1,
            ellipse2: output.ellipse_2,
          };
          reply({ id: request.id, ok: true, kind: 'fisher', value }, [
            value.covariance.buffer as ArrayBuffer,
            value.eigenvalues.buffer as ArrayBuffer,
            value.eigenvectors.buffer as ArrayBuffer,
            value.ellipse1.buffer as ArrayBuffer,
            value.ellipse2.buffer as ArrayBuffer,
          ]);
        } finally {
          output.free();
        }
        break;
      }
      case 'nested': {
        const output = module.run_nested_gaussian(request.livePoints, request.seed);
        try {
          const value: NestedTraceResult = {
            logEvidence: output.log_evidence,
            logEvidenceError: output.log_evidence_error,
            expectedLogEvidence: output.expected_log_evidence,
            information: output.information,
            iterations: output.iterations,
            converged: output.converged,
            livePoints: output.live_points,
            frameCount: output.frame_count,
            parameterNames: output.parameter_names.split(',').filter(Boolean),
            eventIterations: output.event_iterations,
            eventLogEvidence: output.event_log_evidence,
            eventThresholds: output.event_thresholds,
            eventLogPriorVolume: output.event_log_prior_volume,
            livePositions: output.live_positions,
            priorLow: output.prior_low,
            priorHigh: output.prior_high,
          };
          reply({ id: request.id, ok: true, kind: 'nested', value }, [
            value.eventIterations.buffer as ArrayBuffer,
            value.eventLogEvidence.buffer as ArrayBuffer,
            value.eventThresholds.buffer as ArrayBuffer,
            value.eventLogPriorVolume.buffer as ArrayBuffer,
            value.livePositions.buffer as ArrayBuffer,
            value.priorLow.buffer as ArrayBuffer,
            value.priorHigh.buffer as ArrayBuffer,
          ]);
        } finally {
          output.free();
        }
        break;
      }
      case 'thermal': {
        const output = module.run_thermal_twin(request.seed);
        try {
          const value: ThermalTwinResult = {
            timeS: output.time_s,
            plateK: output.plate_k,
            junctionK: output.junction_k,
            sensorK: output.sensor_k,
            observedK: output.observed_k,
            ukfJunctionK: output.ukf_junction_k,
            rtsJunctionK: output.rts_junction_k,
            rtsSensorK: output.rts_sensor_k,
            rtsSdK: output.rts_sd_k,
            gpMeanK: output.gp_mean_k,
            gpSdK: output.gp_sd_k,
            maternMeanK: output.matern_mean_k,
            maternSdK: output.matern_sd_k,
            maternRmsK: output.matern_rms_k,
            maternLengthScaleS: output.matern_length_scale_s,
            maternSignalSdK: output.matern_signal_sd_k,
            maternCoverage95: output.matern_coverage_95,
            maternAtGridEdge: output.matern_at_grid_edge,
            junctionRmseK: output.junction_rmse_k,
            sensorRmseK: output.sensor_rmse_k,
            gpRmsK: output.gp_rms_k,
            kalmanLogLikelihood: output.kalman_log_likelihood,
            dmdTauS: output.dmd_tau_s,
            dmdTauLowS: output.dmd_tau_low_s,
            dmdTauHighS: output.dmd_tau_high_s,
            dmdBootstrapReplicates: output.dmd_bootstrap_replicates,
            dmdFrequencyRadS: output.dmd_frequency_rad_s,
            dmdRelativeResidual: output.dmd_relative_residual,
            dmdMaxRelativeError: output.dmd_max_relative_error,
            greyboxTauS: output.greybox_tau_s,
            greyboxTauLowS: output.greybox_tau_low_s,
            greyboxTauHighS: output.greybox_tau_high_s,
            greyboxBootstrapReplicates: output.greybox_bootstrap_replicates,
            greyboxMaxRelativeError: output.greybox_max_relative_error,
            greyboxOutputRmsK: output.greybox_output_rms_k,
            rcTauS: output.rc_tau_s,
            rcDmdRelativeError: output.rc_dmd_relative_error,
            rcGreyboxRelativeError: output.rc_greybox_relative_error,
            rcDisagreementModes: output.rc_disagreement_modes,
            rcTolerance: output.rc_tolerance,
            gapReferenceTemperatureK: output.gap_reference_temperature_k,
            gapRawOffsetEv: output.gap_raw_offset_ev,
            gapRawSdEv: output.gap_raw_sd_ev,
            gapCorrectedOffsetEv: output.gap_corrected_offset_ev,
            gapCorrectedSdEv: output.gap_corrected_sd_ev,
            gapShiftEv: output.gap_shift_ev,
            gapShiftSdEv: output.gap_shift_sd_ev,
            gapShiftLowEv: output.gap_shift_low_ev,
            gapShiftHighEv: output.gap_shift_high_ev,
            gapMeanLagK: output.gap_mean_lag_k,
            gapPoints: output.gap_points,
            gapReadoutNoiseEv: output.gap_readout_noise_ev,
            controlTimeS: output.control_time_s,
            controlSetpointK: output.control_setpoint_k,
            controlPidK: output.control_pid_k,
            controlMpcK: output.control_mpc_k,
            controlStepK: output.control_step_k,
            controlBandK: output.control_band_k,
            controlHorizonSteps: output.control_horizon_steps,
            controlHorizonS: output.control_horizon_s,
            controlErrorWeight: output.control_error_weight,
            controlMoveWeight: output.control_move_weight,
            controlMaxCommandK: output.control_max_command_k,
            controlPidGains: output.control_pid_gains,
            controlPidSettlingS: output.control_pid_settling_s,
            controlPidOvershootPercent: output.control_pid_overshoot_percent,
            controlPidSteadyStateK: output.control_pid_steady_state_k,
            controlMpcSettlingS: output.control_mpc_settling_s,
            controlMpcOvershootPercent: output.control_mpc_overshoot_percent,
            controlMpcSteadyStateK: output.control_mpc_steady_state_k,
            sampleCount: output.sample_count,
            lagTauS: output.lag_tau_s,
            trueTauS: output.true_tau_s,
            maxLagK: output.max_lag_k,
            ambientK: output.ambient_k,
            heaterK: output.heater_k,
          };
          reply({ id: request.id, ok: true, kind: 'thermal', value }, [
            value.timeS.buffer as ArrayBuffer,
            value.plateK.buffer as ArrayBuffer,
            value.junctionK.buffer as ArrayBuffer,
            value.sensorK.buffer as ArrayBuffer,
            value.observedK.buffer as ArrayBuffer,
            value.ukfJunctionK.buffer as ArrayBuffer,
            value.rtsJunctionK.buffer as ArrayBuffer,
            value.rtsSensorK.buffer as ArrayBuffer,
            value.rtsSdK.buffer as ArrayBuffer,
            value.gpMeanK.buffer as ArrayBuffer,
            value.gpSdK.buffer as ArrayBuffer,
            value.maternMeanK.buffer as ArrayBuffer,
            value.maternSdK.buffer as ArrayBuffer,
            value.dmdTauS.buffer as ArrayBuffer,
            value.dmdTauLowS.buffer as ArrayBuffer,
            value.dmdTauHighS.buffer as ArrayBuffer,
            value.dmdFrequencyRadS.buffer as ArrayBuffer,
            value.greyboxTauS.buffer as ArrayBuffer,
            value.greyboxTauLowS.buffer as ArrayBuffer,
            value.greyboxTauHighS.buffer as ArrayBuffer,
            value.rcTauS.buffer as ArrayBuffer,
            value.rcDmdRelativeError.buffer as ArrayBuffer,
            value.rcGreyboxRelativeError.buffer as ArrayBuffer,
            value.rcDisagreementModes.buffer as ArrayBuffer,
            value.controlTimeS.buffer as ArrayBuffer,
            value.controlSetpointK.buffer as ArrayBuffer,
            value.controlPidK.buffer as ArrayBuffer,
            value.controlMpcK.buffer as ArrayBuffer,
            value.controlPidGains.buffer as ArrayBuffer,
          ]);
        } finally {
          output.free();
        }
        break;
      }
      case 'design': {
        const output = module.run_design_report(request.seed);
        try {
          const value: DesignReportResult = {
            candidateTemperatureK: output.candidate_temperature_k,
            candidateCurrentA: output.candidate_current_a,
            candidateBits: output.candidate_bits,
            candidateStandardErrorBits: output.candidate_standard_error_bits,
            candidateDuplicate: output.candidate_duplicate,
            candidateDOptimalScore: output.candidate_d_optimal_score,
            dOptimalIndex: output.d_optimal_index,
            eigOptimalIndex: output.eig_optimal_index,
            dOptimalScore: output.d_optimal_score,
            beliefSdEgEv: output.belief_sd_eg_ev,
            beliefSdLnB: output.belief_sd_ln_b,
            startTemperatureK: output.start_temperature_k,
            baseCurrentA: output.base_current_a,
            sigmaV: output.sigma_v,
            outer: output.outer,
            inner: output.inner,
            innerPrior: output.inner_prior,
            seed: output.seed,
            candidates: output.candidates,
          };
          reply({ id: request.id, ok: true, kind: 'design', value }, [
            value.candidateTemperatureK.buffer as ArrayBuffer,
            value.candidateCurrentA.buffer as ArrayBuffer,
            value.candidateBits.buffer as ArrayBuffer,
            value.candidateStandardErrorBits.buffer as ArrayBuffer,
            value.candidateDuplicate.buffer as ArrayBuffer,
            value.candidateDOptimalScore.buffer as ArrayBuffer,
            value.startTemperatureK.buffer as ArrayBuffer,
          ]);
        } finally {
          output.free();
        }
        break;
      }
      case 'designGame': {
        const output = module.run_design_game(request.picks);
        try {
          const value: DesignGameResult = {
            roundIndex: output.round_index,
            readerPick: output.reader_pick,
            designerPick: output.designer_pick,
            readerSdEgEv: output.reader_sd_eg_ev,
            designerSdEgEv: output.designer_sd_eg_ev,
            matched: output.matched,
            initialSdEgEv: output.initial_sd_eg_ev,
            readerFinalSdEgEv: output.reader_final_sd_eg_ev,
            designerFinalSdEgEv: output.designer_final_sd_eg_ev,
            matchedRounds: output.matched_rounds,
            maxRounds: output.max_rounds,
          };
          reply({ id: request.id, ok: true, kind: 'designGame', value }, [
            value.roundIndex.buffer as ArrayBuffer,
            value.readerPick.buffer as ArrayBuffer,
            value.designerPick.buffer as ArrayBuffer,
            value.readerSdEgEv.buffer as ArrayBuffer,
            value.designerSdEgEv.buffer as ArrayBuffer,
            value.matched.buffer as ArrayBuffer,
          ]);
        } finally {
          output.free();
        }
        break;
      }
      case 'morph': {
        const output = module.run_morph_report(request.particles, request.seed);
        try {
          const value: MorphReportResult = {
            particleCount: output.particle_count,
            frameCount: output.frame_count,
            dimension: output.dimension,
            source: output.source,
            target: output.target,
            trajectory: output.trajectory,
            displacement: output.displacement,
            stiffShare: output.stiff_share,
            sourceMean: output.source_mean,
            sourceSd: output.source_sd,
            targetMean: output.target_mean,
            targetSd: output.target_sd,
            w2Plan: output.w2_plan,
            w2Matched: output.w2_matched,
            maxDisplacement: output.max_displacement,
            sinkhornEpsilon: output.sinkhorn_epsilon,
            sinkhornIterations: output.sinkhorn_iterations,
            sinkhornConverged: output.sinkhorn_converged,
            sinkhornMarginalError: output.sinkhorn_marginal_error,
            referenceTemperatureK: output.reference_temperature_k,
            nominalEgEv: output.nominal_eg_ev,
            nominalLnB: output.nominal_ln_b,
            stiffDirection: output.stiff_direction,
            conditionNumber: output.condition_number,
            seed: output.seed,
          };
          reply({ id: request.id, ok: true, kind: 'morph', value }, [
            value.source.buffer as ArrayBuffer,
            value.target.buffer as ArrayBuffer,
            value.trajectory.buffer as ArrayBuffer,
            value.displacement.buffer as ArrayBuffer,
            value.stiffShare.buffer as ArrayBuffer,
            value.sourceMean.buffer as ArrayBuffer,
            value.sourceSd.buffer as ArrayBuffer,
            value.targetMean.buffer as ArrayBuffer,
            value.targetSd.buffer as ArrayBuffer,
            value.stiffDirection.buffer as ArrayBuffer,
          ]);
        } finally {
          output.free();
        }
        break;
      }
      case 'npe': {
        const output = module.run_npe(
          request.manifestJson,
          request.weights,
          request.condition,
          request.samples,
          request.seed,
        );
        try {
          const value: NpeResult = {
            parameterNames: output.parameter_names.split(',').filter(Boolean),
            parameterCount: output.parameter_count,
            sampleCount: output.sample_count,
            draws: output.draws,
            mean: output.mean,
            variance: output.variance,
            q05: output.q05,
            q50: output.q50,
            q95: output.q95,
            oodDistance: output.ood_distance,
            oodThreshold: output.ood_threshold,
            ood: output.ood,
            weightsSha256: output.weights_sha256,
          };
          reply({ id: request.id, ok: true, kind: 'npe', value }, [
            value.draws.buffer as ArrayBuffer,
            value.mean.buffer as ArrayBuffer,
            value.variance.buffer as ArrayBuffer,
            value.q05.buffer as ArrayBuffer,
            value.q50.buffer as ArrayBuffer,
            value.q95.buffer as ArrayBuffer,
          ]);
        } finally {
          output.free();
        }
        break;
      }
      case 'svgd': {
        const output = module.run_svgd_comparison(
          request.model,
          request.temperatureK,
          request.voltageV,
          request.currentA,
          request.sigmaV,
          request.mclmcDraws,
          request.parameterCount,
          request.drawsPerParameter,
          request.particles,
          request.iterations,
          request.stepSize,
          request.bandwidth,
          request.seed,
          request.traceFrames,
        );
        try {
          const value: SvgdComparisonResult = {
            parameterNames: output.parameter_names.split(',').filter(Boolean),
            parameterCount: output.parameter_count,
            particleCount: output.particle_count,
            frameCount: output.frame_count,
            iterations: output.iterations,
            trajectory: output.trajectory,
            particles: output.particles,
            svgdMean: output.svgd_mean,
            svgdVariance: output.svgd_variance,
            mclmcMean: output.mclmc_mean,
            mclmcVariance: output.mclmc_variance,
            mclmcParticles: output.mclmc_particles,
            mclmcParticleCount: output.mclmc_particle_count,
            w2Distance: output.w2_distance,
            w2BootstrapSe: output.w2_bootstrap_se,
            bandwidth: output.bandwidth,
            stepSize: output.step_size,
            finalLogpMean: output.final_logp_mean,
          };
          reply({ id: request.id, ok: true, kind: 'svgd', value }, [
            value.trajectory.buffer as ArrayBuffer,
            value.particles.buffer as ArrayBuffer,
            value.svgdMean.buffer as ArrayBuffer,
            value.svgdVariance.buffer as ArrayBuffer,
            value.mclmcMean.buffer as ArrayBuffer,
            value.mclmcVariance.buffer as ArrayBuffer,
            value.mclmcParticles.buffer as ArrayBuffer,
          ]);
        } finally {
          output.free();
        }
        break;
      }
      case 'sampler': {
        const output = module.run_sampler(
          request.model,
          request.temperatureK,
          request.voltageV,
          request.currentA,
          request.sigmaV,
          request.config.chains,
          request.config.warmup,
          request.config.draws,
          request.config.seed,
          request.config.pilotSeed,
          request.config.targetAccept,
          request.config.initialStep,
          request.config.meanTrajectorySteps,
          request.config.energyErrorLimit,
        );
        try {
          const value: SamplerResult = {
            parameterNames: output.parameter_names.split(',').filter(Boolean),
            draws: output.draws,
            parameterCount: output.parameter_count,
            drawsPerParameter: output.draws_per_parameter,
            chainCount: output.chain_count,
            drawsPerChain: output.draws_per_chain,
            energyErrorTrace: output.energy_error_trace,
            rhat: output.rhat,
            essBulk: output.ess_bulk,
            rhatMax: output.rhat_max,
            essBulkMin: output.ess_bulk_min,
            energyErrorMean: output.energy_error_mean,
            divergences: output.divergences,
            passes: output.passes,
            acceptanceRate: output.acceptance_rate,
            stepSize: output.step_size,
          };
          reply({ id: request.id, ok: true, kind: 'sampler', value }, [
            value.draws.buffer as ArrayBuffer,
            value.energyErrorTrace.buffer as ArrayBuffer,
            value.rhat.buffer as ArrayBuffer,
            value.essBulk.buffer as ArrayBuffer,
          ]);
        } finally {
          output.free();
        }
        break;
      }
      default: {
        const exhaustive: never = request;
        throw new Error(`unknown request: ${JSON.stringify(exhaustive)}`);
      }
    }
  } catch (error) {
    reply({
      id: request.id,
      ok: false,
      error: error instanceof Error ? error.message : String(error),
    });
  }
};
