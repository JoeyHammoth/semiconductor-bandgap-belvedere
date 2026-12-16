// Regenerate the committed degradation artifacts from the built WASM core.
// Run from the repository root after `wasm-pack build` has populated web/static/wasm.
import fs from 'node:fs';
import {
  initSync,
  run_sampler,
  posterior_predictive,
  run_svgd_comparison,
} from '../static/wasm/bgo_wasm.js';

initSync({ module: fs.readFileSync('web/static/wasm/bgo_wasm_bg.wasm') });

const data = 'web/static/data';
const m0 = JSON.parse(fs.readFileSync(`${data}/m0-report-si.json`, 'utf8'));
const obs = m0.observations;
const temps = new Float64Array(obs.temperature_k);
const volts = new Float64Array(obs.voltage_v);
const current = obs.current_a;
const sigma = obs.noise.likelihood_sigma_v;

function samplerResult(output) {
  return {
    parameterNames: output.parameter_names.split(',').filter(Boolean),
    draws: Array.from(output.draws),
    parameterCount: output.parameter_count,
    drawsPerParameter: output.draws_per_parameter,
    chainCount: output.chain_count,
    drawsPerChain: output.draws_per_chain,
    energyErrorTrace: Array.from(output.energy_error_trace),
    rhat: Array.from(output.rhat),
    essBulk: Array.from(output.ess_bulk),
    rhatMax: output.rhat_max,
    essBulkMin: output.ess_bulk_min,
    energyErrorMean: output.energy_error_mean,
    divergences: output.divergences,
    passes: output.passes,
    acceptanceRate: output.acceptance_rate,
    stepSize: output.step_size,
  };
}

const prod = run_sampler(
  m0.model,
  temps,
  volts,
  current,
  sigma,
  4,
  5000,
  4000,
  0x6d636c6d,
  0x6d636c6d,
  0.995,
  0.4,
  16,
  0.1,
);
const result = samplerResult(prod);
const predSeed = (0x6d636c6d ^ 0x51ed270b) >>> 0;
const predOut = posterior_predictive(
  m0.model,
  temps,
  current,
  sigma,
  prod.draws,
  prod.parameter_count,
  prod.draws_per_parameter,
  predSeed,
  500,
);
const predictive = {
  mean: Array.from(predOut.mean),
  q05: Array.from(predOut.q05),
  q50: Array.from(predOut.q50),
  q95: Array.from(predOut.q95),
  lines: Array.from(predOut.lines),
  lineCount: predOut.line_count,
  pointCount: predOut.point_count,
};

fs.writeFileSync(
  `${data}/m0-precomputed.json`,
  JSON.stringify({
    schema_version: 1,
    source:
      'Rust bgo-wasm run_sampler and posterior_predictive on web/static/data/m0-report-si.json',
    case_id: m0.case_id,
    config: {
      chains: 4,
      warmup: 5000,
      draws: 4000,
      seed: 0x6d636c6d,
      pilotSeed: 0x6d636c6d,
      targetAccept: 0.995,
      initialStep: 0.4,
      meanTrajectorySteps: 16,
      energyErrorLimit: 0.1,
    },
    predictiveSeed: predSeed,
    predictiveLineCount: 500,
    result,
    predictive,
  }),
);

const mclmc = run_sampler(
  m0.model,
  temps,
  volts,
  current,
  sigma,
  2,
  400,
  800,
  0x53570001,
  0x53570001,
  0.995,
  0.4,
  8,
  0.1,
);
const mclmcResult = samplerResult(mclmc);
const svgdOut = run_svgd_comparison(
  m0.model,
  temps,
  volts,
  current,
  sigma,
  mclmc.draws,
  mclmc.parameter_count,
  mclmc.draws_per_parameter,
  192,
  240,
  0.08,
  0.5,
  0x53574152,
  48,
);
const svgd = {
  parameterNames: svgdOut.parameter_names.split(',').filter(Boolean),
  parameterCount: svgdOut.parameter_count,
  particleCount: svgdOut.particle_count,
  frameCount: svgdOut.frame_count,
  iterations: svgdOut.iterations,
  trajectory: Array.from(svgdOut.trajectory),
  particles: Array.from(svgdOut.particles),
  svgdMean: Array.from(svgdOut.svgd_mean),
  svgdVariance: Array.from(svgdOut.svgd_variance),
  mclmcMean: Array.from(svgdOut.mclmc_mean),
  mclmcVariance: Array.from(svgdOut.mclmc_variance),
  mclmcParticles: Array.from(svgdOut.mclmc_particles),
  mclmcParticleCount: svgdOut.mclmc_particle_count,
  w2Distance: svgdOut.w2_distance,
  w2BootstrapSe: svgdOut.w2_bootstrap_se,
  bandwidth: svgdOut.bandwidth,
  stepSize: svgdOut.step_size,
  finalLogpMean: svgdOut.final_logp_mean,
};

fs.writeFileSync(
  `${data}/svgd-replay.json`,
  JSON.stringify({
    schema_version: 1,
    source:
      'Rust bgo-wasm run_sampler and run_svgd_comparison on web/static/data/m0-report-si.json',
    case_id: m0.case_id,
    seed: 0x53574152,
    particles: 192,
    iterations: 240,
    traceFrames: 48,
    bandwidth: 0.5,
    stepSize: 0.08,
    result: svgd,
    mclmc: mclmcResult,
  }),
);

console.log('precompute-fallbacks: wrote m0-precomputed.json and svgd-replay.json');
