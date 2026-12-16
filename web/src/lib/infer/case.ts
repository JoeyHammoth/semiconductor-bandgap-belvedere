export interface InferNoise {
  adc_lsb_v: number;
  likelihood_sigma_v: number;
  voltage_sigma_v: number;
}

export interface InferAnchor {
  kind: string;
  label: string;
  note: string;
  source: string;
  value_ev: number;
}

export interface InferObservations {
  current_a: number;
  noise: InferNoise;
  synthetic: boolean;
  temperature_k: number[];
  voltage_v: number[];
}

export interface InferCase {
  schema_version: number;
  case_id: string;
  model: string;
  synthetic: boolean;
  description: string;
  anchor: InferAnchor;
  config_sha256: string;
  reference_sha256: string;
  seed: number;
  source_reference: string;
  noise: InferNoise;
  observations: InferObservations;
}

export interface ProductionSampler {
  chains: number;
  warmup: number;
  draws: number;
  seed: number;
  /** Shared base seed for the covariance pilot. */
  pilotSeed: number;
  targetAccept: number;
  initialStep: number;
  meanTrajectorySteps: number;
  energyErrorLimit: number;
}

/** The production defaults used by the native reference tests. */
export const PRODUCTION_SAMPLER: ProductionSampler = {
  chains: 4,
  warmup: 5_000,
  draws: 4_000,
  seed: 0x6d63_6c6d,
  pilotSeed: 0x6d63_6c6d,
  targetAccept: 0.995,
  initialStep: 0.4,
  meanTrajectorySteps: 16,
  energyErrorLimit: 0.1,
};

import type { PredictiveResult, SamplerResult, SvgdComparisonResult } from '../engine/protocol';

export { wasmBase } from '../engine/base';

async function readArtifact(name: string) {
  const response = await fetch(`../data/${name}`);
  let raw: Record<string, unknown> | null = null;
  if (response.ok) {
    raw = JSON.parse(await response.text(), (_, value) =>
      Array.isArray(value) && typeof value[0] === 'number' ? Float64Array.from(value) : value,
    ) as Record<string, unknown>;
  }
  if (!raw || raw.schema_version !== 1 || raw.case_id !== 'm0-report-si') {
    throw new Error('bad artifact');
  }
  return raw;
}

export async function loadPrecomputedM0() {
  const raw = await readArtifact('m0-precomputed.json');
  return {
    result: raw.result as SamplerResult,
    predictive: raw.predictive as PredictiveResult,
  };
}

export async function loadSvgdReplay() {
  const raw = await readArtifact('svgd-replay.json');
  return {
    result: raw.result as SvgdComparisonResult,
    mclmc: raw.mclmc as SamplerResult,
  };
}

export async function loadInferCase(): Promise<InferCase> {
  const url = new URL('../data/m0-report-si.json', window.location.href);
  const response = await fetch(url);
  if (!response.ok) throw new Error(`synthetic case fetch failed: ${response.status}`);
  const value = (await response.json()) as InferCase;
  if (
    value.schema_version !== 1 ||
    value.model !== 'M0' ||
    value.synthetic !== true ||
    value.observations.synthetic !== true ||
    value.observations.temperature_k.length !== value.observations.voltage_v.length ||
    value.observations.temperature_k.length < 2
  ) {
    throw new Error('synthetic case failed validation');
  }
  return value;
}
