"""Validate the Kalman marginal likelihood against a full latent-state HMC run.

The shipped S6 thermal twin reports the Kalman prediction-error log-likelihood
for the configured three-state chain. That number is the normalising constant
of the observations given the latent trajectory, so an independent estimate can
be obtained by sampling the *joint* latent model and integrating over the
inverse temperature with HMC:

    log Z = integral_0^1 E_{p_beta}[log p(y | x)] d beta,
    p_beta(x) proportional to p(x) p(y | x)^beta.

The integral is evaluated with Gauss-Legendre nodes. At beta = 1 the same
samples also give the marginal posterior of the junction, which is compared
with the RTS smoother.

Everything here is synthetic and offline: the browser site never runs HMC, and
the committed artifact is the evidence the validation table cites.

Run from ``train/``::

    uv run python -m bgo_train.thermal --write
    uv run python -m bgo_train.thermal --check
    uv run python -m bgo_train.thermal --fresh-check

``--fresh-check`` re-runs the HMC side and compares it with the committed
artifact without writing anything; the scheduled workflow uses it to catch
drift in the sampler or its dependencies.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpy.polynomial.legendre import leggauss
from numpyro.infer import MCMC, NUTS

jax.config.update("jax_enable_x64", True)

TRAIN_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACT = TRAIN_ROOT / "tests" / "references" / "thermal_kalman_hmc.json"
PROCESS_VARIANCE = 1.0e-4
INITIAL_VARIANCE = 1.0e-4
FRESH_EVIDENCE_NATS = 0.15
FRESH_POSTERIOR_K = 0.05

TOLERANCE_NATS = 0.5


@dataclass(frozen=True)
class ThermalConfig:
    ambient_k: float = 293.15
    initial_k: float = 293.15
    heater_k: float = 25.0
    duration_s: float = 1800.0
    sample_s: float = 10.0
    tau_plate_s: float = 420.0
    tau_junction_s: float = 75.0
    tau_sensor_s: float = 25.0
    sensor_noise_k: float = 0.04
    seed: int = 0x5EED_7E11

    @property
    def points(self) -> int:
        return round(self.duration_s / self.sample_s) + 1

    @property
    def measurement_variance(self) -> float:
        return max(self.sensor_noise_k, 1.0e-3) ** 2


# The three heater-on intervals of the synthetic identification schedule.
PULSES: tuple[tuple[float, float], ...] = ((60.0, 150.0), (300.0, 600.0), (780.0, 1500.0))


def heater_target_k(config: ThermalConfig, time_s: float) -> float:
    return config.heater_k if any(start <= time_s < stop for start, stop in PULSES) else 0.0


def transition(config: ThermalConfig) -> np.ndarray:
    """Lower-triangular transition: the junction sees the updated plate."""
    dt = config.sample_s
    plate = 1.0 - math.exp(-dt / config.tau_plate_s)
    junction = 1.0 - math.exp(-dt / config.tau_junction_s)
    sensor = 1.0 - math.exp(-dt / config.tau_sensor_s)
    return np.array(
        [
            [1.0 - plate, 0.0, 0.0],
            [junction * (1.0 - plate), 1.0 - junction, 0.0],
            [sensor * junction * (1.0 - plate), sensor * (1.0 - junction), 1.0 - sensor],
        ]
    )


def controls(config: ThermalConfig) -> np.ndarray:
    """Heater contribution to each state at every step."""
    dt = config.sample_s
    plate = 1.0 - math.exp(-dt / config.tau_plate_s)
    junction = 1.0 - math.exp(-dt / config.tau_junction_s)
    sensor = 1.0 - math.exp(-dt / config.tau_sensor_s)
    matrix = np.zeros((config.points, 3))
    for index in range(config.points):
        target = config.ambient_k + heater_target_k(config, index * dt)
        plate_input = plate * target
        matrix[index] = [
            0.0 if index == 0 else plate_input,
            0.0 if index == 0 else junction * plate_input,
            0.0 if index == 0 else sensor * junction * plate_input,
        ]
    return matrix


def simulate(config: ThermalConfig) -> dict[str, Any]:
    """Synthetic sensor trace; the same chain the Rust twin runs."""
    rng = np.random.default_rng(config.seed)
    dt = config.sample_s
    plate_alpha = 1.0 - math.exp(-dt / config.tau_plate_s)
    junction_alpha = 1.0 - math.exp(-dt / config.tau_junction_s)
    sensor_alpha = 1.0 - math.exp(-dt / config.tau_sensor_s)
    time_s = np.arange(config.points) * dt
    target = np.array([config.ambient_k + heater_target_k(config, value) for value in time_s])
    plate = junction = sensor = config.initial_k
    plate_trace = np.empty(config.points)
    junction_trace = np.empty(config.points)
    sensor_trace = np.empty(config.points)
    observed = np.empty(config.points)
    for index in range(config.points):
        if index > 0:
            plate += (target[index] - plate) * plate_alpha
            junction += (plate - junction) * junction_alpha
            sensor += (junction - sensor) * sensor_alpha
        plate_trace[index] = plate
        junction_trace[index] = junction
        sensor_trace[index] = sensor
        observed[index] = sensor + config.sensor_noise_k * rng.normal()
    return {
        "time_s": time_s,
        "plate_k": plate_trace,
        "junction_k": junction_trace,
        "sensor_k": sensor_trace,
        "observed_k": observed,
    }


def kalman(
    config: ThermalConfig, observed: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Kalman prediction-error log-likelihood plus the RTS junction posterior."""
    matrix = transition(config)
    control = controls(config)
    mean = np.array([config.initial_k] * 3)
    covariance = INITIAL_VARIANCE * np.eye(3)
    count = len(observed)
    filtered: list[np.ndarray] = []
    filtered_covariance: list[np.ndarray] = []
    predicted: list[np.ndarray] = []
    predicted_covariance: list[np.ndarray] = []
    log_likelihood = 0.0

    for index in range(count):
        if index > 0:
            mean = matrix @ mean + control[index]
            covariance = matrix @ covariance @ matrix.T + PROCESS_VARIANCE * np.eye(3)
        predicted.append(mean.copy())
        predicted_covariance.append(covariance.copy())

        variance = covariance[2, 2] + config.measurement_variance
        gain = covariance[:, 2] / variance
        innovation = float(observed[index]) - mean[2]
        log_likelihood += -0.5 * (
            math.log(2.0 * math.pi * variance) + innovation * innovation / variance
        )
        mean = mean + gain * innovation
        covariance = covariance - np.outer(gain, covariance[2, :])
        covariance = 0.5 * (covariance + covariance.T)
        filtered.append(mean.copy())
        filtered_covariance.append(covariance.copy())

    smoothed = [value.copy() for value in filtered]
    smoothed_covariance = [value.copy() for value in filtered_covariance]
    for index in range(count - 2, -1, -1):
        gain = (
            filtered_covariance[index]
            @ matrix.T
            @ np.linalg.inv(predicted_covariance[index + 1])
        )
        smoothed[index] = filtered[index] + gain @ (smoothed[index + 1] - predicted[index + 1])
        smoothed_covariance[index] = filtered_covariance[index] + gain @ (
            smoothed_covariance[index + 1] - predicted_covariance[index + 1]
        ) @ gain.T
        smoothed_covariance[index] = 0.5 * (smoothed_covariance[index] + smoothed_covariance[index].T)

    junction_mean = np.array([value[1] for value in smoothed])
    junction_sd = np.sqrt(np.maximum(np.array([value[1, 1] for value in smoothed_covariance]), 0.0))
    return log_likelihood, junction_mean, junction_sd


def _latent_paths(config: ThermalConfig, z: jax.Array) -> jax.Array:
    """Map standard-normal shocks to the latent trajectory (linear, so exact)."""
    matrix = jnp.asarray(transition(config))
    control = jnp.asarray(controls(config))
    scale = math.sqrt(PROCESS_VARIANCE)

    def step(state: jax.Array, inputs: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        shock, offset = inputs
        value = matrix @ state + offset + scale * shock
        return value, value

    first = jnp.asarray([config.initial_k] * 3) + math.sqrt(INITIAL_VARIANCE) * z[0]
    _, rest = jax.lax.scan(step, first, (z[1:], control[1:]))
    return jnp.concatenate([first[None, :], rest], axis=0)


def _log_likelihood(config: ThermalConfig, observed: jax.Array, z: jax.Array) -> jax.Array:
    paths = _latent_paths(config, z)
    residual = observed - paths[:, 2]
    variance = config.measurement_variance
    return -0.5 * jnp.sum(jnp.log(2.0 * math.pi * variance) + residual * residual / variance)


def _hmc(
    config: ThermalConfig,
    observed: np.ndarray,
    *,
    nodes: int,
    chains: int,
    warmup: int,
    draws: int,
) -> dict[str, Any]:
    points = config.points
    observed_jax = jnp.asarray(observed)

    def model(beta: float) -> None:
        z = numpyro.sample("z", dist.Normal(0.0, 1.0).expand([points, 3]).to_event(2))
        numpyro.factor("likelihood", beta * _log_likelihood(config, observed_jax, z))

    legendre, weights = leggauss(nodes)
    betas = 0.5 * (legendre + 1.0)
    quadrature = 0.5 * weights
    evidence = 0.0
    terms: list[dict[str, float]] = []

    for beta, weight in zip(betas, quadrature):
        kernel = NUTS(model, target_accept_prob=0.8)
        mcmc = MCMC(
            kernel,
            num_warmup=warmup,
            num_samples=draws,
            num_chains=chains,
            progress_bar=False,
        )
        mcmc.run(jax.random.PRNGKey(config.seed), beta=float(beta))
        chain_samples = mcmc.get_samples()["z"]
        likelihood = jax.vmap(lambda value: _log_likelihood(config, observed_jax, value))(
            chain_samples
        )
        likelihood = np.asarray(likelihood)
        mean = float(likelihood.mean())
        standard_error = float(likelihood.std(ddof=1) / math.sqrt(likelihood.size))
        contribution = float(weight) * mean
        evidence += contribution
        terms.append(
            {
                "beta": float(beta),
                "weight": float(weight),
                "mean_log_likelihood": mean,
                "standard_error": standard_error,
                "contribution": contribution,
            }
        )
    # The Gauss-Legendre nodes do not include 1, so the posterior comparison
    # gets its own draw from the joint posterior at beta = 1.
    posterior = MCMC(
        NUTS(model, target_accept_prob=0.8),
        num_warmup=warmup,
        num_samples=draws,
        num_chains=chains,
        progress_bar=False,
    )
    posterior.run(jax.random.PRNGKey(config.seed), beta=1.0)
    samples = posterior.get_samples()["z"]
    paths = jax.vmap(lambda value: _latent_paths(config, value))(samples)
    paths = np.asarray(paths)
    junction_mean = paths[:, :, 1].mean(axis=0)
    junction_sd = paths[:, :, 1].std(axis=0, ddof=1)
    return {
        "log_evidence": evidence,
        "terms": terms,
        "junction_mean_k": junction_mean,
        "junction_sd_k": junction_sd,
        "draws": draws,
        "warmup": warmup,
        "chains": chains,
        "nodes": nodes,
    }


def build_artifact(
    config: ThermalConfig,
    *,
    nodes: int,
    chains: int,
    warmup: int,
    draws: int,
) -> dict[str, Any]:
    started = time.time()
    run = simulate(config)
    observed = run["observed_k"]
    kalman_log_likelihood, rts_mean, rts_sd = kalman(config, observed)
    hmc = _hmc(
        config,
        observed,
        nodes=nodes,
        chains=chains,
        warmup=warmup,
        draws=draws,
    )
    difference = hmc["log_evidence"] - kalman_log_likelihood
    max_mean_diff = float(np.max(np.abs(hmc["junction_mean_k"] - rts_mean)))
    max_sd_diff = float(np.max(np.abs(hmc["junction_sd_k"] - rts_sd)))
    return {
        "schema_version": 1,
        "synthetic": True,
        "note": (
            "Synthetic only (ADR 0006). The Kalman prediction-error log-likelihood is compared "
            "with thermodynamic integration over the full latent-state model using NUTS at "
            "Gauss-Legendre inverse temperatures."
        ),
        "config": asdict(config),
        "pulses_s": [list(pulse) for pulse in PULSES],
        "trace_sha256": hashlib.sha256(np.ascontiguousarray(observed, dtype=np.float64).tobytes()).hexdigest(),
        "observations_k": [float(value) for value in observed],
        "kalman_log_likelihood": kalman_log_likelihood,
        "hmc": {
            "log_evidence": hmc["log_evidence"],
            "terms": hmc["terms"],
            "draws": hmc["draws"],
            "warmup": hmc["warmup"],
            "chains": hmc["chains"],
            "nodes": hmc["nodes"],
            "max_abs_posterior_mean_difference_k": max_mean_diff,
            "max_abs_posterior_sd_difference_k": max_sd_diff,
        },
        "difference_nats": difference,
        "tolerance_nats": TOLERANCE_NATS,
        "runtime_s": time.time() - started,
        "generated_by": "cd train && uv run python -m bgo_train.thermal --write",
    }


def check_artifact(path: Path) -> int:
    artifact = json.loads(path.read_text())
    config = ThermalConfig(**artifact["config"])
    observed = np.asarray(artifact["observations_k"], dtype=np.float64)
    expected_hash = hashlib.sha256(np.ascontiguousarray(observed).tobytes()).hexdigest()
    if expected_hash != artifact["trace_sha256"]:
        print("thermal: the committed observations do not match their hash")
        return 1
    log_likelihood, _, _ = kalman(config, observed)
    stored = artifact["kalman_log_likelihood"]
    if abs(log_likelihood - stored) > 1.0e-9:
        print(f"thermal: Kalman likelihood moved: {log_likelihood} vs stored {stored}")
        return 1
    difference = artifact["hmc"]["log_evidence"] - stored
    print(
        "thermal: Kalman {:.4f}, HMC {:.4f}, difference {:+.4f} nats (tolerance {}), "
        "posterior max mean diff {:.4f} K, max sd diff {:.4f} K".format(
            stored,
            artifact["hmc"]["log_evidence"],
            difference,
            artifact["tolerance_nats"],
            artifact["hmc"]["max_abs_posterior_mean_difference_k"],
            artifact["hmc"]["max_abs_posterior_sd_difference_k"],
        )
    )
    return 0 if abs(difference) <= artifact["tolerance_nats"] else 1


def compare_fresh(committed: dict[str, Any], fresh: dict[str, Any]) -> list[str]:
    """Problems with a fresh HMC run against the committed artifact."""
    problems: list[str] = []
    for key in ("config", "pulses_s", "trace_sha256"):
        if committed.get(key) != fresh.get(key):
            problems.append(f"{key} differs from the committed artifact")
    kalman_drift = abs(committed["kalman_log_likelihood"] - fresh["kalman_log_likelihood"])
    if kalman_drift > 1.0e-9:
        problems.append(f"Kalman likelihood moved by {kalman_drift:.3e}")
    evidence_drift = abs(committed["hmc"]["log_evidence"] - fresh["hmc"]["log_evidence"])
    if evidence_drift > FRESH_EVIDENCE_NATS:
        problems.append(
            f"HMC log evidence moved by {evidence_drift:.4f} nats "
            f"(allowed {FRESH_EVIDENCE_NATS})"
        )
    mean_drift = abs(
        committed["hmc"]["max_abs_posterior_mean_difference_k"]
        - fresh["hmc"]["max_abs_posterior_mean_difference_k"]
    )
    if mean_drift > FRESH_POSTERIOR_K:
        problems.append(f"posterior mean difference moved by {mean_drift:.4f} K")
    sd_drift = abs(
        committed["hmc"]["max_abs_posterior_sd_difference_k"]
        - fresh["hmc"]["max_abs_posterior_sd_difference_k"]
    )
    if sd_drift > FRESH_POSTERIOR_K:
        problems.append(f"posterior sd difference moved by {sd_drift:.4f} K")
    if abs(fresh["difference_nats"]) > fresh["tolerance_nats"]:
        problems.append(
            f"fresh Kalman/HMC difference {fresh['difference_nats']:+.4f} nats "
            f"is outside {fresh['tolerance_nats']}"
        )
    return problems


def fresh_check(
    path: Path,
    *,
    nodes: int,
    chains: int,
    warmup: int,
    draws: int,
) -> int:
    committed = json.loads(path.read_text())
    fresh = build_artifact(
        ThermalConfig(),
        nodes=nodes,
        chains=chains,
        warmup=warmup,
        draws=draws,
    )
    print(
        "thermal: fresh HMC {:.4f} vs committed {:.4f} nats, "
        "fresh difference {:+.4f} nats".format(
            fresh["hmc"]["log_evidence"],
            committed["hmc"]["log_evidence"],
            fresh["difference_nats"],
        )
    )
    problems = compare_fresh(committed, fresh)
    for problem in problems:
        print(f"thermal: {problem}")
    if problems:
        return 1
    print("thermal: fresh regeneration agrees with the committed artifact")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate the committed artifact")
    parser.add_argument("--check", action="store_true", help="verify the committed artifact")
    parser.add_argument(
        "--fresh-check",
        action="store_true",
        help="re-run HMC and compare it with the committed artifact",
    )
    parser.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--nodes", type=int, default=7)
    parser.add_argument("--chains", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=400)
    parser.add_argument("--draws", type=int, default=500)
    args = parser.parse_args()

    if args.check:
        return check_artifact(args.artifact)
    if args.fresh_check:
        return fresh_check(
            args.artifact,
            nodes=args.nodes,
            chains=args.chains,
            warmup=args.warmup,
            draws=args.draws,
        )
    if not args.write:
        parser.error("pass --write, --check or --fresh-check")

    artifact = build_artifact(
        ThermalConfig(),
        nodes=args.nodes,
        chains=args.chains,
        warmup=args.warmup,
        draws=args.draws,
    )
    difference = artifact["difference_nats"]
    print(
        f"thermal: Kalman {artifact['kalman_log_likelihood']:.4f}, "
        f"HMC {artifact['hmc']['log_evidence']:.4f}, difference {difference:+.4f} nats, "
        f"posterior max mean diff "
        f"{artifact['hmc']['max_abs_posterior_mean_difference_k']:.4f} K"
    )
    if abs(difference) > artifact["tolerance_nats"]:
        print("thermal: outside tolerance; artifact not written")
        return 1
    args.artifact.parent.mkdir(parents=True, exist_ok=True)
    args.artifact.write_text(json.dumps(artifact, indent=2) + "\n")
    print(f"thermal: wrote {args.artifact}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
