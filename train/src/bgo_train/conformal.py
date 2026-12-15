"""Offline conformal-coverage report for the local synthetic M0 flow.

The committed artifact ``web/static/data/conformal-coverage.json`` holds the
per-run calibration and evaluation data for two wrappers:

- **Split conformal on predicted V**: predict the last sweep voltage by a
  straight-line fit to the first 30 points, then wrap the prediction as
  ``prediction ± q`` with the finite-sample conformal quantile of absolute
  calibration residuals.
- **Conformalised quantile regression on NPE credible regions**: the base
  interval is the central 90% interval of 60 posterior draws of ``E_g`` from
  the committed conditional affine flow; the radius is the conformal quantile
  of ``max(lower - y, y - upper)``.

Every run is a fresh synthetic draw from the local M0 prior box
(``E_g ∈ [0.90, 1.10] eV``, ``ln B ∈ [4.5, 6.5]``) with the committed
``m0-report-si.toml`` design and likelihood noise. The split is one seeded
permutation: calibration runs are never reused for evaluation. Both wrappers
give marginal coverage only under exchangeability; that assumption is stated
on the page and no claim is made for a shifted design.

Regenerate with ``uv run python -m bgo_train.conformal --write`` and verify
with ``--check``. No measured data is used (ADR 0006).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CASE_CONFIG = ROOT / "train" / "configs" / "m0-report-si.toml"
MANIFEST_JSON = ROOT / "web" / "static" / "weights" / "m0-flow.json"
WEIGHTS_BIN = ROOT / "web" / "static" / "weights" / "m0-flow.bin"
COVERAGE_JSON = ROOT / "web" / "static" / "data" / "conformal-coverage.json"

SEED = 20261215
SPLIT_SEED = 20261216
CALIBRATION_RUNS = 5_000
EVALUATION_RUNS = 15_000
POSTERIOR_SAMPLES = 60
NOMINAL_LEVELS = (0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.99)
PREDICTION_POINTS = 30
TOLERANCE = 0.02
PRIOR_CENTER = (1.002, 5.504239846)
PRIOR_SCALE = (0.02, 0.2)
PRIOR_LOW = (0.90, 4.5)
PRIOR_HIGH = (1.10, 6.5)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_affine_flow() -> tuple[dict[str, Any], list[dict[str, np.ndarray]]]:
    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    if manifest.get("flow_kind") != "affine":
        raise SystemExit("conformal report needs the committed affine M0 flow")
    flat = np.frombuffer(WEIGHTS_BIN.read_bytes(), dtype="<f8")
    if flat.size != manifest["weight_count"]:
        raise SystemExit("weight count does not match the manifest")
    hidden = int(manifest["hidden_dim"])
    in_dim = int(manifest["condition_dim"]) + 1
    out_dim = 2
    offset = 0
    layers: list[dict[str, np.ndarray]] = []
    for _ in range(int(manifest["layers"])):

        def take(count: int) -> np.ndarray:
            nonlocal offset
            piece = flat[offset : offset + count]
            offset += count
            return piece

        layers.append(
            {
                "w1": take(in_dim * hidden).reshape(in_dim, hidden),
                "b1": take(hidden),
                "w2": take(hidden * hidden).reshape(hidden, hidden),
                "b2": take(hidden),
                "w3": take(hidden * out_dim).reshape(hidden, out_dim),
                "b3": take(out_dim),
            }
        )
    if offset != flat.size:
        raise SystemExit("weight layout did not consume the blob")
    return manifest, layers


def _silu(value: np.ndarray) -> np.ndarray:
    return value / (1.0 + np.exp(-value))


def _flow_samples(
    manifest: dict[str, Any], layers: list[dict[str, np.ndarray]], condition: np.ndarray
) -> np.ndarray:
    """Draw posterior ``E_g`` samples, one row per run, from the committed flow.

    ``condition`` is the raw five-summary array. The result is in eV.
    """
    mean = np.asarray(manifest["condition_mean"], dtype=np.float64)
    scale = np.asarray(manifest["condition_scale"], dtype=np.float64)
    standardised = (condition - mean) / scale
    rng = np.random.default_rng(SEED + 3)
    z = rng.standard_normal((condition.shape[0], POSTERIOR_SAMPLES, 2))
    x = z.copy()
    for index in range(len(layers) - 1, -1, -1):
        layer = layers[index]
        transformed = index % 2
        context = 1 - transformed
        context_values = x[:, :, context : context + 1]
        repeated = np.repeat(standardised[:, None, :], POSTERIOR_SAMPLES, axis=1)
        inputs = np.concatenate([context_values, repeated], axis=2)
        hidden = _silu(inputs @ layer["w1"] + layer["b1"])
        hidden = _silu(hidden @ layer["w2"] + layer["b2"])
        raw = hidden @ layer["w3"] + layer["b3"]
        log_scale = np.clip(raw[:, :, 0], -6.0, 6.0)
        x[:, :, transformed] = (x[:, :, transformed] - raw[:, :, 1]) * np.exp(-log_scale)
    centre = float(manifest["parameter_center"][0])
    parameter_scale = float(manifest["parameter_scale"][0])
    return centre + parameter_scale * x[:, :, 0]


def _summaries(voltage: np.ndarray) -> np.ndarray:
    """Five design-aware summaries, matching ``web/src/lib/infer/npe.ts``."""
    count = voltage.shape[1]
    coordinate = np.linspace(-1.0, 1.0, count)
    design = np.stack(
        [np.ones_like(coordinate), coordinate, coordinate * coordinate], axis=1
    )
    coefficients, _, _, _ = np.linalg.lstsq(design, voltage.T, rcond=None)
    fitted = (design @ coefficients).T
    residual = voltage - fitted
    return np.stack(
        [
            voltage.mean(axis=1),
            coefficients[1],
            coefficients[2],
            np.sqrt((residual**2).mean(axis=1)),
            voltage[:, -1] - voltage[:, 0],
        ],
        axis=1,
    )


def _simulate() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(SEED)
    total = CALIBRATION_RUNS + EVALUATION_RUNS
    centre = np.asarray(PRIOR_CENTER, dtype=np.float64)
    scale = np.asarray(PRIOR_SCALE, dtype=np.float64)
    low = np.asarray(PRIOR_LOW, dtype=np.float64)
    high = np.asarray(PRIOR_HIGH, dtype=np.float64)
    eg = np.clip(rng.normal(centre[0], scale[0], total), low[0], high[0])
    ln_b = np.clip(rng.normal(centre[1], scale[1], total), low[1], high[1])
    temperature = np.linspace(293.15, 383.15, 41)
    current = 3.0e-4
    vt = 1.380649e-23 * temperature / 1.602176634e-19
    ln_is = ln_b[:, None] - eg[:, None] / vt[None, :]
    noiseless = vt[None, :] * np.logaddexp(0.0, math.log(current) - ln_is)
    sigma = math.sqrt(0.00012**2 + 0.000125**2 / 12.0)
    observed = noiseless + rng.normal(0.0, sigma, noiseless.shape)

    # Split-conformal point predictor: straight line on the first 30 points,
    # evaluated at the last (held-out) temperature.
    fit_x = temperature[:PREDICTION_POINTS]
    slope, intercept = np.polyfit(fit_x, observed[:, :PREDICTION_POINTS].T, 1)
    predicted = slope * temperature[-1] + intercept
    residual_abs = np.abs(observed[:, -1] - predicted)

    manifest, layers = _load_affine_flow()
    eg_samples = _flow_samples(manifest, layers, _summaries(observed))
    eg_lower = np.quantile(eg_samples, 0.05, axis=1)
    eg_upper = np.quantile(eg_samples, 0.95, axis=1)

    permutation = np.random.default_rng(SPLIT_SEED).permutation(total)
    calibration = permutation[:CALIBRATION_RUNS]
    evaluation = permutation[CALIBRATION_RUNS:]
    return {
        "weights_sha256": _sha256(WEIGHTS_BIN),
        "calibration_v_abs": residual_abs[calibration],
        "calibration_eg_truth": eg[calibration],
        "calibration_eg_q05": eg_lower[calibration],
        "calibration_eg_q95": eg_upper[calibration],
        "evaluation_v_abs": residual_abs[evaluation],
        "evaluation_eg_truth": eg[evaluation],
        "evaluation_eg_q05": eg_lower[evaluation],
        "evaluation_eg_q95": eg_upper[evaluation],
    }


def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    ordered = np.sort(np.asarray(scores, dtype=np.float64))
    rank = math.ceil((ordered.size + 1) * (1.0 - alpha))
    if rank > ordered.size:
        return math.inf
    return float(ordered[rank - 1])


def _report(data: dict[str, Any]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    max_deviation = 0.0
    for nominal in NOMINAL_LEVELS:
        alpha = 1.0 - nominal
        half_width = _conformal_quantile(data["calibration_v_abs"], alpha)
        covered_v = float((data["evaluation_v_abs"] <= half_width).mean())
        calibration_scores = np.maximum(
            data["calibration_eg_q05"] - data["calibration_eg_truth"],
            data["calibration_eg_truth"] - data["calibration_eg_q95"],
        )
        radius = _conformal_quantile(calibration_scores, alpha)
        evaluation_scores = np.maximum(
            data["evaluation_eg_q05"] - data["evaluation_eg_truth"],
            data["evaluation_eg_truth"] - data["evaluation_eg_q95"],
        )
        covered_eg = float((evaluation_scores <= radius).mean())
        mean_width_eg = float(
            np.mean(data["evaluation_eg_q95"] - data["evaluation_eg_q05"]) + 2.0 * radius
        )
        deviation_v = abs(covered_v - nominal)
        deviation_eg = abs(covered_eg - nominal)
        max_deviation = max(max_deviation, deviation_v, deviation_eg)
        rows.append(
            {
                "nominal": nominal,
                "split_conformal_v": {
                    "coverage": covered_v,
                    "half_width_v": half_width,
                    "deviation": deviation_v,
                },
                "cqr_eg": {
                    "coverage": covered_eg,
                    "radius_ev": radius,
                    "mean_width_ev": mean_width_eg,
                    "deviation": deviation_eg,
                },
            }
        )
    return {
        "schema_version": 1,
        "synthetic": True,
        "model": "M0",
        "prior_scope": "local report-anchored M0",
        "note": (
            "Synthetic local M0 runs only. Coverage is marginal and assumes the "
            "calibration and evaluation runs are exchangeable; no guarantee is "
            "claimed for a shifted design, prior or model. The original "
            "measurements do not exist (ADR 0006)."
        ),
        "exchangeability": (
            "The runs are exchangeable: calibration and evaluation runs are "
            "drawn from the same local M0 prior and the same 41-point design. "
            "Under a shifted design this coverage guarantee does not hold."
        ),
        "predictor": (
            "Predicted V at the last sweep point (383.15 K) from a straight-line "
            "fit to the first 30 points; the base E_g interval is the central 90% "
            "interval of 60 frozen-flow draws."
        ),
        "tested": [f"{PREDICTION_POINTS}-point linear predictor", "conformalised quantile regression"],
        "weights_sha256": data["weights_sha256"],
        "seed": SEED,
        "split_seed": SPLIT_SEED,
        "calibration_fraction": CALIBRATION_RUNS / (CALIBRATION_RUNS + EVALUATION_RUNS),
        "calibration_runs": CALIBRATION_RUNS,
        "evaluation_runs": EVALUATION_RUNS,
        "posterior_samples": POSTERIOR_SAMPLES,
        "base_interval": 0.90,
        "nominal_levels": list(NOMINAL_LEVELS),
        "tolerance": TOLERANCE,
        "max_deviation": max_deviation,
        "pass": max_deviation <= TOLERANCE,
        "rows": rows,
        "calibration": {
            "v_abs_residual": data["calibration_v_abs"].tolist(),
            "eg_truth": data["calibration_eg_truth"].tolist(),
            "eg_q05": data["calibration_eg_q05"].tolist(),
            "eg_q95": data["calibration_eg_q95"].tolist(),
        },
        "evaluation": {
            "v_abs_residual": data["evaluation_v_abs"].tolist(),
            "eg_truth": data["evaluation_eg_truth"].tolist(),
            "eg_q05": data["evaluation_eg_q05"].tolist(),
            "eg_q95": data["evaluation_eg_q95"].tolist(),
        },
    }


def write() -> None:
    data = _simulate()
    report = _report(data)
    COVERAGE_JSON.parent.mkdir(parents=True, exist_ok=True)
    COVERAGE_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"wrote {COVERAGE_JSON}: max deviation {report['max_deviation']:.4f}, "
        f"pass {report['pass']}"
    )
    for row in report["rows"]:
        print(
            f"  nominal {row['nominal']:.2f}: V {row['split_conformal_v']['coverage']:.4f}, "
            f"E_g {row['cqr_eg']['coverage']:.4f}"
        )


def check() -> None:
    if not COVERAGE_JSON.is_file():
        raise SystemExit(f"missing conformal coverage artifact: {COVERAGE_JSON}")
    report = json.loads(COVERAGE_JSON.read_text(encoding="utf-8"))
    if report.get("schema_version") != 1 or report.get("synthetic") is not True:
        raise SystemExit("conformal coverage artifact must be schema 1 and synthetic")
    if report.get("weights_sha256") != _sha256(WEIGHTS_BIN):
        raise SystemExit("conformal coverage does not match the committed flow weights")
    if report.get("calibration_runs") != CALIBRATION_RUNS:
        raise SystemExit("conformal coverage calibration count differs")
    if report.get("evaluation_runs") != EVALUATION_RUNS:
        raise SystemExit("conformal coverage evaluation count differs")
    data = {
        "weights_sha256": report["weights_sha256"],
        "calibration_v_abs": np.asarray(report["calibration"]["v_abs_residual"]),
        "calibration_eg_truth": np.asarray(report["calibration"]["eg_truth"]),
        "calibration_eg_q05": np.asarray(report["calibration"]["eg_q05"]),
        "calibration_eg_q95": np.asarray(report["calibration"]["eg_q95"]),
        "evaluation_v_abs": np.asarray(report["evaluation"]["v_abs_residual"]),
        "evaluation_eg_truth": np.asarray(report["evaluation"]["eg_truth"]),
        "evaluation_eg_q05": np.asarray(report["evaluation"]["eg_q05"]),
        "evaluation_eg_q95": np.asarray(report["evaluation"]["eg_q95"]),
    }
    expected = _report(data)
    if not report.get("pass") or expected["max_deviation"] > TOLERANCE:
        raise SystemExit(
            f"conformal coverage fails the 2 point tolerance: {expected['max_deviation']:.4f}"
        )
    for stored, fresh in zip(report["rows"], expected["rows"]):
        if stored["nominal"] != fresh["nominal"]:
            raise SystemExit("conformal coverage nominal levels are out of order")
        for wrapper in ("split_conformal_v", "cqr_eg"):
            if abs(stored[wrapper]["coverage"] - fresh[wrapper]["coverage"]) > 1e-12:
                raise SystemExit(f"stored {wrapper} coverage does not match its runs")
    print(
        f"conformal coverage consistent: max deviation {expected['max_deviation']:.4f} "
        f"across {len(expected['rows'])} nominal levels"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate the artifact")
    parser.add_argument("--check", action="store_true", help="verify the committed artifact")
    args = parser.parse_args()
    if args.write == args.check:
        parser.error("choose exactly one of --write or --check")
    if args.write:
        write()
    check()


if __name__ == "__main__":
    main()
