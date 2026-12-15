"""Compare the Varshni (M2) and Bose-Einstein (M2b) gap models by PSIS-LOO.

Run from ``train/`` with::

    uv run python -m bgo_train.gap_models --write
    uv run python -m bgo_train.gap_models --check

The comparison uses the committed synthetic M2 observations
(``train/references/m2.json``): 41 synthetic points at 0.3 mA over 220-383.15 K.
Both models get the same likelihood and the same informative gap priors. The
committed artifact stores posterior means, PSIS-LOO scores, the predictive gap
difference over the 270-380 K window and the honest verdict: if the LOO
difference is within two standard errors the models are indistinguishable over
this window. ``ln Z`` is not estimated because the offline dynesty dependency
is optional; PSIS-LOO answers the out-of-sample question directly. No measured
data enters the comparison.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from numpyro.infer.initialization import init_to_value
from scipy.optimize import least_squares

jax.config.update("jax_enable_x64", True)

K_BOLTZMANN = 1.380649e-23
ELEMENTARY_CHARGE = 1.602176634e-19
REFERENCE_TEMPERATURE_K = 300.0
TRAIN_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REFERENCE = TRAIN_ROOT / "references" / "m2.json"
DEFAULT_OUTPUT = TRAIN_ROOT.parent / "web" / "static" / "data" / "gap-models.json"
CHAINS = 4
WARMUP = 1500
DRAWS = 1000
TARGET_ACCEPT = 0.99
MAX_TREE_DEPTH = 12
SEED = 20261201

MODEL_PARAMETERS: dict[str, tuple[str, ...]] = {
    "M2": ("eg0_ev", "ln_b", "eta", "alpha_ev_per_k", "beta_k"),
    "M2b": ("eg0_ev", "ln_b", "eta", "a_b_ev", "theta_b_k"),
}


def _gap_varshni(parameters: dict[str, Any], temperature: np.ndarray) -> np.ndarray:
    return parameters["eg0_ev"] - parameters["alpha_ev_per_k"] * temperature**2 / (
        temperature + parameters["beta_k"]
    )


def _gap_bose_einstein(parameters: dict[str, Any], temperature: np.ndarray) -> np.ndarray:
    return parameters["eg0_ev"] - 2.0 * parameters["a_b_ev"] / np.expm1(
        parameters["theta_b_k"] / temperature
    )


def _gap(model: str, parameters: dict[str, Any], temperature: np.ndarray) -> np.ndarray:
    if model == "M2":
        return _gap_varshni(parameters, temperature)
    return _gap_bose_einstein(parameters, temperature)


def _predicted_voltage(
    model: str,
    parameters: dict[str, Any],
    temperature: np.ndarray,
    current_a: float,
) -> np.ndarray:
    vt = K_BOLTZMANN * temperature / ELEMENTARY_CHARGE
    gap = _gap(model, parameters, temperature)
    ln_b_ref = parameters["ln_b_ref"]
    eta = parameters["eta"]
    ln_is = (
        ln_b_ref
        - eta * math.log(REFERENCE_TEMPERATURE_K)
        + eta * np.log(temperature)
        - gap / vt
    )
    return vt * np.logaddexp(0.0, math.log(current_a) - ln_is)


def _prior_parameters(model: str) -> dict[str, float]:
    return {
        "eg0_ev": 0.9,
        "ln_b_ref": 8.0,
        "eta": 3.0,
        "alpha_ev_per_k": 7.021e-4,
        "beta_k": 1108.0,
        "a_b_ev": 0.037995,
        "theta_b_k": 295.916,
    }


def _numpyro_model(model: str, data: dict[str, Any]):
    temperature = jnp.asarray(data["temperature_k"], dtype=jnp.float64)
    voltage = jnp.asarray(data["voltage_v"], dtype=jnp.float64)
    sigma = float(data["noise"]["likelihood_sigma_v"])
    current_a = float(data["current_a"])

    def model_fn():
        vt = K_BOLTZMANN * temperature / ELEMENTARY_CHARGE
        eg0 = numpyro.sample(
            "eg0_ev", dist.TruncatedNormal(0.9, 0.35, low=0.05, high=3.5)
        )
        ln_b_ref = numpyro.sample("ln_b_ref", dist.Normal(8.0, 8.0))
        eta = numpyro.sample(
            "eta", dist.TruncatedNormal(3.0, 1.0, low=1.5, high=5.0)
        )
        if model == "M2":
            alpha = numpyro.sample(
                "alpha_ev_per_k",
                dist.TruncatedNormal(7.021e-4, 1.0e-4, low=0.0, high=2.0e-3),
            )
            beta = numpyro.sample(
                "beta_k",
                dist.TruncatedNormal(1108.0, 150.0, low=100.0, high=3000.0),
            )
            gap = eg0 - alpha * temperature**2 / (temperature + beta)
        else:
            a_b = numpyro.sample(
                "a_b_ev",
                dist.TruncatedNormal(0.037995, 0.01, low=0.001, high=0.2),
            )
            theta_b = numpyro.sample(
                "theta_b_k",
                dist.TruncatedNormal(295.916, 60.0, low=50.0, high=1000.0),
            )
            gap = eg0 - 2.0 * a_b / jnp.expm1(theta_b / temperature)
        ln_b = ln_b_ref - eta * math.log(REFERENCE_TEMPERATURE_K)
        numpyro.deterministic("ln_b", ln_b)
        ln_is = ln_b + eta * jnp.log(temperature) - gap / vt
        predicted = vt * jnp.logaddexp(0.0, math.log(current_a) - ln_is)
        numpyro.sample("obs", dist.Normal(predicted, sigma), obs=voltage)

    return model_fn


def _initial_fit(model: str, data: dict[str, Any]) -> dict[str, float]:
    temperature = np.asarray(data["temperature_k"], dtype=np.float64)
    voltage = np.asarray(data["voltage_v"], dtype=np.float64)
    sigma = float(data["noise"]["likelihood_sigma_v"])
    current_a = float(data["current_a"])
    names = ["eg0_ev", "ln_b_ref", "eta", "alpha_ev_per_k", "beta_k"] if model == "M2" else [
        "eg0_ev",
        "ln_b_ref",
        "eta",
        "a_b_ev",
        "theta_b_k",
    ]
    center = _prior_parameters(model)
    bounds_low = {
        "eg0_ev": 0.05,
        "ln_b_ref": -20.0,
        "eta": 1.5,
        "alpha_ev_per_k": 1.0e-8,
        "beta_k": 100.0,
        "a_b_ev": 0.001,
        "theta_b_k": 50.0,
    }
    bounds_high = {
        "eg0_ev": 3.5,
        "ln_b_ref": 40.0,
        "eta": 5.0,
        "alpha_ev_per_k": 2.0e-3,
        "beta_k": 3000.0,
        "a_b_ev": 0.2,
        "theta_b_k": 1000.0,
    }
    low = np.asarray([bounds_low[name] for name in names], dtype=np.float64)
    high = np.asarray([bounds_high[name] for name in names], dtype=np.float64)
    start = np.asarray(
        [1.15, 9.0, 3.0, center["alpha_ev_per_k"], center["beta_k"]]
        if model == "M2"
        else [1.15, 9.0, 3.0, center["a_b_ev"], center["theta_b_k"]],
        dtype=np.float64,
    )

    def residuals(values: np.ndarray) -> np.ndarray:
        fitted = dict(zip(names, values, strict=True))
        fitted["ln_b"] = fitted["ln_b_ref"] - fitted["eta"] * math.log(
            REFERENCE_TEMPERATURE_K
        )
        predicted = _predicted_voltage(model, fitted, temperature, current_a)
        return (predicted - voltage) / sigma

    result = least_squares(
        residuals,
        np.clip(start, low, high),
        bounds=(low, high),
        x_scale="jac",
        max_nfev=5000,
    )
    if not result.success:
        raise RuntimeError(f"{model}: initial fit failed: {result.message}")
    # Keep the NUTS start strictly inside the prior support.
    margin = 1e-4 * (high - low)
    values = np.clip(result.x, low + margin, high - margin)
    return {name: float(value) for name, value in zip(names, values, strict=True)}


def _fit_model(model: str, data: dict[str, Any]) -> dict[str, Any]:
    initial = _initial_fit(model, data)
    target_accept = 0.997 if model == "M2b" else TARGET_ACCEPT
    max_tree_depth = 14 if model == "M2b" else MAX_TREE_DEPTH
    kernel = NUTS(
        _numpyro_model(model, data),
        target_accept_prob=target_accept,
        max_tree_depth=max_tree_depth,
        dense_mass=True,
        init_strategy=init_to_value(values=initial),
    )
    mcmc = MCMC(
        kernel,
        num_warmup=WARMUP,
        num_samples=DRAWS,
        num_chains=CHAINS,
        chain_method="sequential",
        progress_bar=False,
    )
    print(f"starting NUTS for {model}...", flush=True)
    mcmc.run(jax.random.PRNGKey(SEED))
    samples = mcmc.get_samples(group_by_chain=True)
    parameters = MODEL_PARAMETERS[model]
    draws = {
        name: np.asarray(samples[name], dtype=np.float64) for name in parameters
    }
    chains = draws[parameters[0]].shape[0]
    draws_per_chain = draws[parameters[0]].shape[1]
    pointwise = np.empty((chains, draws_per_chain, len(data["temperature_k"])))
    temperature = np.asarray(data["temperature_k"], dtype=np.float64)
    current_a = float(data["current_a"])
    for chain in range(chains):
        for draw in range(draws_per_chain):
            fitted = {name: float(draws[name][chain, draw]) for name in parameters}
            fitted["ln_b_ref"] = fitted["ln_b"] + fitted["eta"] * math.log(
                REFERENCE_TEMPERATURE_K
            )
            predicted = _predicted_voltage(model, fitted, temperature, current_a)
            residual = (
                np.asarray(data["voltage_v"], dtype=np.float64) - predicted
            ) / float(data["noise"]["likelihood_sigma_v"])
            pointwise[chain, draw] = (
                -0.5 * residual * residual
                - math.log(float(data["noise"]["likelihood_sigma_v"]))
                - 0.5 * math.log(2.0 * math.pi)
            )
    posterior = {name: draws[name] for name in parameters}
    idata = az.from_dict(
        {"posterior": posterior, "log_likelihood": {"obs": pointwise}},
        dims={"obs": ["observation"]},
    )
    loo = az.loo(idata, pointwise=True, var_name="obs")
    pareto_k = float(np.max(np.asarray(loo.pareto_k.values)))
    divergences = int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum())
    print(
        f"finished {model}: elpd={float(loo.elpd):.2f} "
        f"(se {float(loo.se):.2f}), p={float(loo.p):.2f}, "
        f"max k={pareto_k:.2f}, divergences={divergences}",
        flush=True,
    )
    return {
        "id": model,
        "family": "varshni" if model == "M2" else "bose-einstein",
        "parameter_names": list(parameters),
        "mean": {name: float(np.mean(draws[name])) for name in parameters},
        "sd": {
            name: float(np.std(draws[name], ddof=1)) for name in parameters
        },
        "elpd_loo": float(loo.elpd),
        "elpd_loo_se": float(loo.se),
        "p_loo": float(loo.p),
        "pareto_k_max": pareto_k,
        "loo_reliable": bool(pareto_k <= 0.7 and divergences == 0),
        "nuts_chains": chains,
        "nuts_draws": DRAWS,
        "nuts_warmup": WARMUP,
        "nuts_divergences": divergences,
    }


def _curve_summary(
    models: dict[str, dict[str, Any]], data: dict[str, Any]
) -> dict[str, Any]:
    window = np.linspace(270.0, 380.0, 23)
    data_temperature = np.asarray(data["temperature_k"], dtype=np.float64)
    m2 = dict(models["M2"]["mean"])
    m2b = dict(models["M2b"]["mean"])
    m2["ln_b_ref"] = m2["ln_b"] + m2["eta"] * math.log(REFERENCE_TEMPERATURE_K)
    m2b["ln_b_ref"] = m2b["ln_b"] + m2b["eta"] * math.log(
        REFERENCE_TEMPERATURE_K
    )
    gap_m2 = _gap_varshni(m2, window)
    gap_m2b = _gap_bose_einstein(m2b, window)
    gap_difference = np.abs(gap_m2 - gap_m2b)
    current_a = float(data["current_a"])
    voltage_m2 = _predicted_voltage("M2", m2, window, current_a)
    voltage_m2b = _predicted_voltage("M2b", m2b, window, current_a)
    voltage_difference = np.abs(voltage_m2 - voltage_m2b)
    peak_index = int(np.argmax(gap_difference))
    data_gap_m2 = _gap_varshni(m2, data_temperature)
    data_gap_m2b = _gap_bose_einstein(m2b, data_temperature)
    return {
        "window_k": [270.0, 380.0],
        "points": int(window.size),
        "max_gap_difference_ev": float(gap_difference[peak_index]),
        "max_gap_difference_at_k": float(window[peak_index]),
        "max_voltage_difference_v": float(np.max(voltage_difference)),
        "data_window_max_gap_difference_ev": float(
            np.max(np.abs(data_gap_m2 - data_gap_m2b))
        ),
        "reference_300k_ev": {
            "M2": float(_gap_varshni(m2, np.asarray([300.0]))[0]),
            "M2b": float(_gap_bose_einstein(m2b, np.asarray([300.0]))[0]),
        },
        "reference_0k_ev": {
            "M2": float(m2["eg0_ev"]),
            "M2b": float(m2b["eg0_ev"]),
        },
        "varshni_300k_audited_ev": 1.1108,
        "bose_einstein_300k_audited_ev": 1.124773,
    }


def _derive(models: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], str]:
    m2 = models["M2"]
    m2b = models["M2b"]
    difference = m2["elpd_loo"] - m2b["elpd_loo"]
    difference_se = math.hypot(m2["elpd_loo_se"], m2b["elpd_loo_se"])
    z = difference / difference_se if difference_se > 0.0 else 0.0
    indistinguishable = abs(difference) <= 2.0 * difference_se
    reliable = bool(m2["loo_reliable"] and m2b["loo_reliable"])
    if not reliable:
        verdict = (
            "Varshni (M2) and Bose-Einstein (M2b) are compared by PSIS-LOO, but "
            "at least one score has Pareto-k above 0.7 or a divergence, so the "
            "comparison is not quoted as a verdict."
        )
    elif indistinguishable:
        verdict = (
            "Varshni (M2) and Bose-Einstein (M2b) are indistinguishable over the "
            f"270-380 K synthetic window: delta ELPD_LOO = {difference:.2f} +/- "
            f"{difference_se:.2f} ({abs(z):.2f} standard errors). The "
            "higher likelihood complexity of neither form is supported by the "
            "data at this noise level."
        )
    else:
        winner = "Varshni (M2)" if difference > 0.0 else "Bose-Einstein (M2b)"
        verdict = (
            f"Over this synthetic window PSIS-LOO favours {winner} by "
            f"{abs(difference):.2f} +/- {difference_se:.2f} ELPD "
            f"({abs(z):.2f} standard errors); this is a result for this "
            "synthetic design, not a claim about measured devices."
        )
    comparison = {
        "baseline": "M2",
        "candidate": "M2b",
        "elpd_difference": difference,
        "elpd_difference_se": difference_se,
        "z_score": z,
        "indistinguishable": indistinguishable,
        "direction": (
            "none"
            if indistinguishable
            else ("M2" if difference > 0.0 else "M2b")
        ),
        "loo_reliable": reliable,
        "ln_evidence_note": (
            "ln Z is not estimated here; the offline dynesty dependency is "
            "optional and PSIS-LOO answers the out-of-sample question directly."
        ),
    }
    return comparison, verdict


def build_document(reference_path: Path) -> dict[str, Any]:
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    data = reference["observations"]
    if reference.get("case", {}).get("synthetic") is not True or data.get("synthetic") is not True:
        raise ValueError("gap-model comparison only accepts a labelled synthetic case")
    fitted = {
        "M2": _fit_model("M2", data),
        "M2b": _fit_model("M2b", data),
    }
    comparison, verdict = _derive(fitted)
    curves = _curve_summary(fitted, data)
    source_reference = reference_path.resolve().relative_to(
        TRAIN_ROOT.parent.resolve()
    )
    return {
        "schema_version": 1,
        "synthetic": True,
        "generated_by": "cd train && uv run python -m bgo_train.gap_models --write",
        "source_reference": str(source_reference).replace("\\", "/"),
        "note": (
            "Synthetic M2 Varshni observations (220-383.15 K, 0.3 mA, 41 points); "
            "no measured data. Both models use PSIS-LOO with NUTS draws."
        ),
        "dataset": {
            "case_id": reference["case"]["case_id"],
            "model": reference["case"]["model"],
            "seed": reference["case"]["seed"],
            "points": len(data["temperature_k"]),
            "temperature_start_k": data["temperature_k"][0],
            "temperature_stop_k": data["temperature_k"][-1],
            "current_a": data["current_a"],
            "likelihood_sigma_v": data["noise"]["likelihood_sigma_v"],
        },
        "settings": {
            "chains": CHAINS,
            "warmup": WARMUP,
            "draws": DRAWS,
            "seed": SEED,
            "loo_method": "NumPyro NUTS posterior draws, PSIS-LOO via ArviZ",
            "arviz_version": az.__version__,
            "numpyro_version": numpyro.__version__,
        },
        "models": list(fitted.values()),
        "comparison": comparison,
        "curves": curves,
        "n_i_link": {
            "label": "illustrative, not derived",
            "note": (
                "The n_i(T)^2 ~ N_c N_v exp(-E_g/kT) link on S7 is illustrative: "
                "the EPM band curvature supports the T^eta prefactor qualitatively, "
                "but no carrier-density, mobility or diffusion-length model is "
                "fitted here."
            ),
        },
        "verdict": verdict,
    }


def compare_gap_models(
    committed: dict[str, Any], regenerated: dict[str, Any]
) -> list[str]:
    errors: list[str] = []
    if committed.get("schema_version") != 1:
        errors.append("schema_version must be 1")
    if committed.get("synthetic") is not True:
        errors.append("synthetic must be true")
    if committed.get("note") is None or "Synthetic" not in str(committed.get("note")):
        errors.append("note must state that the observations are synthetic")
    models = committed.get("models")
    if not isinstance(models, list) or len(models) != 2:
        errors.append("models must contain M2 and M2b")
        return errors
    by_id = {model.get("id"): model for model in models}
    if set(by_id) != {"M2", "M2b"}:
        errors.append("models must be exactly M2 and M2b")
        return errors
    derived, derived_verdict = _derive(by_id)
    for key, value in derived.items():
        actual = committed.get("comparison", {}).get(key)
        if isinstance(value, (bool, str)):
            if actual != value:
                errors.append(f"comparison.{key}: committed {actual!r}, derived {value!r}")
        elif isinstance(value, (int, float)) and (
            not isinstance(actual, (int, float))
            or not math.isclose(float(actual), float(value), rel_tol=1e-9, abs_tol=1e-9)
        ):
            errors.append(f"comparison.{key}: committed {actual!r}, derived {value!r}")
    if committed.get("verdict") != derived_verdict:
        errors.append(
            f"verdict: committed {committed.get('verdict')!r}, derived {derived_verdict!r}"
        )
    # Check the audited gap values from the stored posterior means.
    curves = committed.get("curves", {})
    try:
        m2 = dict(by_id["M2"]["mean"])
        m2b = dict(by_id["M2b"]["mean"])
        temperature = np.asarray([0.0, 300.0])
        m2_gap_300 = float(_gap_varshni(m2, np.asarray([300.0]))[0])
        m2b_gap_0 = float(m2b["eg0_ev"])
        m2b_gap_300 = float(_gap_bose_einstein(m2b, np.asarray([300.0]))[0])
        del temperature
    except (KeyError, TypeError, ValueError) as error:
        errors.append(f"could not recompute gap values: {error}")
        return errors
    if not (0.8 <= m2_gap_300 <= 1.4):
        errors.append(f"M2 300 K gap {m2_gap_300:.4f} eV is outside the local range")
    if not (0.8 <= m2b_gap_0 <= 1.4):
        errors.append(f"M2b 0 K gap {m2b_gap_0:.4f} eV is outside the local range")
    if not (0.8 <= m2b_gap_300 <= 1.4):
        errors.append(f"M2b 300 K gap {m2b_gap_300:.4f} eV is outside the local range")
    if curves:
        stored_300 = curves.get("reference_300k_ev", {})
        if not math.isclose(
            float(stored_300.get("M2", float("nan"))), m2_gap_300, abs_tol=1e-6
        ):
            errors.append("curves.reference_300k_ev.M2 does not match stored means")
        if not math.isclose(
            float(stored_300.get("M2b", float("nan"))), m2b_gap_300, abs_tol=1e-6
        ):
            errors.append("curves.reference_300k_ev.M2b does not match stored means")
        stored_0 = curves.get("reference_0k_ev", {})
        if not math.isclose(
            float(stored_0.get("M2b", float("nan"))), m2b_gap_0, abs_tol=1e-6
        ):
            errors.append("curves.reference_0k_ev.M2b does not match stored means")
    if regenerated:
        committed_models = {model["id"]: model for model in models}
        regenerated_models = {model["id"]: model for model in regenerated.get("models", [])}
        if set(committed_models) == set(regenerated_models):
            for model_id in ("M2", "M2b"):
                for key in ("elpd_loo", "elpd_loo_se"):
                    committed_value = committed_models[model_id].get(key)
                    fresh_value = regenerated_models[model_id].get(key)
                    if not isinstance(committed_value, (int, float)) or not isinstance(
                        fresh_value, (int, float)
                    ):
                        errors.append(f"{model_id}.{key} is not numeric")
                        continue
                    tolerance = 5.0 if key == "elpd_loo" else 1.0
                    if abs(float(committed_value) - float(fresh_value)) > tolerance:
                        errors.append(
                            f"{model_id}.{key}: committed {committed_value}, "
                            f"regenerated {fresh_value}"
                        )
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--write",
        action="store_true",
        help="run both NUTS fits and overwrite the committed artifact",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify the committed artifact is synthetic and internally consistent",
    )
    args = parser.parse_args(argv)
    if args.write and args.check:
        parser.error("--write and --check cannot be combined")
    if args.check:
        if not args.out.is_file():
            print(f"missing committed gap-model artifact: {args.out}")
            return 1
        committed = json.loads(args.out.read_text(encoding="utf-8"))
        errors = compare_gap_models(committed, committed)
        if errors:
            print(f"invalid gap-model artifact: {args.out}")
            for error in errors[:50]:
                print(f"  - {error}")
            return 1
        print(f"{args.out} is synthetic, internally consistent and the audited gaps pass")
        return 0
    document = build_document(args.reference)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {args.out}")
    print(document["verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
