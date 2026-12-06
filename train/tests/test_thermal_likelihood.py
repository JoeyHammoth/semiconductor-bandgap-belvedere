import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from bgo_train.thermal import TOLERANCE_NATS, ThermalConfig, compare_fresh, kalman

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "tests" / "references" / "thermal_kalman_hmc.json"


def load() -> dict:
    return json.loads(ARTIFACT.read_text(encoding="utf-8"))


def test_committed_trace_hash_matches_its_observations() -> None:
    document = load()
    observed = np.asarray(document["observations_k"], dtype=np.float64)
    digest = hashlib.sha256(np.ascontiguousarray(observed).tobytes()).hexdigest()
    assert digest == document["trace_sha256"]


def test_fresh_comparison_accepts_a_matching_run() -> None:
    document = load()
    assert compare_fresh(document, copy.deepcopy(document)) == []


def test_fresh_comparison_flags_hmc_drift() -> None:
    document = load()
    drifted = copy.deepcopy(document)
    drifted["hmc"]["log_evidence"] += 0.3
    problems = compare_fresh(document, drifted)
    assert any("log evidence moved" in problem for problem in problems)


def test_fresh_comparison_flags_a_moved_trace() -> None:
    document = load()
    drifted = copy.deepcopy(document)
    drifted["trace_sha256"] = "0" * 64
    problems = compare_fresh(document, drifted)
    assert any("trace_sha256" in problem for problem in problems)


def test_kalman_log_likelihood_recomputes_from_the_committed_trace() -> None:
    document = load()
    config = ThermalConfig(**document["config"])
    observed = np.asarray(document["observations_k"], dtype=np.float64)
    log_likelihood, _, _ = kalman(config, observed)
    assert abs(log_likelihood - document["kalman_log_likelihood"]) <= 1.0e-9
    assert document["synthetic"] is True


def test_full_latent_hmc_evidence_agrees_with_kalman() -> None:
    document = load()
    difference = document["hmc"]["log_evidence"] - document["kalman_log_likelihood"]
    assert abs(difference) <= TOLERANCE_NATS
    assert abs(difference - document["difference_nats"]) <= 1.0e-12


def test_hmc_posterior_matches_the_rts_smoother() -> None:
    document = load()
    assert document["hmc"]["max_abs_posterior_mean_difference_k"] <= 0.05
    assert document["hmc"]["max_abs_posterior_sd_difference_k"] <= 0.05
    assert len(document["hmc"]["terms"]) == document["hmc"]["nodes"]
