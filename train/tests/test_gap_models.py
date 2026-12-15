import copy
import json
from pathlib import Path

import pytest

from bgo_train.gap_models import (
    _derive,
    build_document,
    compare_gap_models,
)

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT.parent / "web" / "static" / "data" / "gap-models.json"


def _load() -> dict:
    return json.loads(ARTIFACT.read_text(encoding="utf-8"))


def _models(
    m2_elpd: float,
    m2_se: float,
    m2_reliable: bool,
    m2b_elpd: float,
    m2b_se: float,
    m2b_reliable: bool,
) -> dict:
    return {
        "M2": {
            "elpd_loo": m2_elpd,
            "elpd_loo_se": m2_se,
            "loo_reliable": m2_reliable,
        },
        "M2b": {
            "elpd_loo": m2b_elpd,
            "elpd_loo_se": m2b_se,
            "loo_reliable": m2b_reliable,
        },
    }


def test_committed_gap_model_artifact_is_synthetic_and_consistent() -> None:
    document = _load()
    assert document["schema_version"] == 1
    assert document["synthetic"] is True
    assert document["source_reference"] == "train/references/m2.json"
    assert "Synthetic" in document["note"]
    assert document["n_i_link"]["label"] == "illustrative, not derived"
    assert "not estimated" in document["comparison"]["ln_evidence_note"]
    assert compare_gap_models(document, copy.deepcopy(document)) == []


def test_committed_gap_model_curves_match_the_audited_values() -> None:
    document = _load()
    curves = document["curves"]
    assert curves["varshni_300k_audited_ev"] == 1.1108
    assert curves["bose_einstein_300k_audited_ev"] == 1.124773
    assert abs(curves["reference_300k_ev"]["M2"] - curves["varshni_300k_audited_ev"]) < 0.02
    # M2b is fitted to Varshni-shaped observations, so its posterior mean
    # shifts away from the truth-based audited 300 K value; the stored means
    # are still checked against the gap formula in compare_gap_models().
    assert abs(curves["reference_300k_ev"]["M2b"] - curves["bose_einstein_300k_audited_ev"]) < 0.1
    assert 0.0 <= curves["max_gap_difference_ev"] < 0.1


def test_gap_model_check_rejects_non_synthetic_or_stale_artifacts() -> None:
    document = _load()
    not_synthetic = copy.deepcopy(document)
    not_synthetic["synthetic"] = False
    assert any("synthetic" in error for error in compare_gap_models(not_synthetic, not_synthetic))

    stale = copy.deepcopy(document)
    stale["models"][0]["elpd_loo"] += 1.0
    errors = compare_gap_models(stale, stale)
    assert any("comparison.elpd_difference" in error for error in errors)
    assert any("verdict" in error for error in errors)

    bad_curve = copy.deepcopy(document)
    bad_curve["curves"]["reference_300k_ev"]["M2"] += 0.1
    errors = compare_gap_models(bad_curve, bad_curve)
    assert any("reference_300k_ev.M2" in error for error in errors)


def test_derive_reports_indistinguishable_models_within_two_standard_errors() -> None:
    comparison, verdict = _derive(_models(100.0, 2.0, True, 98.5, 2.5, True))
    assert comparison["indistinguishable"] is True
    assert comparison["direction"] == "none"
    assert comparison["loo_reliable"] is True
    assert "indistinguishable" in verdict
    assert "synthetic window" in verdict


def test_derive_favours_the_higher_elpd_model_only_when_separated() -> None:
    comparison, verdict = _derive(_models(110.0, 1.0, True, 100.0, 1.0, True))
    assert comparison["indistinguishable"] is False
    assert comparison["direction"] == "M2"
    assert "favours Varshni (M2)" in verdict

    comparison, verdict = _derive(_models(100.0, 1.0, True, 110.0, 1.0, True))
    assert comparison["direction"] == "M2b"
    assert "favours Bose-Einstein (M2b)" in verdict


def test_derive_does_not_quote_a_verdict_when_loo_is_unreliable() -> None:
    comparison, verdict = _derive(_models(110.0, 1.0, False, 100.0, 1.0, True))
    assert comparison["loo_reliable"] is False
    assert "not quoted as a verdict" in verdict
    assert "favours" not in verdict


def test_build_document_refuses_non_synthetic_observations(tmp_path: Path) -> None:
    reference = tmp_path / "m2.json"
    reference.write_text(
        json.dumps(
            {
                "case": {"synthetic": False},
                "observations": {"synthetic": False},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="synthetic"):
        build_document(reference)
