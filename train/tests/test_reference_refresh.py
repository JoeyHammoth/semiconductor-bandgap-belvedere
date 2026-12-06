import json
import shutil
from pathlib import Path

from bgo_train.reference import compare_references

ROOT = Path(__file__).resolve().parents[1]


def _copy_references(tmp_path: Path) -> Path:
    candidate = tmp_path / "references"
    shutil.copytree(ROOT / "references", candidate)
    return candidate


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, document: dict) -> None:
    path.write_text(
        json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def test_committed_references_compare_to_themselves() -> None:
    errors, _ = compare_references(ROOT / "references", ROOT / "references")
    assert errors == []


def test_refresh_accepts_monte_carlo_scatter(tmp_path: Path) -> None:
    candidate = _copy_references(tmp_path)
    path = candidate / "m0-report-si.json"
    document = _load(path)
    reference = document["reference"]

    for name, value in reference["mean"].items():
        reference["mean"][name] = value + 0.01 * reference["sd"][name]
    for name in reference["sd"]:
        reference["sd"][name] *= 1.01
    for quantile in reference["quantiles"].values():
        for name, value in quantile.items():
            quantile[name] = value + 0.01 * reference["sd"][name]
    reference["correlation"]["matrix"][0][1] += 0.001
    reference["correlation"]["matrix"][1][0] += 0.001
    _write(path, document)

    errors, stats = compare_references(ROOT / "references", candidate)
    assert errors == []
    assert stats["mean"] > 0.0
    assert stats["sd"] > 0.0


def test_refresh_accepts_a_shift_within_the_monte_carlo_error(tmp_path: Path) -> None:
    """A two-sigma mean shift must pass; the fixed 0.05 sd limit used to reject it.

    m0-report-si has ESS ~795, so two runs differ by ~0.05 sd at 1 sigma and the
    gate allows 4 sigma. Issue #82 was this limit firing on ordinary scatter.
    """

    candidate = _copy_references(tmp_path)
    path = candidate / "m0-report-si.json"
    document = _load(path)
    reference = document["reference"]
    reference["mean"]["eg_ev"] += 0.10 * reference["sd"]["eg_ev"]
    _write(path, document)

    errors, stats = compare_references(ROOT / "references", candidate)
    assert errors == []
    assert stats["mean"] > 0.09


def test_refresh_rejects_a_meaningful_mean_shift(tmp_path: Path) -> None:
    """Twelve sigma is drift, not scatter, and must still fail."""

    candidate = _copy_references(tmp_path)
    path = candidate / "m0-report-si.json"
    document = _load(path)
    reference = document["reference"]
    reference["mean"]["eg_ev"] += 0.6 * reference["sd"]["eg_ev"]
    _write(path, document)

    errors, _ = compare_references(ROOT / "references", candidate)
    assert any("mean eg_ev" in error for error in errors)


def test_refresh_widens_the_extreme_quantiles(tmp_path: Path) -> None:
    """The 5th and 95th percentiles use 1.5x the secant-density error.

    m0-report-si has se_diff ~0.053 sd at q05, so the gate allows 0.32 sd rather
    than 0.21: the secant density is biased in the tail (two runs flagged one
    extreme quantile each at 4 sigma before this correction).
    """

    candidate = _copy_references(tmp_path)
    path = candidate / "m0-report-si.json"
    document = _load(path)
    reference = document["reference"]
    reference["quantiles"]["0.05"]["eg_ev"] += 0.25 * reference["sd"]["eg_ev"]
    _write(path, document)
    errors, _ = compare_references(ROOT / "references", candidate)
    assert errors == []

    document = _load(path)
    reference = document["reference"]
    reference["quantiles"]["0.05"]["eg_ev"] += 0.20 * reference["sd"]["eg_ev"]
    _write(path, document)
    errors, _ = compare_references(ROOT / "references", candidate)
    assert any("quantile 0.05 eg_ev" in error for error in errors)


def test_refresh_correlation_uses_the_monte_carlo_error(tmp_path: Path) -> None:
    """The m3 pair that failed #82 shifts 0.03 with 4 se ~0.13, so it must pass."""

    candidate = _copy_references(tmp_path)
    path = candidate / "m3.json"
    document = _load(path)
    reference = document["reference"]
    # m3 [0][3] is rho ~ -0.28 at ESS ~1560, so the difference of two runs has a
    # standard error of ~0.033: 0.03 is one sigma, 0.25 is not.
    reference["correlation"]["matrix"][0][3] += 0.03
    reference["correlation"]["matrix"][3][0] += 0.03
    _write(path, document)
    errors, _ = compare_references(ROOT / "references", candidate)
    assert errors == []

    document = _load(path)
    reference = document["reference"]
    reference["correlation"]["matrix"][0][3] += 0.25
    reference["correlation"]["matrix"][3][0] += 0.25
    _write(path, document)
    errors, _ = compare_references(ROOT / "references", candidate)
    assert any("correlation [0][3]" in error for error in errors)
