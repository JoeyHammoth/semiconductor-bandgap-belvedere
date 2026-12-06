import json
import math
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


def test_quantile_density_never_overstates_the_gated_tails() -> None:
    """The density estimate errs towards a wider tolerance, never a tighter one.

    A two-point secant over 0.20 of probability overestimated the Gaussian tail
    density by more than 2x, which understated the standard error and made
    ordinary refreshes look like drift. The three-point difference has to
    stay on the conservative side at every gated level.
    """

    from statistics import NormalDist

    from bgo_train.reference import GATED_QUANTILES, QUANTILES, _quantile_density

    normal = NormalDist()
    document = {
        "quantiles": {
            f"{level:.2f}": {"x": normal.inv_cdf(level)} for level in QUANTILES
        }
    }
    for level in GATED_QUANTILES:
        quantile = float(level)
        z = normal.inv_cdf(quantile)
        true_density = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
        estimate = _quantile_density(document, level, "x")
        assert estimate <= true_density, level

    # The outer levels anchor the estimate; their own sampling error is too
    # large to gate at 4 sigma with 2000 draws.
    assert "0.01" not in GATED_QUANTILES and "0.99" not in GATED_QUANTILES
    assert "0.05" in GATED_QUANTILES and "0.95" in GATED_QUANTILES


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
