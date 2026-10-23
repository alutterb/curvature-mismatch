"""Unit tests for ``pu_manifold.physics_labels`` -- the Phase 9 row-alignment / loader module: the legacy-only alignment, missingness and pre-registration checks (spec 5.9; to legacy/tests at step 15). Split from curvature-experiment/tests/test_physics_labels.py (P3 step 14)."""
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # legacy/: the frozen package
from _pu_manifold_ff3bd61 import physics_labels as pl  # noqa: E402


def _small_oof(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """A small deterministic out-of-fold callable, independent of the sibling Phase 9
    statistics module -- these tests must not depend on the ridge implementation there."""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold

    n = X.shape[0]
    y_hat = np.full(n, np.nan)
    kfold = KFold(n_splits=5, shuffle=True, random_state=0)
    for train_idx, test_idx in kfold.split(X):
        model = Ridge(alpha=1.0).fit(X[train_idx], y[train_idx])
        y_hat[test_idx] = model.predict(X[test_idx])
    return y_hat


def test_alignment_curve_peaks_at_zero_when_aligned():
    rng = np.random.default_rng(1)
    n, d_in = 300, 6
    X = rng.normal(size=(n, d_in))
    w = rng.normal(size=d_in)
    y_true = X @ w + 0.05 * rng.normal(size=n)

    shifts = (-3, -2, -1, 0, 1, 2, 3)
    curve = pl.alignment_r2_curve(X, y_true, shifts, n_permutations=5, permutation_seed=1, oof_fn=_small_oof)
    shift_rows = {row["shift"]: row["r2"] for row in curve if row["alignment"] == "shift"}
    assert max(shift_rows, key=lambda s: shift_rows[s]) == 0

    verdict = pl.alignment_verdict(curve, margin=0.3)
    assert verdict["passed"] is True
    assert verdict["r2_shift0"] == shift_rows[0]


def test_alignment_curve_peaks_at_true_offset_when_shifted():
    rng = np.random.default_rng(2)
    n, d_in = 300, 6
    X = rng.normal(size=(n, d_in))
    w = rng.normal(size=d_in)
    y_true = X @ w + 0.05 * rng.normal(size=n)
    # y_input[j] = y_true[(j - 7) % n] -- so shifted_pairing(n, 7) recovers the true pairing.
    y_input = np.roll(y_true, 7)

    shifts = (-3, -2, -1, 0, 1, 2, 3, 7)
    curve = pl.alignment_r2_curve(
        X, y_input, shifts, n_permutations=5, permutation_seed=2, oof_fn=_small_oof
    )
    shift_rows = {row["shift"]: row["r2"] for row in curve if row["alignment"] == "shift"}
    assert max(shift_rows, key=lambda s: shift_rows[s]) == 7

    verdict = pl.alignment_verdict(curve, margin=0.3)
    assert verdict["passed"] is False  # shift 0 does not win
    assert verdict["clearing_alignments"] == [7]


def test_alignment_verdict_is_strict_at_the_margin():
    curve = [
        {"alignment": "shift", "shift": 0, "r2": 0.50, "n_finite": 100},
        {"alignment": "shift", "shift": 1, "r2": 0.30, "n_finite": 100},
    ]
    verdict = pl.alignment_verdict(curve, margin=0.20)  # gap is exactly 0.20
    assert verdict["gap"] == pytest.approx(0.20)
    assert verdict["passed"] is False


def test_alignment_curve_raises_on_empty_shift_set():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(50, 4))
    y = rng.normal(size=50)
    with pytest.raises(ValueError, match="non-empty"):
        pl.alignment_r2_curve(X, y, (), n_permutations=1, permutation_seed=1, oof_fn=_small_oof)


def _plausible_value(name: str):
    equality_map = {
        "ALIGNMENT_PASS_RULE": pl._REQUIRED_ALIGNMENT_PASS_RULE,
        "ALIGNMENT_SEARCH_RULE": pl._REQUIRED_ALIGNMENT_SEARCH_RULE,
    }
    if name in equality_map:
        return equality_map[name]
    original = getattr(pl, name)
    if isinstance(original, dict):
        return {"placeholder_key": 1}
    if isinstance(original, tuple):
        return (1,)
    return 1


def _unset_value(name: str):
    original = getattr(pl, name)
    if isinstance(original, dict):
        return {}
    if isinstance(original, tuple):
        return ()
    if isinstance(original, str):
        return ""
    return None


@pytest.mark.parametrize("name", pl._REQUIRED_CONSTANTS)
def test_assert_preregistered_rejects_unset_constant(name):
    with pytest.MonkeyPatch.context() as mp:
        for other in pl._REQUIRED_CONSTANTS:
            if other == name:
                continue
            mp.setattr(pl, other, _plausible_value(other))
        mp.setattr(pl, name, _unset_value(name))
        with pytest.raises(RuntimeError, match=re.escape(name)):
            pl.assert_preregistered()


def test_missingness_report_counts_sentinels_separately():
    table = pd.DataFrame({"mag_r_desi": [1.0, -99.0, 2.5, np.nan, -99.0, 3.0, np.inf]})
    column_map = {"mag_r": "mag_r_desi"}

    report = pl.label_missingness_report(table, column_map, sentinels=(-99.0,))
    stats = report["mag_r"]

    assert stats["raw_column"] == "mag_r_desi"
    assert stats["n_total"] == 7
    assert stats["n_finite_raw"] == 5  # 1.0, -99.0, 2.5, -99.0, 3.0 are all finite BEFORE masking
    assert stats["n_sentinel"] == 2
    assert stats["n_finite_masked"] == 3  # only 1.0, 2.5, 3.0 survive sentinel masking
    assert stats["fraction_finite"] == pytest.approx(3 / 7)


def test_missingness_report_all_sentinel_column():
    table = pd.DataFrame({"stellar_mass_raw": [-99.0, -99.0, -99.0]})
    column_map = {"stellar_mass": "stellar_mass_raw"}

    report = pl.label_missingness_report(table, column_map, sentinels=(-99.0,))
    stats = report["stellar_mass"]

    assert stats["n_total"] == 3
    assert stats["n_sentinel"] == 3
    assert stats["n_finite_masked"] == 0  # reports zero rather than raising


def test_missingness_report_raises_on_missing_column():
    table = pd.DataFrame({"mag_r_desi": [1.0, 2.0]})
    column_map = {"mag_r": "not_present"}
    with pytest.raises(KeyError):
        pl.label_missingness_report(table, column_map, sentinels=(-99.0,))
