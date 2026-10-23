"""Unit tests for ``pu_manifold.physics_curvature_probe``, the Phase 9 statistics module: the OOF ridge and the panels. Split from curvature-experiment/tests/test_physics_curvature_probe.py (P3 step 14)."""
from _helpers.paths import CE  # noqa: E402  (P3 step 14)
import re
import subprocess
import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(CE))
from pu_manifold import physics_curvature_probe as pcp  # noqa: E402
from pu_manifold import linear_probe  # noqa: E402
from curvyprobes.probes import panels
from curvyprobes.probes import ridge
from curvyprobes import stats


def test_oof_predictions_are_out_of_fold():
    from sklearn.model_selection import KFold

    rng = np.random.default_rng(3)
    n, d_in = 200, 8
    X = rng.normal(size=(n, d_in))
    w = rng.normal(size=d_in)
    y = X @ w + 0.1 * rng.normal(size=n)
    alpha, n_folds, fold_seed = 10.0, 5, 42

    y_hat = ridge.oof_ridge_predictions(X, y, alpha, n_folds, fold_seed)
    assert np.all(np.isfinite(y_hat))

    # Recover the SAME fold assignment and rebuild y_hat by hand (membership disjointness and
    # exact reproduction of oof_ridge_predictions's own construction).
    kfold = KFold(n_splits=n_folds, shuffle=True, random_state=fold_seed)
    manual_y_hat = np.full(n, np.nan)
    for train_idx, test_idx in kfold.split(X):
        assert set(test_idx.tolist()).isdisjoint(set(train_idx.tolist()))
        fit = ridge.fit_probe(
            X[train_idx], y[train_idx].reshape(-1, 1),
            alpha_grid=(float(alpha), float(alpha)), alpha_per_target=False, fit_intercept=True,
        )
        manual_y_hat[test_idx] = ridge.predict_probe(fit, X[test_idx]).ravel()
    assert np.allclose(y_hat, manual_y_hat, atol=1e-10)

    # A single whole-dataset fit is a materially different prediction from the OOF array.
    whole_fit = ridge.fit_probe(
        X, y.reshape(-1, 1), alpha_grid=(float(alpha), float(alpha)),
        alpha_per_target=False, fit_intercept=True,
    )
    whole_pred = ridge.predict_probe(whole_fit, X).ravel()
    assert not np.allclose(y_hat, whole_pred, atol=1e-6)


def test_oof_raises_on_incomplete_coverage(monkeypatch):
    """Injects a deliberately-defective KFold stand-in that never assigns the last row to any
    test fold, proving the structural guard fires if the fold machinery were ever
    broken. It is a behavioural pin, not a source grep."""

    class _IncompleteKFold:
        def __init__(self, n_splits, shuffle, random_state):
            self.n_splits = n_splits

        def split(self, X):
            n = X.shape[0]
            idx = np.arange(n - 1)  # the last row is never covered
            fold_size = len(idx) // self.n_splits
            for i in range(self.n_splits):
                if i < self.n_splits - 1:
                    test_idx = idx[i * fold_size : (i + 1) * fold_size]
                else:
                    test_idx = idx[i * fold_size :]
                train_idx = np.setdiff1d(np.arange(n), test_idx)
                yield train_idx, test_idx

    import sklearn.model_selection

    monkeypatch.setattr(sklearn.model_selection, "KFold", _IncompleteKFold)

    rng = np.random.default_rng(4)
    n, d_in = 60, 4
    X = rng.normal(size=(n, d_in))
    y = rng.normal(size=n)
    with pytest.raises(ValueError, match="never received a held-out prediction"):
        ridge.oof_ridge_predictions(X, y, alpha=1.0, n_folds=5, fold_seed=0)


def test_constant_evaluation_count_column_is_harmless():
    rng = np.random.default_rng(8)
    n = 200
    x = rng.normal(size=n)
    y = rng.normal(size=n)
    radius = rng.normal(size=n)
    variance = rng.normal(size=n)
    const_count = np.full(n, 17.0)

    three_control = stats.controlled_partial(x, y, np.column_stack([radius, variance, const_count]))
    two_control = stats.controlled_partial(x, y, np.column_stack([radius, variance]))
    assert abs(three_control - two_control) < 1e-12


def test_local_r2_masks_degenerate_neighbourhoods():
    rng = np.random.default_rng(9)
    n = 100
    y = rng.normal(size=n)
    y_hat = y + 0.1 * rng.normal(size=n)

    # Anchor 0: too few finite pairs (min_finite=5, only 2 finite neighbours).
    neighbour_idx = np.zeros((3, 6), dtype=int)
    neighbour_idx[0] = [0, 1, 2, 3, 4, 5]
    y = y.copy()
    y_hat = y_hat.copy()
    y[neighbour_idx[0][2:]] = np.nan  # only 2 finite pairs remain for anchor 0

    # Anchor 1: SST exactly zero (every finite y identical in the neighbourhood).
    neighbour_idx[1] = [10, 11, 12, 13, 14, 15]
    y[neighbour_idx[1]] = 5.0
    y_hat[neighbour_idx[1]] = rng.normal(size=6)

    # Anchor 2: a normal, well-behaved neighbourhood.
    neighbour_idx[2] = [20, 21, 22, 23, 24, 25]

    panel = panels.local_r2_panel(y, y_hat, neighbour_idx, min_finite=5)
    assert np.isnan(panel["r2"][0])
    assert np.isnan(panel["r2"][1])
    assert np.isfinite(panel["r2"][2])
    assert panel["n_masked_anchors"] == 2
