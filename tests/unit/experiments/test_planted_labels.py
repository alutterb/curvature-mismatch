"""Numerics shared by the planted-label stages (experiments/planted_labels.py), each against a known answer."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from curvyprobes.experiments import planted_labels as shared
from curvyprobes.geometry.ii_spectrum import sym_flatten


def test_heights_times_a_flattened_matrix_is_the_quadratic_form():
    rng = np.random.default_rng(0)
    u = rng.standard_normal((50, 5))
    S = rng.standard_normal((5, 5))
    S = S + S.T
    assert np.allclose(shared.heights(u) @ sym_flatten(S), 0.5 * np.einsum("ni,ij,nj->n", u, S, u), atol=1e-12)


def test_ridge_path_is_sklearn_ridge_with_an_unpenalised_intercept():
    rng = np.random.default_rng(1)
    F = rng.standard_normal((200, 12)) + 3.0
    Y = F @ rng.standard_normal((12, 3)) + rng.standard_normal((200, 3)) + 5.0
    folds = shared.fold_ids(200, 7, 0)
    alphas = (0.01, 3.0)
    P = shared.ridge_oof(F, Y, folds, alphas)
    for a, alpha in enumerate(alphas):
        for f in range(shared.N_FOLDS):
            te = folds == f
            ref = Ridge(alpha=alpha, fit_intercept=True).fit(F[~te], Y[~te]).predict(F[te])
            assert np.allclose(P[a][te], ref, atol=1e-8)


def test_ridge_path_is_sklearn_ridge_with_fewer_training_rows_than_features():
    """The own-side scoring of K2 fits 768 coordinates on as few as 410 rows: a rank-deficient Gram matrix."""
    rng = np.random.default_rng(8)
    F = rng.standard_normal((60, 100))
    Y = rng.standard_normal((60, 2))
    folds = shared.fold_ids(60, 7, 3)
    P = shared.ridge_oof(F, Y, folds, (0.01, 10.0**-0.5))
    for a, alpha in enumerate((0.01, 10.0**-0.5)):
        for f in range(shared.N_FOLDS):
            te = folds == f
            ref = Ridge(alpha=alpha, fit_intercept=True).fit(F[~te], Y[~te]).predict(F[te])
            assert np.allclose(P[a][te], ref, atol=1e-8)


def test_ridge_path_near_least_squares_returns_an_exactly_linear_label_out_of_fold():
    rng = np.random.default_rng(2)
    F = rng.standard_normal((300, 8))
    Y = (F @ rng.standard_normal(8) + 2.0)[:, None]
    P = shared.ridge_oof(F, Y, shared.fold_ids(300, 7, 1), (1e-10,))
    assert np.allclose(P[0], Y, atol=1e-6)


def test_affine_readout_reads_an_affine_label_exactly_and_misses_a_centred_square():
    rng = np.random.default_rng(3)
    u = rng.standard_normal((4000, 3))
    folds = shared.fold_ids(4000, 7, 2)
    Y = np.stack([u @ np.array([1.0, -2.0, 0.5]) + 3.0, u[:, 0] ** 2], axis=1)
    P = shared.affine_oof(u, Y, folds)
    assert np.allclose(P[:, 0], Y[:, 0], atol=1e-9)
    r2 = 1 - ((Y[:, 1] - P[:, 1]) ** 2).sum() / ((Y[:, 1] - Y[:, 1].mean()) ** 2).sum()
    assert abs(r2) < 0.02


def test_folds_cover_every_row_once_and_depend_only_on_seed_and_position():
    f = shared.fold_ids(2048, 20261121, 17)
    counts = np.bincount(f, minlength=shared.N_FOLDS)
    assert counts.sum() == 2048 and counts.max() - counts.min() <= 1
    assert np.array_equal(f, shared.fold_ids(2048, 20261121, 17))
    assert not np.array_equal(f, shared.fold_ids(2048, 20261121, 18))


def test_weighted_median_is_the_median_of_the_resampled_anchors():
    rng = np.random.default_rng(4)
    x = rng.standard_normal(40)
    W = rng.integers(0, 4, size=(25, 40)).astype(float)
    W[0] = 1.0
    got = shared.weighted_medians(x, W)
    assert got[0] == pytest.approx(np.median(x))
    for r in range(1, 25):
        assert got[r] == pytest.approx(np.median(np.repeat(x, W[r].astype(int))))
    x[3] = np.nan
    assert shared.weighted_medians(x, W)[0] == pytest.approx(np.median(np.delete(x, 3)))
    lo, hi = shared.interval(shared.weighted_medians(np.full(40, 2.5), W))
    assert lo == hi == 2.5


def test_block_bootstrap_resamples_whole_blocks_of_overlapping_anchors():
    neigh = np.array([[0, 1, 2, 3], [0, 1, 2, 4], [10, 11, 12, 13], [10, 11, 12, 14], [20, 21, 22, 23], [20, 21, 22, 24]])
    W = shared.boot_weights(neigh, n_blocks=3, n_boot=200, seed=0)
    assert W.shape == (200, 6) and np.all(W.sum(1) == 6)
    for i in (0, 2, 4):  # anchors sharing three of four neighbours are one block
        assert np.array_equal(W[:, i], W[:, i + 1])
    assert np.array_equal(W, shared.boot_weights(neigh, n_blocks=3, n_boot=200, seed=0))


def test_block_bootstrap_refuses_blocks_that_collapsed():
    """Anchors that share no neighbour are all at the same distance, so the clustering cannot cut them into the
    requested blocks; a resample of one block is the full sample and every interval would have zero width."""
    neigh = np.arange(24).reshape(6, 4)
    with pytest.raises(ValueError, match="the bootstrap would be degenerate"):
        shared.boot_weights(neigh, n_blocks=3, n_boot=10, seed=0)


def test_outside_pilot_drops_every_fourth_position():
    m = shared.outside_pilot(np.arange(512))
    assert m.sum() == 384 and not m[0] and not m[508] and m[1] and m[511]
    assert shared.outside_pilot(np.array([0, 16, 17])).tolist() == [False, False, True]  # a subset keeps its positions


def test_marks_say_held_failed_met_or_undetermined():
    assert shared.mark("P", "in range", 0.5, True)["result"] == "held"
    assert shared.mark("P", "in range", 0.5, False)["result"] == "failed"
    assert shared.mark("P", "in range", float("nan"), True)["result"] == "failed"
    assert shared.mark("F", "includes zero", [-0.1, 0.2], True, kind="falsifier")["result"] == "met"
    assert shared.mark("F", "includes zero", [0.1, 0.2], False, kind="falsifier")["result"] == "not met"
    assert shared.mark("F", "includes zero", [float("nan"), 0.2], False, kind="falsifier")["result"] == "undetermined"
