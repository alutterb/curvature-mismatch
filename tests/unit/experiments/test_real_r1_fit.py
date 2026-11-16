"""The numerics of stage R1 (experiments/real_r1_fit.py) on inputs with known answers.

The toy: one patch of a sheet that bends in two known patterns, with the whole patch as the data. A label that is
linear in the ambient coordinates has the curvature K = sum_a (v . n_a) Q_a in the chart, and a probe near least
squares reproduces it, so the capture is 1. Adding a chart quadratic gamma (1/2) u^T H u in a pattern H the sheet
does not bend in gives the label curvature the probe cannot have: the capture over all patterns falls to
|K|^2 / (|K|^2 + gamma^2 |H|^2), stays 1 in the sheet's own patterns and is 0 in the pattern of H."""

import numpy as np
import pytest
from _planted_sheet import flat, orthonormal_patterns, patch

from curvyprobes.experiments import real_r1_fit as rf
from curvyprobes.geometry.algebra import quad_design
from curvyprobes.geometry.local_fit import sym_unflatten
from curvyprobes.probes.alpha_star import oof_fold_alphas
from curvyprobes.probes.ridge import oof_ridge_predictions


D_CHART, M = 3, 6
TOY = rf.R1Config(n_splits=3, min_finite=200, bands=((0, 2), (2, 3), (3, 6)), strong=(0, 2), weak=(2, 6))
OLS = [(1e-8,) * TOY.n_folds]


def _sheet(seed=0, n=4000):
    """A two-pattern sheet, its tangent frame and a pattern basis V whose first two columns are the sheet's patterns."""
    rng = np.random.default_rng(seed)
    patterns, V = orthonormal_patterns(rng, D_CHART, 2)
    X, T, u = patch(patterns, n=n, seed=seed)
    return X, T, u, patterns, V, rng


def _capture(sums, view, target=0, a=0):
    views = TOY.views(M)
    return rf.to_views(sums["N"], views)[a, target, view] / rf.to_views(sums["HH"], views)[target, view]


def test_components_recover_a_quadratic_on_a_half_and_under_a_mask():
    rng = np.random.default_rng(1)
    u = rng.standard_normal((300, D_CHART))
    S = rng.standard_normal((D_CHART, D_CHART))
    S = S + S.T
    V = np.linalg.qr(rng.standard_normal((M, M)))[0]
    y = 0.5 * np.einsum("ni,ij,nj->n", u, S, u) + u @ rng.standard_normal(D_CHART) + 0.7
    rows = rng.permutation(300)[:150]
    got = rf.components(quad_design(u[rows]), y[rows, None], V)
    np.testing.assert_allclose(got[:, 0], V.T @ flat(S), atol=1e-9)


def test_components_are_linear_in_the_columns():
    rng = np.random.default_rng(2)
    A = quad_design(rng.standard_normal((200, D_CHART)))
    T = rng.standard_normal((200, 3))
    V = np.linalg.qr(rng.standard_normal((M, M)))[0]
    w = np.array([0.3, -1.2, 2.0])
    np.testing.assert_allclose(rf.components(A, T @ w[:, None], V)[:, 0], rf.components(A, T, V) @ w, atol=1e-10)


def test_half_rows_split_every_neighbour_once_and_depend_on_the_position_only():
    a = rf.half_rows(100, 7, 3, 4)
    assert a.shape == (4, 2, 50)
    for split in a:
        assert sorted(np.concatenate(split).tolist()) == list(range(100))
    np.testing.assert_array_equal(a, rf.half_rows(100, 7, 3, 4))
    assert not np.array_equal(a, rf.half_rows(100, 7, 4, 4))
    assert not np.array_equal(a[0], a[1])


def test_a_prediction_that_is_a_times_the_label_reads_a_in_every_view():
    X, T, u, patterns, V, rng = _sheet()
    y = (X @ rng.standard_normal(X.shape[1]))[:, None]
    sums = rf.anchor_sums(X, T, V, y, np.stack([0.4 * y]), np.eye(1), np.ones(len(y), bool), 0, TOY)
    views = TOY.views(M)
    N, HH, KK = (rf.to_views(sums[k], views) for k in ("N", "HH", "KK"))
    signal = [0, 3, 5]  # the views that hold the sheet's patterns; elsewhere the label has no curvature to divide by
    np.testing.assert_allclose(N[0, 0, signal] / HH[0, signal], 0.4, atol=1e-12)
    np.testing.assert_allclose(KK[0, 0], 0.16 * HH[0], rtol=1e-10, atol=1e-20)


def test_a_linear_label_reads_one_and_its_curvature_is_the_sheets():
    X, T, u, patterns, V, rng = _sheet()
    v = rng.standard_normal(X.shape[1])
    y = (X @ v)[:, None]
    P = rf.oof_probe(X, y, OLS, TOY)
    sums = rf.anchor_sums(X, T, V, y, P, np.eye(1), np.ones(len(y), bool), 0, TOY)
    for view in (0, 3, 5):  # the sheet's two patterns, the strong view, all patterns
        assert _capture(sums, view) == pytest.approx(1.0, abs=1e-6)
    K = np.einsum("a,aij->ij", _normal_weights(X, T, u, patterns, v), patterns)
    energy = rf.to_views(sums["HH"], TOY.views(M))[0, 5]
    assert energy == pytest.approx((K**2).sum(), rel=0.02)


def _normal_weights(X, T, u, patterns, v):
    """v . n_a for the sheet's normal directions n_a, read off the sheet itself: X = u T^T + heights N^T."""
    heights = 0.5 * np.einsum("ni,aij,nj->na", u, patterns, u)
    N = np.linalg.lstsq(heights, X - u @ T.T, rcond=None)[0].T  # (D, c)
    return v @ N


def test_a_label_with_curvature_of_its_own_reads_the_known_share_with_and_without_noise():
    X, T, u, patterns, V, rng = _sheet(seed=3, n=6000)
    v = rng.standard_normal(X.shape[1])
    H = np.zeros(M)
    H[2] = 1.0  # the third basis pattern: the sheet does not bend in it
    Hm = sym_unflatten(V @ H, D_CHART)
    K = np.einsum("a,aij->ij", _normal_weights(X, T, u, patterns, v), patterns)
    gamma = 0.8 * np.linalg.norm(K)
    clean = X @ v + gamma * 0.5 * np.einsum("ni,ij,nj->n", u, Hm, u)
    want = (K**2).sum() / ((K**2).sum() + gamma**2)
    noise = 0.5 * clean.std() * np.random.default_rng(5).standard_normal(len(clean))
    for y, tol in ((clean, 0.03), (clean + noise, 0.12)):
        P = rf.oof_probe(X, y[:, None], OLS, TOY)
        sums = rf.anchor_sums(X, T, V, y[:, None], P, np.eye(1), np.ones(len(y), bool), 0, TOY)
        assert _capture(sums, 5) == pytest.approx(want, abs=tol)  # all patterns
        assert _capture(sums, 0) == pytest.approx(1.0, abs=tol)  # the sheet's own patterns
        assert abs(_capture(sums, 1)) < tol  # the pattern of H: the probe has no curvature there


def test_the_twin_of_a_linear_label_reads_one_through_the_mix():
    X, T, u, patterns, V, rng = _sheet(seed=4, n=6000)
    s = X @ rng.standard_normal(X.shape[1])
    cols = np.column_stack([s, rf.noise_columns(len(s), [(11, j) for j in range(3)])])
    preds = rf.oof_probe(X, cols, OLS, TOY)
    sigmas = rf.matched_sigmas(cols, preds[0], 0.7)
    mix = rf.twin_mix(sigmas, with_label=False)
    sums = rf.anchor_sums(X, T, V, cols, preds, mix, np.ones(len(s), bool), 0, TOY)
    views = TOY.views(M)
    N, HH = rf.to_views(sums["N"], views)[0], rf.to_views(sums["HH"], views)
    assert N[0, 5] / HH[0, 5] == pytest.approx(1.0, abs=1e-6)  # the noise-free linear part
    assert N[1:, 5].sum() / HH[1:, 5].sum() == pytest.approx(1.0, abs=0.1)  # its noisy copies, pooled
    direct = rf.anchor_sums(X, T, V, cols @ mix[1][:, None], preds @ mix[1][:, None], np.eye(1), np.ones(len(s), bool), 0, TOY)
    np.testing.assert_allclose(direct["HH"][0], sums["HH"][1], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(direct["N"][0, 0], sums["N"][0, 1], rtol=1e-9, atol=1e-12)


def test_oof_probe_is_the_papers_probe_with_fold_penalties_and_missing_rows():
    rng = np.random.default_rng(6)
    X = rng.standard_normal((400, 8))
    y = X @ rng.standard_normal(8) + 0.5 * rng.standard_normal(400)
    y[rng.permutation(400)[:37]] = np.nan
    fin = np.isfinite(y)
    fold_alphas = (0.3, 1.0, 0.3, 3.0, 0.3)
    got = rf.oof_probe(X[fin], y[fin, None], [(5.0,) * 5, fold_alphas], TOY)[:, :, 0]
    np.testing.assert_allclose(got[0], oof_ridge_predictions(X[fin], y[fin], 5.0, 5, TOY.fold_seed), atol=1e-8)
    np.testing.assert_allclose(got[1], oof_fold_alphas(X, y, fold_alphas, 5, TOY.fold_seed)[fin], atol=1e-8)
    with pytest.raises(ValueError, match="fold penalties"):
        rf.oof_probe(X[fin], y[fin, None], [(1.0, 2.0)], TOY)


def test_noise_sd_gives_the_twin_the_target_r2():
    rng = np.random.default_rng(8)
    X = rng.standard_normal((1500, 6))
    cols = np.column_stack([X @ rng.standard_normal(6), rf.noise_columns(1500, [(3, 0), (3, 1)])])
    preds = rf.oof_probe(X, cols, [(0.1,) * 5], TOY)
    for j, sigma in enumerate(rf.matched_sigmas(cols, preds[0], 0.62), start=1):
        assert rf.r2(cols[:, 0] + sigma * cols[:, j], preds[0][:, 0] + sigma * preds[0][:, j]) == pytest.approx(0.62, abs=1e-6)
    with pytest.raises(ValueError, match="already below the target"):
        rf.noise_sd(cols[:, 0], 0.5 * preds[0][:, 0], cols[:, 1], preds[0][:, 1], 0.99)


def test_twin_mix_orders_the_targets():
    np.testing.assert_array_equal(rf.twin_mix(np.array([2.0, 3.0]), with_label=True), [[1, 0, 0, 0], [0, 1, 0, 0], [0, 1, 2, 0], [0, 1, 0, 3]])
    np.testing.assert_array_equal(rf.twin_mix(np.array([2.0, 3.0]), with_label=False), [[1, 0, 0], [1, 2, 0], [1, 0, 3]])


def test_an_anchor_with_too_few_finite_neighbours_is_nan():
    X, T, u, patterns, V, rng = _sheet(n=600)
    y = (X @ rng.standard_normal(X.shape[1]))[:, None]
    finite = np.zeros(len(y), bool)
    finite[:150] = True
    sums = rf.anchor_sums(X, T, V, y, np.stack([y]), np.eye(1), finite, 0, TOY)
    assert all(np.isnan(v).all() for v in sums.values())
    assert np.isfinite(rf.anchor_sums(X, T, V, y, np.stack([y]), np.eye(1), ~finite, 0, TOY)["HH"]).all()


def test_gate_directions_are_unit_principal_then_random():
    rng = np.random.default_rng(9)
    X = rng.standard_normal((500, 10)) * np.arange(10, 0, -1)
    cfg = rf.R1Config(gate_principal=(0, 2), gate_n_random=3)
    dirs = rf.gate_directions(X, cfg)
    assert dirs.shape == (10, 5)
    np.testing.assert_allclose(np.linalg.norm(dirs, axis=0), 1.0, atol=1e-12)
    assert abs(dirs[0, 0]) > 0.9 and abs(dirs[2, 1]) > 0.9  # the first and the third largest variance
    np.testing.assert_array_equal(dirs, rf.gate_directions(X, cfg))


def test_the_default_constants_are_the_preregistered_ones():
    cfg = rf.R1Config()
    assert (cfg.n_splits, cfg.split_seed, cfg.min_finite) == (5, 20261201, 1024)
    assert cfg.bands == ((0, 1), (1, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 100), (100, 136))
    assert (cfg.strong, cfg.weak) == ((0, 16), (100, 136))
    assert (cfg.alpha_fixed, cfg.alpha_ols) == (100.0, 1e-3)
    assert cfg.gate_principal == (0, 1, 3, 7, 15, 31, 63, 127)
    assert (cfg.gate_n_random, cfg.gate_n_draws, cfg.gate_dir_seed, cfg.gate_noise_seed) == (8, 4, 20261202, 20261203)
    assert (cfg.gate_tol_clean, cfg.gate_tol_all, cfg.gate_tol_band) == (0.01, 0.05, 0.10)
    assert (cfg.n_twins, cfg.twin_seed) == (8, 20261204)
    assert cfg.views(136)[-3:] == ((0, 16), (100, 136), (0, 136))
