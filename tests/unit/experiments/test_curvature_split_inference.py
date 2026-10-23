"""experiments/curvature_split.py: the calibration on planted fields, the Haar and permutation nulls, the block
bootstrap, and the bias correction."""
import numpy as np
import pytest
from _split_sheet import CFG, Sheet, stack

from curvyprobes.experiments import curvature_split as ks
from curvyprobes.stats import block_weights


@pytest.fixture(scope="module")
def fitted():
    sh = Sheet()
    y = sh.label()
    ok = np.isfinite(y)
    h = [ks.label_fits(sh.X, y, ok, sh.a, sh.Q, sh.frozen["halves"][p], CFG) for p in (0, 1)]
    valid = ok[sh.a] & np.isfinite(h[0]).all(axis=(0, 1, 3)) & np.isfinite(h[1]).all(axis=(0, 1, 3))
    nulls = ks.null_draws(valid, sh.panel["distances"][:, -1], 2, CFG)
    z, _, _ = sh.sums(y, nulls=nulls)
    return sh, y, z, nulls, valid


def _calibrate(fitted, rule):
    from dataclasses import replace

    sh, y, z, _, _ = fitted
    cfg = replace(CFG, calibration_rule=rule)
    W = sh.probes(y, 100.0)
    out = []
    for v in (0, 1):
        G, r, s = (stack(z, v, k) for k in ("G", "r", "s"))
        real = ks.split_over_combos(G, r[:, None], s[:, None], W, sh.frozen["halvings"], cfg)
        c = ks.full_fit(G.sum(axis=0), r.sum(axis=0)[None], s.sum(axis=0)[None], cfg)["v"][0]
        fits = [ks.full_fit(G[p], r[p][None], s[p][None], cfg, 1 + p) for p in (0, 1)]
        c_part, lam_part = np.stack([f["v"][0] for f in fits]), np.array([f["lam"][0] for f in fits])
        E_real, UE_real = float(real["E"][:, 0, 0].sum()), float(real["U"][:, 0, 0].sum())
        out.append(ks.calibrate(z, v, G, W, sh.frozen["halvings"], cfg, c, c_part, lam_part, E_real, UE_real))
    return out


def test_the_calibration_recovers_u_true_on_the_sheet_under_the_revised_rule(fitted):
    """The spec's sheet check (0.05 at every t), with the planted noise at a half fit's full variance (review C1) and
    the revised rule (review C2, I1: bias in energy units against max(E_pl, E_real), t = 1 at the real unreachable
    energy). Planning: full 0.034 / 0.029 / 0.013 / 0.005, traceless 0.000 / -0.001 / -0.001 / 0.003."""
    for v, cb in enumerate(_calibrate(fitted, "revised")):
        assert cb["U_true"][0] == 0.0 and np.all(np.diff(cb["U_true"]) > 0)
        assert np.abs(cb["bias"]).max() < 0.05, (v, cb["bias"])
        assert abs(cb["E_pl_over_E_real"][2] - 1.0) < 0.2  # t = 1 is at the real label's scale
        assert max(cb["reachable_fraction"]) < 0.02  # the planted U field is (almost) off the span: U_true is a truth


def test_the_spec_share_gate_misses_t0_on_the_sheet_with_full_scale_noise(fitted):
    """A finding, pinned: under the spec rule the full-variant share bias at t = 0 is 0.059, above the spec's own sheet
    tolerance 0.05, once the planted noise has a half fit's full variance (review C1); t > 0 stay within it. This is
    why the gate rule is a user decision (review C2); the test changes only if the estimator does."""
    full, traceless = _calibrate(fitted, "spec")
    assert full["t_scale"] == 1.0 and 0.05 < full["bias"][0] < 0.07
    assert np.abs(full["bias"][1:]).max() < 0.05 and np.abs(traceless["bias"]).max() < 0.05
    assert np.allclose(full["bias"], full["share_bias"])


def test_the_null_draws(fitted):
    sh, _, _, (haar, perm, signs), valid = fitted
    b = valid.size
    assert haar.shape == (CFG.n_haar, b, 2, 2) and np.allclose(np.einsum("kbji,kbjl->kbil", haar, haar), np.eye(2))
    radius = sh.panel["distances"][:, -1]
    edges = np.quantile(radius[valid], np.linspace(0, 1, CFG.n_radius_bins + 1)[1:-1])
    bins = np.searchsorted(edges, radius)
    for k in range(3):
        assert np.array_equal(np.sort(perm[k]), np.arange(b)) and np.array_equal(bins[perm[k]], bins)
        assert valid[perm[k]][valid].all() and (perm[k][~valid] == np.flatnonzero(~valid)).all()
    assert signs.shape == (2, b, CFG.n_splits, 2) and set(np.unique(signs)) == {-1.0, 1.0}


def test_haar_keeps_the_gram_and_with_identity_rotations_gives_back_r(fitted):
    sh, y, z, (haar, perm, signs), valid = fitted
    eye = np.broadcast_to(np.eye(2), (1,) + haar.shape[1:]).copy()
    same = np.tile(np.arange(valid.size), (1, 1))
    z1, _, _ = sh.sums(y, nulls=(eye, same, signs))
    for v in (0, 1):
        assert np.allclose(stack(z1, v, "r_haar")[:, 0], stack(z, v, "r"))
        assert np.allclose(stack(z1, v, "r_perm")[:, 0], stack(z, v, "r"))
        assert np.allclose(stack(z1, v, "s_perm")[:, 0], stack(z, v, "s"))
        assert not np.allclose(stack(z, v, "r_haar")[:, 0], stack(z, v, "r"))


def test_the_bootstrap_with_unit_weights_is_the_point_estimate(fitted):
    sh, y, z, _, _ = fitted
    W = sh.probes(y, 100.0)
    G, r, s = stack(z, 0, "G"), stack(z, 0, "r")[:, None], stack(z, 0, "s")[:, None]
    real = ks.split_over_combos(G, r, s, W, sh.frozen["halvings"], CFG)
    ones = np.ones((2, CFG.n_blocks))
    bt = ks.bootstrap(G, r, s, W, sh.frozen["halvings"], real["lam"], ones, CFG)
    for k in ("E", "U", "L", "X"):
        assert np.allclose(bt[k][0], real[k].sum(axis=0), rtol=1e-8)
    assert bt["n_indefinite"].tolist() == [0]
    Wb = block_weights(np.arange(CFG.n_blocks), 30, seed=1)
    bt = ks.bootstrap(G, r, s, W, sh.frozen["halvings"], real["lam"], Wb, CFG)
    assert np.allclose(bt["U"] + bt["L"] + bt["X"], bt["E"]) and bt["U"].std() > 0


def test_bias_correct_maps_through_the_calibration_curve():
    est, true = np.array([0.1, 0.4, 0.7, 0.85]), np.array([0.0, 0.33, 0.67, 0.83])
    assert np.allclose(ks.bias_correct(est, est, true), true)
    assert np.isclose(ks.bias_correct(np.array(0.55), est, true), 0.5)
    assert ks.bias_correct(np.array(0.0), est, true) == 0.0  # extended below, clipped at 0
    assert np.isclose(ks.bias_correct(np.array(0.9), est, true), 0.83 + 0.05 * 0.16 / 0.15)
