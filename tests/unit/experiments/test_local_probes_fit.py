"""The numerics of the local-probe stage (experiments/local_probes_fit.py) on inputs with known answers.

The toy: a patch of a sheet x = T u + sum_a w_a n_a (1/2) u^T Q_a u that bends in two known patterns with distinct
strengths, and no scatter off it. There the normal coordinate n_a . x is the sheet's height exactly, so a refit along
the normal directions can make any curvature in the sheet's patterns, and its fitted bends t_a w_a are the label's
unread curvature in those patterns."""

import numpy as np
import pytest

from curvyprobes.experiments import local_probes_fit as lf
from curvyprobes.experiments import real_r1_fit as rf
from curvyprobes.geometry.local_fit import ii_frames, sym_unflatten


D_CHART, M, D_AMB = 3, 6, 12
TOY = lf.LocalConfig(
    r1=rf.R1Config(n_splits=3, min_finite=200, bands=((0, 2), (2, 3), (3, 6)), strong=(0, 2), weak=(2, 6))
)
WEIGHTS = np.array([2.0, 0.7])


def _sheet(seed=0, n=3000, s=0.3):
    """The toy patch: X (n, D), its frames (Q, s, V, U as ``bending_frames`` returns them) and the chart u."""
    rng = np.random.default_rng(seed)
    V0 = np.linalg.qr(rng.standard_normal((M, M)))[0]
    patterns = sym_unflatten(V0[:, :2].T, D_CHART)
    frame = np.linalg.qr(rng.standard_normal((D_AMB, D_AMB)))[0]
    T, Nrm = frame[:, :D_CHART], frame[:, D_CHART : D_CHART + 2]
    u = s * rng.standard_normal((n, D_CHART)) + 0.2 * s  # off-centre, as real patches are
    h = 0.5 * np.einsum("ni,aij,nj->na", u, patterns, u) * WEIGHTS
    X = u @ T.T + h @ Nrm.T
    J = T[None]
    Hess = np.einsum("a,da,aij->dij", WEIGHTS, Nrm, patterns)[None]
    image = frame[:, -1][None]  # a radial direction the sheet does not use
    return X, lf.bending_frames(J, Hess, image), u, rng


def test_bending_frames_are_ii_frames_plus_the_normal_directions():
    rng = np.random.default_rng(1)
    J = rng.standard_normal((4, D_AMB, D_CHART))
    Hess = rng.standard_normal((4, D_AMB, D_CHART, D_CHART))
    Hess = Hess + Hess.transpose(0, 1, 3, 2)
    image = rng.standard_normal((4, D_AMB))
    Qj = np.linalg.qr(J)[0]
    image = image - np.einsum("bdk,bk->bd", Qj, np.einsum("bdk,bd->bk", Qj, image))  # radial, so normal to the sheet
    got = lf.bending_frames(J, Hess, image)
    ref = ii_frames(J, Hess, image, radial=True, traceless=False)
    for key in ("Q", "s", "V"):
        np.testing.assert_allclose(got[key], ref[key], atol=1e-12)
    # U diag(s) V^T is the in-sphere II: n_k carries the bending s_k V_k, and is orthogonal to the tangent frame
    np.testing.assert_allclose(np.einsum("bdk,bdj->bkj", got["U"], got["Q"]), 0.0, atol=1e-10)


def test_the_toy_sheet_bends_along_its_normals_with_its_weights():
    X, fr, u, rng = _sheet()
    np.testing.assert_allclose(fr["s"][0, :2], WEIGHTS, atol=1e-12)
    np.testing.assert_allclose(fr["s"][0, 2:], 0.0, atol=1e-12)
    heights = (lf.heights(u) @ fr["V"][0][:, :2]) * fr["s"][0, :2]
    np.testing.assert_allclose(X @ fr["U"][0][:, :2], heights, atol=1e-10)  # n_k . x is the height, sign included


def test_loo_ridge_is_exact_leave_one_out():
    rng = np.random.default_rng(2)
    F = rng.standard_normal((60, 5))
    R = F @ rng.standard_normal((5, 2)) + rng.standard_normal((60, 2))
    grid = (0.3, float("inf"))
    fit = lf.loo_ridge(F, R, grid)
    for col in range(2):
        brute = []
        for alpha in grid:
            err = 0.0
            for i in range(60):
                keep = np.arange(60) != i
                Fk, rk = F[keep], R[keep, col]
                if np.isinf(alpha):
                    pred = rk.mean()
                else:
                    mF, mr = Fk.mean(0), rk.mean()
                    w = np.linalg.solve((Fk - mF).T @ (Fk - mF) + alpha * np.eye(5), (Fk - mF).T @ (rk - mr))
                    pred = (F[i] - mF) @ w + mr
                err += (R[i, col] - pred) ** 2
            brute.append(err)
        assert fit["arg"][col] == int(np.argmin(brute))
    assert fit["arg"][0] == 0  # a real signal: the finite penalty wins


def test_loo_ridge_chooses_no_correction_for_pure_noise_mostly():
    rng = np.random.default_rng(3)
    F = rng.standard_normal((300, 20))
    fit = lf.loo_ridge(F, rng.standard_normal((300, 40)), lf.LocalConfig().grid)
    assert np.isinf(np.array(lf.LocalConfig().grid)[fit["arg"]]).mean() > 0.5


def test_curvature_block_has_no_chart_affine_part_on_the_training_rows():
    X, fr, u, rng = _sheet()
    A = np.concatenate([np.ones((len(u), 1)), u], axis=1)
    train = rng.permutation(len(u))[:1000]
    F, scale = lf.curvature_block(X @ rng.standard_normal((D_AMB, 4)), A, train)
    np.testing.assert_allclose(A[train].T @ F[train], 0.0, atol=1e-8)
    assert (F[train] ** 2).mean() == pytest.approx(1.0) and scale > 0


def test_split_gain_returns_known_parts_and_adds_up():
    X, fr, u, rng = _sheet()
    Qa, Qq = lf.chart_bases(u)
    a = Qa @ rng.standard_normal(Qa.shape[1])
    c = Qq[:, Qa.shape[1] :] @ rng.standard_normal(Qq.shape[1] - Qa.shape[1])
    o = rng.standard_normal(len(u))
    o = o - Qq @ (Qq.T @ o)
    D = np.column_stack([a + c + o])
    rows = np.arange(len(u))
    got = lf.split_gain(D, np.zeros_like(D), D, rows, (Qa, Qq))  # on all rows the parts are orthogonal: exact
    np.testing.assert_allclose(got[:, 0], [a @ a, c @ c, o @ o], rtol=1e-10)
    y = D + rng.standard_normal(D.shape)
    half = rows[:1500]
    got = lf.split_gain(y[half], np.zeros((1500, 1)), D, half, (Qa, Qq))
    assert got.sum() == pytest.approx(((y[half]) ** 2).sum() - ((y[half] - D[half]) ** 2).sum())


def _arms(X, fr, Y, P, cfg=TOY, position=0):
    return lf.anchor_arms(X, fr["Q"][0], fr["s"][0], fr["V"][0], fr["U"][0], Y, P, np.ones(len(X), bool), position, cfg)


def test_a_label_the_optimal_probe_reads_gains_nothing_from_any_refit():
    X, fr, u, rng = _sheet(seed=4)
    y = X @ rng.standard_normal(D_AMB) + 0.3 * rng.standard_normal(len(X))
    design = np.c_[np.ones(len(X)), X]
    lin = design @ np.linalg.lstsq(design, y, rcond=None)[0]  # the probe is the label's least-squares linear fit
    out = _arms(X, fr, y[:, None], lin[None, :, None])
    gain = out["gain"][0, :, :, 0].sum(1) / out["sst"][0]
    assert np.all(gain < 0.003)  # nothing to find: at most a finite-sample loss
    assert np.all(np.abs(out["unread"][0, :, 0]) < 0.02 * out["curved"][0] + 1e-6)


def test_the_refits_recover_curvature_the_probe_misses_and_the_bends_match_it():
    X, fr, u, rng = _sheet(seed=5)
    lin = X @ rng.standard_normal(D_AMB)
    H = sym_unflatten(fr["V"][0][:, 0] * 0.8 - fr["V"][0][:, 1] * 0.6, D_CHART)  # in the sheet's two patterns
    q = 0.5 * np.einsum("ni,ij,nj->n", u, H, u)
    y = lin + 3.0 * q + 0.05 * rng.standard_normal(len(X))
    out = _arms(X, fr, y[:, None], lin[None, :, None])
    r2 = 1.0 - out["sse"][0, :, 0] / out["sst"][0]
    i = {name: lf.ARMS.index(name) for name in lf.ARMS}
    for name in lf.REFITS:
        assert r2[i[name]] > r2[i["level"]] + 0.5 * out["curved"][0] / (out["sst"][0] / (2 * TOY.r1.n_splits * 1500))
        f = lf.REFITS.index(name)
        straight, curved, off = out["gain"][0, f, :, 0]
        assert abs(straight) < 0.05 * curved and abs(off) < 0.05 * curved
        realised = curved / out["sst"][0]
        predicted = (out["unread"][0, i["level"], 0] - out["unread"][0, i[name], 0]) / (
            out["sst"][0] / (2 * TOY.r1.n_splits * 1500)
        )
        assert realised == pytest.approx(predicted, rel=0.1)
    # the bend refit's fitted bends t_k s_k are the optimal probe's unread pattern amounts, pooled cross-fit ratio 1
    num, den = out["bend_vs_unread"][0, :, 0]
    assert num / den == pytest.approx(1.0, abs=0.1)


def test_held_out_shares_of_a_scattered_sheet():
    """Normal coordinates that are the decoder's heights plus scatter off the sheet: held out, the decoder's height
    explains the in-sample share, and so does any chart quadratic, by least squares or ridge, up to a small fitting
    cost (six monomials on 1,500 rows)."""
    X, fr, u, rng = _sheet(seed=7)
    U = fr["U"][0][:, :2]
    h = (X - X.mean(0)) @ U
    Xs = X + (0.5 * h.std(0) * rng.standard_normal((len(X), 2))) @ U.T  # scatter along the two used normals only
    f = {k: v[0] for k, v in fr.items()}
    inside = lf.normal_shares(Xs, f["Q"], f["s"], f["V"], f["U"])[0, :2]
    height, plain, ridge = lf.heldout_shares(Xs, f["Q"], f["s"], f["V"], f["U"], 0, TOY)[:, :2]
    assert np.all(inside > 0.5) and np.allclose(height, inside, atol=0.03)
    assert np.all(plain <= height + 0.005) and np.all(np.abs(ridge - height) < 0.02) and np.all(plain > height - 0.02)


def test_the_optimal_arms_sums_are_stage_r1s():
    X, fr, u, rng = _sheet(seed=6)
    y = (
        X @ rng.standard_normal(D_AMB)
        + 0.5 * np.einsum("ni,ij,nj->n", u, np.eye(D_CHART), u)
        + 0.1 * rng.standard_normal(len(X))
    )
    P = np.stack([0.9 * y + 0.05 * rng.standard_normal(len(y)), 0.5 * y])[:, :, None]
    out = _arms(X, fr, y[:, None], P)
    ref = rf.anchor_sums(X, fr["Q"][0], fr["V"][0], y[:, None], P, np.eye(1), np.ones(len(y), bool), 0, TOY.r1)
    views = TOY.r1.views(M)
    np.testing.assert_allclose(out["HH"], rf.to_views(ref["HH"], views), rtol=1e-8, atol=1e-14)
    np.testing.assert_allclose(out["N"][:, 0], rf.to_views(ref["N"], views), rtol=1e-8, atol=1e-14)
    np.testing.assert_allclose(out["KK"][:, 0], rf.to_views(ref["KK"], views), rtol=1e-8, atol=1e-14)


def test_an_anchor_with_too_few_finite_rows_is_none():
    X, fr, u, rng = _sheet(n=400)
    y = X @ rng.standard_normal(D_AMB)
    finite = np.zeros(len(y), bool)
    finite[:150] = True
    assert (
        lf.anchor_arms(X, fr["Q"][0], fr["s"][0], fr["V"][0], fr["U"][0], y[:, None], y[None, :, None], finite, 0, TOY)
        is None
    )


def test_stack_anchors_fills_missing_anchors():
    X, fr, u, rng = _sheet(n=400)
    y = X @ rng.standard_normal(D_AMB)
    one = _arms(X, fr, y[:, None], y[None, :, None])
    got = lf.stack_anchors([one, None], one)
    assert np.isnan(got["sse"][1]).all() and (got["arg"][1] == 0).all()
    np.testing.assert_array_equal(got["sse"][0], one["sse"])


def test_the_default_constants_are_the_preregistered_ones():
    cfg = lf.LocalConfig()
    assert cfg.grid[0] == pytest.approx(0.01) and cfg.grid[-2] == pytest.approx(1e4) and np.isinf(cfg.grid[-1])
    assert len(cfg.grid) == 14
    assert cfg.r1 == rf.R1Config()
    assert lf.ARMS == ("optimal", "level", "bend", "sheet", "quad")


def test_loo_ridge_breaks_a_tie_toward_no_correction():
    rng = np.random.default_rng(7)
    fit = lf.loo_ridge(rng.standard_normal((50, 4)), np.full((50, 2), 3.0), lf.LocalConfig().grid)
    assert (fit["arg"] == len(lf.LocalConfig().grid) - 1).all()  # a constant residual: every penalty ties


def test_a_patch_with_missing_label_rows_gives_finite_sums_and_stage_r1s():
    X, fr, u, rng = _sheet(seed=8, n=800)
    y = X @ rng.standard_normal(D_AMB) + 0.5 * np.einsum("ni,ij,nj->n", u, np.eye(D_CHART), u)
    y = y + 0.1 * rng.standard_normal(len(y))
    finite = np.ones(len(y), bool)
    finite[rng.permutation(len(y))[:40]] = False
    Y = np.where(finite, y, np.nan)[:, None]
    P = np.stack([np.where(finite, 0.9 * y, np.nan), np.where(finite, 0.5 * y, np.nan)])[:, :, None]
    out = lf.anchor_arms(X, fr["Q"][0], fr["s"][0], fr["V"][0], fr["U"][0], Y, P, finite, 0, TOY)
    for key, value in out.items():
        assert np.isfinite(value).all(), key  # a missing row must not reach any sum
    ref = rf.anchor_sums(X, fr["Q"][0], fr["V"][0], Y, P, np.eye(1), finite, 0, TOY.r1)
    views = TOY.r1.views(M)
    np.testing.assert_allclose(out["HH"], rf.to_views(ref["HH"], views), rtol=1e-8, atol=1e-14)
    np.testing.assert_allclose(out["N"][:, 0], rf.to_views(ref["N"], views), rtol=1e-8, atol=1e-14)
