"""experiments/witness_signflip.py: test B as a sign-flip randomisation (spec docs/superpowers/specs/2026-10-20-affine-
witness-design.md, Amendment 1, A2 and A3's identities): the draws reproduce the projection computed directly, all-plus
signs reproduce the observed U and V, the p-value counts ties and NaN draws against rejection, the misfit-free variance
matches per-ball fits, and the randomisation is not anti-conservative under a symmetric-noise affine null."""

from typing import Dict

import numpy as np
import pytest
from _witness_cloud import graph_cloud

from curvyprobes.experiments import witness_signflip as sf
from curvyprobes.experiments.witness_inference import binomial_flag
from curvyprobes.geometry import witness_local as wl
from curvyprobes.geometry import witness_operator as wo


@pytest.fixture(scope="module")
def cl() -> Dict[str, object]:
    c = graph_cloud()
    op = c["op"]
    X = np.asarray(c["X"])
    z = np.asarray(c["z"])
    rng = np.random.default_rng(11)
    y = z[:, 0] + 0.7 * z[:, 1] ** 2 + 0.05 * rng.standard_normal(len(z))
    B = wo.stacked(wo.apply(op, X))
    cs = wo.column_space(B)
    h = wo.stacked(wo.apply(op, (y - y.mean())[:, None]))[:, 0]
    w = np.linalg.lstsq(np.column_stack([np.ones(len(y)), X]), y, rcond=None)[0][1:] * 0.9
    ls = sf.ls_residual(X, y)
    T_r = wo.stacked(wo.apply(op, ls["r"][:, None]))[:, 0]
    return {**c, "y": y, "B": B, "Q": cs["Q"], "h": h, "w": w, "ls": ls, "b_fix": h - T_r - B @ w}


def test_signflip_draws_reproduce_direct_projection(cl):
    op, Q, r, b_fix, B, w, h = cl["op"], cl["Q"], cl["ls"]["r"], cl["b_fix"], cl["B"], cl["w"], cl["h"]
    S = np.random.default_rng(2).choice([-1.0, 1.0], size=(op.n_A, 3))
    U, V = sf.signflip_fields(op, Q, r, S, b_fix)
    beta = cl["ls"]["beta"][1:]
    for j in range(3):
        T = wo.stacked(wo.apply(op, (r * S[:, j])[:, None]))[:, 0]
        p = wo.project(Q, T, T + B @ (beta - w))  # the affine part from the explicit weights, not b_fix
        assert np.allclose(U[:, j], p["U"], atol=1e-12 * np.abs(p["U"]).max())
        assert np.allclose(V[:, j], p["V"], atol=1e-9 * np.abs(p["V"]).max())
    U1, V1 = sf.signflip_fields(op, Q, r, np.ones((op.n_A, 1)), b_fix)
    frozen = wo.project(Q, h, h - B @ w)
    scale = np.linalg.norm(h) + np.linalg.norm(B @ w)
    assert np.linalg.norm(U1[:, 0] - frozen["U"]) <= 1e-9 * scale
    assert np.linalg.norm(V1[:, 0] - frozen["V"]) <= 1e-9 * scale


def test_pvalue_counts_ties_and_nans(cl, monkeypatch):
    op, Q, r, b_fix = cl["op"], cl["Q"], cl["ls"]["r"], cl["b_fix"]
    b = len(op.r)
    seq = iter([0.1] + [0.1, -0.5, 0.3, float("nan"), 0.2])
    monkeypatch.setattr(sf, "_rho", lambda *a, **k: next(seq))
    out = sf.signflip_test(op, Q, r, b_fix, np.zeros((b, 1)), np.zeros(b), np.ones(b, bool), 5, (0, 0), batch=2)
    assert out["rho"] == 0.1 and out["n_nan"] == 1
    n_le, n_nan = 2, 1  # the tie 0.1 and -0.5; the NaN draw
    assert out["p"] == pytest.approx((1 + n_le + n_nan) / 6)
    assert out["reject"] is False


def test_misfit_free_var_matches_loop(cl):
    op, X, Xn, zn = cl["op"], np.asarray(cl["X"]), np.asarray(cl["X_new"]), np.asarray(cl["z_new"])
    z = np.asarray(cl["z"])
    S = wo.membership(Xn, op.anchor_x, op.r)
    designs = wl.ball_designs(op, Xn, S)
    rng = np.random.default_rng(4)
    out = {}
    for name, f in (("quad", lambda q: 0.5 * q[:, 0] ** 2), ("cubic", lambda q: 2.0 * q[:, 0] ** 3)):
        y = f(z) + 0.1 * rng.standard_normal(len(z))
        yn = f(zn) + 0.1 * rng.standard_normal(len(zn))
        coefs = wl.local_coefs(op, y - y.mean())[:, :, 0]
        v = sf.misfit_free_var(designs, coefs, yn - y.mean())
        for a in np.flatnonzero(op.eligible).tolist():
            rows, cols = op.rows[a], S.indices[S.indptr[a] : S.indptr[a + 1]]
            c = np.linalg.lstsq(op.phi(a, X[rows]), y[rows] - y.mean(), rcond=None)[0]
            assert np.isclose(v[a], np.var(yn[cols] - y.mean() - op.phi(a, Xn[cols]) @ c), rtol=1e-8)
        out[name] = np.nanmedian(v)
    assert out["quad"] == pytest.approx(0.01, rel=0.35)
    assert out["cubic"] > out["quad"]


def test_ls_residual_maker_matches_lstsq(cl):
    X, y = np.asarray(cl["X"]), cl["y"]
    ls = sf.ls_residual(X, y)
    assert ls["rank"] == X.shape[1] + 1
    assert np.allclose(sf.ResidualMaker(X).resid(y), ls["r"], atol=1e-10 * np.abs(y).max())


def test_signflip_null_is_not_anticonservative(cl):
    op, Q, X = cl["op"], cl["Q"], np.asarray(cl["X"])
    Xn = np.asarray(cl["X_new"])
    S = wo.membership(Xn, op.anchor_x, op.r)
    Z_fixed = np.log(op.r)[:, None]
    keep = op.eligible.copy()
    B = wo.stacked(wo.apply(op, X))
    w0 = np.random.default_rng(9).normal(0.0, 1.0, X.shape[1])
    rej = 0
    n_real = 150
    for i in range(n_real):
        rng = np.random.default_rng(np.random.SeedSequence(77, spawn_key=(i,)))
        y = X @ w0 + 0.2 * rng.standard_normal(len(X))
        yn = Xn @ w0 + 0.2 * rng.standard_normal(len(Xn))
        ls = sf.ls_residual(X, y)
        w = ls["beta"][1:]
        h = wo.stacked(wo.apply(op, (y - y.mean())[:, None]))[:, 0]
        T_r = wo.stacked(wo.apply(op, ls["r"][:, None]))[:, 0]
        e = yn - Xn @ w - ls["beta"][0]
        mse = (S @ e**2) / np.maximum(S @ np.ones(len(yn)), 1)
        out = sf.signflip_test(op, Q, ls["r"], h - T_r - B @ w, Z_fixed, -mse, keep, 99, (i,), level=0.05)
        rej += int(out["reject"])
    assert not binomial_flag(rej, n_real, 0.05)["flag"]
    assert rej / n_real <= 0.10
