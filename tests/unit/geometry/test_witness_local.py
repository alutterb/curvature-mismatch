"""geometry/witness_local.py: the within-ball curvature witness f_Q of the affine witness experiment (spec
docs/superpowers/specs/2026-10-20-affine-witness-design.md, Amendment 1, A1 and A3's identities): the curvature
mismatch of the least-squares readout is the quadratic block of the ball fits, g_a keeps a ball's curvature and drops
its tangent level and slope, the sparse map equals direct evaluation, and f_Q splits into its U and V parts."""

from typing import Dict

import numpy as np
import pytest
from test_witness_operator import cloud

from curvyprobes.geometry import witness_local as wl
from curvyprobes.geometry import witness_operator as wo


@pytest.fixture(scope="module")
def setup() -> Dict[str, object]:
    c = cloud()
    X = np.asarray(c["X"])
    mean_X = X.mean(0)
    Xc = X - mean_X
    anchors = np.asarray(c["anchors"])
    op = wo.build_operator(Xc, Xc[anchors], np.asarray(c["Q"]), np.asarray(c["r"]), np.ones(len(anchors), bool))
    z = np.asarray(c["z"])
    rng = np.random.default_rng(5)
    y = z[:, 0] + 0.8 * z[:, 1] ** 2 - 0.5 * z[:, 0] * z[:, 2] + 0.05 * rng.standard_normal(len(z))
    Phi = np.column_stack([np.ones(len(y)), X])
    beta = np.linalg.lstsq(Phi, y, rcond=None)[0]
    r = y - Phi @ beta
    B = wo.stacked(wo.apply(op, Xc))
    h = wo.stacked(wo.apply(op, (y - y.mean())[:, None]))[:, 0]
    return {
        "c": c,
        "op": op,
        "Xc": Xc,
        "y": y,
        "r": r,
        "beta": beta,
        "B": B,
        "h": h,
        "Gamma": wl.level_slope_maps(op),
        "mean_X": mean_X,
    }


def new_rows(s: Dict[str, object]) -> np.ndarray:
    """Fresh rows from the same manifold (the cloud's draws past n = 4000), centred like the operator's rows, plus one row
    far from every anchor."""
    Xn = np.asarray(cloud(n=4400)["X"])[4000:] - np.asarray(s["mean_X"])
    return np.vstack([Xn, 50.0 * np.ones((1, Xn.shape[1]))])


def test_delta_of_ls_readout_is_quadratic_block(setup):
    op, r, B, h, beta = setup["op"], setup["r"], setup["B"], setup["h"], setup["beta"]
    d, m = op.Q.shape[2], op.G2.shape[1]
    c = wl.local_coefs(op, r)[:, :, 0]
    E2 = wo.hessian_selector(d)
    via_c = np.concatenate([np.sqrt(op.pi[a]) * op.r[a] ** -2 * (E2 @ c[a]) for a in range(len(op.r))])
    delta = h - B @ beta[1:]
    assert np.allclose(via_c, delta, rtol=1e-8, atol=1e-8 * np.abs(delta).max())
    assert np.allclose(wl.coef_from_field(op, delta), c[:, 1 + d :], rtol=1e-7, atol=1e-7 * np.abs(c).max())
    assert m == d * (d + 1) // 2


def test_pure_tangent_quadratic_is_reproduced_on_one_ball(setup):
    op, Xc, Gamma = setup["op"], np.asarray(setup["Xc"]), setup["Gamma"]
    d = op.Q.shape[2]
    a = int(np.flatnonzero(op.eligible)[0])
    rows = op.rows[a]
    u = (Xc - op.anchor_x[a]) @ op.Q[a]
    rng = np.random.default_rng(3)
    H = rng.standard_normal((d, d))
    H = H + H.T
    target = 0.5 * np.einsum("ni,ij,nj->n", u, H, u)
    c = wl.local_coefs(op, target)[a, :, 0]
    g = wl.row_weights(op, Gamma, a, Xc[rows]) @ c[1 + d :]
    lead = c[: 1 + d] + Gamma[a] @ c[1 + d :]
    L = op.phi(a, Xc[rows])[:, : 1 + d]
    scale = np.abs(target[rows]).max()
    assert np.allclose(g + L @ lead, target[rows], atol=1e-10 * scale)
    proj = L @ np.linalg.lstsq(L, target[rows], rcond=None)[0]
    assert np.allclose(g, target[rows] - proj, atol=1e-10 * scale)
    affine = 0.4 + u @ rng.standard_normal(d)
    ca = wl.local_coefs(op, affine)[a, :, 0]
    ga = wl.row_weights(op, Gamma, a, Xc[rows]) @ ca[1 + d :]
    assert np.abs(ga).max() <= 1e-10 * np.abs(affine[rows]).max()


def test_fq_sparse_map_equals_direct(setup):
    op, Gamma, r = setup["op"], setup["Gamma"], setup["r"]
    d, m = op.Q.shape[2], op.G2.shape[1]
    Xn = new_rows(setup)
    S = wo.membership(Xn, op.anchor_x, op.r)
    coefs = wl.local_coefs(op, r)[:, :, 0]
    direct = wl.local_scores(op, Gamma, coefs, Xn, S)
    K = wl.fq_matrix(op, Gamma, Xn, S)
    via_map = np.asarray(K @ coefs[:, 1 + d :].ravel())
    assert np.allclose(via_map, direct["fQ"], rtol=1e-10, atol=1e-12 * np.abs(direct["fQ"]).max())
    assert direct["n_cov"][-1] == 0 and via_map[-1] == 0.0 and direct["fQ"][-1] == 0.0
    two = int(np.flatnonzero(direct["n_cov"] >= 2)[0])
    balls = [a for a in range(len(op.r)) if S[a, two] > 0]
    g = [wl.row_weights(op, Gamma, a, Xn[two : two + 1]) @ coefs[a, 1 + d :] for a in balls]
    assert np.isclose(direct["fQ"][two], np.mean(g))
    assert K.shape == (Xn.shape[0], len(op.r) * m)


def test_fq_splits_into_u_and_v(setup):
    op, Gamma, r, B, h, beta = (setup[k] for k in ("op", "Gamma", "r", "B", "h", "beta"))
    d = op.Q.shape[2]
    Xn = new_rows(setup)
    S = wo.membership(Xn, op.anchor_x, op.r)
    K = wl.fq_matrix(op, Gamma, Xn, S)
    cs = wo.column_space(B)
    p = wo.project(cs["Q"], h, h - B @ beta[1:])
    fQ = np.asarray(K @ wl.local_coefs(op, r)[:, 1 + d :, 0].ravel())
    fU = np.asarray(K @ wl.coef_from_field(op, p["U"]).ravel())
    fV = np.asarray(K @ wl.coef_from_field(op, p["V"]).ravel())
    assert np.allclose(fU + fV, fQ, rtol=1e-8, atol=1e-8 * np.abs(fQ).max())
    assert np.abs(fU).max() > 0 and np.abs(fV).max() > 0


def test_fl_is_fq_plus_faff_and_reproduces_the_ball_fit(setup):
    op, Gamma, r, Xc = setup["op"], setup["Gamma"], setup["r"], np.asarray(setup["Xc"])
    coefs = wl.local_coefs(op, r)[:, :, 0]
    a = int(np.flatnonzero(op.eligible)[0])
    rows = op.rows[a]
    S1 = wo.membership(Xc[rows], op.anchor_x[a : a + 1], op.r[a : a + 1])
    sub = wo.Operator(op.anchor_x[a : a + 1], op.Q[a : a + 1], op.r[a : a + 1], [op.rows[a]], [op.QR[a]], op.S_A[a],
                      op.G2[a : a + 1], op.G1[a : a + 1], np.ones(1), np.ones(1, bool), op.cond[a : a + 1],
                      op.count[a : a + 1], op.n_A)  # fmt: skip
    s = wl.local_scores(sub, Gamma[a : a + 1], coefs[a : a + 1], Xc[rows], S1)
    fit = op.phi(a, Xc[rows]) @ np.linalg.lstsq(op.phi(a, Xc[rows]), r[rows], rcond=None)[0]
    assert np.allclose(s["fL"], fit, atol=1e-10 * np.abs(fit).max())
    d = op.Q.shape[2]
    lead = op.phi(a, Xc[rows])[:, : 1 + d] @ (coefs[a, : 1 + d] + Gamma[a] @ coefs[a, 1 + d :])
    assert np.allclose(s["faff"], lead, atol=1e-10 * np.abs(fit).max())


def test_ineligible_anchor_maps_back_to_zero(setup):
    op = setup["op"]
    m = op.G2.shape[1]
    pi = op.pi.copy()
    pi[0] = 0.0
    op2 = wo.Operator(op.anchor_x, op.Q, op.r, op.rows, op.QR, op.S_A, op.G2, op.G1, pi, op.eligible, op.cond, op.count,
                      op.n_A)  # fmt: skip
    c = wl.coef_from_field(op2, np.ones(len(op.r) * m))
    assert np.all(c[0] == 0.0) and np.all(np.isfinite(c))
