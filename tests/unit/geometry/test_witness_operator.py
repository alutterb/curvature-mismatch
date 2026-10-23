"""geometry/witness_operator.py: the common local quadratic operator of the affine witness experiment (spec
docs/superpowers/specs/2026-10-20-affine-witness-design.md, handoff sections 2-4): E2, the metric norm in the
orthonormal frame, T_A 1 = 0, the n_A adjoint factor, U = 0 for affine targets, probe invariance, identities (4),
(5) and (11), excluded anchors, rows in no ball, the noise energy N_a, scaled coordinates and the column space."""

from typing import Dict

import numpy as np
import pytest

from curvyprobes.geometry import witness_operator as wo
from curvyprobes.geometry.algebra import metric_norms, quad_design
from curvyprobes.geometry.ii_spectrum import sym_flatten
from curvyprobes.geometry.local_fit import decoder_basis


EPS = np.finfo(float).eps


def cloud(seed: int = 0, n: int = 4000, D: int = 12, d: int = 3, b: int = 24, k: int = 300) -> Dict[str, object]:
    """Points on a curved d-manifold in R^D: the graph z -> (z, 0.5 z^T A_j z), rotated, plus 1e-3 noise; anchors are
    seeded rows, with the graph's exact tangent J and Hessian at each anchor's latent point."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((D - d, d, d))
    A = 0.5 * (A + A.transpose(0, 2, 1))
    O, _ = np.linalg.qr(rng.standard_normal((D, D)))
    z = rng.uniform(-1.0, 1.0, (n, d))

    def graph(zz: np.ndarray) -> np.ndarray:
        return np.concatenate([zz, 0.5 * np.einsum("jab,na,nb->nj", A, zz, zz)], axis=1) @ O.T

    X = graph(z) + 1e-3 * rng.standard_normal((n, D))
    anchors = np.sort(rng.choice(n, b, replace=False))
    za = z[anchors]
    J = np.concatenate([np.broadcast_to(np.eye(d), (b, d, d)), np.einsum("jab,nb->nja", A, za)], axis=1)
    J = np.einsum("Ee,ned->nEd", O, J)
    H = np.concatenate([np.zeros((b, d, d, d)), np.broadcast_to(A, (b, D - d, d, d))], axis=1)
    H = np.einsum("Ee,nedf->nEdf", O, H)
    Q, _ = np.linalg.qr(J)
    r = wo.ball_radii(X, X[anchors], k)
    return {"X": X, "z": z, "anchors": anchors, "J": J, "Hess": H, "Q": Q, "r": r, "d": d, "b": b, "rng": rng}


@pytest.fixture(scope="module")
def cl() -> Dict[str, object]:
    return cloud()


def operator(c: Dict[str, object]) -> wo.Operator:
    X = np.asarray(c["X"])
    anchors = np.asarray(c["anchors"])
    extra = np.ones(len(anchors), bool)
    return wo.build_operator(X, X[anchors], np.asarray(c["Q"]), np.asarray(c["r"]), extra)


def explicit_T(op: wo.Operator) -> np.ndarray:
    """T_A as a (b*m, n_A) matrix, applied to blocks of identity columns."""
    cols = []
    for s in range(0, op.n_A, 500):
        e = np.zeros((op.n_A, min(500, op.n_A - s)))
        e[np.arange(s, s + e.shape[1]), np.arange(e.shape[1])] = 1.0
        cols.append(wo.stacked(wo.apply(op, e)))
    return np.concatenate(cols, axis=1)


def affine_tol(op: wo.Operator, y: np.ndarray) -> float:
    yc = y - y.mean()
    return float(100 * EPS * op.cond[op.eligible].max() * np.linalg.norm(wo.stacked(wo.apply(op, np.abs(yc)[:, None]))))


def test_hessian_selector_returns_sym_flatten_of_H():
    rng = np.random.default_rng(1)
    d = 3
    u = rng.standard_normal((200, d))
    H = rng.standard_normal((d, d))
    H = H + H.T
    g = rng.standard_normal(d)
    f = 0.7 + u @ g + 0.5 * np.einsum("ni,ij,nj->n", u, H, u)
    coef = np.linalg.lstsq(quad_design(u), f, rcond=None)[0]
    assert np.allclose(wo.hessian_selector(d) @ coef, sym_flatten(H), atol=1e-12)
    assert np.allclose(wo.gradient_selector(d) @ coef, g, atol=1e-12)


def test_frame_change_preserves_the_metric_norm():
    rng = np.random.default_rng(2)
    J = rng.standard_normal((4, 9, 3))
    M = rng.standard_normal((4, 3, 3))
    M = M + M.transpose(0, 2, 1)
    g = np.einsum("bai,baj->bij", J, J)
    _, R = np.linalg.qr(J)
    Ri = np.linalg.inv(R)
    on = np.einsum("bji,bjk,bkl->bil", Ri, M, Ri)
    assert np.allclose(np.linalg.norm(sym_flatten(on), axis=1), metric_norms(M, np.linalg.inv(g))["fro"], rtol=1e-12)


def test_operator_kills_constants_and_has_the_adjoint_factor(cl):
    op = operator(cl)
    assert op.eligible.all()
    scale = max(np.abs(op.G2[a]).max() * np.abs(op.design(np.zeros((1, cl["d"])))).max() for a in range(cl["b"]))
    assert np.abs(wo.apply(op, np.ones((op.n_A, 1)))).max() < 1e-12 * max(scale, 1.0)
    rng = np.random.default_rng(3)
    m = op.G2.shape[1]
    U = rng.standard_normal((cl["b"], m))
    f_on_A = wo.evaluate(op, U, cl["X"], op.S_A)
    T = explicit_T(op)
    assert np.allclose(f_on_A, op.n_A * T.T @ U.ravel(), rtol=1e-9, atol=1e-9 * np.abs(f_on_A).max())


def affine_and_probes(c: Dict[str, object], op: wo.Operator):
    X = np.asarray(c["X"])
    rng = np.random.default_rng(4)
    w0 = rng.standard_normal(X.shape[1])
    B = wo.stacked(wo.apply(op, X))
    cs = wo.column_space(B)
    weak = np.linalg.svd(B, full_matrices=False)[2][cs["rank"] - 1]
    from sklearn.linear_model import Ridge

    probes = {
        "w0": w0,
        "zero": np.zeros_like(w0),
        "ridge": Ridge(alpha=1e3).fit(X, 0.3 + X @ w0).coef_,
        "random": rng.standard_normal(X.shape[1]),
    }
    return w0, weak, B, cs, probes


def test_affine_target_has_zero_U_for_any_probe(cl):
    op = operator(cl)
    w0, weak, B, cs, probes = affine_and_probes(cl, op)
    X = np.asarray(cl["X"])
    for target in (w0, weak):
        y = 0.3 + X @ target
        h = wo.stacked(wo.apply(op, y[:, None]))[:, 0]
        tol = affine_tol(op, y)
        for w in probes.values():
            assert np.linalg.norm(wo.project(cs["Q"], h, h - B @ w)["U"]) <= tol


def test_U_is_probe_invariant_and_identities_hold(cl):
    op = operator(cl)
    _, _, B, cs, probes = affine_and_probes(cl, op)
    z = np.asarray(cl["z"])
    y = z[:, 0] ** 2
    h = wo.stacked(wo.apply(op, y[:, None]))[:, 0]
    Us = []
    for w in probes.values():
        delta = h - B @ w
        p = wo.project(cs["Q"], h, delta)
        Q = cs["Q"]
        assert np.allclose(delta - Q @ (Q.T @ delta), p["U"], atol=1e-12 * np.linalg.norm(h))
        assert np.isclose(
            np.linalg.norm(delta) ** 2, np.linalg.norm(p["U"]) ** 2 + np.linalg.norm(p["V"]) ** 2, rtol=1e-12
        )
        Us.append(p["U"])
    for U in Us[1:]:
        assert np.allclose(U, Us[0], atol=1e-12 * np.linalg.norm(h))


def test_decoder_correction_identity(cl):
    op = operator(cl)
    _, _, B, _, probes = affine_and_probes(cl, op)
    basis = decoder_basis(np.asarray(cl["J"]), np.asarray(cl["Hess"]))
    Bdec = (np.sqrt(op.pi)[:, None, None] * basis.transpose(0, 2, 1)).reshape(-1, B.shape[1])
    h = wo.stacked(wo.apply(op, (np.asarray(cl["z"])[:, 1] ** 2)[:, None]))[:, 0]
    w = probes["random"]
    assert np.allclose(h - B @ w, (h - Bdec @ w) + (Bdec - B) @ w, atol=1e-12 * np.linalg.norm(h - B @ w))


def cross_terms(c: Dict[str, object], op: wo.Operator):
    X = np.asarray(c["X"])
    B = wo.stacked(wo.apply(op, X))
    cs = wo.column_space(B)
    h = wo.stacked(wo.apply(op, (np.asarray(c["z"])[:, 0] ** 2)[:, None]))[:, 0]
    w = np.random.default_rng(5).standard_normal(X.shape[1])
    p = wo.project(cs["Q"], h, h - B @ w)
    return wo.anchor_terms(p["U"], p["V"], op.pi, op.G2.shape[1])


def test_cross_terms_sum_to_zero_and_decompose_D(cl):
    op = operator(cl)
    t = cross_terms(cl, op)
    assert np.allclose(t["D"], t["A"] + t["C"] + t["J"], rtol=1e-12, atol=1e-14 * t["D"].max())
    assert abs((op.pi * t["J"]).sum()) < 1e-10 * (op.pi * t["D"]).sum()


def test_excluded_anchor_keeps_cross_term_identity(cl):
    X = np.asarray(cl["X"])
    anchors = np.asarray(cl["anchors"])
    extra = np.ones(len(anchors), bool)
    extra[3] = False
    op = wo.build_operator(X, X[anchors], np.asarray(cl["Q"]), np.asarray(cl["r"]), extra)
    assert op.pi[3] == 0.0 and np.isclose(op.pi.sum(), 1.0) and not op.eligible[3]
    assert np.all(wo.apply(op, X)[3] == 0.0)
    t = cross_terms(cl, op)
    assert t["D"][3] == 0.0
    assert abs((op.pi * t["J"]).sum()) < 1e-10 * (op.pi * t["D"]).sum()


def test_operator_on_finite_rows_keeps_affine_null(cl):
    X = np.asarray(cl["X"])
    rng = np.random.default_rng(6)
    finite = rng.random(len(X)) >= 0.1
    XA = X[finite]
    anchors = np.asarray(cl["anchors"])
    op = wo.build_operator(XA, X[anchors], np.asarray(cl["Q"]), np.asarray(cl["r"]), np.ones(len(anchors), bool))
    assert np.abs(wo.apply(op, np.ones((op.n_A, 1)))).max() < 1e-10
    y = 0.3 + XA @ rng.standard_normal(X.shape[1])
    B = wo.stacked(wo.apply(op, XA))
    cs = wo.column_space(B)
    h = wo.stacked(wo.apply(op, y[:, None]))[:, 0]
    assert np.linalg.norm(wo.project(cs["Q"], h, h)["U"]) <= affine_tol(op, y)


def test_rows_outside_every_ball_score_zero(cl):
    op = operator(cl)
    X = np.asarray(cl["X"])
    far = np.zeros((1, X.shape[1]))
    far[0, 0] = 10.0
    S = wo.membership(far, op.anchor_x, op.r)
    assert S.nnz == 0
    f = wo.evaluate(op, np.ones((cl["b"], op.G2.shape[1])), far, S)
    assert f.shape == (1,) and f[0] == 0.0 and np.isfinite(f).all()


def small_cloud():
    return cloud(seed=7, n=600, b=6, k=150)


def test_noise_energy_matches_a_brute_force_sum():
    c = small_cloud()
    op = operator(c)
    X = np.asarray(c["X"])
    cs = wo.column_space(wo.stacked(wo.apply(op, X)))
    T = explicit_T(op)
    resid = np.random.default_rng(8).standard_normal(op.n_A)
    Q = cs["Q"]
    m = op.G2.shape[1]
    K = op.n_A * T  # column i is k(x_i)
    P = K - Q @ (Q.T @ K)
    brute = np.array(
        [(resid**2 * (P[a * m : (a + 1) * m] ** 2).sum(0)).sum() / op.n_A**2 / op.pi[a] for a in range(c["b"])]
    )
    got = wo.noise_energy(wo.noise_projector(op, Q), op.pi, op.n_A, resid)
    assert np.allclose(got, brute, rtol=1e-10)


def test_noise_energy_is_the_expected_pure_noise_A():
    c = small_cloud()
    op = operator(c)
    X = np.asarray(c["X"])
    B = wo.stacked(wo.apply(op, X))
    cs = wo.column_space(B)
    rng = np.random.default_rng(9)
    w0 = rng.standard_normal(X.shape[1])
    sigma = 0.3
    m = op.G2.shape[1]
    draws = []
    for _ in range(400):
        y = X @ w0 + sigma * rng.standard_normal(op.n_A)
        h = wo.stacked(wo.apply(op, y[:, None]))[:, 0]
        p = wo.project(cs["Q"], h, h - B @ w0)
        draws.append(wo.anchor_terms(p["U"], p["V"], op.pi, m)["A"])
    A = np.array(draws)
    N = wo.noise_energy(wo.noise_projector(op, cs["Q"]), op.pi, op.n_A, sigma * np.ones(op.n_A))
    assert np.all(np.abs(A.mean(0) - N) <= 4 * A.std(0) / np.sqrt(len(A)))


def test_scaled_coordinates_return_the_unscaled_hessian():
    rng = np.random.default_rng(10)
    D, n = 2, 3000
    X = rng.uniform(-0.02, 0.02, (n, D))
    H = np.array([[1.5, -0.4], [-0.4, 0.8]])
    g = np.array([0.3, -0.2])
    y = 0.1 + X @ g + 0.5 * np.einsum("ni,ij,nj->n", X, H, X)
    ax = np.zeros((1, D))
    Q = np.eye(D)[None]
    r = np.array([0.01])
    op = wo.build_operator(X, ax, Q, r, np.ones(1, bool))
    got = wo.apply(op, y[:, None])[0, :, 0]
    assert np.allclose(got, np.sqrt(op.pi[0]) * sym_flatten(H), rtol=1e-10)
    assert np.allclose(wo.apply(op, y[:, None], block="grad")[0, :, 0], np.sqrt(op.pi[0]) * g, rtol=1e-10)


def test_column_space_svd_and_pivoted_qr_agree(cl):
    op = operator(cl)
    cs = wo.column_space(wo.stacked(wo.apply(op, np.asarray(cl["X"]))))
    assert cs["rank"] == cs["qr_rank"] and cs["qr_subspace_gap"] < 1e-8


def test_kernel_matrix_matches_evaluate(cl):
    op = operator(cl)
    X = np.asarray(cl["X"])[:700]
    S = wo.membership(X, op.anchor_x, op.r)
    C = np.random.default_rng(13).standard_normal((cl["b"], op.G2.shape[1]))
    K = wo.kernel_matrix(op, X, S)
    assert K.shape == (700, C.size)
    assert np.allclose(K @ C.ravel(), wo.evaluate(op, C, X, S), rtol=1e-12, atol=1e-12)
