"""geometry/local_fit.py (Test 1): II frames, analytic <v, II>, the batched fit against local_quadratics, Haar."""
import numpy as np

from curvyprobes.geometry.algebra import local_quadratics
from curvyprobes.geometry.ii_spectrum import ii_spectra, sym_flatten
from curvyprobes.geometry.local_fit import (
    analytic_hessians,
    haar_matrices,
    haar_rotate,
    ii_frames,
    local_fit,
    sym_unflatten,
    traceless_projector,
)


def _random_geometry(rng, b=5, D=40, d=4):
    J = rng.standard_normal((b, D, d))
    H = rng.standard_normal((b, D, d, d))
    H = 0.5 * (H + np.swapaxes(H, 2, 3))
    return J, H, rng.standard_normal((b, D))


def test_ii_frames_singular_values_are_ii_spectra_s():
    J, H, img = _random_geometry(np.random.default_rng(0))
    fr = ii_frames(J, H, img)
    assert np.allclose(fr["s"], ii_spectra(J, H, img)["s_insphere"], rtol=0, atol=1e-12)
    V = fr["V"]
    assert np.allclose(np.einsum("bmi,bmj->bij", V, V), np.eye(V.shape[1]), atol=1e-12)
    e = sym_flatten(np.eye(4)) / 2.0
    assert np.abs(np.einsum("bmk,m->bk", V[:, :, :9], e)).max() < 1e-12  # the leading traceless directions


def test_sym_unflatten_and_projector():
    rng = np.random.default_rng(1)
    A = rng.standard_normal((3, 4, 4))
    A = A + np.swapaxes(A, 1, 2)
    assert np.allclose(sym_unflatten(sym_flatten(A), 4), A)
    P0 = traceless_projector(4)
    A0 = sym_unflatten(sym_flatten(A) @ P0, 4)
    assert np.allclose(np.trace(A0, axis1=1, axis2=2), 0, atol=1e-12)
    assert np.allclose(P0 @ P0, P0)


def _graph_manifold(rng, d=3, p=4):
    """x(z) = (z, q_1(z), ..., q_p(z)), q_j = z^T A_j z / 2: exact J and Hess at any z."""
    A = rng.standard_normal((p, d, d))
    A = 0.5 * (A + np.swapaxes(A, 1, 2))

    def x(z):
        return np.concatenate([z, 0.5 * np.einsum("ni,jik,nk->nj", z, A, z)], axis=1)

    def jac_hess(z):
        n = z.shape[0]
        J = np.concatenate([np.broadcast_to(np.eye(d), (n, d, d)), np.einsum("jik,nk->nji", A, z)], axis=1)
        H = np.concatenate([np.zeros((n, d, d, d)), np.broadcast_to(A, (n, p, d, d))], axis=1)
        return J, H

    return x, jac_hess, A


def test_analytic_hessian_at_the_graph_origin():
    rng = np.random.default_rng(2)
    x, jac_hess, A = _graph_manifold(rng)
    J, H = jac_hess(np.zeros((1, 3)))
    v = rng.standard_normal((7, 2))
    h = analytic_hessians(J, H, v)
    assert np.allclose(h[:, 0], sym_flatten(np.einsum("jp,juv->puv", v[3:], A)), atol=1e-12)


def test_fitted_hessian_of_a_linear_label_is_the_analytic_one_on_a_small_patch():
    rng = np.random.default_rng(3)
    x, jac_hess, _ = _graph_manifold(rng)
    z0 = rng.standard_normal((1, 3)) * 0.5
    dz = 1e-4 * rng.standard_normal((200, 3))
    Z = np.concatenate([z0 + dz, z0 - dz])  # +-pairs cancel the cubic term's leak into the quadratic fit
    X = np.concatenate([x(z0), x(Z)])
    J, H = jac_hess(z0)
    Q = np.linalg.qr(J)[0]
    v = rng.standard_normal((7, 1))
    fit = local_fit(X, np.array([0]), np.arange(1, 401)[None], Q, X @ v, min_rows=10)
    exact = analytic_hessians(J, H, v)[0]
    assert np.abs(fit["hess"][:, 0] - exact).max() / np.abs(exact).max() < 1e-6


def test_local_fit_equals_local_quadratics_with_masks():
    rng = np.random.default_rng(4)
    n, D, d, b, k = 600, 10, 3, 6, 120
    X = rng.standard_normal((n, D))
    J = rng.standard_normal((b, D, d))
    a = rng.choice(n, b, replace=False)
    neigh = np.stack([rng.choice(n, k, replace=False) for _ in range(b)])
    y = np.sin(X[:, 0]) + X[:, 1] ** 2 * X[:, 2]
    y[rng.random(n) < 0.3] = np.nan
    z = np.cos(X[:, 3]) * X[:, 4]
    z[np.isnan(y)] = np.nan
    g = np.einsum("bai,baj->bij", J, J)
    ref = local_quadratics(X, a, neigh, {"J": J, "g": g, "ginv": np.linalg.inv(g)}, {"y": y, "z": z}, min_finite=20)
    Q, R = np.linalg.qr(J)
    Rinv = np.linalg.inv(R)
    fit = local_fit(X, a, neigh, Q, np.stack([y, z], axis=1), min_rows=20)
    for j, name in enumerate(("y", "z")):
        want = sym_flatten(np.einsum("bji,bjk,bkl->bil", Rinv, ref["hess"][name], Rinv))
        assert np.allclose(fit["hess"][:, j], want, rtol=0, atol=1e-10)


def test_local_fit_leaves_a_thin_anchor_nan():
    rng = np.random.default_rng(5)
    X = rng.standard_normal((50, 5))
    Q = np.linalg.qr(rng.standard_normal((1, 5, 2)))[0]
    y = X[:, 0].copy()
    y[10:] = np.nan
    fit = local_fit(X, np.array([0]), np.arange(50)[None], Q, y[:, None], min_rows=5)
    assert np.isnan(fit["hess"]).all() and np.isnan(fit["grad"]).all()


def test_haar_rotation_keeps_norms_and_is_orthogonal():
    rng = np.random.default_rng(6)
    R = haar_matrices(rng, 4, 3)
    assert np.allclose(np.einsum("bji,bjk->bik", R, R), np.eye(3), atol=1e-12)
    h = rng.standard_normal((2, 4, 5, 6))
    hr = haar_rotate(h, R)
    assert np.allclose(np.linalg.norm(hr, axis=-1), np.linalg.norm(h, axis=-1))
    assert np.allclose(haar_rotate(h, np.broadcast_to(np.eye(3), (4, 3, 3))), h)
