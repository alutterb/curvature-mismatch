"""geometry/bending.py: the bend's inverse, its isometry, its derivatives against finite differences, the composed
decoder geometry against finite differences of T o F, equations (4) and (5), kappa = 0 and the stable b."""

import numpy as np

from curvyprobes.geometry import bending as bd
from curvyprobes.geometry.decoder import geometry_from_arrays


RNG = np.random.default_rng(0)
D, d, B = 7, 2, 5
MU = 0.1 * RNG.standard_normal(D)
V = RNG.standard_normal(D)
V /= np.linalg.norm(V)
X = RNG.standard_normal((50, D))
C0, A = RNG.standard_normal(D), RNG.standard_normal((D, d))
BQ = RNG.standard_normal((D, d, d))
BQ = BQ + BQ.transpose(0, 2, 1)
Z0 = 0.5 * RNG.standard_normal((B, d))


def F(z: np.ndarray) -> np.ndarray:  # a quadratic decoder: its J and Hess are exact
    return C0 + z @ A.T + 0.5 * np.einsum("Dij,ni,nj->nD", BQ, z, z)


def decoder_arrays():
    J = A[None] + np.einsum("Dij,nj->nDi", BQ, Z0)
    return J, np.broadcast_to(BQ, (B, D, d, d)).copy(), F(Z0)


def test_the_inverse_recovers_the_features():
    for k in (0.0, 0.3, 1.7, 25.0):
        assert np.abs(bd.unbend(bd.bend(X, MU, V, k), MU, V, k) - X).max() < 1e-12


def test_kappa_zero_appends_a_zero_coordinate():
    Z = bd.bend(X, MU, V, 0.0)
    assert np.array_equal(Z[:, :D], X - MU) and np.array_equal(Z[:, D], np.zeros(len(X)))


def test_the_bend_is_an_isometry_and_its_jacobian_is_right():
    k = 1.7
    DT = bd.jacobian(X, MU, V, k)
    assert np.abs(np.einsum("nEi,nEj->nij", DT, DT) - np.eye(D)).max() < 1e-14
    h = 1e-6
    fd = np.stack([(bd.bend(X + h * e, MU, V, k) - bd.bend(X - h * e, MU, V, k)) / (2 * h) for e in np.eye(D)], axis=2)
    assert np.abs(fd - DT).max() < 1e-8


def test_b_is_stable_where_kappa_s_is_tiny():
    s = np.array([1e-9, -3e-8, 2e-5])
    p = bd.profile(s, 0.7)
    assert np.allclose(p["b"], 0.7 * s**2 / 2, rtol=1e-9) and (p["b"] > 0).all()
    assert np.allclose(p["a"], s, rtol=1e-9)


def test_the_composed_geometry_matches_finite_differences_of_T_o_F():
    k = 1.7
    J, H, img = decoder_arrays()
    cg = bd.compose_geometry(J, H, img, MU, V, k)

    def G(z):
        return bd.bend(F(z), MU, V, k)

    h, E = 1e-4, np.eye(d)
    fdJ = np.stack([(G(Z0 + h * E[i]) - G(Z0 - h * E[i])) / (2 * h) for i in range(d)], axis=2)
    fdH = np.zeros_like(cg["Hess"])
    for i in range(d):
        for j in range(d):
            fdH[:, :, i, j] = (
                G(Z0 + h * E[i] + h * E[j])
                - G(Z0 + h * E[i] - h * E[j])
                - G(Z0 - h * E[i] + h * E[j])
                + G(Z0 - h * E[i] - h * E[j])
            ) / (4 * h * h)
    assert np.abs(fdJ - cg["J"]).max() < 1e-7 and np.abs(fdH - cg["Hess"]).max() < 1e-6
    assert np.allclose(cg["image"], G(Z0))


def test_equations_four_and_five():
    J, H, img = decoder_arrays()
    g0 = geometry_from_arrays(J, H, img)
    for k in (0.0, 0.4, 1.7):
        gk = geometry_from_arrays(**bd.compose_geometry(J, H, img, MU, V, k))
        assert np.abs(gk["g"] - g0["g"]).max() < 1e-12  # the pulled-back metric is unchanged
        assert np.abs(gk["II"] - bd.ii_formula(g0["II"], J, img, MU, V, k)).max() < 1e-12
        added = bd.ii_energy(gk["II"], gk["ginv"]) - bd.ii_energy(g0["II"], g0["ginv"])
        assert np.allclose(added, bd.added_energy(J, img, g0["ginv"], MU, V, k), atol=1e-12)
    assert (bd.added_energy(J, img, g0["ginv"], MU, V, 1.7) > 0).all()
