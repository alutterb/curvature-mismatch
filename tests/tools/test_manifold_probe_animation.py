"""tools/animation/manifold_probe_animation.py: the math behind the animation (numpy only, no plotly).

K_a = <w_N, II_a> and H_a are checked against an intrinsic Hessian built from finite differences alone: the metric from
differences of the embedding, the Christoffel symbols from differences of the metric, the coordinate Hessian from
differences of the function. Gradient descent is checked against the closed-form ridge solution.
"""
import sys
from pathlib import Path

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "animation"))
import manifold_probe_animation as mpa  # noqa: E402


ANCHORS = [(0.0, 0.0), mpa.ANCHOR, (-0.9, 0.4), (1.1, -1.0)]


def fd_grad(phi, p, h=1e-5):
    e = np.eye(2) * h
    return np.array([(phi(*(p + e[i])) - phi(*(p - e[i]))) / (2 * h) for i in range(2)])


def fd_hess(phi, p, h=1e-3):
    e = np.eye(2) * h
    return np.array([[(phi(*(p + e[i] + e[j])) - phi(*(p + e[i] - e[j])) - phi(*(p - e[i] + e[j]))
                       + phi(*(p - e[i] - e[j]))) / (4 * h * h) for j in range(2)] for i in range(2)])


def fd_metric(p, h=1e-5):
    e = np.eye(2) * h
    J = np.array([(mpa.embed(*(p + e[i])) - mpa.embed(*(p - e[i]))) / (2 * h) for i in range(2)])  # rows d_i x
    return J @ J.T


def fd_christoffel(p, h=1e-4):
    """G[k, i, j] = 1/2 g^kl (d_i g_jl + d_j g_il - d_l g_ij), every derivative a finite difference."""
    e = np.eye(2) * h
    dg = np.array([(fd_metric(p + e[m]) - fd_metric(p - e[m])) / (2 * h) for m in range(2)])  # dg[m] = d_m g
    ginv = np.linalg.inv(fd_metric(p))
    lower = 0.5 * (np.einsum("ijl->lij", dg) + np.einsum("jil->lij", dg) - dg)  # lower[l, i, j]
    return np.einsum("kl,lij->kij", ginv, lower)


def fd_intrinsic_hessian(phi, p):
    p = np.asarray(p, float)
    return fd_hess(phi, p) - np.einsum("kij,k->ij", fd_christoffel(p), fd_grad(phi, p))


@pytest.mark.parametrize("anchor", ANCHORS)
def test_probe_hessian_is_w_normal_against_II(anchor):
    w, b = np.array([0.7, -1.3, 0.9]), 0.4
    K = mpa.probe_hessian(w, *anchor)
    fd = fd_intrinsic_hessian(lambda u, v: mpa.predict(w, b, u, v), anchor)
    np.testing.assert_allclose(K, fd, atol=2e-6)
    # the same number through the scalar second fundamental form: (w . n) f_ij / sqrt(1 + |grad f|^2)
    g = mpa.surface_grad(*anchor)
    np.testing.assert_allclose(K, (w @ mpa.unit_normal(*anchor)) * mpa.HESS_F / np.sqrt(1 + g @ g), atol=1e-12)


@pytest.mark.parametrize("anchor", ANCHORS)
def test_target_hessian_matches_finite_differences(anchor):
    np.testing.assert_allclose(mpa.label_grad(*anchor), fd_grad(mpa.label, np.asarray(anchor, float)), atol=1e-8)
    np.testing.assert_allclose(mpa.target_hessian(*anchor), fd_intrinsic_hessian(mpa.label, anchor), atol=2e-6)


def test_probe_restricted_to_M_curves_only_through_the_normal_part_of_w():
    """A probe whose weight is tangent to M at a has K_a = 0, however large w."""
    a = mpa.ANCHOR
    n = mpa.unit_normal(*a)
    w_tangent = np.array([3.0, -2.0, 1.0])
    w_tangent -= (w_tangent @ n) * n
    np.testing.assert_allclose(mpa.probe_hessian(w_tangent, *a), 0.0, atol=1e-12)


def test_gradient_descent_converges_to_the_closed_form_ridge_solution():
    prob = mpa.make_problem()
    X, y = prob["X"], prob["y"]
    w_star, b_star = mpa.ridge_closed_form(X, y, mpa.LAMBDA)
    # the closed form is a stationary point of the objective
    r = y - X @ w_star - b_star
    np.testing.assert_allclose(-2 / len(y) * X.T @ r + 2 * mpa.LAMBDA * w_star, 0.0, atol=1e-12)
    np.testing.assert_allclose(r.sum(), 0.0, atol=1e-10)
    W, B, losses = mpa.ridge_gd(X, y, mpa.LAMBDA, mpa.W0, mpa.B0, 2000)
    np.testing.assert_allclose(W[-1], w_star, atol=1e-9)
    np.testing.assert_allclose(B[-1], b_star, atol=1e-9)
    assert np.all(np.diff(losses) <= 1e-15)  # step 1/L: the loss never goes up
    # the iterates the animation shows end at the optimum, with a residual the probe cannot remove
    np.testing.assert_allclose(prob["W"][-1], w_star, atol=1e-4)
    assert prob["losses"][-1] == pytest.approx(prob["loss_star"], rel=1e-6)
    assert prob["loss_star"] > 1e-3


def test_geodesic_is_unit_speed_and_its_second_derivative_is_the_intrinsic_hessian():
    a = mpa.ANCHOR
    t, cs = mpa.geodesic(*a, (1.0, 0.0), 0.3, 300)
    pts = mpa.embed(cs[:, 0], cs[:, 1])
    speed = np.linalg.norm(np.diff(pts, axis=0), axis=1) / np.diff(t)
    np.testing.assert_allclose(speed, 1.0, atol=1e-4)
    m, h = len(t) // 2, t[1] - t[0]
    gdot = (cs[m + 1] - cs[m - 1]) / (2 * h)
    w, b = np.array([0.7, -1.3, 0.9]), 0.4
    for phi, H in [(mpa.label, mpa.target_hessian(*a)), (lambda u, v: mpa.predict(w, b, u, v), mpa.probe_hessian(w, *a))]:
        vals = phi(cs[:, 0], cs[:, 1])
        second = (vals[m + 1] - 2 * vals[m] + vals[m - 1]) / h**2
        assert second == pytest.approx(gdot @ H @ gdot, abs=1e-4)
