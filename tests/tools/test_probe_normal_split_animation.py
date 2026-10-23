"""tools/animation/probe_normal_split_animation.py: the math behind the w_T / w_N animation (numpy only).

K = <w_N, II(T, T)> and H are checked against second derivatives along M in arc length taken by finite differences of
the embedding alone. On the unit circle K = -(w.x). The peel-off gap is (1/2) II h^2 to leading order and the probe
reads it as (1/2) K h^2. Gradient descent ends at the closed-form OLS solution.
"""
import sys
from pathlib import Path

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "animation"))
import probe_normal_split_animation as pns  # noqa: E402


W = np.array([0.7, -1.3])
THETAS = [-1.2, -0.3, 0.6, 1.5, 2.4]


def fd_along_arc(g, th, h=1e-4):
    """Second derivative in arc length of g at theta: d/ds = (1/sigma) d/dtheta, sigma = |dx/dtheta|, every derivative
    a central difference of the embedding and of g."""
    def sigma(t):
        return np.linalg.norm(pns.embed(t + h) - pns.embed(t - h)) / (2 * h)

    def dg_ds(t):
        return (g(t + h) - g(t - h)) / (2 * h) / sigma(t)

    return (dg_ds(th + h) - dg_ds(th - h)) / (2 * h) / sigma(th)


@pytest.mark.parametrize("th", THETAS)
def test_probe_hessian_is_the_second_derivative_of_w_dot_x_along_m(th):
    fd = fd_along_arc(lambda t: float(pns.embed(t) @ W), th)
    assert pns.probe_hessian(W, th) == pytest.approx(fd, abs=2e-4)


@pytest.mark.parametrize("th", THETAS)
def test_label_hessian_is_the_second_derivative_of_y_along_m(th):
    fd = fd_along_arc(lambda t: float(pns.label(t)), th)
    assert pns.label_hessian(th) == pytest.approx(fd, abs=2e-4)


def test_on_the_unit_circle_k_is_minus_w_dot_x():
    th = np.linspace(-3.0, 3.0, 13)
    k = pns.probe_hessian(W, th, a=1.0, b=1.0)
    assert np.allclose(k, -(pns.embed(th, 1.0, 1.0) @ W), atol=1e-12)


def test_split_is_orthogonal_and_w_tangent_to_m_gives_zero_k():
    for th in THETAS:
        wt, wn = pns.split(W, th)
        assert np.allclose(wt + wn, W) and abs(wt @ wn) < 1e-12
        assert np.allclose(pns.second_fundamental_form(th) @ wt, 0.0, atol=1e-12)  # II is normal to M
        assert pns.probe_hessian(pns.tangent(th), th) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("th", [-0.3, 0.6, 1.5])
def test_peel_off_gap_is_half_ii_h_squared_and_the_probe_reads_half_k_h_squared(th):
    ii, k = pns.second_fundamental_form(th), float(pns.probe_hessian(W, th))
    for h in (0.04, 0.02, 0.01):
        g = pns.gap(th, h)
        assert np.linalg.norm(g - 0.5 * ii * h * h) < 6.0 * h**3
        assert W @ g == pytest.approx(0.5 * k * h * h, abs=8.0 * h**3)


def test_gradient_descent_reaches_closed_form_ols_without_the_loss_rising():
    prob = pns.make_problem()
    assert np.allclose(prob["W"][-1], prob["w_star"], atol=1e-6)
    assert prob["B"][-1] == pytest.approx(prob["b_star"], abs=1e-6)
    assert np.all(np.diff(prob["losses"]) <= 1e-15)
    assert prob["losses"][-1] == pytest.approx(prob["loss_star"], rel=1e-9)


def test_the_tangent_turns_past_any_direction_so_w_n_vanishes_somewhere():
    th = np.linspace(*pns.THETA, 2001)
    w_fin = pns.make_problem()["W"][-1]
    k = pns.probe_hessian(w_fin, th)
    assert k.min() < 0 < k.max() or np.any(np.abs(k) < 1e-3)
