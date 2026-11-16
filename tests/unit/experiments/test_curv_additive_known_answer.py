"""Known-answer check of the additive test's scoring code on a quadratic graph (the cp-curv-additive pre-registration,
last section; its synthetic_check.py, which passed seven of seven before the pod run).

Sheet: x = (R0, u, b_1..b_m + xi, junk), u ~ N(0, s^2 I_d), b_k = (1/2) sigma_k V_k(u, u), xi off-sheet noise of
variance tau^2. Label: y = l.u + sum_k h_k (1/2) V_k(u, u) + eps. Least squares at penalty alpha under-bends pattern k
by c_k = var_k / (var_k + tau^2 + alpha / n), var_k = (s^4 / 2) sigma_k^2, so in the population

    best added gamma           = sum c_k (1 - c_k) h_k^2 / sum c_k^2 h_k^2
    drop in MSE from gamma q   = (s^4 / 2) [sum c_k (1 - c_k) h_k^2]^2 / sum c_k^2 h_k^2
    drop from [q, filter undone] (tau = 0) = (s^4 / 2) sum (1 - c_k)^2 h_k^2     (the whole on-sheet remainder)

The functions the pod run called (fold_fits, anchor_stats, per_anchor) must return these.
"""

import numpy as np
import pytest

from curvyprobes.experiments import curv_additive_analyse as an
from curvyprobes.experiments import curv_additive_fit as ca
from curvyprobes.experiments.normal_scaling_controls import in_sphere


d, K, n, s, R0 = 4, 10, 200_000, 0.7, 5.0
m = d * (d + 1) // 2


def _sheet():
    iu, ju = np.triu_indices(d)
    O = np.linalg.qr(np.random.default_rng(0).standard_normal((m, m)))[0]  # rows: orthonormal flattened patterns
    V = np.zeros((m, d, d))
    for k in range(m):
        V[k][iu, ju] = O[k] / np.where(iu == ju, 1.0, np.sqrt(2.0))
        V[k] = V[k] + V[k].T - np.diag(np.diag(V[k]))
    sigma = np.geomspace(3.0, 0.05, m)
    D = 1 + d + m + K
    J = np.zeros((1, D, d))
    J[0, 1 : 1 + d] = np.eye(d)
    Hess = np.zeros((1, D, d, d))
    Hess[0, 1 + d : 1 + d + m] = sigma[:, None, None] * V
    image = np.zeros((1, D))
    image[0, 0] = R0
    return V, sigma, D, ca.geometry_from_arrays(J, Hess, image), image


def _case(tau, alpha, h_scale, seed):
    V, sigma, D, geo, image = _sheet()
    xhat = image / np.linalg.norm(image, axis=1, keepdims=True)
    col = {nm: 1 + i for i, nm in enumerate(ca.FEATURES)}
    r = np.random.default_rng(seed)
    u = s * r.standard_normal((n, d))
    quad = 0.5 * np.einsum("ki,mij,kj->km", u, V, u)
    X = np.zeros((n, D))
    X[:, 0] = R0
    X[:, 1 : 1 + d] = u
    X[:, 1 + d : 1 + d + m] = sigma * quad + tau * r.standard_normal((n, m))
    X[:, 1 + d + m :] = 0.05 * r.standard_normal((n, K))
    h = h_scale * r.standard_normal(m)
    y = u @ r.standard_normal(d) + quad @ h + 0.3 * r.standard_normal(n)
    alphas = np.full(5, float(alpha))
    W, b, fold, n_train, eig = ca.fold_fits(X, y, list(alphas), 5, 0)
    draws = ca.control_draws(D, d, geo["J"][0], geo["ginv"][0], xhat[0], geo["g"][0], np.random.default_rng(1))
    st = ca.anchor_stats(
        X, y, fold, image[0], W, b, alphas, n_train, geo["J"][0], geo["g"][0], geo["ginv"][0], geo["II"][0], xhat[0],
        in_sphere(geo["II"][0], xhat[0]), draws, eig,
    )  # fmt: skip
    GT, GS = st["GT"][None], st["GS"][None]
    var = 0.5 * s**4 * sigma**2
    c = var / (var + tau**2 + alpha / n_train[0])
    pred = {
        "gamma": (c * (1 - c) * h**2).sum() / max((c**2 * h**2).sum(), 1e-300),
        "drop": 0.5 * s**4 * (c * (1 - c) * h**2).sum() ** 2 / max((c**2 * h**2).sum(), 1e-300),
        "all": 0.5 * s**4 * ((1 - c) ** 2 * h**2).sum(),
    }
    got = {}
    for name, cols in (("curv", [col["curv"]]), ("curv+undo_lit", [col["curv"], col["undo_lit"]])):
        gamma, drop = an.per_anchor(GT, GS, cols)
        got[name] = (gamma[0].mean(axis=0), drop.sum() / n)
    return got, pred


def test_ridge_filter_only_gives_the_closed_form_gamma_gain_and_remainder():
    got, pred = _case(0.0, 300.0, 1.0, 1)
    assert abs(got["curv"][0][0] - pred["gamma"]) < 0.03 * abs(pred["gamma"])
    assert abs(got["curv"][1] - pred["drop"]) < 0.05 * pred["drop"]
    assert abs(got["curv+undo_lit"][1] - pred["all"]) < 0.05 * pred["all"]


def test_off_sheet_noise_only_gives_the_closed_form_gamma_and_gain():
    got, pred = _case(0.15, 1e-3, 1.0, 2)
    assert abs(got["curv"][0][0] - pred["gamma"]) < 0.03 * abs(pred["gamma"])
    assert abs(got["curv"][1] - pred["drop"]) < 0.05 * pred["drop"]


@pytest.mark.parametrize("tau, alpha, h_scale, seed", [(0.15, 300.0, 0.0, 3), (0.0, 1e-3, 1.0, 4)])
def test_nothing_to_find_gives_no_gain(tau, alpha, h_scale, seed):
    got, _ = _case(tau, alpha, h_scale, seed)  # a linear label, and a fit with nothing under-bent
    assert abs(got["curv"][1]) < 1e-5


def test_the_copied_geometry_equals_the_packages():
    from curvyprobes.geometry.decoder import geometry_from_arrays

    rng = np.random.default_rng(5)
    J, Hess, image = rng.standard_normal((3, 20, 4)), rng.standard_normal((3, 20, 4, 4)), rng.standard_normal((3, 20))
    Hess = 0.5 * (Hess + Hess.transpose(0, 1, 3, 2))
    a, b = ca.geometry_from_arrays(J, Hess, image), geometry_from_arrays(J, Hess, image)
    assert set(a) == set(b) and all(np.array_equal(a[k], b[k]) for k in a)
