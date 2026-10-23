"""probes/kernel_ridge.py: the subset-of-regressors solve equals Nystroem + Ridge, recovers a nonlinear label, matches
ridge on a linear one, and extends a grid whose choice lies on an edge."""
import numpy as np

from curvyprobes.probes import kernel_ridge as kr
from curvyprobes.probes.ridge import global_probe

SEEDS = {"landmarks": 1, "cv_folds": 2, "distance_pairs": 3}
CS, KS = (1 / 4, 1.0, 4.0), (-6, -4, -2, 0)


def test_the_features_and_solve_equal_nystroem_and_ridge():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((600, 5))
    r = np.sin(2 * X[:, 0]) + 0.1 * rng.standard_normal(600)
    L, g, lam = X[:200], 0.2, 1.0
    ref = kr.nystroem_ridge_reference(X, r, L, g, lam)
    Phi = kr.features(X, L, g, kr.normalization(L, g)).astype(float)
    beta = np.linalg.solve(Phi.T @ Phi + lam * np.eye(200), Phi.T @ r)
    assert np.abs(Phi @ beta - ref).max() / np.abs(ref).max() < 1e-4  # float32 kernel, float64 solve


def test_a_near_singular_landmark_kernel_stays_stable():
    """Dense landmarks on a 2-D sheet and a wide kernel make K_mm numerically singular; the floored normalization
    keeps every fold's system positive definite and the kernel readout no worse than the probe."""
    rng = np.random.default_rng(4)
    Z = rng.uniform(-1, 1, (4000, 2))
    X = np.concatenate([Z, 0.5 * (Z**2).sum(axis=1, keepdims=True)], axis=1)
    y = 0.1 * X @ np.array([1.0, -1.0, 0.5]) + 0.002 * rng.standard_normal(4000)
    tr = rng.random(4000) < 0.5
    r2_lin, r2_kr, fit = _readout(X, y, tr, cs=(1.0, 4.0, 16.0))
    assert fit["record"]["cv_lu_fallbacks"] == 0 and fit["record"]["final_cholesky_ok"]
    assert r2_kr > r2_lin - 0.01, (r2_lin, r2_kr)


def _readout(X, y, tr, cs=CS, alpha=0.1):
    """The experiment's readout on a small problem: a tuned (here barely shrinking) ridge probe plus kernel ridge on
    its residual, scored on the held-out rows."""
    w, b = global_probe(X[tr], y[tr], alpha)
    fit = kr.fit_kernel_residual(X[tr], y[tr] - X[tr] @ w - b, 300, cs, KS, 3, 500, SEEDS)
    lin = X[~tr] @ w + b
    r2 = lambda p: 1 - np.mean((y[~tr] - p) ** 2) / np.var(y[~tr])  # noqa: E731
    return r2(lin), r2(lin + kr.predict_kernel(fit, X[~tr])), fit


def test_linear_plus_kernel_recovers_a_nonlinear_label_and_matches_ridge_on_a_linear_one():
    """At unit scale, on the tuned probe's residual (the spec's rule change C1): |R2_kr - R2_alpha*| < 0.01 on a linear
    label. On the alpha = 100 probe's residual the kernel would take back that probe's 14% shrinkage instead."""
    rng = np.random.default_rng(1)
    X = rng.uniform(-1, 1, (3000, 4))
    tr = rng.random(3000) < 0.7
    r2_lin, r2_kr, fit = _readout(X, np.sin(3 * X[:, 0]) * X[:, 1] + 0.05 * rng.standard_normal(3000), tr)
    assert r2_kr > r2_lin + 0.5 and r2_kr > 0.8, (r2_lin, r2_kr)
    assert fit["record"]["n_landmarks"] == 300 and fit["record"]["final_cholesky_ok"]
    r2_lin, r2_kr, _ = _readout(X, X @ np.array([1.0, -2.0, 0.5, 0.3]) + 0.1 * rng.standard_normal(3000), tr)
    assert abs(r2_kr - r2_lin) < 0.01, (r2_lin, r2_kr)


def test_a_choice_on_a_grid_edge_extends_the_grid_once():
    """sin(8 x) needs a narrow kernel and little ridge: both first choices lie on an edge (c = 1/4, k = -6), each axis
    extends once by two steps, and the final choice (c = 1/4, k = -7) is inside the extended grid."""
    rng = np.random.default_rng(2)
    X = rng.uniform(-1, 1, (1500, 3))
    r = np.sin(8 * X[:, 0]) + 0.02 * rng.standard_normal(1500)
    fit = kr.fit_kernel_residual(X, r, 300, (0.25, 0.5), (-6, -4, -2), 3, 500, SEEDS)
    rec = fit["record"]
    assert rec["extended"] == ["c_low", "k_low"] and not rec["on_edge"]
    assert rec["c_grid"] == [1 / 16, 1 / 8, 0.25, 0.5] and rec["k_grid"] == [-8, -7, -6, -4, -2]
    assert (rec["c"], rec["k"]) == (0.25, -7)
    assert set(rec["cv_mse"]) == {f"{c:g},{k}" for c in rec["c_grid"] for k in rec["k_grid"]}


def test_median_distance_and_rbf():
    X = np.arange(10.0)[:, None]
    assert kr.median_sq_dist(X, 1000, 0) > 0
    K = kr.rbf(X, X, 0.5)
    assert K.dtype == np.float32 and np.allclose(np.diag(K), 1.0) and np.isclose(K[0, 1], np.exp(-0.5))


def test_a_fixed_refit_reproduces_the_cv_fit_at_its_choice():
    """fit_kernel_fixed at the (c, k) the CV chose, with the same seeds and rows, is the CV fit's final fit."""
    rng = np.random.default_rng(3)
    X = rng.uniform(-1, 1, (1200, 3))
    r = np.sin(3 * X[:, 0]) + 0.1 * rng.standard_normal(1200)
    cv = kr.fit_kernel_residual(X, r, 200, (0.5, 1.0, 2.0), (-5, -3, -1), 3, 400, SEEDS)
    fx = kr.fit_kernel_fixed(X, r, 200, cv["record"]["c"], cv["record"]["k"], 400, SEEDS)
    assert fx["gamma"] == cv["gamma"] and np.array_equal(fx["landmarks"], cv["landmarks"])
    assert np.array_equal(fx["beta"], cv["beta"])
    assert np.array_equal(kr.predict_kernel(fx, X[:50]), kr.predict_kernel(cv, X[:50]))
    half = kr.fit_kernel_fixed(X[:600], r[:600], 200, cv["record"]["c"], cv["record"]["k"], 400, SEEDS)
    assert half["record"]["n_rows"] == 600 and half["record"]["final_cholesky_ok"]
