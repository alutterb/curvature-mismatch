"""experiments/floor_calibration.py: the closed-form floor of the arc, the posterior quadrature, the varying arc's
curvature, the off-manifold scale, the global split recovering the arc's floor, and the whitening check."""

import numpy as np

from curvyprobes.experiments import floor_calibration as fc
from curvyprobes.experiments import linear_floor as lf


def test_the_closed_form_floor():
    assert fc.closed_form_floor(fc.arc(0.0)) < 1e-14  # the straight embedding: an affine readout is exact
    g = [fc.closed_form_floor(fc.arc(k)) for k in fc.KAPPAS]
    assert all(b > a for a, b in zip(g, g[1:]))  # more bending, a larger floor
    rng = np.random.default_rng(0)
    t = rng.uniform(-1, 1, 400_000)
    B = np.column_stack([np.ones_like(t), fc.arc(2.0)(t)])
    coef, *_ = np.linalg.lstsq(B, t, rcond=None)
    assert np.isclose(fc.closed_form_floor(fc.arc(2.0)), np.mean((t - B @ coef) ** 2), rtol=0.02)
    # the handoff's other example on the same quadrature: X = (T, T^2), Y = T^3 has G = 4/175
    tq, wq = np.polynomial.legendre.leggauss(50)
    Bq = np.column_stack([np.ones_like(tq), tq, tq**2])
    c, *_ = np.linalg.lstsq(Bq * np.sqrt(wq / 2)[:, None], tq**3 * np.sqrt(wq / 2), rcond=None)
    assert np.isclose((wq / 2) @ (tq**3 - Bq @ c) ** 2, 4 / 175)


def test_the_posterior_and_the_noisy_truth(monkeypatch):
    F = fc.arc(1.0)
    t = np.linspace(-0.8, 0.8, 9)
    post = fc.posterior(F(t), F, 1e-3)
    assert np.allclose(post["m"], t, atol=1e-4) and (post["var"] < 1e-5).all()
    monkeypatch.setattr(fc, "N_TRUTH", 50_000)
    small, big = fc.noisy_truth(F, 0.01, 0), fc.noisy_truth(F, 0.2, 0)
    assert small["R_Bayes"] < big["R_Bayes"] and np.isclose(small["R_Bayes"], fc.SIGMA_Y**2, rtol=0.05)
    assert np.isclose(small["G"], fc.closed_form_floor(F), rtol=0.1)
    assert np.isclose(big["R_lin"], big["R_Bayes"] + big["G"])


def test_the_varying_arc_bends_as_stated():
    F = fc.varying_arc()
    t = np.linspace(-0.9, 0.9, 7)
    h = 1e-3
    d1 = (F(t + h) - F(t - h)) / (2 * h)
    d2 = (F(t + h) - 2 * F(t) + F(t - h)) / h**2
    assert np.allclose(np.linalg.norm(d1, axis=1), 1.0, atol=1e-3)
    assert np.allclose(np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]), fc.KAPPA_MAX * (1 + t) / 2, atol=2e-2)


def test_the_off_manifold_scale():
    rng = np.random.default_rng(1)
    X = np.zeros((3000, 30))
    X[:, :16] = rng.standard_normal((3000, 16))
    X[:, 16:] = 0.1 * rng.standard_normal((3000, 14))
    idx = np.argsort(((X[:20, None] - X[None]) ** 2).sum(axis=2), axis=1)[:, :500]
    sc = fc.offmanifold_sigma(X, idx, fc.arc(0.0))
    assert 0 < sc["q"] < 0.02 and np.isclose(sc["V_arc"], 1 / 3, rtol=1e-6)
    assert np.isclose(sc["sigma_x"], np.sqrt(sc["q"] / 3 / fc.D))


def test_the_varying_arc_local_check_runs_without_the_kernel():
    cfg = fc.calibration_config("reduced")
    smp = fc.sample(fc.varying_arc(), fc.isometry(6, 12), 0.0, 8000, 7)
    out = fc.local_check(smp, cfg, 8, n_anchors=64, k=400)
    assert out["n_anchors"] == 64 and np.isfinite(out["rho_G_kappa"]) and len(out["G_mean_by_kappa_tercile"]) == 3


def test_the_calibration_budgets():
    assert not fc.calibration_config("reduced").kernel and fc.calibration_config("reduced").choose == "first_fold"
    assert fc.calibration_config("spec").kernel and fc.calibration_config().choose == "every_fold"


def test_the_split_recovers_the_arc():
    cfg = fc.calibration_config("reduced")
    cfg.n_boot = 200
    U = fc.isometry(3, 20)
    F = fc.arc(2.0)
    smp = fc.sample(F, U, 0.0, 20_000, 4)
    truth = {"R_Bayes": fc.SIGMA_Y**2, "G": fc.closed_form_floor(F), "R_lin": fc.SIGMA_Y**2 + fc.closed_form_floor(F)}
    rec, _ = lf.global_split(smp["X"], smp["y"], 0.1, cfg, 5, curve=False)
    rv = fc.recovery(rec, truth)
    assert rv["G_in_G_hat_interval"] and rv["R_Bayes_in_R_flex_interval"] and rv["R_lin_in_interval"], rv
    assert abs(rv["best_affine_excess_over_truth"]) < 0.002


def test_whitening_leaves_the_affine_readout_and_its_floor_unchanged():
    """OLS is affine invariant: its out-of-fold predictions on A (X - mean) equal those on X (to 1e-8), and so does
    G^_OLS = MSE(OLS) - MSE(OLS + kNN of its residual), the residual model fitted in the raw coordinates
    (floor_calibration.whitening_check, which the calibration job runs). Near-OLS's numerical ridge (1e-8 x trace)
    is not affine invariant: its difference is about 1e-8 x trace / (the variance of a direction), reported only."""
    rng = np.random.default_rng(5)
    X = rng.standard_normal((3000, 6)) @ rng.standard_normal((6, 6)) + 2.0
    y = np.sin(X[:, 0]) + 0.1 * rng.standard_normal(3000)
    out = fc.whitening_check({"X": X, "y": y, "U": fc.isometry(0, 6)}, lf.Config(), 1, 2.0)
    assert out["ols_max_abs_diff"] < 1e-8 and out["G_hat_ols_abs_diff"] < 1e-8 and out["G_hat_ols"][0] > 0.1
    assert 0 < out["near_ols_max_abs_diff"] < 1e-4
    assert not np.isclose(out["II_norm_raw_median"], out["II_norm_whitened_median"], rtol=1e-3)
    assert np.isclose(out["II_norm_raw_median"], 2.0)  # the arc's curvature kappa
