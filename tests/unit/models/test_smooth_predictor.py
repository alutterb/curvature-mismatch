"""The smooth predictor phi (U3 of docs/plans/2026-11-06-2149-feat-hess-denoise-plan.md): its local quadratic
Hessian recovers a known Hessian on a smooth target, and NaN label rows still receive a prediction."""

import numpy as np
import torch

from curvyprobes.geometry.algebra import local_quadratics
from curvyprobes.models.smooth_predictor import train_smooth_predictor
from curvyprobes.probes.panels import knn_panel


N, B, K = 6000, 64, 400


def _plane(seed=0):
    rng = np.random.default_rng(seed)
    z = rng.uniform(-1.0, 1.0, (N, 2))
    W, _ = np.linalg.qr(rng.standard_normal((8, 2)))
    X = z @ W.T
    H = np.array([[1.5, 0.4], [0.4, -0.8]])
    b = np.array([0.3, -0.6])
    y = 0.5 * np.einsum("ni,ij,nj->n", z, H, z) + z @ b
    a = np.sort(rng.choice(np.flatnonzero(np.abs(z).max(axis=1) < 0.7), B, replace=False))
    geo = {
        "J": np.broadcast_to(W, (B, 8, 2)).copy(),
        "ginv": np.broadcast_to(np.eye(2), (B, 2, 2)).copy(),
        "g": np.broadcast_to(np.eye(2), (B, 2, 2)).copy(),
    }
    return X, y, a, geo, H


def test_phi_hessian_recovers_known_hessian_on_smooth_target():
    X, y, a, geo, H = _plane()
    threads = torch.get_num_threads()
    torch.set_num_threads(4)
    try:
        fit = train_smooth_predictor(X, y, hidden=(64, 64), max_epochs=120, lr=3e-3, patience=20)
    finally:
        torch.set_num_threads(threads)
    assert fit["r2_holdout"] > 0.98 and fit["phi"].shape == (N,)
    neigh = knn_panel(X, a, K)["indices"]
    lq = local_quadratics(X, a, neigh, geo, {"f": fit["phi"], "y": y}, 32)
    rel_phi = np.linalg.norm(lq["hess"]["f"] - H, axis=(1, 2)) / np.linalg.norm(H)
    rel_y = np.linalg.norm(lq["hess"]["y"] - H, axis=(1, 2)) / np.linalg.norm(H)
    assert np.median(rel_y) < 1e-6  # the noise-free label itself: the estimator is exact on a quadratic
    assert np.median(rel_phi) < 0.2


def test_nan_rows_are_skipped_for_training_and_still_predicted():
    X, y, *_ = _plane(1)
    y = y.copy()
    y[:500] = np.nan
    fit = train_smooth_predictor(X, y, hidden=(16,), max_epochs=3, patience=1)
    assert np.isfinite(fit["phi"]).all() and fit["n_train"] + fit["n_holdout"] == N - 500
    assert fit["holdout_idx"].size == fit["n_holdout"] and np.isfinite(y[fit["holdout_idx"]]).all()
    assert fit["epochs"] <= 3
