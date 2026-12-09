"""Point-cloud mean curvature and its Swiss-roll ground truth (spec 5.4 geometry/point_cloud.py): every function of
pu_manifold/curvature_probe.py; the analytic H vector of pu_manifold/decoder_curvature.py joins at step 3. Its
curvature convention constant is in geometry/conventions.py from step 3 on.
"""

from typing import Any

import numpy as np
from scipy.special import gammaln
from scipy.stats import spearmanr
from sklearn.datasets import make_swiss_roll
from sklearn.neighbors import NearestNeighbors


def swiss_roll_analytic_H(t: np.ndarray) -> np.ndarray:
    """Trace-convention mean curvature of the RAW make_swiss_roll surface X(t, y) = (t cos t, y, t sin t).

    A ruled cylinder over the Archimedean spiral r(t) = t; the ruling has zero curvature, so tr(II) is the spiral's
    curvature, by the polar formula kappa = (r^2 + 2 r'^2 - r r'') / (r^2 + r'^2)^1.5 with r = t, r' = 1, r'' = 0:
    kappa(t) = (t^2 + 2) / (1 + t^2)^1.5. Trace convention: twice the averaged kappa/2;
    test_curvature_convention_is_trace_not_averaged pins this.
    """
    t = np.asarray(t, dtype=np.float64)
    return np.asarray((t**2 + 2) / (1 + t**2) ** 1.5)


def swiss_roll_analytic_H_scaled(t: np.ndarray, global_std: float) -> np.ndarray:
    """Curvature has units of inverse length: CLAUDE.md's mandatory preprocessing centres and divides by ONE global
    scalar standard deviation (X_raw.std(), no axis), so distances shrink by 1/s and curvature grows by s. Apply before
    comparing with H_est."""
    return swiss_roll_analytic_H(t) * global_std


def make_swiss_roll_fixture(n: int, seed: int) -> dict[str, Any]:
    """The mandatory Swiss roll anchor through the same interface shape as make_graph_of_function_fixture (so plan
    02.5-07's sweep runner treats both uniformly)."""
    X_raw, t = make_swiss_roll(n_samples=n, noise=0.0, random_state=seed)
    global_std = float(X_raw.std())
    X = (X_raw - X_raw.mean(axis=0)) / global_std
    return {"X": X, "t": t, "H_norm": swiss_roll_analytic_H_scaled(t, global_std), "global_std": global_std}


def local_tangent_basis(centered: np.ndarray, d: int) -> np.ndarray:
    """(d, D) top-d right singular vectors of a (k, D) centred neighbourhood, by the thin SVD (O(k^2 D) against O(D^3)
    for the covariance: at D = 768, n = 10,000 seconds against hours)."""
    k, D = centered.shape
    if d > min(k, D):
        raise ValueError(
            f"local_tangent_basis: d={d} exceeds min(k={k}, D={D}); cannot extract a {d}-dimensional tangent basis "
            f"from {k} neighbours in {D} dimensions."
        )
    return np.linalg.svd(centered, full_matrices=False)[2][:d]


def local_density_weights(X: np.ndarray, k_density: int, d: int) -> np.ndarray:
    """Inverse k-NN density weights w_i = 1/rho_i, normalised to mean 1.

    rho_i = k_density / (n V_d r_i^d), r_i the distance to the k_density-th neighbour, V_d = pi^(d/2) / Gamma(d/2 + 1);
    computed in log space with gammaln and shifted by the max. k_density is the only constant (no strength knob). On a
    flat manifold asymmetric sampling gives a nonzero centroid displacement that centroid_mean_curvature would read as
    ||H||; weighting removes that tangential bias.
    """
    n = X.shape[0]
    dist = NearestNeighbors(n_neighbors=k_density + 1).fit(X).kneighbors(X)[0]  # dist[:, 0] is self
    r = dist[:, k_density]
    log_Vd = (d / 2.0) * np.log(np.pi) - gammaln(d / 2.0 + 1.0)
    log_w = np.log(n) + log_Vd + d * np.log(r) - np.log(k_density)
    log_w = log_w - log_w.max()
    w = np.exp(log_w)
    return np.asarray(w / w.mean())


def centroid_mean_curvature(X: np.ndarray, k: int, d: int, density_correct: bool = False,
                            k_density: int | None = None) -> np.ndarray:
    """(n, D) trace-convention mean curvature vectors from the centroid displacement of each k-neighbourhood.

    Per point p: centered = neigh - p, gap = centered.mean(axis=0), Vt from local_tangent_basis,
    gap_normal = gap - Vt.T @ (Vt @ gap) (the (D, D) projector is never formed), r2 = mean(||centered||^2),
    H = gap_normal * (2 d / r2).

    Scale constant: for u uniform in a d-ball of radius r, E[c - p] = (r^2 / (2(d+2))) H and
    E[u_i u_j] = (r^2 / (d+2)) delta_ij, so r2 = d r^2 / (d+2) and H = (2d / r2) gap, not 2(d+2) / r2. On an exact
    symmetric neighbourhood of a unit d-sphere, d in {2, 3, 5, 8}, 2(d+2)/r2 returns H = d + 2 and 2d/r2 the true H = d;
    test_centroid_estimator_known_curvature checks this (a Spearman rank check cannot).

    Caveats: (1) exact only as the radius -> 0, O(r^2) relative bias at finite k; (2) non-uniform density gives a
    nonzero gap even on a flat manifold, uncorrected by default (density_correct=True weights by
    local_density_weights and requires k_density); (3) recovers H and ||H||, never the full II.
    """
    if density_correct and k_density is None:
        raise ValueError("centroid_mean_curvature: k_density must be given when density_correct=True.")
    _, idx = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)  # idx[:, 0] is self
    weights = local_density_weights(X, k_density, d) if density_correct and k_density is not None else None
    H_est = np.zeros(X.shape, dtype=np.float64)
    for i in range(X.shape[0]):
        neigh_idx = idx[i, 1:]
        centered = X[neigh_idx] - X[i]
        if weights is not None:
            w = weights[neigh_idx]
            w_sum = w.sum()
            gap = (w[:, None] * centered).sum(axis=0) / w_sum
            r2 = (w * np.sum(centered**2, axis=1)).sum() / w_sum
        else:
            gap = centered.mean(axis=0)
            r2 = np.mean(np.sum(centered**2, axis=1))
        Vt = local_tangent_basis(centered, d)
        gap_normal = gap - Vt.T @ (Vt @ gap)
        H_est[i] = gap_normal * (2 * d / r2)
    return H_est


def mean_curvature_norm(H_vec: np.ndarray) -> np.ndarray:
    """||H||, the only reportable scalar: a signed scalar along a chosen normal is sign-ambiguous in high codimension
    (no canonical outward direction), which is why curvature.py's docstring and CURV-03 mandate the norm."""
    return np.asarray(np.linalg.norm(H_vec, axis=-1))


def spearman_gate_statistic(h_est_norm: np.ndarray, h_true_norm: np.ndarray) -> float:
    """D-01's gating statistic: ordering, not magnitude, is gated (Phase 4 partitions the manifold by |H| quantiles; the
    trace-vs-averaged question OQ-CONV affects only magnitude)."""
    return float(spearmanr(h_est_norm, h_true_norm).statistic)


def median_relative_error(h_est_norm: np.ndarray, h_true_norm: np.ndarray, floor: float | None = None) -> float:
    """NON-GATING evidence under D-01 (the gate is spearman_gate_statistic); correct only when both sides are trace
    convention and on the same global_std scale."""
    h_est_norm = np.asarray(h_est_norm, dtype=np.float64)
    h_true_norm = np.asarray(h_true_norm, dtype=np.float64)
    if floor is None:
        floor = 1e-3 * np.median(np.abs(h_true_norm))
    denom = np.maximum(np.abs(h_true_norm), floor)
    return float(np.median(np.abs(h_est_norm - h_true_norm) / denom))


def swiss_roll_analytic_H_vector(t: np.ndarray, global_std: float) -> np.ndarray:
    """(n, 3) analytic mean curvature VECTOR of the preprocessed Swiss roll: the curvature vector of the spiral
    c(t) = (t cos t, t sin t) in the x-z plane; its norm matches swiss_roll_analytic_H_scaled
    (test_swiss_roll_analytic_H_vector_norm_pins_sealed_module)."""
    t = np.asarray(t, dtype=np.float64)
    d1 = np.stack([np.cos(t) - t * np.sin(t), np.sin(t) + t * np.cos(t)], axis=1)
    d2 = np.stack([-2 * np.sin(t) - t * np.cos(t), 2 * np.cos(t) - t * np.sin(t)], axis=1)
    speed2 = np.sum(d1 * d1, axis=1)
    k_vec = (d2 - (np.sum(d2 * d1, axis=1) / speed2)[:, None] * d1) / speed2[:, None]
    H_vec = np.zeros((t.shape[0], 3), dtype=np.float64)
    H_vec[:, 0] = k_vec[:, 0] * global_std  # column 1, the ruling, stays 0
    H_vec[:, 2] = k_vec[:, 1] * global_std
    return H_vec
