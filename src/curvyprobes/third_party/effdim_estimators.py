"""Five functions (kNN helper and four intrinsic-dimension estimators) copied byte for byte from EffDim.

Source: https://github.com/amanasci/EffDim, src/effdim/geometry.py at commit
c1d47d92691dd8290dbad4e487062fdf025028d2 (blob a9b907643a7d88d8832a689f06332c2b2780c7fb, unchanged
since 8695b77, 2026-02-20; authors per EffDim commits 6e7a739, 8d53fca, 65b2662, 8695b77).
Copyright (c) 2024 EffDim Contributors, MIT License (LICENSE-effdim in this directory).
Only the imports these functions need are kept. The function bodies are not edited (defect D6 is
copied as is); curvature-experiment/tests/test_third_party_effdim.py checks their source hashes.
"""
import numpy as np
import faiss
from typing import Optional


def compute_knn_distances(data: np.ndarray, k: int) -> np.ndarray:
    """
    Compute k nearest neighbors distances for each point in data.
    Returns squared distances.
    Excludes the point itself (distance 0).
    """
    n_samples, n_features = data.shape
    # Ensure data is float32 for FAISS and contiguous
    data = np.ascontiguousarray(data, dtype=np.float32)

    # Exact search using L2 distance
    index = faiss.IndexFlatL2(n_features)
    index.add(data)

    # Search for k+1 neighbors (including self)
    k_search = min(k + 1, n_samples)

    # distances_sq is (n_samples, k_search)
    # indices is (n_samples, k_search)
    distances_sq, _ = index.search(data, k_search)

    # The first column corresponds to the point itself (distance ~0)
    # We return the remaining k columns
    return distances_sq[:, 1:]


def mle_dimensionality(
    data: np.ndarray,
    k: int = 10,
    precomputed_knn_dist_sq: Optional[np.ndarray] = None
) -> float:
    """
    Estimate intrinsic dimensionality using Levina-Bickel MLE.
    Includes protection against duplicate points (distance=0).
    Uses FAISS for fast nearest neighbor search.
    """
    n_samples = data.shape[0]
    if n_samples < 2:
        return 0.0

    if precomputed_knn_dist_sq is None:
        # Cap k to available neighbors
        k = min(k, n_samples - 1)
        if k < 2:
            return 0.0

        # Get squared distances to k neighbors
        dist_sq = compute_knn_distances(data, k)
    else:
        dist_sq = precomputed_knn_dist_sq
        k = dist_sq.shape[1]
        if k < 2:
            return 0.0

    # Convert to Euclidean distances
    dist = np.sqrt(dist_sq)

    # Add epsilon to avoid division by zero or log(0)
    dist = dist + 1e-10

    # The k-th neighbor is at index k-1 (last column)
    r_k = dist[:, k-1]  # shape (n_samples,)
    r_j = dist[:, :k-1] # shape (n_samples, k-1)

    # Compute sum of log ratios: sum_{j=1}^{k-1} ln(r_k / r_j)
    # ln(r_k / r_j) = ln(r_k) - ln(r_j)

    # Broadcasting r_k to (n_samples, 1) to subtract
    log_r_k = np.log(r_k).reshape(-1, 1)
    log_r_j = np.log(r_j)

    sum_log_ratios = np.sum(log_r_k - log_r_j, axis=1)

    # Estimate for each point: d_i = (k - 1) / sum_log_ratios
    with np.errstate(divide='ignore', invalid='ignore'):
        dim_estimates = (k - 1) / (sum_log_ratios + 1e-10)

    # Average over all points to get the estimate
    return float(np.mean(dim_estimates))


def two_nn_dimensionality(
    data: np.ndarray,
    precomputed_knn_dist_sq: Optional[np.ndarray] = None
) -> float:
    """
    Estimate intrinsic dimensionality using Two-NN.
    Corrects the regression target to -log(1 - F(mu)).
    Uses FAISS for fast nearest neighbor search.
    """
    n_samples = data.shape[0]
    if n_samples < 3:
        return 0.0

    if precomputed_knn_dist_sq is None:
        # Get squared distances to 2 neighbors (r1, r2)
        dist_sq = compute_knn_distances(data, 2)
    else:
        dist_sq = precomputed_knn_dist_sq

    if dist_sq.shape[1] < 2:
        return 0.0

    # dist_sq has columns: r1^2, r2^2
    r1 = np.sqrt(dist_sq[:, 0])
    r2 = np.sqrt(dist_sq[:, 1])

    # Add epsilon
    r1 = r1 + 1e-10
    r2 = r2 + 1e-10

    mu = r2 / r1

    # Sort mu values
    mu = np.sort(mu)

    # Drop last point to avoid F(mu) = 1 -> log(0)
    mu = mu[:-1]
    n_fit = len(mu)

    if n_fit == 0:
        return 0.0

    # x = ln(mu)
    x = np.log(mu)

    # y = -ln(1 - F(mu)) = -ln(1 - i/N)
    # where i is rank 1..n_fit
    # Note: original paper uses F(mu_i) = i/N where i=1..N
    # Since we dropped the last one, i goes 1..N-1
    i = np.arange(1, n_fit + 1)
    y = -np.log(1.0 - i / n_samples)

    # Linear regression through origin: y = d * x
    # d = (x . y) / (x . x)
    x_dot_x = np.dot(x, x)
    if x_dot_x == 0:
        return 0.0

    d = np.dot(x, y) / x_dot_x
    
    return float(d)


def mind_mlk_dimensionality(
    data: np.ndarray,
    k: int = 10,
    precomputed_knn_dist_sq: Optional[np.ndarray] = None
) -> float:
    """
    Estimate intrinsic dimensionality using MiND-MLk
    (Maximum Likelihood on Minimum Distances, k neighbors).
    Returns the median of per-point estimates for robustness.
    Uses FAISS for fast nearest neighbor search.
    """
    n_samples = data.shape[0]
    if n_samples < 2:
        return 0.0

    if precomputed_knn_dist_sq is None:
        k = min(k, n_samples - 1)
        if k < 2:
            return 0.0
        dist_sq = compute_knn_distances(data, k)
    else:
        dist_sq = precomputed_knn_dist_sq
        k = dist_sq.shape[1]
        if k < 2:
            return 0.0

    # Convert to Euclidean distances
    dist = np.sqrt(dist_sq)

    # Add epsilon to avoid division by zero or log(0)
    dist = dist + 1e-10

    # The k-th neighbor is at index k-1 (last column)
    r_k = dist[:, k - 1].reshape(-1, 1)
    r_j = dist[:, :k - 1]

    log_r_k = np.log(r_k)
    log_r_j = np.log(r_j)

    sum_log_ratios = np.sum(log_r_k - log_r_j, axis=1)

    with np.errstate(divide='ignore', invalid='ignore'):
        dim_estimates = (k - 1) / (sum_log_ratios + 1e-10)

    return float(np.median(dim_estimates))


def tle_dimensionality(
    data: np.ndarray,
    k: int = 10,
    precomputed_knn_dist_sq: Optional[np.ndarray] = None
) -> float:
    """
    Estimate intrinsic dimensionality using TLE
    (Tight Localities Estimator).
    Maximizes likelihood on scale-normalized distances.
    Uses FAISS for fast nearest neighbor search.
    """
    n_samples = data.shape[0]
    if n_samples < 2:
        return 0.0

    if precomputed_knn_dist_sq is None:
        k = min(k, n_samples - 1)
        if k < 2:
            return 0.0
        dist_sq = compute_knn_distances(data, k)
    else:
        dist_sq = precomputed_knn_dist_sq
        k = dist_sq.shape[1]
        if k < 2:
            return 0.0

    # Convert to Euclidean distances
    dist = np.sqrt(dist_sq)

    # Add epsilon to avoid division by zero or log(0)
    dist = dist + 1e-10

    r_k = dist[:, k - 1].reshape(-1, 1)
    r_j = dist[:, :k - 1]

    # Normalized distances
    u_j = r_j / r_k

    # Per-point estimate: d_i = -(k-1) / Σⱼ ln(u_j) = (k-1) / Σⱼ ln(1/u_j)
    log_u = np.log(u_j)
    neg_sum_log_u = -np.sum(log_u, axis=1)

    with np.errstate(divide='ignore', invalid='ignore'):
        dim_estimates = (k - 1) / (neg_sum_log_u + 1e-10)

    return float(np.mean(dim_estimates))
