"""k-nearest-neighbour regression for the linear-floor experiment (docs/superpowers/specs/2026-10-17-linear-floor-split-
design.md, Estimation 3): the mean of each target column over a query's k nearest reference rows (sklearn's
brute-force search, Euclidean or cosine), k chosen per column by an inner cross-validation on the reference rows. The
neighbour search is done once for all columns (the residual and the pure version share it)."""

from typing import Any, Dict, Optional, Sequence

import numpy as np


KS = (5, 10, 20, 50, 100, 200)
METRICS = ("euclidean", "cosine")


def knn_means(X_ref: np.ndarray, R_ref: np.ndarray, X_query: np.ndarray, ks: Sequence[int], metric: str) -> np.ndarray:
    """(n_query, t, len(ks)): for each column of R_ref (n_ref, t) and each k in ks, the mean over the query's k
    nearest rows of X_ref."""
    from sklearn.neighbors import NearestNeighbors

    idx = (
        NearestNeighbors(n_neighbors=max(ks), algorithm="brute", metric=metric)
        .fit(X_ref)
        .kneighbors(X_query, return_distance=False)
    )
    csum = np.cumsum(np.asarray(R_ref, dtype=np.float64)[idx], axis=1)  # (n_query, kmax, t)
    return np.stack([csum[:, k - 1] / k for k in ks], axis=2)


def fit_predict(
    X_ref: np.ndarray,
    R_ref: np.ndarray,
    X_query: np.ndarray,
    metric: str,
    n_folds: int,
    seed: int,
    ks: Sequence[int] = KS,
    k_fixed: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """kNN regression of every column of R_ref (n, t) on X_ref: k chosen per column among ks by n_folds-fold
    cross-validation over the reference rows (seeded folds, pooled mean squared validation error), or given per column
    by ``k_fixed`` (no CV), then predicted at X_query from all reference rows. Returns {"pred": (n_query, t),
    "k": [t], "cv_mse": [t][len(ks)] or None}."""
    R = np.asarray(R_ref, dtype=np.float64).reshape(X_ref.shape[0], -1)
    if k_fixed is not None:
        order = sorted(set(int(k) for k in k_fixed))
        allk = knn_means(X_ref, R, X_query, order, metric)
        pred = np.stack([allk[:, c, order.index(int(k))] for c, k in enumerate(k_fixed)], axis=1)
        return {"pred": pred, "k": [int(k) for k in k_fixed], "cv_mse": None}
    n = X_ref.shape[0]
    folds = np.zeros(n, dtype=np.int64)
    folds[np.random.default_rng(seed).permutation(n)] = np.arange(n) % n_folds
    sse = np.zeros((R.shape[1], len(ks)))
    for f in range(n_folds):
        va = folds == f
        P = knn_means(X_ref[~va], R[~va], X_ref[va], ks, metric)
        sse += ((P - R[va][:, :, None]) ** 2).sum(axis=0)
    cv = sse / n
    best = [int(ks[j]) for j in np.argmin(cv, axis=1)]
    allk = knn_means(X_ref, R, X_query, sorted(set(best)), metric)
    order = sorted(set(best))
    pred = np.stack([allk[:, c, order.index(k)] for c, k in enumerate(best)], axis=1)
    return {"pred": pred, "k": best, "cv_mse": cv.tolist()}
