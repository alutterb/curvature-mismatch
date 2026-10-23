"""Test 1 surrogate residuals (docs/superpowers/specs/2026-10-14-test1-streamlined-design.md, Method 1-2): the
near-OLS split y = beta.x + r, and smooth random fields A exp(-tau L) xi on a kNN graph of X, with their linear part
removed and y's missingness mask copied. L is the random-walk Laplacian I - D^-1 W of the union-symmetrised graph."""

from typing import Any, Dict

import numpy as np


REL_RIDGE = 1e-8  # ridge = REL_RIDGE * trace(centred X^T X / n): numerical only


def near_ols(X: np.ndarray, Z: np.ndarray, rows: np.ndarray, rel_ridge: float = REL_RIDGE) -> Dict[str, np.ndarray]:
    """Near-OLS of every column of Z (n, t) on [1, X] over ``rows`` (a boolean mask). Returns beta (D, t), the
    intercept (t,) and the residual Z - intercept - X beta, NaN outside ``rows``."""
    Xr = X[rows]
    mu = Xr.mean(axis=0)
    Xc = Xr - mu
    C = Xc.T @ Xc / Xr.shape[0]
    lam = rel_ridge * np.trace(C)
    Zr = Z[rows]
    zmu = Zr.mean(axis=0)
    beta = np.linalg.solve(C + lam * np.eye(C.shape[0]), Xc.T @ (Zr - zmu) / Xr.shape[0])
    intercept = zmu - mu @ beta
    resid = np.full(Z.shape, np.nan)
    resid[rows] = Zr - intercept - Xr @ beta
    return {"beta": beta, "intercept": intercept, "resid": resid, "ridge": np.asarray(lam)}


def knn_indices(X: np.ndarray, k: int) -> np.ndarray:
    """(n, k) indices of each row's k nearest other rows (sklearn brute force, the row itself dropped)."""
    from sklearn.neighbors import NearestNeighbors

    idx = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X, return_distance=False)
    return np.asarray(idx[:, 1:])


def knn_graph(knn: np.ndarray) -> Any:
    """Union-symmetrised 0/1 adjacency (scipy CSR, no self loops) from kNN indices (n, k)."""
    from scipy import sparse

    n, k = knn.shape
    rows = np.repeat(np.arange(n), k)
    W = sparse.csr_matrix((np.ones(rows.size), (rows, knn.ravel())), shape=(n, n))
    W = ((W + W.T) > 0).astype(np.float64)
    W.setdiag(0)
    W.eliminate_zeros()
    return W


def heat_diffuse(W: Any, xi: np.ndarray, tau: float) -> np.ndarray:
    """exp(-tau L) xi for L = I - D^-1 W, column by column of xi (n, t)."""
    from scipy import sparse
    from scipy.sparse.linalg import expm_multiply

    deg = np.asarray(W.sum(axis=1)).ravel()
    L = sparse.identity(W.shape[0], format="csr") - sparse.diags(1.0 / deg) @ W
    return np.asarray(expm_multiply(-tau * L, xi))


def surrogate_fields(
    X: np.ndarray, W: Any, rows: np.ndarray, tau: float, n_fields: int, seed: int, rel_ridge: float = REL_RIDGE
) -> np.ndarray:
    """(n, n_fields) unit-amplitude surrogate residuals: white noise xi (seeded), diffused for time tau, its near-OLS
    linear part on ``rows`` removed, NaN outside ``rows``. Multiply by A for the matched amplitude."""
    xi = np.random.default_rng(seed).standard_normal((X.shape[0], n_fields))
    return near_ols(X, heat_diffuse(W, xi, tau), rows, rel_ridge)["resid"]


LINK_KNOTS = 8  # interior knots of the readout link, at the quantiles i / (LINK_KNOTS + 1) of beta.x


def readout_link(K: np.ndarray, y: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """g(K): a cubic least-squares regression spline of y on the readout K = beta.x over ``rows``, LINK_KNOTS interior
    knots at quantiles of K, boundary knots at its minimum and maximum, no penalty. NaN outside ``rows``."""
    from scipy.interpolate import make_lsq_spline

    order = np.argsort(K[rows], kind="stable")
    xs = K[rows][order]
    inner = np.quantile(xs, np.arange(1, LINK_KNOTS + 1) / (LINK_KNOTS + 1))
    knots = np.concatenate([np.full(4, xs[0]), inner, np.full(4, xs[-1])])
    spline = make_lsq_spline(xs, y[rows][order], knots, k=3)
    out = np.full(K.shape, np.nan)
    out[rows] = spline(K[rows])
    return out
