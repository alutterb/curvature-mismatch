"""Test 1 surrogate residuals: the near-OLS split y = beta.x + r, and smooth random fields A exp(-tau L) xi on a kNN
graph of X, with their linear part removed and y's missingness mask copied. L is the random-walk Laplacian
I - D^-1 W of the union-symmetrised graph."""

from typing import Any, Dict

import numpy as np


# ridge = REL_RIDGE * trace(centred X^T X / n): numerical only
REL_RIDGE = 1e-8
# interior knots of the readout link, at the quantiles i / (LINK_KNOTS + 1) of beta.x
LINK_KNOTS = 8


def near_ols(X: np.ndarray, Z: np.ndarray, rows: np.ndarray, rel_ridge: float = REL_RIDGE) -> Dict[str, np.ndarray]:
    """Near-OLS of every column of `Z` (n, t) on `[1, X]` over the boolean mask `rows`; residuals NaN elsewhere."""
    Xr = X[rows]
    n_r = Xr.shape[0]
    mu = Xr.mean(axis=0)
    Xc = Xr - mu
    C = Xc.T @ Xc / n_r
    lam = rel_ridge * np.trace(C)
    Zr = Z[rows]
    zmu = Zr.mean(axis=0)
    beta = np.linalg.solve(C + lam * np.eye(C.shape[0]), Xc.T @ (Zr - zmu) / n_r)
    intercept = zmu - mu @ beta
    resid = np.full(Z.shape, np.nan)
    resid[rows] = Zr - intercept - Xr @ beta
    return {"beta": beta, "intercept": intercept, "resid": resid, "ridge": np.asarray(lam)}


def knn_indices(X: np.ndarray, k: int) -> np.ndarray:
    """The `k` nearest neighbours of every row of `X`, the row itself excluded; shape (n, k)."""
    from sklearn.neighbors import NearestNeighbors

    # default algorithm, metric and n_jobs: neighbour tie order depends on them
    idx = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X, return_distance=False)
    return np.asarray(idx[:, 1:])


def knn_graph(knn: np.ndarray) -> Any:
    """Union-symmetrised 0/1 adjacency of a kNN index array, scipy CSR, no self loops."""
    import scipy.sparse

    n, k = knn.shape
    rows = np.repeat(np.arange(n), k)
    W = scipy.sparse.csr_matrix((np.ones(rows.size), (rows, knn.ravel())), shape=(n, n))
    W = ((W + W.T) > 0).astype(np.float64)
    W.setdiag(0)
    W.eliminate_zeros()
    return W


def heat_diffuse(W: Any, xi: np.ndarray, tau: float) -> np.ndarray:
    """`exp(-tau L) xi` for `L = I - D^-1 W`, all columns of `xi` (n, t) at once."""
    import scipy.sparse
    import scipy.sparse.linalg

    deg = np.asarray(W.sum(axis=1)).ravel()
    L = scipy.sparse.identity(W.shape[0], format="csr") - scipy.sparse.diags(1.0 / deg) @ W
    return np.asarray(scipy.sparse.linalg.expm_multiply(-tau * L, xi))


def surrogate_fields(
    X: np.ndarray, W: Any, rows: np.ndarray, tau: float, n_fields: int, seed: int, rel_ridge: float = REL_RIDGE
) -> np.ndarray:
    """`n_fields` heat-diffused white-noise fields with their near-OLS linear part on X removed; (n, n_fields),
    NaN outside `rows`. Multiply by A for the matched amplitude."""
    xi = np.random.default_rng(seed).standard_normal((X.shape[0], n_fields))
    return near_ols(X, heat_diffuse(W, xi, tau), rows, rel_ridge)["resid"]


def readout_link(K: np.ndarray, y: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """g(K): cubic least-squares regression spline of y on K over `rows`, LINK_KNOTS interior knots at quantiles of
    K, boundary knots at min and max, no penalty; NaN outside `rows`."""
    import scipy.interpolate

    order = np.argsort(K[rows], kind="stable")
    xs = K[rows][order]
    inner = np.quantile(xs, np.arange(1, LINK_KNOTS + 1) / (LINK_KNOTS + 1))
    knots = np.concatenate([np.full(4, xs[0]), inner, np.full(4, xs[-1])])
    spline = scipy.interpolate.make_lsq_spline(xs, y[rows][order], knots, k=3)
    out = np.full(K.shape, np.nan)
    out[rows] = spline(K[rows])
    return out
