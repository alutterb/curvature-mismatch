"""RBF kernel ridge with Nystroem features for the nonlinear-gain experiment, numpy/scipy only.

The features are sklearn's Nystroem features Phi = K_nm N with N = U diag(1 / sqrt(max(s, 1e-12))) U^T from the
eigendecomposition of K_mm (sklearn takes an SVD of the same symmetric matrix; for its positive eigenvalues the two
agree, and `test_kernel_ridge` checks the predictions against Nystroem + Ridge). The eigendecomposition is taken once
per bandwidth and shared by every fold and lam; the ridge on Phi is one Cholesky of Phi^T Phi + lam I per
(gamma, fold, lam). Kernel products in float32 (the spec's cast), the solve in float64.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple, cast

import numpy as np
import scipy.linalg


EIG_FLOOR = 1e-12


def sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """(na, nb) squared Euclidean distances, clipped at 0."""
    norms = (A * A).sum(axis=1)[:, None] + (B * B).sum(axis=1)[None, :]
    return cast(np.ndarray, np.maximum(norms - 2.0 * (A @ B.T), 0.0))


def rbf(A: np.ndarray, B: np.ndarray, gamma: float, chunk: int = 4096) -> np.ndarray:
    """(na, nb) float32 exp(-gamma |a - b|^2), in blocks of `chunk` rows of A (BLAS results depend on the block)."""
    out = np.empty((A.shape[0], B.shape[0]), dtype=np.float32)
    for lo in range(0, A.shape[0], chunk):
        out[lo:lo + chunk] = np.exp(-gamma * sq_dists(A[lo:lo + chunk], B))
    return out


def median_sq_dist(X: np.ndarray, n_pairs: int, seed: int) -> float:
    """Median squared distance over n_pairs seeded pairs of distinct rows."""
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    i = rng.integers(0, n, n_pairs)
    j = (i + rng.integers(1, n, n_pairs)) % n
    return float(np.median(((X[i] - X[j]) ** 2).sum(axis=1)))


def normalization(L: np.ndarray, gamma: float) -> np.ndarray:
    """(m, m) float32 Nystroem normalization K_mm^(-1/2) from the eigendecomposition of K_mm."""
    s, U = np.linalg.eigh(rbf(L, L, gamma).astype(np.float64))
    return cast(np.ndarray, ((U / np.sqrt(np.maximum(s, EIG_FLOOR))) @ U.T).astype(np.float32))


def features(X: np.ndarray, L: np.ndarray, gamma: float, N: np.ndarray) -> np.ndarray:
    """Nystroem features Phi = K(X, L) N (float32)."""
    return cast(np.ndarray, rbf(X, L, gamma) @ N)


def solve(A: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, bool]:
    """A^-1 b by Cholesky, falling back to LU (flag False) when A is not positive definite."""
    try:
        return scipy.linalg.cho_solve(scipy.linalg.cho_factor(A, lower=True, check_finite=False), b), True
    except scipy.linalg.LinAlgError:
        return np.linalg.solve(A, b), False


def landmarks_and_scale(
    X: np.ndarray, n_landmarks: int, n_pairs: int, seeds: Dict[str, int]
) -> Tuple[np.ndarray, float]:
    """The seeded landmark rows of X and the median squared distance m2."""
    n = X.shape[0]
    pick = np.random.default_rng(seeds["landmarks"]).choice(n, min(n_landmarks, n), replace=False)
    return X[np.sort(pick)], median_sq_dist(X, n_pairs, seeds["distance_pairs"])


def final_fit(X: np.ndarray, r: np.ndarray, L: np.ndarray, g: float, k: int) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Ridge on the features of all rows at gamma g and lam = 10^k n: (normalization, beta, Cholesky ok)."""
    N = normalization(L, g)
    Phi = features(X, L, g, N)
    A = (Phi.T @ Phi).astype(np.float64) + 10.0**k * X.shape[0] * np.eye(L.shape[0])
    beta, pd_ok = solve(A, (Phi.T @ r.astype(np.float32)).astype(np.float64))
    return N, beta, pd_ok


def cv_table(
    X: np.ndarray, r: np.ndarray, L: np.ndarray, m2: float, folds: np.ndarray, cs: Sequence[float], ks: Sequence[int]
) -> Tuple[Dict[Tuple[float, int], float], int]:
    """{(c, k): mean squared validation error} over the folds, and the number of LU fallbacks."""
    n_f, eye = int(folds.max()) + 1, np.eye(L.shape[0])
    table: Dict[Tuple[float, int], float] = {}
    n_lu = 0
    for c in cs:
        g = 1.0 / (c * m2)
        Phi = features(X, L, g, normalization(L, g))
        P = [Phi[folds == f] for f in range(n_f)]
        R = [r[folds == f] for f in range(n_f)]
        A_f = [(P_f.T @ P_f).astype(np.float64) for P_f in P]
        b_f = [(P_f.T @ r_f.astype(np.float32)).astype(np.float64) for P_f, r_f in zip(P, R)]
        A = sum(A_f[1:], A_f[0])  # left to right in fold order
        b = sum(b_f[1:], b_f[0])
        for k in ks:
            sse = 0.0
            for f in range(n_f):
                n_tr = int((folds != f).sum())
                beta, ok = solve(A - A_f[f] + 10.0**k * n_tr * eye, b - b_f[f])
                n_lu += 0 if ok else 1
                sse += float(((R[f] - P[f] @ beta.astype(np.float32)) ** 2).sum())
            table[(c, k)] = sse / X.shape[0]
    return table, n_lu


def extend_axis(v: Any, grid: List[Any], axis: str, low: List[Any], high: List[Any], extended: List[str]) -> List[Any]:
    """The new values (low or high) when v sits on a not yet extended edge of grid; the edge goes into extended."""
    for side, edge, new in (("low", grid[0], low), ("high", grid[-1], high)):
        if v == edge and f"{axis}_{side}" not in extended:
            extended.append(f"{axis}_{side}")
            return new
    return []


def fit_kernel_residual(
    X: np.ndarray, r: np.ndarray, n_landmarks: int, cs: Sequence[float], ks: Sequence[int], n_folds: int,
    n_pairs: int, seeds: Dict[str, int],
) -> Dict[str, Any]:
    """Kernel ridge of r (n,) on X (n, D): landmarks n_landmarks seeded rows of X, gamma = 1 / (c m2) with m2 the median
    squared distance of n_pairs seeded pairs, lam = 10^k x (rows of the fit), (c, k) by n_folds-fold cross-validation
    on the grid cs x ks. A choice on a grid edge extends that axis once by two steps (c by factors of 2, k by 1) and is
    flagged if it lands on the new edge. Returns the landmarks, gamma, the normalization, beta and the record."""
    n = X.shape[0]
    L, m2 = landmarks_and_scale(X, n_landmarks, n_pairs, seeds)
    folds = np.zeros(n, dtype=np.int64)
    folds[np.random.default_rng(seeds["cv_folds"]).permutation(n)] = np.arange(n) % n_folds
    cs_l, ks_l = sorted(cs), sorted(ks)
    table, n_lu = cv_table(X, r, L, m2, folds, cs_l, ks_l)
    extended: List[str] = []
    for _ in range(2):
        c, k = min(table, key=table.__getitem__)  # the first in insertion order on a tie
        new_c = extend_axis(c, cs_l, "c", [c / 4, c / 2], [c * 2, c * 4], extended)
        new_k = extend_axis(k, ks_l, "k", [k - 2, k - 1], [k + 1, k + 2], extended)
        if not new_c and not new_k:
            break
        cs_l, ks_l = sorted(cs_l + new_c), sorted(ks_l + new_k)
        for cc in cs_l:
            if missing := [kk for kk in ks_l if (cc, kk) not in table]:
                more, more_lu = cv_table(X, r, L, m2, folds, [cc], missing)
                table.update(more)
                n_lu += more_lu
    c, k = min(table, key=table.__getitem__)
    g = 1.0 / (c * m2)
    N, beta, pd_ok = final_fit(X, r, L, g, k)
    record = {
        "c": c, "k": k, "gamma": g, "median_sq_dist": m2, "bandwidth": float(np.sqrt(1.0 / (2.0 * g))),
        "c_grid": cs_l, "k_grid": ks_l, "extended": extended,
        "on_edge": bool(c in (cs_l[0], cs_l[-1]) or k in (ks_l[0], ks_l[-1])), "final_cholesky_ok": pd_ok,
        "cv_lu_fallbacks": n_lu, "cv_mse": {f"{cc:g},{kk}": v for (cc, kk), v in sorted(table.items())},
        "n_rows": n, "n_landmarks": int(L.shape[0]),
    }
    return {"landmarks": L, "gamma": g, "normalization": N, "beta": beta, "record": record}


def fit_kernel_fixed(
    X: np.ndarray, r: np.ndarray, n_landmarks: int, c: float, k: int, n_pairs: int, seeds: Dict[str, int]
) -> Dict[str, Any]:
    """Kernel ridge of r on X at a fixed (c, k), chosen elsewhere: the landmarks and m2 drawn from this X as
    fit_kernel_residual draws them, gamma = 1 / (c m2), final fit on all rows of this X."""
    L, m2 = landmarks_and_scale(X, n_landmarks, n_pairs, seeds)
    g = 1.0 / (c * m2)
    N, beta, pd_ok = final_fit(X, r, L, g, k)
    record = {
        "c": c, "k": k, "gamma": g, "median_sq_dist": m2, "final_cholesky_ok": pd_ok,
        "n_rows": int(X.shape[0]), "n_landmarks": int(L.shape[0]),
    }
    return {"landmarks": L, "gamma": g, "normalization": N, "beta": beta, "record": record}


def predict_kernel(fit: Dict[str, Any], X: np.ndarray) -> np.ndarray:
    """Predictions of a kernel fit at X."""
    Phi = features(X, fit["landmarks"], fit["gamma"], fit["normalization"]).astype(np.float64)
    return cast(np.ndarray, Phi @ fit["beta"])


def nystroem_ridge_reference(
    X: np.ndarray, r: np.ndarray, L: np.ndarray, gamma: float, lam: float, X_new: Optional[np.ndarray] = None
) -> np.ndarray:
    """Tests only: sklearn's Nystroem + Ridge on the same landmarks, predicted at X (or X_new)."""
    from sklearn.kernel_approximation import Nystroem
    from sklearn.linear_model import Ridge

    ny = Nystroem(gamma=gamma, n_components=L.shape[0], random_state=0).fit(L)
    ridge = Ridge(alpha=lam, fit_intercept=False).fit(ny.transform(X), r)
    return np.asarray(ridge.predict(ny.transform(X if X_new is None else X_new)))
