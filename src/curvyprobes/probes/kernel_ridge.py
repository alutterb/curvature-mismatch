"""RBF kernel ridge with Nystroem features for the nonlinear-gain experiment
(docs/superpowers/specs/2026-10-16-nonlinear-gain-design.md), numpy/scipy only.

The features are sklearn's Nystroem features Phi = K_nm N with N = U diag(1 / sqrt(max(s, 1e-12))) U^T from the
eigendecomposition of K_mm (sklearn takes an SVD of the same symmetric matrix; for its positive eigenvalues the two
agree, and `test_kernel_ridge` checks the predictions against Nystroem + Ridge). The eigendecomposition is taken once
per bandwidth and shared by every fold and lam; the ridge on Phi is one Cholesky of Phi^T Phi + lam I per
(gamma, fold, lam). Kernel products in float32 (the spec's cast), the solve in float64."""

from typing import Any, Dict, List, Optional, Sequence, Tuple, cast

import numpy as np


EIG_FLOOR = 1e-12  # sklearn's Nystroem floor on the kernel's singular values


def sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """(na, nb) squared Euclidean distances, float64, clipped at 0."""
    d2 = (A * A).sum(axis=1)[:, None] + (B * B).sum(axis=1)[None, :] - 2.0 * (A @ B.T)
    return cast(np.ndarray, np.maximum(d2, 0.0))


def rbf(A: np.ndarray, B: np.ndarray, gamma: float, chunk: int = 4096) -> np.ndarray:
    """(na, nb) float32 exp(-gamma |a - b|^2), computed in float64 chunks of rows of A."""
    out = np.empty((A.shape[0], B.shape[0]), dtype=np.float32)
    for lo in range(0, A.shape[0], chunk):
        out[lo : lo + chunk] = np.exp(-gamma * sq_dists(A[lo : lo + chunk], B))
    return out


def median_sq_dist(X: np.ndarray, n_pairs: int, seed: int) -> float:
    """The median squared distance over n_pairs seeded random pairs of distinct rows of X."""
    rng = np.random.default_rng(seed)
    i = rng.integers(0, X.shape[0], n_pairs)
    j = (i + rng.integers(1, X.shape[0], n_pairs)) % X.shape[0]
    return float(np.median(((X[i] - X[j]) ** 2).sum(axis=1)))


def normalization(L: np.ndarray, gamma: float) -> np.ndarray:
    """(m, m) float32 Nystroem normalization K_mm^(-1/2) on the landmarks L, eigenvalues floored at EIG_FLOOR."""
    s, U = np.linalg.eigh(rbf(L, L, gamma).astype(np.float64))
    return cast(np.ndarray, ((U / np.sqrt(np.maximum(s, EIG_FLOOR))) @ U.T).astype(np.float32))


def features(X: np.ndarray, L: np.ndarray, gamma: float, N: np.ndarray) -> np.ndarray:
    """(n, m) float32 Nystroem features of the rows of X."""
    return cast(np.ndarray, rbf(X, L, gamma) @ N)


def _solve(A: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, bool]:
    """A^-1 b by Cholesky; LU (and False) when A is not numerically positive definite."""
    from scipy.linalg import LinAlgError, cho_factor, cho_solve

    try:
        return cast(np.ndarray, cho_solve(cho_factor(A, lower=True, check_finite=False), b)), True
    except LinAlgError:
        return cast(np.ndarray, np.linalg.solve(A, b)), False


def _landmarks_scale(X: np.ndarray, n_landmarks: int, n_pairs: int, seeds: Dict[str, int]) -> Tuple[np.ndarray, float]:
    """n_landmarks seeded rows of X and the median squared distance of n_pairs seeded pairs."""
    n = X.shape[0]
    L = X[np.sort(np.random.default_rng(seeds["landmarks"]).choice(n, min(n_landmarks, n), replace=False))]
    return L, median_sq_dist(X, n_pairs, seeds["distance_pairs"])


def _final(X: np.ndarray, r: np.ndarray, L: np.ndarray, g: float, k: int) -> Tuple[np.ndarray, np.ndarray, bool]:
    """The normalization, beta and the Cholesky flag of the ridge on all rows of X at gamma g, lam = 10^k x n."""
    N = normalization(L, g)
    Phi = features(X, L, g, N)
    beta, pd_ok = _solve(
        (Phi.T @ Phi).astype(np.float64) + 10.0**k * X.shape[0] * np.eye(L.shape[0]),
        (Phi.T @ r.astype(np.float32)).astype(np.float64),
    )
    return N, beta, pd_ok


def _grid_cv(
    X: np.ndarray, r: np.ndarray, L: np.ndarray, m2: float, cs: Sequence[float], ks: Sequence[int], folds: np.ndarray
) -> Tuple[Dict[Tuple[float, int], float], int]:
    """Mean squared validation error over the folds for every (c, k): gamma = 1 / (c m2), lam = 10^k (fold training
    rows); and the number of fold solves that fell back from Cholesky to LU."""
    out: Dict[Tuple[float, int], float] = {}
    n_lu = 0
    n_f = int(folds.max()) + 1
    eye = np.eye(L.shape[0])
    for c in cs:
        g = 1.0 / (c * m2)
        Phi = features(X, L, g, normalization(L, g))
        parts = [(Phi[folds == f], r[folds == f]) for f in range(n_f)]
        Af = [(P.T @ P).astype(np.float64) for P, _ in parts]
        bf = [(P.T @ rr.astype(np.float32)).astype(np.float64) for P, rr in parts]
        A, b = sum(Af), sum(bf)
        for k in ks:
            sse = 0.0
            for f, (P, rr) in enumerate(parts):
                n_tr = int((folds != f).sum())
                beta, pd_ok = _solve(A - Af[f] + 10.0**k * n_tr * eye, b - bf[f])
                n_lu += not pd_ok
                sse += float(((rr - P @ beta.astype(np.float32)) ** 2).sum())
            out[(c, k)] = sse / X.shape[0]
    return out, n_lu


def fit_kernel_residual(
    X: np.ndarray,
    r: np.ndarray,
    n_landmarks: int,
    cs: Sequence[float],
    ks: Sequence[int],
    n_folds: int,
    n_pairs: int,
    seeds: Dict[str, int],
) -> Dict[str, Any]:
    """Kernel ridge of r (n,) on X (n, D): landmarks n_landmarks seeded rows of X, gamma = 1 / (c m2) with m2 the median
    squared distance of n_pairs seeded pairs, lam = 10^k x (rows of the fit), (c, k) by n_folds-fold cross-validation
    on the grid cs x ks. A choice on a grid edge extends that axis once by two steps (c by factors of 2, k by 1) and is
    flagged if it lands on the new edge. Returns the landmarks, gamma, the normalization, beta and the record."""
    n = X.shape[0]
    L, m2 = _landmarks_scale(X, n_landmarks, n_pairs, seeds)
    folds = np.zeros(n, dtype=np.int64)
    folds[np.random.default_rng(seeds["cv_folds"]).permutation(n)] = np.arange(n) % n_folds
    cs_l, ks_l = sorted(cs), sorted(ks)
    table, n_lu = _grid_cv(X, r, L, m2, cs_l, ks_l, folds)
    extended: List[str] = []
    for _ in range(2):
        c, k = min(table, key=lambda key: table[key])
        new_c: List[float] = []
        new_k: List[int] = []
        if c == cs_l[0] and "c_low" not in extended:
            new_c, extended = [c / 4, c / 2], extended + ["c_low"]
        elif c == cs_l[-1] and "c_high" not in extended:
            new_c, extended = [c * 2, c * 4], extended + ["c_high"]
        if k == ks_l[0] and "k_low" not in extended:
            new_k, extended = [k - 2, k - 1], extended + ["k_low"]
        elif k == ks_l[-1] and "k_high" not in extended:
            new_k, extended = [k + 1, k + 2], extended + ["k_high"]
        if not new_c and not new_k:
            break
        cs_l, ks_l = sorted(cs_l + new_c), sorted(ks_l + new_k)
        for cc in [cc for cc in cs_l if any((cc, kk) not in table for kk in ks_l)]:
            more, lu = _grid_cv(X, r, L, m2, [cc], [kk for kk in ks_l if (cc, kk) not in table], folds)
            table.update(more)
            n_lu += lu
    c, k = min(table, key=lambda key: table[key])
    g = 1.0 / (c * m2)
    N, beta, pd_ok = _final(X, r, L, g, k)
    return {
        "landmarks": L,
        "gamma": g,
        "normalization": N,
        "beta": beta,
        "record": {
            "c": c,
            "k": k,
            "gamma": g,
            "median_sq_dist": m2,
            "bandwidth": float(np.sqrt(1.0 / (2.0 * g))),
            "c_grid": cs_l,
            "k_grid": ks_l,
            "extended": extended,
            "on_edge": bool(c in (cs_l[0], cs_l[-1]) or k in (ks_l[0], ks_l[-1])),
            "final_cholesky_ok": pd_ok,
            "cv_lu_fallbacks": n_lu,
            "cv_mse": {f"{cc:g},{kk}": v for (cc, kk), v in sorted(table.items())},
            "n_rows": n,
            "n_landmarks": int(L.shape[0]),
        },
    }


def fit_kernel_fixed(
    X: np.ndarray, r: np.ndarray, n_landmarks: int, c: float, k: int, n_pairs: int, seeds: Dict[str, int]
) -> Dict[str, Any]:
    """Kernel ridge of r on X at a fixed (c, k), chosen elsewhere: the landmarks and the median squared distance m2
    drawn from this X as fit_kernel_residual draws them, gamma = 1 / (c m2), lam = 10^k x (rows of this fit). The same
    return keys as fit_kernel_residual (record: c, k, gamma, median_sq_dist, final_cholesky_ok, n_rows, n_landmarks)."""
    L, m2 = _landmarks_scale(X, n_landmarks, n_pairs, seeds)
    g = 1.0 / (c * m2)
    N, beta, pd_ok = _final(X, r, L, g, k)
    return {
        "landmarks": L,
        "gamma": g,
        "normalization": N,
        "beta": beta,
        "record": {
            "c": c,
            "k": k,
            "gamma": g,
            "median_sq_dist": m2,
            "final_cholesky_ok": pd_ok,
            "n_rows": int(X.shape[0]),
            "n_landmarks": int(L.shape[0]),
        },
    }


def predict_kernel(fit: Dict[str, Any], X: np.ndarray) -> np.ndarray:
    """The fitted kernel part at the rows of X."""
    Phi = features(X, fit["landmarks"], fit["gamma"], fit["normalization"])
    return cast(np.ndarray, Phi.astype(np.float64) @ fit["beta"])


def nystroem_ridge_reference(
    X: np.ndarray, r: np.ndarray, L: np.ndarray, gamma: float, lam: float, X_new: Optional[np.ndarray] = None
) -> np.ndarray:
    """sklearn's Nystroem features on the landmarks L and Ridge(lam, no intercept) on them: the reference the solve
    must reproduce (tests only)."""
    from sklearn.kernel_approximation import Nystroem
    from sklearn.linear_model import Ridge

    ny = Nystroem(gamma=gamma, n_components=L.shape[0], random_state=0).fit(L)
    model = Ridge(alpha=lam, fit_intercept=False).fit(ny.transform(X), r)
    return cast(np.ndarray, model.predict(ny.transform(X if X_new is None else X_new)))
