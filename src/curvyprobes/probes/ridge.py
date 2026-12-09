"""Ridge probes (spec 5.4 probes/ridge.py): fit_probe and predict_probe of pu_manifold/linear_probe.py. The OOF ridge
wrappers join at steps 5 and 8."""

from typing import Any, Dict, Iterable, List, Tuple, cast

import numpy as np
from sklearn.linear_model import Ridge, RidgeCV

from curvyprobes.config import prereg_stats


ALPHA_GRID = tuple(float(a) for a in np.logspace(-3, 4, 15))


def finite_rows(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The float64 rows of X and y (raveled) where y is finite, and the finite mask (shared by the OOF wrappers)."""
    y = np.asarray(y, dtype=np.float64).ravel()
    fin = np.isfinite(y)
    return np.asarray(X, dtype=np.float64)[fin], y[fin], fin


def scatter_finite(fin: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Full-length float64 array: values at the finite rows, NaN elsewhere."""
    out = np.full(fin.shape[0], np.nan)
    out[fin] = values
    return out


def fit_probe(
    X_train: np.ndarray, Y_train: np.ndarray, alpha_grid: Any, alpha_per_target: bool, fit_intercept: bool
) -> Dict[str, Any]:
    """Fit sklearn's RidgeCV on (X_train, Y_train) over the alpha grid."""
    X_train = np.asarray(X_train, dtype=np.float64)
    Y_train = np.asarray(Y_train, dtype=np.float64)
    if X_train.ndim != 2:
        raise ValueError(f"fit_probe: X_train must be two-dimensional, got shape {X_train.shape}.")
    if Y_train.ndim != 2:
        raise ValueError(f"fit_probe: Y_train must be two-dimensional, got shape {Y_train.shape}.")
    if X_train.shape[0] != Y_train.shape[0]:
        raise ValueError(f"fit_probe: X_train has {X_train.shape[0]} rows but Y_train has {Y_train.shape[0]} rows.")
    if not np.all(np.isfinite(X_train)):
        raise ValueError("fit_probe: X_train contains a non-finite value.")
    if not np.all(np.isfinite(Y_train)):
        raise ValueError("fit_probe: Y_train contains a non-finite value.")
    grid = tuple(float(a) for a in alpha_grid)
    if not grid:
        raise ValueError("fit_probe: alpha_grid must be non-empty.")
    estimator = RidgeCV(alphas=grid, alpha_per_target=alpha_per_target, fit_intercept=fit_intercept)
    return {"estimator": estimator.fit(X_train, Y_train)}


def predict_probe(fit: Dict[str, Any], X: np.ndarray) -> np.ndarray:
    """Predictions of a fitted probe at X."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"predict_probe: X must be two-dimensional, got shape {X.shape}.")
    if not np.all(np.isfinite(X)):
        raise ValueError("predict_probe: X contains a non-finite value.")
    return cast(np.ndarray, fit["estimator"].predict(X))


def oof_ridge_predictions(X: np.ndarray, y: np.ndarray, alpha: float, n_folds: int, fold_seed: int) -> np.ndarray:
    """Out-of-fold ridge predictions at a fixed alpha, every row held out exactly once.

    ``alpha_grid`` is ``(float(alpha), float(alpha))``, two identical entries, instead of
    ``(float(alpha),)``. ``sklearn==1.9.0``'s ``RidgeCV.fit`` mutates ``self.alphas[0]`` in
    place on the single-candidate path, which raises ``TypeError`` on the immutable
    one-element tuple ``fit_probe`` builds, but not with two or more entries. A grid with one
    distinct value cannot select anything else, and the result was measured bit-identical to
    a single-alpha ``sklearn.linear_model.Ridge`` fit (same ``coef_``, same predictions).
    """
    from sklearn.model_selection import KFold

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).ravel()
    y_hat = np.full(y.shape[0], np.nan)
    for train, test in KFold(n_splits=n_folds, shuffle=True, random_state=fold_seed).split(X):
        fit = fit_probe(X[train], y[train].reshape(-1, 1), (float(alpha), float(alpha)), False, True)
        y_hat[test] = np.asarray(predict_probe(fit, X[test]), dtype=np.float64).ravel()
    n_missing = int((~np.isfinite(y_hat)).sum())
    if n_missing:
        raise ValueError(f"oof_ridge_predictions: {n_missing} rows never received a held-out prediction -- every row must be assigned to exactly one test fold.")
    return y_hat


def oof_predictions_finite(X: np.ndarray, y_full: np.ndarray, alpha: float, n_folds: int, fold_seed: int) -> np.ndarray:
    """oof_ridge_predictions on the finite rows of y_full, NaN elsewhere. A Physics label may carry sentinel-masked NaN
    rows (``photo_z`` and ``stellar_mass`` are not 100% populated, 09-DATA-MANIFEST.md); the folds use finite rows only.
    """
    y_full = np.asarray(y_full, dtype=np.float64).ravel()
    finite = np.isfinite(y_full)
    if not finite.any():
        return np.full(y_full.shape[0], np.nan)
    return scatter_finite(finite, oof_ridge_predictions(X[finite], y_full[finite], alpha, n_folds, fold_seed))


def oof_predictions_grid(
    X: np.ndarray, y: np.ndarray, alpha_grid: Iterable[float],
    n_folds: int = prereg_stats.N_OOF_FOLDS, fold_seed: int = prereg_stats.OOF_FOLD_SEED,
) -> Tuple[np.ndarray, List[float]]:
    """OOF predictions on the finite rows with an alpha grid, and the alpha each outer fold used.

    A one-value grid (a, a) is the published fixed-alpha path; a longer grid selects alpha by RidgeCV inside each
    outer fold's training rows only.
    """
    from sklearn.model_selection import KFold

    grid = tuple(float(a) for a in alpha_grid)
    Xf, yf, fin = finite_rows(X, y)
    yf_hat = np.full(yf.shape[0], np.nan)
    fold_alphas: List[float] = []
    for tr, te in KFold(n_splits=n_folds, shuffle=True, random_state=fold_seed).split(Xf):
        fit = fit_probe(Xf[tr], yf[tr].reshape(-1, 1), grid, False, True)
        yf_hat[te] = np.asarray(predict_probe(fit, Xf[te]), dtype=np.float64).ravel()
        fold_alphas.append(float(fit["estimator"].alpha_))
    return scatter_finite(fin, yf_hat), fold_alphas


def select_alpha(X: np.ndarray, y: np.ndarray) -> float:
    """RidgeCV's alpha over ALPHA_GRID on the finite rows of y."""
    fin = np.isfinite(y)
    fit = fit_probe(np.asarray(X, float)[fin], np.asarray(y, float)[fin].reshape(-1, 1), ALPHA_GRID, False, True)
    return float(fit["estimator"].alpha_)


def global_probe(X: np.ndarray, y: np.ndarray, alpha: float) -> Tuple[np.ndarray, float]:
    """Ridge weight and intercept on the finite rows of y; X and y reach sklearn in their own dtype."""
    fin = np.isfinite(y)
    ridge = Ridge(alpha=float(alpha)).fit(X[fin], y[fin])
    return ridge.coef_.astype(np.float64), float(ridge.intercept_)
