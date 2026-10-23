"""Ridge probes (spec 5.4 probes/ridge.py): fit_probe and predict_probe of pu_manifold/linear_probe.py. The OOF
ridge wrappers join at steps 5 and 8."""

from collections.abc import Iterable
from typing import Any, Dict, List, Tuple, cast

import numpy as np
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import KFold

from curvyprobes.config import prereg_stats


def fit_probe(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    alpha_grid: Any,
    alpha_per_target: bool,
    fit_intercept: bool,
) -> Dict[str, Any]:
    """Wraps ``sklearn.linear_model.RidgeCV(alphas=alpha_grid,
    alpha_per_target=alpha_per_target, fit_intercept=fit_intercept)``. Never hand-rolls a CV
    loop or a least-squares solver. Returns a flat dict carrying the fitted estimator and
    everything a caller or test might want to inspect without refitting.
    """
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
    alpha_grid = tuple(float(a) for a in alpha_grid)
    if len(alpha_grid) == 0:
        raise ValueError("fit_probe: alpha_grid must be non-empty.")

    estimator = RidgeCV(alphas=alpha_grid, alpha_per_target=alpha_per_target, fit_intercept=fit_intercept)
    estimator.fit(X_train, Y_train)

    return {
        "estimator": estimator,
        "coef_shape": tuple(np.asarray(estimator.coef_).shape),
        "intercept_shape": tuple(np.asarray(estimator.intercept_).shape),
        "alpha_": estimator.alpha_,
        "alpha_grid": alpha_grid,
        "alpha_per_target": bool(alpha_per_target),
        "fit_intercept": bool(fit_intercept),
        "n_train": int(X_train.shape[0]),
        "n_features": int(X_train.shape[1]),
        "n_targets": int(Y_train.shape[1]),
    }


def predict_probe(fit: Dict[str, Any], X: np.ndarray) -> np.ndarray:
    """``fit["estimator"].predict(X)``."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"predict_probe: X must be two-dimensional, got shape {X.shape}.")
    if not np.all(np.isfinite(X)):
        raise ValueError("predict_probe: X contains a non-finite value.")
    return cast(np.ndarray, fit["estimator"].predict(X))


def oof_ridge_predictions(X: np.ndarray, y: np.ndarray, alpha: float, n_folds: int, fold_seed: int) -> np.ndarray:
    """Explicit ``sklearn.model_selection.KFold(n_splits=n_folds, shuffle=True,
    random_state=fold_seed)``; for each fold calls ``linear_probe.fit_probe`` on the train rows
    with an ``alpha_grid`` holding exactly ONE DISTINCT value (pinning alpha with no selection
    possible) and ``linear_probe.predict_probe`` on the held-out rows, writing into a
    full-length output array pre-filled with NaN. The fold structure is supplied here and never
    by the estimator's own internal machinery; a single whole-dataset fit is not an out-of-fold
    prediction. Raises ``ValueError`` when any output entry is still NaN after the loop, which is the
    structural proof every row got exactly one held-out prediction.

    ``alpha_grid`` is passed as ``(float(alpha), float(alpha))`` (a two-entry tuple whose
    entries are bit-identical) rather than the more obvious one-element ``(float(alpha),)``.
    This is a measured, sealed-module-adjacent workaround (Rule 1/3, documented in
    ``09-01-SUMMARY.md``): ``sklearn==1.9.0``'s ``RidgeCV.fit`` mutates ``self.alphas[0]``
    in-place on the single-candidate fast path, which raises ``TypeError`` when ``alphas`` is an
    immutable one-element tuple (as ``linear_probe.fit_probe`` always constructs, regardless of
    what the caller passes in) but not when it holds two or more entries. Measured bit-identical
    to a genuine single-alpha ``sklearn.linear_model.Ridge`` fit (same ``coef_``, same
    predictions) because a candidate grid with only one DISTINCT value cannot select anything
    but that value, so "no selection possible" is preserved exactly; only the sklearn-internal
    fast-path branch changes. ``linear_probe.py`` is sealed and is not edited to work around
    this."""
    from sklearn.model_selection import KFold

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).ravel()
    n = X.shape[0]
    y_hat = np.full(n, np.nan, dtype=np.float64)

    kfold = KFold(n_splits=n_folds, shuffle=True, random_state=fold_seed)
    for train_idx, test_idx in kfold.split(X):
        fit = fit_probe(
            X[train_idx],
            y[train_idx].reshape(-1, 1),
            alpha_grid=(float(alpha), float(alpha)),
            alpha_per_target=False,
            fit_intercept=True,
        )
        preds = predict_probe(fit, X[test_idx])
        y_hat[test_idx] = np.asarray(preds, dtype=np.float64).ravel()

    if not np.all(np.isfinite(y_hat)):
        n_missing = int(np.sum(~np.isfinite(y_hat)))
        raise ValueError(
            f"oof_ridge_predictions: {n_missing} rows never received a held-out prediction -- "
            "every row must be assigned to exactly one test fold."
        )
    return y_hat


def oof_predictions_finite(X: np.ndarray, y_full: np.ndarray, alpha: float, n_folds: int, fold_seed: int) -> np.ndarray:
    """`pcp.oof_ridge_predictions` requires every row of `y` to be finite (its own structural
    out-of-fold proof guard); a Physics label may carry sentinel-masked `NaN` rows (`photo_z`
    and `stellar_mass` are not 100% populated, 09-DATA-MANIFEST.md). Fits and predicts OOF
    only on the finite subset of rows, scattering the result back into a full-length array with
    `NaN` at every non-finite row, never widening the fold structure to hold out a row with no
    real label value. Returns an all-`NaN` array, rather than raising, when no row is finite."""
    y_full = np.asarray(y_full, dtype=np.float64).ravel()
    finite = np.isfinite(y_full)
    y_hat_full = np.full(y_full.shape[0], np.nan, dtype=np.float64)
    if not np.any(finite):
        return y_hat_full
    y_hat_full[finite] = oof_ridge_predictions(
        X[finite], y_full[finite], alpha=alpha, n_folds=n_folds, fold_seed=fold_seed
    )
    return y_hat_full


ALPHA_GRID = tuple(float(a) for a in np.logspace(-3, 4, 15))


def oof_predictions_grid(
    X: np.ndarray,
    y: np.ndarray,
    alpha_grid: Iterable[float],
    n_folds: int = prereg_stats.N_OOF_FOLDS,
    fold_seed: int = prereg_stats.OOF_FOLD_SEED,
) -> Tuple[np.ndarray, List[float]]:
    """pcp.oof_ridge_predictions on the finite rows, with an alpha grid: a one-value grid (a, a) is the published
    fixed-alpha path; a longer grid selects alpha by RidgeCV inside each outer fold's training rows only."""
    y = np.asarray(y, dtype=np.float64).ravel()
    fin = np.isfinite(y)
    y_hat = np.full(y.shape[0], np.nan)
    Xf, yf = np.asarray(X, dtype=np.float64)[fin], y[fin]
    out = np.full(yf.shape[0], np.nan)
    alphas: List[float] = []
    for tr, te in KFold(n_splits=n_folds, shuffle=True, random_state=fold_seed).split(Xf):
        fit = fit_probe(
            Xf[tr],
            yf[tr].reshape(-1, 1),
            alpha_grid=tuple(float(a) for a in alpha_grid),
            alpha_per_target=False,
            fit_intercept=True,
        )
        out[te] = np.asarray(predict_probe(fit, Xf[te]), dtype=np.float64).ravel()
        alphas.append(float(fit["estimator"].alpha_))
    y_hat[fin] = out
    return y_hat, alphas


def select_alpha(X: np.ndarray, y: np.ndarray) -> float:
    fin = np.isfinite(y)
    fit = fit_probe(
        np.asarray(X, float)[fin],
        np.asarray(y, float)[fin].reshape(-1, 1),
        alpha_grid=ALPHA_GRID,
        alpha_per_target=False,
        fit_intercept=True,
    )
    return float(fit["estimator"].alpha_)


def global_probe(X: np.ndarray, y: np.ndarray, alpha: float) -> Tuple[np.ndarray, float]:
    fin = np.isfinite(y)
    ridge = Ridge(alpha=float(alpha)).fit(X[fin], y[fin])
    return ridge.coef_.astype(np.float64), float(ridge.intercept_)
