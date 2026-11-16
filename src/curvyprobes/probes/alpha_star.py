"""The tuned ridge alpha (alpha*) rule, and the reader of its committed records.

Per label, on its finite rows: outer KFold(5, seed 20260902) as the published OOF folds; inside each outer fold's
training rows an inner KFold(5, same seed) scores held-out R^2 for every grid alpha; the one-standard-error rule picks
that fold's alpha; the fold's held-out predictions use it; the global probe uses alpha* = the median fold alpha.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from curvyprobes.config import prereg_stats
from curvyprobes.probes.ridge import fit_probe, predict_probe
from curvyprobes.storage.records import read_rows, sha256_file


GRID = tuple(float(a) for a in np.logspace(-6, 4, 21))


def same_grid(grid: Any) -> bool:
    """Whether a record's grid is the committed GRID: same length, every entry within 1e-12 relative. numpy's logspace
    differs by one ULP between machines (the pod wrote 9.999999999999999e-06 where this file computes 1e-05)."""
    try:
        g = np.asarray(grid, dtype=np.float64)
    except TypeError, ValueError:
        return False
    return g.shape == (len(GRID),) and bool(np.allclose(g, GRID, rtol=1e-12, atol=0.0))


def path_predictions(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, grid: Sequence[float]) -> np.ndarray:
    """Held-out predictions at every grid alpha, shape (n_te, len(grid)): one sklearn Ridge whose targets are y_tr
    repeated once per alpha, each column with its own alpha. The cholesky solver forms X^T X once; on the ViT-B
    embeddings (55,000 x 768) it matched the SVD solver to 1e-12 in every prediction at 1/7 of the time."""
    Y = np.repeat(np.asarray(y_tr, dtype=np.float64)[:, None], len(grid), axis=1)
    model = Ridge(alpha=np.asarray(grid, dtype=np.float64), fit_intercept=True, solver="cholesky").fit(X_tr, Y)
    return np.asarray(model.predict(X_te), dtype=np.float64)


def r2_columns(y: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Held-out R^2 of each column of P against y."""
    return np.asarray(1.0 - ((y[:, None] - P) ** 2).sum(0) / ((y - y.mean()) ** 2).sum(), dtype=np.float64)


def inner_curve(
    X: np.ndarray, y: np.ndarray, grid: Sequence[float], n_folds: int, seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Mean held-out R^2 per grid alpha over the inner folds, and its standard error (sd with ddof 1 / sqrt(folds))."""
    scores = np.array(
        [
            r2_columns(y[te], path_predictions(X[tr], y[tr], X[te], grid))
            for tr, te in KFold(n_splits=n_folds, shuffle=True, random_state=seed).split(X)
        ]
    )
    return scores.mean(0), scores.std(0, ddof=1) / np.sqrt(n_folds)


def one_se_alpha(mean: np.ndarray, se: np.ndarray, grid: Sequence[float]) -> float:
    """The largest alpha whose mean is at least the best mean minus the best alpha's standard error (argmax: the
    smallest alpha wins a tie)."""
    best = int(np.argmax(mean))
    return float(grid[int(np.flatnonzero(mean >= mean[best] - se[best]).max())])


def nested_select(
    X: np.ndarray,
    y: np.ndarray,
    grid: Sequence[float] = GRID,
    n_folds: int = prereg_stats.N_OOF_FOLDS,
    seed: int = prereg_stats.OOF_FOLD_SEED,
) -> Dict[str, Any]:
    """The rule on one label: fold alphas, alpha*, nested OOF predictions and R^2 (also at alpha = 100 and at each
    grid alpha, unnested, for the flatness check), the inner curves and the grid-edge flag. No geometry."""
    grid = tuple(float(a) for a in grid)
    y = np.asarray(y, dtype=np.float64).ravel()
    fin = np.isfinite(y)
    Xf, yf = np.asarray(X, dtype=np.float64)[fin], y[fin]
    P_all = np.full((yf.shape[0], len(grid)), np.nan)
    out = np.full(yf.shape[0], np.nan)
    fold_alphas: List[float] = []
    curves: List[Dict[str, List[float]]] = []
    for tr, te in KFold(n_splits=n_folds, shuffle=True, random_state=seed).split(Xf):
        mean, se = inner_curve(Xf[tr], yf[tr], grid, n_folds, seed)
        a = one_se_alpha(mean, se, grid)
        P_all[te] = path_predictions(Xf[tr], yf[tr], Xf[te], grid)
        out[te] = P_all[te, grid.index(a)]
        fold_alphas.append(a)
        curves.append({"mean": mean.tolist(), "se": se.tolist()})
    y_hat = np.full(y.shape[0], np.nan)
    y_hat[fin] = out
    by_alpha = r2_columns(yf, P_all)
    return {
        "fold_alphas": fold_alphas,
        "alpha_star": float(np.median(fold_alphas)),
        "at_grid_edge": any(a in (grid[0], grid[-1]) for a in fold_alphas),
        "y_hat": y_hat,
        "oof_r2": float(r2_columns(yf, out[:, None])[0]),
        "oof_r2_at_100": (
            float(by_alpha[grid.index(prereg_stats.ALPHA_RIDGE)]) if prereg_stats.ALPHA_RIDGE in grid else None
        ),
        "oof_r2_by_alpha": by_alpha.tolist(),
        "inner_curves": curves,
        "n_finite": int(fin.sum()),
    }


def oof_fold_alphas(
    X: np.ndarray,
    y: np.ndarray,
    fold_alphas: Sequence[float],
    n_folds: int = prereg_stats.N_OOF_FOLDS,
    seed: int = prereg_stats.OOF_FOLD_SEED,
) -> np.ndarray:
    """OOF predictions on the finite rows with outer fold i fitted at fold_alphas[i], through the published fixed-alpha
    path (fit_probe on a two-entry one-value grid; see oof_ridge_predictions): all 100 reproduces alpha = 100."""
    if len(fold_alphas) != n_folds:
        raise ValueError(f"oof_fold_alphas: {len(fold_alphas)} fold alphas for {n_folds} folds")
    y = np.asarray(y, dtype=np.float64).ravel()
    fin = np.isfinite(y)
    Xf, yf = np.asarray(X, dtype=np.float64)[fin], y[fin]
    out = np.full(yf.shape[0], np.nan)
    for a, (tr, te) in zip(fold_alphas, KFold(n_splits=n_folds, shuffle=True, random_state=seed).split(Xf)):
        fit = fit_probe(Xf[tr], yf[tr].reshape(-1, 1), (float(a), float(a)), False, True)
        out[te] = np.asarray(predict_probe(fit, Xf[te]), dtype=np.float64).ravel()
    y_hat = np.full(y.shape[0], np.nan)
    y_hat[fin] = out
    return y_hat


def load_table(
    path: Union[str, Path],
    labels: Sequence[str],
    X: np.ndarray,
    embedding_column: Optional[str],
    encoder: Optional[str] = None,
) -> Dict[str, Any]:
    """{label: {"alpha": alpha*, "fold_alphas": [...]}} from a committed alpha-select record, plus "_sha256". Refuses a
    record made under another grid, fold count or seed, one selected on other embeddings (n, in_dim, embedding column
    and, when the caller names one, encoder), a missing label, and any fold alpha at the grid edge."""
    rows = read_rows(path)
    env = next((r for r in rows if r.get("row") == "environment"), None)
    want = {"grid": list(GRID), "n_folds": prereg_stats.N_OOF_FOLDS, "fold_seed": prereg_stats.OOF_FOLD_SEED}
    if env is None or not same_grid(env.get("grid")) or any(env.get(k) != want[k] for k in ("n_folds", "fold_seed")):
        raise SystemExit(f"{path}: not an alpha-select record under the committed rule {want}")
    here = {"n": int(X.shape[0]), "in_dim": int(X.shape[1]), "embedding_column": embedding_column}
    if encoder is not None:
        here["encoder"] = encoder
    other = {k: (env.get(k), v) for k, v in here.items() if env.get(k) != v}
    if other:
        raise SystemExit(f"{path}: alpha* selected on other embeddings; record vs loaded {other}")
    res = {r["label"]: r for r in rows if r.get("row") == "result"}
    missing = [lab for lab in labels if lab not in res]
    if missing:
        raise SystemExit(f"{path}: no alpha* for {missing}")
    edge = [lab for lab in labels if res[lab]["at_grid_edge"]]
    if edge:
        raise SystemExit(f"{path}: fold alpha at the grid edge for {edge}; the amendment stops geometry runs here")
    out: Dict[str, Any] = {
        lab: {"alpha": float(res[lab]["alpha_star"]), "fold_alphas": [float(a) for a in res[lab]["fold_alphas"]]}
        for lab in labels
    }
    out["_sha256"] = sha256_file(path)
    return out
