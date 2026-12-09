"""Per-anchor neighbourhood panels (spec 5.4 probes/panels.py): the k-NN panel and the local out-of-fold R^2 panel of
pu_manifold/physics_curvature_probe.py. The runner-file probe panels join at step 8."""

from typing import Any, Dict, Iterable, Optional, Sequence

import numpy as np
from sklearn.neighbors import NearestNeighbors

from curvyprobes.config import prereg_stats
from curvyprobes.config.schema import MULTISCALE_KS, ProbeConfig
from curvyprobes.probes import alpha_star, ridge


def knn_panel(X_all: np.ndarray, anchor_idx: np.ndarray, k: int) -> Dict[str, np.ndarray]:
    """The k nearest rows of X_all to each anchor (a query from the anchors only, never an all-pairs graph)."""
    X64 = np.asarray(X_all, dtype=np.float64)
    nn = NearestNeighbors(n_neighbors=k).fit(X64)
    distances, indices = nn.kneighbors(X64[np.asarray(anchor_idx)])
    return {"distances": distances, "indices": indices, "log_knn_radius": np.log(distances[:, -1])}


def local_r2_panel(y: np.ndarray, y_hat: np.ndarray, neighbour_idx: np.ndarray, min_finite: int) -> Dict[str, Any]:
    """Per-anchor local R^2 of y_hat against y over the anchor's neighbours where both are finite.

    y and y_hat are separate REQUIRED positional arguments: the outcome is the local out-of-fold R2, never the catalog
    label value, the exact substitution behind the colleague's own `probe_label_alignment_failure`.
    """
    y = np.asarray(y, dtype=np.float64).ravel()
    y_hat = np.asarray(y_hat, dtype=np.float64).ravel()
    neighbour_idx = np.asarray(neighbour_idx)
    n_anchors = neighbour_idx.shape[0]
    r2 = np.full(n_anchors, np.nan)
    local_label_variance = np.full(n_anchors, np.nan)
    local_evaluation_count = np.zeros(n_anchors, dtype=np.int64)
    n_masked = 0
    for i in range(n_anchors):
        y_nb, yhat_nb = y[neighbour_idx[i]], y_hat[neighbour_idx[i]]
        both = np.isfinite(y_nb) & np.isfinite(yhat_nb)
        n_fin = int(both.sum())
        local_evaluation_count[i] = n_fin
        if n_fin < min_finite:
            n_masked += 1
            continue
        y_f, yhat_f = y_nb[both], yhat_nb[both]
        local_label_variance[i] = float(np.var(y_f))
        sst = float(np.sum((y_f - float(np.mean(y_f))) ** 2))
        if sst == 0.0:
            n_masked += 1
            continue
        sse = float(np.sum((y_f - yhat_f) ** 2))
        r2[i] = 1.0 - sse / sst
    return {"r2": r2, "local_label_variance": local_label_variance, "local_evaluation_count": local_evaluation_count,
            "n_masked_anchors": n_masked}


def probe_outcome(X: np.ndarray, y: np.ndarray, panel: Dict[str, np.ndarray], probe: ProbeConfig) -> Dict[str, Any]:
    """Local OOF R^2 per anchor, its density controls Z and the global OOF R^2 at the probe's fixed alpha."""
    y = np.asarray(y, dtype=np.float64)
    y_hat = ridge.oof_ridge_predictions(X, y, probe.alpha, probe.n_folds, probe.fold_seed)
    loc = local_r2_panel(y, y_hat, panel["indices"], probe.min_finite)
    Z = np.column_stack([panel["log_knn_radius"], loc["local_label_variance"], loc["local_evaluation_count"]])
    global_oof_r2 = 1.0 - float(np.sum((y - y_hat) ** 2) / np.sum((y - y.mean()) ** 2))
    return {"r2": loc["r2"], "Z": Z, "global_oof_r2": global_oof_r2, "n_masked": int(loc["n_masked_anchors"])}


def probe_panel(
    X: np.ndarray, y: np.ndarray, a: np.ndarray, panel: Dict[str, np.ndarray], alpha_grid: Iterable[float],
    fold_alphas: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """The split runner's per-label probe block (OOF predictions, local R^2, multi-scale controls), at an alpha grid,
    or with fold_alphas at those fixed per-fold alphas (alpha*, probes/alpha_star.py; alpha_grid unused). `a` (the
    anchor indices) is unused but stays in the signature."""
    y = np.asarray(y, dtype=np.float64)
    if fold_alphas is None:
        y_hat, fold_alphas_out = ridge.oof_predictions_grid(X, y, alpha_grid)
    else:
        y_hat = alpha_star.oof_fold_alphas(X, y, fold_alphas)
        fold_alphas_out = [float(f) for f in fold_alphas]
    loc = local_r2_panel(y, y_hat, panel["indices"], prereg_stats.MIN_FINITE_NEIGHBOURS)
    k = panel["indices"].shape[1]
    log_r_multi = np.column_stack([np.log(panel["distances"][:, kk - 1]) for kk in MULTISCALE_KS if kk <= k])
    Z_multi = np.column_stack([log_r_multi, loc["local_label_variance"], loc["local_evaluation_count"]])
    global_oof_r2 = 1.0 - float(np.nansum((y - y_hat) ** 2) / np.nansum((y - np.nanmean(y)) ** 2))
    return {"y_hat": y_hat, "fold_alphas": fold_alphas_out, "r2": loc["r2"], "Z_multi": Z_multi,
            "global_oof_r2": global_oof_r2}
