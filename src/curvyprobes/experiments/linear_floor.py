"""The linear-readout error split: what least squares can remove, what no affine readout can, and what geometry
explains about the rest.

docs/superpowers/specs/2026-10-17-linear-floor-split-design.md (from the theory handoff
docs/superpowers/notes/2026-10-17-linear-probe-geometry-theory-handoff.md). Per label, held-out mean squared errors
from a seeded 5-fold partition of the finite rows: R(f^) of the paper's ridge probe (alpha = 100) and of the tuned
probe (alpha*); R_lin* = the smaller of near-OLS and ridge with alpha chosen by inner CV (the best affine readout), with
a learning curve fitted by a + b/(n - p - 1); R_flex = the smallest of near-OLS plus a flexible model of its residual
(Nystroem RBF kernel ridge, kNN in two metrics), an upper bound on R_Bayes, so G^ = R_lin* - R_flex is a lower bound on
the floor G. The split: excess, floor and noise bound as shares of R(f^), with a row bootstrap. Then the same readouts
within each half of ksplit's partition give a per-anchor floor G^_a, and a held-out test asks whether the curvature the
best affine readout inherits (whitened ||K*||, primary) predicts G^_a beyond a baseline. Exploratory, unblinded.
"""

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from curvyprobes.data.surrogates import near_ols
from curvyprobes.probes import knn_regress
from curvyprobes.probes.kernel_ridge import fit_kernel_fixed, fit_kernel_residual, predict_kernel
from curvyprobes.probes.ridge import global_probe


SEED = 20261019
OFFSETS = {
    "folds": 0,
    "subsample": 1,
    "inner_cv": 2,
    "landmarks": 3,
    "kernel_cv": 4,
    "distance_pairs": 5,
    "bootstrap": 6,
    "blocks": 7,
}
ALPHA_STAR = {"mag_r": 0.1, "photo_z": 0.001, "smooth_fraction": 0.001, "stellar_mass": 0.1}
ALPHA_RIDGE = 100.0  # the paper's probe (prereg_stats.ALPHA_RIDGE)
RIDGE_GRID = tuple(10.0**k for k in range(-5, 4))  # the inner-CV ridge's alphas (absolute, as alpha = 100 and alpha*)
P_DIM = 768
AFFINE = ("near_ols", "ridge_cv")
PROBES = ("alpha100", "alpha_star")
FLEX = ("ols_krr", "ols_knn_euclidean", "ols_knn_cosine")  # residual models on top of near-OLS: the bound
PURE = ("krr", "knn_euclidean", "knn_cosine")  # on y directly: reported beside, not used for the bound
SPLIT_Q = (0.625, 99.375)  # Bonferroni over the four labels


@dataclass
class Config:
    n_folds: int = 5
    n_seeds: int = 5
    sizes: Tuple[int, ...] = (10_000, 20_000, 40_000)  # below the full training folds
    n_boot: int = 1000
    n_landmarks: int = 8000  # the nlgain kernel ridge
    gamma_c: Tuple[float, ...] = (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0, 2.0, 4.0)
    lam_k: Tuple[int, ...] = tuple(range(-6, 5))
    n_cv_folds: int = 5
    n_pairs: int = 2000
    knn_ks: Tuple[int, ...] = knn_regress.KS
    ridge_grid: Tuple[float, ...] = RIDGE_GRID
    choose: str = "every_fold"  # "every_fold": the inner CVs run in every outer fold; "first_fold": in fold 0 only
    pure: bool = True  # fit the pure kernel ridge and kNN (reported beside the bound)
    pure_cv: bool = True  # the pure kernel ridge chooses its own (c, k); False: refitted at the residual model's
    kernel: bool = True  # fit the kernel-ridge residual model at all
    n_blocks: int = 32
    n_near: int = 10  # tangent-frame turning: the nearest anchors
    seed: int = SEED


def row_folds(rows: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """(n,) the fold 0 .. n_folds - 1 of every row in the mask ``rows`` (seeded, balanced), -1 elsewhere."""
    folds = np.full(rows.size, -1, dtype=np.int64)
    idx = np.flatnonzero(rows)
    folds[idx[np.random.default_rng(seed).permutation(idx.size)]] = np.arange(idx.size) % n_folds
    return folds


def ridge_cv(X: np.ndarray, y: np.ndarray, grid: Tuple[float, ...], n_folds: int, seed: int) -> Dict[str, Any]:
    """Ridge (sklearn, intercept fitted) with alpha chosen among ``grid`` by seeded n_folds-fold CV on (X, y)."""
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold

    m = RidgeCV(alphas=grid, cv=KFold(n_folds, shuffle=True, random_state=seed)).fit(X, y)
    return {"w": m.coef_.astype(np.float64), "b": float(m.intercept_), "alpha": float(m.alpha_)}


def affine_fits(X: np.ndarray, y: np.ndarray, alpha_star: float, cfg: Config, seed: int) -> Dict[str, Any]:
    """The four affine readouts fitted on (X, y): {name: (w (D,), b)} for alpha100, alpha_star, near_ols, ridge_cv, and
    the inner-CV ridge's alpha."""
    out: Dict[str, Any] = {}
    out["alpha100"] = global_probe(X, y, ALPHA_RIDGE)
    out["alpha_star"] = global_probe(X, y, alpha_star)
    ols = near_ols(X, y[:, None], np.ones(y.size, dtype=bool))
    out["near_ols"] = (ols["beta"][:, 0], float(ols["intercept"][0]))
    rc = ridge_cv(X, y, cfg.ridge_grid, cfg.n_folds, seed)
    out["ridge_cv"] = (rc["w"], rc["b"])
    out["ridge_cv_alpha"] = rc["alpha"]
    return out


def kernel_seeds(seed: int) -> Dict[str, int]:
    return {
        "landmarks": seed + OFFSETS["landmarks"],
        "cv_folds": seed + OFFSETS["kernel_cv"],
        "distance_pairs": seed + OFFSETS["distance_pairs"],
    }


def kernel_fit(
    X: np.ndarray, r: np.ndarray, cfg: Config, seed: int, params: Optional[Tuple[float, int]] = None
) -> Dict[str, Any]:
    """The nlgain kernel ridge of r on X: (c, k) by its inner CV when ``params`` is None, else refitted at the given
    (c, k) with lam = 10^k x (rows of this fit)."""
    if params is None:
        return fit_kernel_residual(
            X, r, cfg.n_landmarks, cfg.gamma_c, cfg.lam_k, cfg.n_cv_folds, cfg.n_pairs, kernel_seeds(seed)
        )
    return fit_kernel_fixed(X, r, cfg.n_landmarks, params[0], params[1], cfg.n_pairs, kernel_seeds(seed))


def fold_readouts(
    X: np.ndarray,
    y: np.ndarray,
    tr: np.ndarray,
    te: np.ndarray,
    alpha_star: float,
    cfg: Config,
    seed: int,
    kernel: str = "cv",
    knn: str = "cv",
    fixed: Optional[Dict[str, Any]] = None,
    pure: bool = True,
) -> Dict[str, Any]:
    """Every readout fitted on the rows ``tr`` (index array) and predicted at ``te``: the four affine readouts, near-OLS
    plus kernel ridge and plus kNN (Euclidean, cosine) of its training residual, and (``pure``) kernel ridge and kNN on
    y directly. ``kernel`` and ``knn``: "cv" (inner CV chooses (c, k) / k), "fixed" (taken from ``fixed``, the
    "choices" of an earlier call) or "off". Returns {"pred": {name: (te.size,)}, "record": {...}, "choices": {...}}."""
    Xtr, ytr, Xte = X[tr], y[tr], X[te]
    fits = affine_fits(Xtr, ytr, alpha_star, cfg, seed + OFFSETS["inner_cv"])
    pred = {name: Xte @ fits[name][0] + fits[name][1] for name in PROBES + AFFINE}
    rec: Dict[str, Any] = {"ridge_cv_alpha": fits["ridge_cv_alpha"], "n_train": int(tr.size)}
    choices: Dict[str, Any] = {}
    w0, b0 = fits["near_ols"]
    res = ytr - Xtr @ w0 - b0
    targets = np.stack([res, ytr - ytr.mean()], axis=1) if pure else res[:, None]
    for metric in knn_regress.METRICS if knn != "off" else ():
        kf = None if knn == "cv" else (fixed or {})[f"knn_{metric}"][: targets.shape[1]]
        kn = knn_regress.fit_predict(Xtr, targets, Xte, metric, cfg.n_folds, seed + OFFSETS["inner_cv"], cfg.knn_ks, kf)
        pred[f"ols_knn_{metric}"] = pred["near_ols"] + kn["pred"][:, 0]
        if pure:
            pred[f"knn_{metric}"] = ytr.mean() + kn["pred"][:, 1]
        choices[f"knn_{metric}"] = kn["k"]
    if kernel != "off":
        jobs = [("krr", res, "ols_krr", pred["near_ols"])]
        if pure:
            jobs.append(("krr_pure", ytr - ytr.mean(), "krr", np.full(te.size, ytr.mean())))
        for j, (key, target, name, base) in enumerate(jobs):
            if key == "krr_pure" and not cfg.pure_cv:  # runtime ruling R3: at the residual model's (c, k)
                params: Optional[Tuple[float, int]] = (choices["krr"][0], choices["krr"][1])
            else:
                params = None if kernel == "cv" else tuple((fixed or {})[key])
            kf = kernel_fit(Xtr, target, cfg, seed + j, params)
            pred[name] = base + predict_kernel(kf, Xte)
            rec[key] = {k: v for k, v in kf["record"].items() if k != "cv_mse"}
            choices[key] = [float(kf["record"]["c"]), int(kf["record"]["k"])]
    rec["choices"] = choices
    return {"pred": pred, "record": rec, "choices": choices}


def out_of_fold(
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    alpha_star: float,
    cfg: Config,
    seed: int,
    pure: Optional[bool] = None,
) -> Dict[str, Any]:
    """Out-of-fold predictions (n,) of every readout over the rows with folds >= 0 (NaN elsewhere), the per-fold
    records and choices. cfg.choose "first_fold": the kernel ridge's (c, k) and the kNN k are chosen by their inner CVs
    in fold 0 and refitted at those choices in the other folds; "every_fold": chosen in every fold."""
    pure = cfg.pure if pure is None else pure
    pred: Dict[str, np.ndarray] = {}
    recs: List[Dict[str, Any]] = []
    choices: List[Dict[str, Any]] = []
    for f in range(int(folds.max()) + 1):
        tr, te = np.flatnonzero((folds >= 0) & (folds != f)), np.flatnonzero(folds == f)
        mode = "fixed" if cfg.choose == "first_fold" and f > 0 else "cv"
        fr = fold_readouts(
            X,
            y,
            tr,
            te,
            alpha_star,
            cfg,
            seed + 1000 * (f + 1),
            mode if cfg.kernel else "off",
            mode,
            choices[0] if mode == "fixed" else None,
            pure,
        )
        for name, pv in fr["pred"].items():
            pred.setdefault(name, np.full(y.size, np.nan))[te] = pv
        recs.append(fr["record"])
        choices.append(fr["choices"])
    return {"pred": pred, "records": recs, "choices": choices}


def subsamples(tr: np.ndarray, sizes: Tuple[int, ...], seed: int) -> Dict[str, Any]:
    """Nested seeded subsamples of the rows ``tr``: {"sizes": {n: rows}} the first n rows of one seeded permutation
    for every n in sizes below tr.size, and {"half": rows} its first tr.size // 2 rows (the kernel ridge's size)."""
    perm = tr[np.random.default_rng(seed).permutation(tr.size)]
    return {"sizes": {n: np.sort(perm[:n]) for n in sizes if n < tr.size}, "half": np.sort(perm[: tr.size // 2])}


def learning_curve(
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    choices: List[Dict[str, Any]],
    alpha_star: float,
    cfg: Config,
    seed: int,
) -> Dict[str, Any]:
    """Held-out squared errors below the full training folds: for every size in cfg.sizes and seed s < cfg.n_seeds,
    each fold's training rows subsampled (``subsamples``), the affine readouts and near-OLS plus kNN (k by its inner
    CV) fitted on the subsample and scored on the whole held-out fold; near-OLS plus kernel ridge at half the training
    rows with seed 0 only, refitted at the fold's full-n (c, k) with lam = 10^k x (rows). Returns {"sq": {(size, s):
    {name: (n,)}}, "krr_half": {name: (n,)}, "n_half": int}."""
    sq: Dict[Tuple[int, int], Dict[str, np.ndarray]] = {}
    half: Dict[str, np.ndarray] = {}
    n_half = 0
    for f in range(int(folds.max()) + 1):
        tr_all, te = np.flatnonzero((folds >= 0) & (folds != f)), np.flatnonzero(folds == f)
        for s in range(cfg.n_seeds):
            sub = subsamples(tr_all, cfg.sizes, seed + OFFSETS["subsample"] + 100 * f + s)
            if s == 0 and cfg.kernel:
                fr = fold_readouts(
                    X,
                    y,
                    sub["half"],
                    te,
                    alpha_star,
                    cfg,
                    seed + 1000 * (f + 1),
                    "fixed",
                    "off",
                    choices[f],
                    pure=False,
                )
                n_half = int(sub["half"].size)
                for name in ("ols_krr",) + AFFINE:
                    half.setdefault(name, np.full(y.size, np.nan))[te] = (fr["pred"][name] - y[te]) ** 2
            for n, idx in sub["sizes"].items():
                fr = fold_readouts(X, y, idx, te, alpha_star, cfg, seed + 1000 * (f + 1), "off", "cv", None, pure=False)
                for name, pv in fr["pred"].items():
                    sq.setdefault((n, s), {}).setdefault(name, np.full(y.size, np.nan))[te] = (pv - y[te]) ** 2
    return {"sq": sq, "krr_half": half, "n_half": n_half}


def curve_fit(ns: np.ndarray, mse: np.ndarray, p: int = P_DIM) -> Tuple[float, float]:
    """Least-squares (a, b) of mse = a + b / (n - p - 1)."""
    A = np.stack([np.ones(len(ns)), 1.0 / (np.asarray(ns, dtype=np.float64) - p - 1)], axis=1)
    coef, *_ = np.linalg.lstsq(A, np.asarray(mse, dtype=np.float64), rcond=None)
    return float(coef[0]), float(coef[1])


def split_point(sq: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """The split from the out-of-fold squared errors (rows, paired): every readout's MSE; R_lin* (the smaller affine),
    R_flex (the smallest residual model), G^ = R_lin* - R_flex, the per-readout G^ (flexible and pure), and per probe
    the shares of R(f^): excess (R(f^) - R_lin*) / R(f^), floor G^ / R(f^), noise bound R_flex / R(f^)."""
    mse = {k: float(np.mean(v)) for k, v in sq.items()}
    lin = min(AFFINE, key=lambda k: mse[k])
    flex = min((k for k in FLEX if k in mse), key=lambda k: mse[k])
    r_lin, r_flex = mse[lin], mse[flex]
    out: Dict[str, Any] = {
        "mse": mse,
        "best_affine": lin,
        "best_flex": flex,
        "R_lin": r_lin,
        "R_flex": r_flex,
        "G_hat": r_lin - r_flex,
        "G_hat_by_readout": {k: r_lin - mse[k] for k in FLEX + PURE if k in mse},
    }
    for p in PROBES:
        R = mse[p]
        out[p] = {"R": R, "excess": (R - r_lin) / R, "floor": (r_lin - r_flex) / R, "noise_bound": r_flex / R}
    return out


def split_bootstrap(
    sq: Dict[str, np.ndarray], n_boot: int, seed: int, q: Tuple[float, float] = SPLIT_Q
) -> Dict[str, Any]:
    """Row-bootstrap intervals (test-sample noise only) of R_lin*, R_flex, G^ and the probes' shares: rows resampled
    with replacement, paired across readouts, the min choices redone in every replicate."""
    names = list(sq)
    M = np.stack([sq[k] for k in names], axis=1)
    rng = np.random.default_rng(seed)
    keys = ["R_lin", "R_flex", "G_hat"] + [f"{p}.{s}" for p in PROBES for s in ("excess", "floor", "noise_bound")]
    draws = np.empty((n_boot, len(keys)))
    for i in range(n_boot):
        m = M[rng.integers(0, M.shape[0], M.shape[0])].mean(axis=0)
        pt = split_point({k: np.array([m[j]]) for j, k in enumerate(names)})
        draws[i] = [pt["R_lin"], pt["R_flex"], pt["G_hat"]] + [
            pt[p][s] for p in PROBES for s in ("excess", "floor", "noise_bound")
        ]
    return {k: [float(v) for v in np.percentile(draws[:, j], q)] for j, k in enumerate(keys)}


def global_split(
    X: np.ndarray, y: np.ndarray, alpha_star: float, cfg: Config, seed: int, curve: bool = True
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """The global split of one label: out-of-fold readouts over the finite rows, the split and its bootstrap, the
    fold-to-fold spread, the split on fold 0's rows alone (under cfg.choose "first_fold" the only fold whose
    hyperparameters saw none of its own labels), the learning curve (R_lin* fit a + b/(n - p - 1); R_flex by size and whether its last step
    still falls by more than its interval). Returns the record and the squared-error vectors."""
    rows = np.isfinite(y)
    folds = row_folds(rows, cfg.n_folds, seed + OFFSETS["folds"])
    oof = out_of_fold(X, y, folds, alpha_star, cfg, seed)
    sq = {k: (v[rows] - y[rows]) ** 2 for k, v in oof["pred"].items()}
    point = split_point(sq)
    rec: Dict[str, Any] = {
        "n_rows": int(rows.sum()),
        "split": point,
        "interval": split_bootstrap(sq, cfg.n_boot, seed + OFFSETS["bootstrap"]),
        "by_fold": {k: [float(np.mean(sq[k][folds[rows] == f])) for f in range(cfg.n_folds)] for k in sq},
        "fold0": {  # plan review F1: fold 0 alone, its choices made on its own training rows (the strict lower bound)
            "n_rows": int((folds[rows] == 0).sum()),
            "split": split_point({k: v[folds[rows] == 0] for k, v in sq.items()}),
            "interval": split_bootstrap(
                {k: v[folds[rows] == 0] for k, v in sq.items()}, cfg.n_boot, seed + OFFSETS["bootstrap"] + 2
            ),
        },
        "folds": oof["records"],
    }
    if curve:
        lc = learning_curve(X, y, folds, oof["choices"], alpha_star, cfg, seed)
        n_full = int(rows.sum() * (cfg.n_folds - 1) / cfg.n_folds)
        per = {
            n: [split_point({k: v[rows] for k, v in lc["sq"][(n, s)].items()}) for s in range(cfg.n_seeds)]
            for n in cfg.sizes
            if (n, 0) in lc["sq"]
        }
        ns = sorted(per) + [n_full]
        r_lin = [float(np.mean([p["R_lin"] for p in per[n]])) for n in sorted(per)] + [point["R_lin"]]
        a, b = curve_fit(np.array(ns), np.array(r_lin), X.shape[1])
        knn_flex = [k for k in FLEX if k != "ols_krr"]
        r_flex_knn = [float(np.mean([min(p["mse"][k] for k in knn_flex) for p in per[n]])) for n in sorted(per)]
        r_flex_knn.append(min(point["mse"][k] for k in knn_flex))
        best = point["best_flex"]  # its last step: n/2 -> full for the kernel ridge, the largest size -> full for kNN
        if best == "ols_krr":
            prev, n_prev = lc["krr_half"]["ols_krr"][rows], lc["n_half"]
        else:
            n_prev = max(per)
            prev = np.mean([lc["sq"][(n_prev, s)][best][rows] for s in range(cfg.n_seeds)], axis=0)
        rng = np.random.default_rng(seed + OFFSETS["bootstrap"] + 1)
        diff = prev - sq[best]
        boot = [float(diff[rng.integers(0, diff.size, diff.size)].mean()) for _ in range(cfg.n_boot)]
        lo, hi = np.percentile(boot, SPLIT_Q)
        rec["curve"] = {
            "n": ns,
            "R_lin": r_lin,
            "fit_a": a,
            "fit_b": b,
            "R_lin_full_minus_a": point["R_lin"] - a,
            "R_flex_knn": r_flex_knn,
            "last_step": {"readout": best, "from_n": int(n_prev), "to_n": n_full},
            "last_step_drop": float(diff.mean()),
            "last_step_interval": [float(lo), float(hi)],
            "bound_loose": bool(lo > 0),
            "krr_half": {"n": lc["n_half"], **{k: float(np.mean(v[rows])) for k, v in lc["krr_half"].items()}},
        }
    return rec, sq


def side_readouts(
    X: np.ndarray, y: np.ndarray, part: np.ndarray, side: int, alpha_star: float, cfg: Config, seed: int
) -> Dict[str, Any]:
    """Every readout of the bound (probes, affine, residual models; no pure ones) fitted only on the finite rows of
    part ``side``, out of fold within it (cfg.n_folds seeded folds): squared errors (n,) NaN outside the side's finite
    rows, the side's best affine readout and best residual model (by their MSE over the side), the records."""
    rows = np.isfinite(y) & (part == side)
    folds = row_folds(rows, cfg.n_folds, seed + OFFSETS["folds"])
    oof = out_of_fold(X, y, folds, alpha_star, cfg, seed, pure=False)
    sq = {k: np.where(rows, (v - y) ** 2, np.nan) for k, v in oof["pred"].items()}
    mse = {k: float(np.nanmean(v)) for k, v in sq.items()}
    return {
        "sq": sq,
        "best_affine": min(AFFINE, key=lambda k: mse[k]),
        "best_flex": min((k for k in FLEX if k in mse), key=lambda k: mse[k]),
        "mse": mse,
        "records": oof["records"],
    }


def local_terms(side: Dict[str, Any], panel_idx: np.ndarray) -> Dict[str, np.ndarray]:
    """Per anchor (b,), over its panel neighbours in the side (finite labels): the local MSE of the side's best affine
    readout and best residual model, the local floor G^_a (their difference), the local excess of each probe over
    the best affine readout, and the number of points."""
    sq = side["sq"]
    nb = sq[side["best_affine"]][panel_idx]
    ok = np.isfinite(nb)
    cnt = ok.sum(axis=1)

    def local(name: str) -> np.ndarray:
        v = sq[name][panel_idx]
        return np.where(cnt > 0, np.nansum(v, axis=1) / np.maximum(cnt, 1), np.nan)

    lin, flex = local(side["best_affine"]), local(side["best_flex"])
    return {
        "lin": lin,
        "flex": flex,
        "G": lin - flex,
        **{f"excess_{p}": local(p) - lin for p in PROBES},
        "count": cnt.astype(np.float64),
    }


BASELINE = ("local_label_var", "log_patch_radius", "count", "density")
PREDICTORS = (
    "ii_shape",  # pure geometry: ||II^S||_g (in-sphere shape), Euclidean
    "turning",
    "ii_full_w",  # whitened: the full ||II'||_g'
    "turning_w",
    "K_star",  # readout-facing: ||<w*_N, II>||_g, its in-sphere shape and sphere parts, the normal share
    "K_star_shape",
    "K_star_sphere",
    "normal_share",
    "K_star_w",  # the primary predictor
    "normal_share_w",
    "grad_norm",  # label structure (a control, not geometry)
    "hess_xf",
    "grad_w_cos",
    "grad_norm_w",
    "hess_xf_w",
    "grad_w_cos_w",
)
GROUPS = {
    "geometry": PREDICTORS[0:4],
    "readout": PREDICTORS[4:10],
    "label_structure_control": PREDICTORS[10:16],
}
PRIMARY = "K_star_w"
PRIMARY_LABELS = ("mag_r", "photo_z")
PRIMARY_Q = (1.25, 98.75)  # Bonferroni over the two primary labels
EXPLORATORY_Q = (2.5, 97.5)  # unadjusted
GATE_LOCAL, SESOI = 0.3, 0.02
GEOMETRY_TOL = 1e-6  # the projected-decoder checks (re-review F1)


def geometry_check(geo: Dict[str, np.ndarray], checks: Dict[str, float]) -> Dict[str, Any]:
    """Re-review F1: the stored geometry is that of the projected decoder F/||F|| (||image|| = 1, J^T image = 0, the
    radial part of II equal to -g, the latter two from split_columns' checks); SystemExit otherwise."""
    norm_dev = float(np.max(np.abs(np.linalg.norm(geo["image"], axis=1) - 1.0)))
    got = {
        "image_norm_max_dev": norm_dev,
        "JT_xhat_max": float(checks["JT_xhat_max"]),
        "II_rad_vs_minus_g_max_rel": float(checks["II_rad_vs_minus_g_max_rel"]),
    }
    bad = {k: v for k, v in got.items() if not v <= GEOMETRY_TOL}
    if bad:
        raise SystemExit(f"the stored geometry is not that of the projected decoder F/||F||: {bad}")
    return {**got, "ok": True}


def whitened_geometry(
    J: np.ndarray, Hess: np.ndarray, image: np.ndarray, wh: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """The decoder geometry after x -> A (x - mean): J' = A J, the second derivatives A d2F, the image A (image - mean);
    geometry_from_arrays then gives g' = J'^T J' and II' = (I - P_T') A d2F."""
    from curvyprobes.geometry.decoder import geometry_from_arrays

    A = wh["A"]
    return geometry_from_arrays(
        np.einsum("ED,bDi->bEi", A, J), np.einsum("ED,bDij->bEij", A, Hess), (image - wh["mean"]) @ A
    )


def frames(geo: Dict[str, np.ndarray], radial: bool) -> Dict[str, np.ndarray]:
    """ii_frames of a geometry: the orthonormal tangent frames Q and the singular values of II (in-sphere when radial)."""
    from curvyprobes.geometry.local_fit import ii_frames

    return ii_frames(geo["J"], geo["Hess"], geo["image"], radial=radial, traceless=False)


def k_norm(geo: Dict[str, np.ndarray], Q: np.ndarray, w: np.ndarray) -> np.ndarray:
    """(b,) ||<w_N, II>||_g computed directly: w_N = (I - Q Q^T) w (Q the orthonormal tangent frame), the
    contraction with II and its metric Frobenius norm; uses neither the image nor a radial direction."""
    from curvyprobes.geometry.algebra import metric_norms

    wN = w[None, :] - np.einsum("bDi,bi->bD", Q, np.einsum("bDi,D->bi", Q, w))
    return metric_norms(np.einsum("baij,ba->bij", geo["II"], wN), geo["ginv"])["fro"]


def readout_predictors(
    geo: Dict[str, np.ndarray], Q: np.ndarray, w: np.ndarray, b0: float, split: bool
) -> Dict[str, np.ndarray]:
    """||K_w||_g = ||<w_N, II>||_g (and with ``split`` its in-sphere shape and sphere parts, split_columns' pf_tan and
    pf_rad) and the normal share ||w_N|| / ||w|| = sqrt(1 - ||Q^T w||^2 / ||w||^2) per anchor; ||K_w||_g is checked
    against k_norm (plan review F5), SystemExit otherwise."""
    from curvyprobes.probes.probe_facing import split_columns

    b, _, d = geo["J"].shape
    Z = np.zeros((b, d, d))
    cols = split_columns(geo, w, b0, Z, Z, d)
    wT2 = (np.einsum("bDi,D->bi", Q, w) ** 2).sum(axis=1)
    K = cols["cols"]["pf_full"]
    if not np.allclose(K, k_norm(geo, Q, w), rtol=1e-8, atol=1e-12):  # plan review F5: no image used as a normal
        raise SystemExit("split_columns' pf_full is not ||<(I - P_T) w, II>||_g for this geometry")
    out = {"K": K, "normal_share": np.sqrt(np.maximum(1.0 - wT2 / float(w @ w), 0.0))}
    if split:
        out.update({"K_shape": cols["cols"]["pf_tan"], "K_sphere": cols["cols"]["pf_rad"]})
    return out


def label_predictors(
    X: np.ndarray,
    y_part: np.ndarray,
    anchors: np.ndarray,
    panel_idx: np.ndarray,
    Q: np.ndarray,
    halves: np.ndarray,
    w: np.ndarray,
    min_rows: int,
) -> Dict[str, np.ndarray]:
    """From the part's labels only (y_part NaN outside the part): the local gradient norm (local_fit on the anchor's
    panel neighbours in the part, chart u = Q^T (x - x_a)), the cross-fitted Hessian norm sqrt(max(mean_s <h_s^A,
    h_s^B>, 0)) over ksplit's evaluation halves of the part (curvature_split.label_fits) and the cosine between the
    gradient and Q^T w."""
    from curvyprobes.experiments import curvature_split as cs
    from curvyprobes.geometry.local_fit import local_fit

    lf = local_fit(X, anchors, panel_idx, Q, y_part[:, None], min_rows)
    grad = lf["grad"][:, 0]
    H = cs.label_fits(X, y_part, np.isfinite(y_part), anchors, Q, halves, cs.Config(min_rows=min_rows))
    xf = np.einsum("sbm,sbm->b", H[:, 0], H[:, 1]) / H.shape[0]
    wT = np.einsum("bDi,D->bi", Q, w)
    gn = np.linalg.norm(grad, axis=1)
    return {
        "grad_norm": gn,
        "hess_xf": np.sqrt(np.maximum(xf, 0.0)),
        "grad_w_cos": np.einsum("bi,bi->b", grad, wT) / np.maximum(gn * np.linalg.norm(wT, axis=1), 1e-300),
    }


def baseline_features(y_part: np.ndarray, panel: Dict[str, np.ndarray], dist10: np.ndarray) -> np.ndarray:
    """(b, 4) BASELINE from the part's labels: the label variance over the anchor's panel neighbours in the part, the
    log patch radius, their count and their mean distance to the 10th nearest neighbour (density)."""
    idx = panel["indices"]
    v = y_part[idx]
    ok = np.isfinite(v)
    cnt = ok.sum(axis=1)
    mean = np.nansum(v, axis=1) / np.maximum(cnt, 1)
    var = np.nansum((v - mean[:, None]) ** 2, axis=1) / np.maximum(cnt, 1)
    dens = np.where(ok, dist10[idx], 0.0).sum(axis=1) / np.maximum(cnt, 1)
    out = np.stack([var, np.log(panel["distances"][:, -1]), cnt.astype(np.float64), dens], axis=1)
    out[cnt < 2] = np.nan
    return out


def part_predictors(
    X: np.ndarray,
    y: np.ndarray,
    part: np.ndarray,
    e: int,
    anchors: np.ndarray,
    panel: Dict[str, np.ndarray],
    geo: Dict[str, np.ndarray],
    geo_w: Dict[str, np.ndarray],
    fr: Dict[str, np.ndarray],
    fr_w: Dict[str, np.ndarray],
    wh: Dict[str, np.ndarray],
    halves: np.ndarray,
    dist10: np.ndarray,
    turning: Tuple[np.ndarray, np.ndarray],
    min_rows: int,
) -> Dict[str, Any]:
    """BASELINE (b, 4) and PREDICTORS (b, 16) from part e alone: w* is near-OLS fitted on the part's finite rows, the
    label-structure quantities use the part's labels; the whitened ones use X' = (X - mean) A, the frames of A J and
    w*' = A^-1 w* (the same affine readout in the new coordinates)."""
    y_part = np.where(part == e, y, np.nan)
    rows = np.isfinite(y_part)
    ols = near_ols(X, y[:, None], rows)
    w, b0 = ols["beta"][:, 0], float(ols["intercept"][0])
    Xw = (X - wh["mean"]) @ wh["A"]
    ww = wh["A_inv"] @ w
    ro = readout_predictors(geo, fr["Q"], w, b0, split=True)
    ro_w = readout_predictors(geo_w, fr_w["Q"], ww, b0 + float(w @ wh["mean"]), split=False)
    lab = label_predictors(X, y_part, anchors, panel["indices"], fr["Q"], halves, w, min_rows)
    lab_w = label_predictors(Xw, y_part, anchors, panel["indices"], fr_w["Q"], halves, ww, min_rows)
    cols = {
        "ii_shape": np.sqrt((fr["s"] ** 2).sum(axis=1)),
        "turning": turning[0],
        "ii_full_w": np.sqrt((fr_w["s"] ** 2).sum(axis=1)),
        "turning_w": turning[1],
        "K_star": ro["K"],
        "K_star_shape": ro["K_shape"],
        "K_star_sphere": ro["K_sphere"],
        "normal_share": ro["normal_share"],
        "K_star_w": ro_w["K"],
        "normal_share_w": ro_w["normal_share"],
        **lab,
        **{f"{k}_w": v for k, v in lab_w.items()},
    }
    return {
        "base": baseline_features(y_part, panel, dist10),
        "pred": np.stack([cols[k] for k in PREDICTORS], axis=1),
        "w_star_norm": float(np.linalg.norm(w)),
    }


def test_scores(
    base: List[np.ndarray],
    pred: List[np.ndarray],
    target: List[np.ndarray],
    blocks: np.ndarray,
    halvings: np.ndarray,
    weights: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """(n_scorings, P, 2) held-out Spearman of the baseline and of the baseline plus predictor j: per direction e
    (base[e] (b, 4), pred[e] (b, P) from P_e, target[e] (b,) from P_(1-e)) and predictor j, the anchors where the
    baseline, predictor j and the target are finite, features ranked over them; a rank ridge fitted on one block half
    and scored on the other, for every halving and both halves (anchors repeated by ``weights``)."""
    from curvyprobes.experiments.curvature_split import _rank, rank_ridge_score

    P = pred[0].shape[1]
    out = np.full((len(target) * halvings.shape[0] * 2, P, 2), np.nan)
    for j in range(P):
        r = 0
        for e in range(len(target)):
            v = np.isfinite(base[e]).all(axis=1) & np.isfinite(pred[e][:, j]) & np.isfinite(target[e])
            F = np.full((v.size, base[e].shape[1] + 1), np.nan)
            F[v] = _rank(np.column_stack([base[e][v], pred[e][v, j]]))
            nb = base[e].shape[1]
            for hv in range(halvings.shape[0]):
                side = halvings[hv][blocks]
                for half in (0, 1):
                    tr = np.repeat(np.flatnonzero(v & (side == half)), weights[v & (side == half)].astype(np.int64))
                    te = np.repeat(np.flatnonzero(v & (side != half)), weights[v & (side != half)].astype(np.int64))
                    if min(tr.size, te.size) >= nb + 3:
                        out[r, j, 0] = rank_ridge_score(
                            F[tr][:, :nb], target[e][tr], F[te][:, :nb], target[e][te], alpha
                        )
                        out[r, j, 1] = rank_ridge_score(F[tr], target[e][tr], F[te], target[e][te], alpha)
                    r += 1
    return out


def geometry_test(
    base: List[np.ndarray],
    pred: List[np.ndarray],
    target: List[np.ndarray],
    blocks: np.ndarray,
    halvings: np.ndarray,
    n_boot: int,
    seed: int,
    alpha: float = 1.0,
) -> Dict[str, Any]:
    """Δρ of every predictor (the mean over the scorings of baseline-plus-predictor minus baseline, on that predictor's
    anchors) and its 32-block bootstrap draws (anchors reweighted, everything refitted); the baseline's mean score."""
    from curvyprobes.stats import block_weights

    point = test_scores(base, pred, target, blocks, halvings, np.ones(blocks.size), alpha)
    Wb = block_weights(blocks, n_boot, seed)
    draws = np.array(
        [
            np.nanmean(s[:, :, 1] - s[:, :, 0], axis=0)
            for s in (test_scores(base, pred, target, blocks, halvings, w, alpha) for w in Wb)
        ]
    )
    return {
        "delta": np.nanmean(point[:, :, 1] - point[:, :, 0], axis=0),
        "draws": draws,
        "baseline_rho": [float(v) for v in np.nanmean(point[:, :, 0], axis=0)],
        "n_anchors": [
            int(
                sum(
                    (np.isfinite(base[e]).all(axis=1) & np.isfinite(pred[e][:, j]) & np.isfinite(target[e])).sum()
                    for e in range(len(target))
                )
            )
            for j in range(pred[0].shape[1])
        ],
    }


def primary_reading(gate_ok: bool, lo: float, hi: float) -> str:
    """The spec's reading of the primary predictor (fixed before the run)."""
    if not gate_ok:
        return "not interpretable: local floor not reliably measured"
    if lo > 0:
        return "adds held-out information about the floor"
    if hi < SESOI:
        return "no added value"
    return "inconclusive"


def quintile_table(values: Dict[str, np.ndarray], key: np.ndarray) -> Dict[str, Any]:
    """Mean of each local term per quintile of ``key`` (an anchor label; anchors with a finite key and finite terms)."""
    ok = np.isfinite(key) & np.all([np.isfinite(v) for v in values.values()], axis=0)
    edges = np.quantile(key[ok], [0.2, 0.4, 0.6, 0.8])
    q = np.digitize(key, edges)
    return {
        "edges": [float(x) for x in edges],
        "n": [int((ok & (q == i)).sum()) for i in range(5)],
        **{k: [float(np.mean(v[ok & (q == i)])) for i in range(5)] for k, v in values.items()},
    }


def run_label(
    X: np.ndarray,
    y: np.ndarray,
    anchors: np.ndarray,
    panel: Dict[str, np.ndarray],
    geo: Dict[str, np.ndarray],
    frozen: Dict[str, Any],
    label: str,
    alpha_star: float,
    cfg: Config,
    anchor_labels: Dict[str, np.ndarray],
    dist10: np.ndarray,
    min_rows: int,
    curve: bool = True,
    partial: Optional[Callable[[str, Dict[str, Any]], None]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """The global split, the local terms on both sides of ksplit's partition with their reliability gate, the
    predictors from the other side and the held-out geometry test, for one label. ``partial(stage, record)`` is
    called after the global split ("global") and after each side's local terms ("side0", "side1"), plan review F3."""
    from curvyprobes.experiments.curvature_split import Config as KsConfig
    from curvyprobes.experiments.curvature_split import eval_overlap
    from curvyprobes.geometry.whitening import turning_rate, whitening
    from curvyprobes.stats import overlap_blocks, overlap_matrix

    t0 = time.monotonic()
    timings: Dict[str, float] = {}
    part = frozen["part"]
    blocks = overlap_blocks(overlap_matrix(panel["indices"]), cfg.n_blocks)
    if int(np.unique(blocks).size) != cfg.n_blocks or not np.array_equal(blocks, frozen["blocks"]):
        raise SystemExit(f"the overlap blocks of the published panel are not ksplit's {cfg.n_blocks} blocks")
    glob, _ = global_split(X, y, alpha_star, cfg, cfg.seed, curve=curve)
    timings["global"] = time.monotonic() - t0
    print(f"[floor] {label}: global split done at {timings['global']:.0f}s", flush=True)
    done: Dict[str, Any] = {"label": label, "global": glob}
    if partial is not None:
        partial("global", done)
    sides, terms = [], []
    for s in (0, 1):
        sides.append(side_readouts(X, y, part, s, alpha_star, cfg, cfg.seed + 50_000 * (s + 1)))
        terms.append(local_terms(sides[-1], panel["indices"]))
        done[f"side{s}"] = {
            "best_affine": sides[-1]["best_affine"],
            "best_flex": sides[-1]["best_flex"],
            "mse": sides[-1]["mse"],
            **{k: v.tolist() for k, v in terms[-1].items()},
        }
        if partial is not None:
            partial(f"side{s}", done)
    timings["local"] = time.monotonic() - t0
    print(f"[floor] {label}: local readouts done at {timings['local']:.0f}s", flush=True)
    from curvyprobes.experiments.curvature_split import _spearman

    both = np.isfinite(terms[0]["G"]) & np.isfinite(terms[1]["G"])
    rho_gate = _spearman(terms[0]["G"][both], terms[1]["G"][both])
    gate_ok = bool(rho_gate >= GATE_LOCAL)
    wh = whitening(X)
    geo_w = whitened_geometry(geo["J"], geo["Hess"], geo["image"], wh)
    fr, fr_w = frames(geo, radial=True), frames(geo_w, radial=False)
    turning = (turning_rate(fr["Q"], geo["image"], cfg.n_near), turning_rate(fr_w["Q"], geo_w["image"], cfg.n_near))
    preds = [
        part_predictors(
            X, y, part, e, anchors, panel, geo, geo_w, fr, fr_w, wh, frozen["halves"][e], dist10, turning, min_rows
        )
        for e in (0, 1)
    ]
    target = [terms[1 - e]["G"] for e in (0, 1)]  # predictors from P_e, the target from P_(1-e)
    gt = geometry_test(
        [p["base"] for p in preds],
        [p["pred"] for p in preds],
        target,
        blocks,
        frozen["halvings"],
        cfg.n_boot,
        cfg.seed + OFFSETS["blocks"],
    )
    timings["geometry"] = time.monotonic() - t0
    q_primary = PRIMARY_Q if label in PRIMARY_LABELS else EXPLORATORY_Q
    tests: Dict[str, Any] = {}
    for j, name in enumerate(PREDICTORS):
        q = q_primary if name == PRIMARY else EXPLORATORY_Q
        lo, hi = (float(v) for v in np.nanpercentile(gt["draws"][:, j], q))
        tests[name] = {
            "delta_rho": float(gt["delta"][j]),
            "interval": [lo, hi],
            "q": list(q),
            "baseline_rho": gt["baseline_rho"][j],
            "n_anchor_directions": gt["n_anchors"][j],
            "undefined_draws": int(np.isnan(gt["draws"][:, j]).sum()),
            "primary": bool(name == PRIMARY and label in PRIMARY_LABELS),
        }
    prim = tests[PRIMARY]
    avg = {k: (terms[0][k] + terms[1][k]) / 2 for k in ("G", "flex", "lin", "excess_alpha100", "excess_alpha_star")}
    valid = np.isfinite(terms[0]["G"]) & np.isfinite(terms[1]["G"])
    row: Dict[str, Any] = {
        "experiment": "linear-floor",
        "label": label,
        "alpha_star": alpha_star,
        "global": glob,
        "local": {
            "sides": [
                {
                    "best_affine": sd["best_affine"],
                    "best_flex": sd["best_flex"],
                    "mse": sd["mse"],
                    "folds": sd["records"],
                }
                for sd in sides
            ],
            "gate": {"rho_P0_P1": rho_gate, "ok": gate_ok, "n_anchors": int(both.sum()), "threshold": GATE_LOCAL},
            "overlap_same_part": eval_overlap(
                frozen, valid, X.shape[0], KsConfig(n_halvings=int(frozen["halvings"].shape[0]))
            )["same_part"],
            "by_redshift": quintile_table(avg, anchor_labels["photo_z"]),
            "by_magnitude": quintile_table(avg, anchor_labels["mag_r"]),
        },
        "geometry": {
            "whitening": {"eps": float(wh["eps"]), "condition_number": float(wh["cond"])},
            "tests": tests,
            "groups": {g: list(v) for g, v in GROUPS.items()},
            "primary": {
                "predictor": PRIMARY,
                "label_is_primary": label in PRIMARY_LABELS,
                "reading": primary_reading(gate_ok, *prim["interval"])
                if label in PRIMARY_LABELS
                else "exploratory label: not read",
            },
        },
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(cfg).items()},
        "timings_s": {k: round(v, 1) for k, v in timings.items()},
    }
    arrays: Dict[str, Any] = {"anchor_idx": anchors, "blocks": blocks}
    for s in (0, 1):
        arrays.update({f"side{s}_{k}": v for k, v in terms[s].items()})
    for e in (0, 1):
        arrays[f"P{e}_base"], arrays[f"P{e}_pred"] = preds[e]["base"], preds[e]["pred"]
    return row, arrays


ALPHA_RECORD = Path(__file__).resolve().parents[3] / (
    "curvature-experiment/results/review-robustness/records/11_review_robustness_vit_base.jsonl"
)
ALPHA_RECORD_SHA = "3b4a7f9b5ae63eff92157d16c5e79fb9ee8651198d23e49a06b014a0761b103b"
ANCHOR_LABELS = Path(__file__).resolve().parents[3] / "results/reliability/anchor_labels.npz"
ANCHOR_LABELS_SHA = "1fa82b13f2d4477d249185ded28d4506a05e7b683768b3f41b05a84df632b505"


BUDGETS: Dict[str, Dict[str, Any]] = {
    "spec": {},  # every inner CV in every outer fold, as the spec says
    "reduced": {  # the plan's runtime rulings R1, R3, R5: only after the user approved them
        "choose": "first_fold",
        "pure_cv": False,
        "gamma_c": (0.25, 0.5, 1.0, 2.0, 4.0),
        "lam_k": (-6, -5, -4, -3, -2),
    },
}


def alpha_star_from_record(path: Path, label: str) -> float:
    """alpha* of a label: the `alpha` of its review-robustness row with alpha_mode "tuned"; refused unless the record
    has the expected sha and the value equals ALPHA_STAR."""
    from curvyprobes.storage.records import sha256_file

    if sha256_file(str(path)) != ALPHA_RECORD_SHA:
        raise SystemExit(f"{path}: not the review-robustness record with sha {ALPHA_RECORD_SHA}")
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    got = [float(r["alpha"]) for r in rows if r.get("alpha_mode") == "tuned" and r.get("label") == label]
    if got != [ALPHA_STAR[label]]:
        raise SystemExit(f"alpha* for {label}: the record says {got}, ALPHA_STAR {ALPHA_STAR[label]}")
    return got[0]


def load_anchor_labels(path: Path, anchors: np.ndarray) -> Dict[str, np.ndarray]:
    """The anchors' own labels (results/reliability/anchor_labels.npz), sha and anchors checked."""
    from curvyprobes.storage.records import sha256_file

    if sha256_file(str(path)) != ANCHOR_LABELS_SHA:
        raise SystemExit(f"{path}: not the anchor labels with sha {ANCHOR_LABELS_SHA}")
    z = np.load(path)
    if not np.array_equal(z["anchor_idx"], anchors):
        raise SystemExit(f"{path}: other anchors")
    return {k: z[k] for k in z.files}


def main(argv: Optional[Sequence[str]] = None, prog: Optional[str] = None) -> None:
    from curvyprobes.config.schema import AnchorConfig, ProbeConfig
    from curvyprobes.data.surrogates import knn_indices
    from curvyprobes.experiments import split_reliability as sr
    from curvyprobes.experiments.curvature_capacity import COLUMN, LABEL_TABLE, PARQUET
    from curvyprobes.experiments.curvature_split import PANEL_SHA
    from curvyprobes.experiments.nonlinear_gain import KSPLIT, load_ksplit_split
    from curvyprobes.probes.panels import knn_panel

    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--label", required=True, choices=sr.LABELS + ("calibration",))
    p.add_argument("--out", required=True, help="output directory (records and per-anchor arrays)")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument(
        "--budget",
        choices=sorted(BUDGETS),
        default="spec",
        help="spec: as the spec says; reduced: the plan's runtime ruling (only after the user approved it)",
    )
    p.add_argument("--reference", default=str(sr.REFERENCE), help="the committed stored d = 16 summaries")
    p.add_argument("--geometry", default=sr.GEOMETRY_D16)
    p.add_argument("--ksplit", default=KSPLIT, help="ksplit's frozen split (read only; part, halves, blocks, halvings)")
    p.add_argument("--parquet-path", default=PARQUET)
    p.add_argument("--embedding-column", default=COLUMN)
    p.add_argument("--label-table", default=LABEL_TABLE)
    if prog is not None:
        p.prog = prog
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.label == "calibration":
        from curvyprobes.experiments import floor_calibration

        floor_calibration.main_calibration(a, out)
        return
    cfg, probe, anc = Config(**BUDGETS[a.budget]), ProbeConfig(), AnchorConfig()
    alpha_star = alpha_star_from_record(ALPHA_RECORD, a.label)
    ref = sr.load_reference(Path(a.reference), a.label)
    inp, geo = sr.load_inputs(a)
    frozen, ks_sha = load_ksplit_split(Path(a.ksplit), inp, PANEL_SHA)
    anchor_labels = load_anchor_labels(ANCHOR_LABELS, inp.anchor_idx)
    t0 = time.monotonic()
    panel = knn_panel(inp.X, inp.anchor_idx, anc.k)
    ks = [kk for kk in anc.multiscale_ks if kk <= anc.k]
    Z_radii = (panel["log_knn_radius"], np.column_stack([np.log(panel["distances"][:, kk - 1]) for kk in ks]))
    full = sr.label_pass(inp.X, inp.y, inp.anchor_idx, panel, Z_radii, geo, 16, probe)
    check = sr.reference_check(sr.summaries(full, Z_radii[0], 2000), ref, a.label)
    gcheck = geometry_check(geo, full["checks"])
    print(f"[floor] {a.label}: reference and geometry checks passed at {time.monotonic() - t0:.0f}s", flush=True)
    knn10 = knn_indices(inp.X, 10)
    dist10 = np.linalg.norm(inp.X - inp.X[knn10[:, -1]], axis=1)

    def partial(stage: str, rec: Dict[str, Any]) -> None:  # plan review F3: kept if the pod restarts
        (out / f"floor_{a.label}_partial.json").write_text(json.dumps({**rec, "stage": stage}, indent=1) + "\n")

    row, arrays = run_label(
        inp.X,
        inp.y,
        inp.anchor_idx,
        panel,
        geo,
        frozen,
        a.label,
        alpha_star,
        cfg,
        anchor_labels,
        dist10,
        probe.min_finite,
        partial=partial,
    )
    row["budget"] = a.budget
    row["reference"] = check
    row["geometry_check"] = gcheck
    row["provenance"] = {
        **inp.provenance,
        "ksplit_split_sha256": ks_sha,
        "record_sha256": sr.RECORD_SHA,
        "alpha_record_sha256": ALPHA_RECORD_SHA,
        "anchor_labels_sha256": ANCHOR_LABELS_SHA,
        "threads": a.threads,
        "numpy": np.__version__,
    }
    row["wall_s"] = time.monotonic() - t0
    (out / f"floor_{a.label}.json").write_text(json.dumps(row, indent=1) + "\n")
    with open(out / "floor.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")
    np.savez_compressed(out / f"floor_{a.label}_arrays.npz", **arrays)
    s = row["global"]["split"]
    for pname in PROBES:
        print(
            f"{a.label} {pname}: excess {s[pname]['excess']:+.3f} floor {s[pname]['floor']:+.3f} noise bound "
            f"{s[pname]['noise_bound']:+.3f}",
            flush=True,
        )
    g = row["geometry"]
    print(
        f"{a.label}: local gate rho {row['local']['gate']['rho_P0_P1']:+.3f}; {PRIMARY} Δρ "
        f"{g['tests'][PRIMARY]['delta_rho']:+.3f} {g['tests'][PRIMARY]['interval']}: {g['primary']['reading']}",
        flush=True,
    )
    print(f"{a.label}: done ({row['wall_s']:.0f}s)", flush=True)
    print("FLOOR_DONE", flush=True)
