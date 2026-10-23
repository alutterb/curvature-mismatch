"""Nonlinear gain: does the probe's residual curvature mark where a nonlinear readout helps?

docs/superpowers/specs/2026-10-16-nonlinear-gain-design.md. For a label y, per anchor: features from point part P_e
(the cross-fitted residual curvature sqrt xf(r_w, r_w) of the alpha = 100 probe fitted on P_e, and baselines), readouts
fitted on P_(1-e)^j (the alpha = 100 probe, and the probe plus RBF kernel ridge on its residual), the target ΔR² of the
kernel readout over the probe on the anchor's neighbours in P_(1-e)^(j'): three disjoint label sets per direction,
four directions. A feature-reliability gate runs first and stops the run before any kernel ridge if it fails. Then
two contrasts (baseline with and without residual size, against baseline plus curvature), scored across ksplit's
balanced block halvings, with a 32-block bootstrap. Unblinded and exploratory. No torch.
"""

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from curvyprobes.experiments import curvature_split as cs
from curvyprobes.experiments.curvature_capacity import Inputs, sha256_bytes
from curvyprobes.geometry.algebra import quad_design
from curvyprobes.geometry.local_fit import anchor_fits


SEED = 20261017
OFFSETS = {
    "sub_split": 0,
    "landmarks": 1,
    "cv_folds": 2,
    "distance_pairs": 3,
    "bootstrap": 4,
    "permutations": 5,
}  # the halvings are ksplit's, reused
LOWER_Q, UPPER_Q = 1.25, 98.75  # Bonferroni over the two labels
FEATURES = (
    "local_label_var",
    "log_patch_radius",
    "count",
    "density",
    "quad_resid_var",
    "curv_noise",
    "resid_var",
    "curv_resid",
)  # the last is the primary curvature feature
BASE_A = FEATURES[:7]  # baseline with residual size
BASE_B = FEATURES[:6]  # baseline without residual size
CURV = FEATURES.index("curv_resid")
DESCRIPTIVE = (
    "curv_resid_traceless",
    "curv_resid_star",
    "curv_unreachable",
    "curv_left",
    "probe_curv",
    "resid_var_star",
)
GATE_FEATURE, GATE_TARGET, HEADROOM, SESOI = 0.5, 0.3, 0.01, 0.02


@dataclass
class Config:
    n_splits: int = 5  # ksplit's evaluation halves
    n_landmarks: int = 8000
    gamma_c: Tuple[float, ...] = (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0, 2.0, 4.0)
    lam_k: Tuple[int, ...] = tuple(range(-6, 5))
    n_cv_folds: int = 5
    n_pairs: int = 2000
    min_target: int = 200
    n_boot: int = 1000
    n_perm: int = 200
    n_radius_bins: int = 8
    n_blocks: int = 32
    min_rows: int = 32
    contrast_ridge: float = 1.0
    seed: int = SEED


def directions() -> List[Tuple[int, int]]:
    """(e, j): features from P_e, readouts on P_(1-e)^j, target on P_(1-e)^(1-j)."""
    return [(e, j) for e in (0, 1) for j in (0, 1)]


def freeze_subsplit(part: np.ndarray, cfg: Config) -> np.ndarray:
    """(n,) 0/1: a seeded half split (a = 0, b = 1) of each part's points."""
    rng = np.random.default_rng(cfg.seed + OFFSETS["sub_split"])
    sub = np.zeros(part.size, dtype=np.int64)
    for p in (0, 1):
        idx = np.flatnonzero(part == p)
        sub[idx[rng.permutation(idx.size)[idx.size // 2 :]]] = 1
    return sub


def label_sets(part: np.ndarray, sub: np.ndarray, rows: np.ndarray, e: int, j: int) -> Dict[str, np.ndarray]:
    """The three disjoint row masks of direction (e, j): feature (P_e), readout (P_(1-e)^j), target (P_(1-e)^(1-j)),
    finite labels only."""
    return {
        "feature": rows & (part == e),
        "readout": rows & (part == 1 - e) & (sub == j),
        "target": rows & (part == 1 - e) & (sub == 1 - j),
    }


def quad_resid_var(X: np.ndarray, y: np.ndarray, anchor: int, Q: np.ndarray, idx: np.ndarray) -> float:
    """The residual variance (sum of squares over n - n_coef) of the local quadratic fit of y on the rows idx, in the
    chart u = Q^T (x - x_anchor)."""
    A = quad_design((X[idx] - X[anchor]) @ Q)
    coef, *_ = np.linalg.lstsq(A, y[idx], rcond=None)
    res = y[idx] - A @ coef
    return float(res @ res / max(idx.size - A.shape[1], 1))


def feature_pass(
    inp: Inputs,
    Q: np.ndarray,
    frozen: Dict[str, Any],
    panel: Dict[str, np.ndarray],
    knn10: np.ndarray,
    w: np.ndarray,
    b0: np.ndarray,
    cfg: Config,
    ws: np.ndarray,
    bs: np.ndarray,
    wc: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Per part e (2, b, ...): FEATURES, the traceless curvature and the alpha* probe's residual curvature (and, with
    wc (2, D), the descriptive w_curv parts), all from the anchor's panel neighbours in P_e and P_e's evaluation halves,
    the alpha = 100 probe w (2, D), b0 (2,) and the alpha* probe ws (2, D), bs (2,) fitted on P_e (the alpha* residual's
    local variance is a descriptive check, plan re-review F1). Curvatures are cross-fitted, clipped at 0 before the root; the count of clipped anchors is kept by the caller.
    An anchor whose label or any half fit is missing is NaN (valid = all finite)."""
    S = cfg.n_splits
    rows = np.isfinite(inp.y)
    part = frozen["part"]
    b = inp.anchor_idx.size
    P = cs.projectors(Q.shape[2])
    feats = np.full((2, b, len(FEATURES)), np.nan)
    desc = np.full((2, b, len(DESCRIPTIVE)), np.nan)
    raw = np.full((2, b, 2), np.nan)  # the unclipped full and traceless xf(r_w, r_w)
    dist10 = np.linalg.norm(inp.X - inp.X[knn10[:, -1]], axis=1)
    for e in (0, 1):
        res = inp.y - inp.X @ w[e] - b0[e]
        res_star = inp.y - inp.X @ ws[e] - bs[e]
        cols = [inp.y, inp.X @ w[e], inp.X @ ws[e]] + ([inp.X @ wc[e]] if wc is not None else [])
        T = np.stack(cols, axis=1)
        for a in range(b):
            if not rows[inp.anchor_idx[a]]:
                continue
            F = anchor_fits(
                inp.X, T, rows, int(inp.anchor_idx[a]), Q[a], frozen["halves"][e][:, a].reshape(2 * S, -1), cfg.min_rows
            ).reshape(S, 2, T.shape[1], -1)
            if not np.isfinite(F).all():
                continue
            C = [np.einsum("sim,mn,sjn->ij", F[:, 0], P[v], F[:, 1]) / (2 * S) for v in (0, 1)]
            C = [c + c.T for c in C]
            rw = [c[0, 0] - 2 * c[0, 1] + c[1, 1] for c in C]
            nb = panel["indices"][a]
            nb = nb[(part[nb] == e) & rows[nb]]
            noise = float(((F[:, 0, 0] - F[:, 1, 0]) ** 2).sum() / (2 * S))
            feats[e, a] = [
                np.var(inp.y[nb]),
                np.log(panel["distances"][a, -1]),
                nb.size,
                dist10[nb].mean(),
                quad_resid_var(inp.X, inp.y, int(inp.anchor_idx[a]), Q[a], nb),
                noise,
                np.var(res[nb]),
                np.sqrt(max(rw[0], 0.0)),
            ]
            raw[e, a] = rw
            c0 = C[0]
            d = [
                np.sqrt(max(rw[1], 0.0)),
                np.sqrt(max(c0[0, 0] - 2 * c0[0, 2] + c0[2, 2], 0.0)),
                np.nan,
                np.nan,
                np.sqrt(max(c0[1, 1], 0.0)),
                np.var(res_star[nb]),
            ]
            if wc is not None:
                d[2] = np.sqrt(max(c0[0, 0] - 2 * c0[0, 3] + c0[3, 3], 0.0))
                d[3] = np.sqrt(max(c0[3, 3] - 2 * c0[1, 3] + c0[1, 1], 0.0))
            desc[e, a] = d
    valid = np.isfinite(feats).all(axis=(0, 2))
    return {"feats": feats, "desc": desc, "raw": raw, "valid": valid}


def feature_gate(f: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """Gate 1: Spearman across the valid anchors of the primary curvature feature from P_0 against P_1, at least
    GATE_FEATURE; also the clipped and tied anchors per feature."""
    v = f["valid"]
    rho = cs._spearman(f["feats"][0, v, CURV], f["feats"][1, v, CURV])
    ties = {
        name: [int(v.sum() - np.unique(f["feats"][e, v, i]).size) for e in (0, 1)] for i, name in enumerate(FEATURES)
    }
    return {
        "rho_P0_P1": rho,
        "ok": bool(rho >= GATE_FEATURE),
        "n_valid": int(v.sum()),
        "clipped": {
            "curv_resid": [int((f["raw"][e, v, 0] <= 0).sum()) for e in (0, 1)],
            "curv_resid_traceless": [int((f["raw"][e, v, 1] <= 0).sum()) for e in (0, 1)],
        },
        "ties": ties,
        "reliability": {
            name: cs._spearman(f["feats"][0, v, i], f["feats"][1, v, i]) for i, name in enumerate(FEATURES)
        },
    }


def readouts(
    inp: Inputs, sets: Dict[str, np.ndarray], alpha_star: float, cfg: Config, seed_base: int
) -> Dict[str, Any]:
    """The readouts of one direction, fitted on the readout rows: Ridge(100), Ridge(alpha_star) and Ridge(alpha_star)
    plus RBF kernel ridge on its residual (the spec's rule change C1: the gain is measured against the best linear
    readout, not against the shrunken alpha = 100 probe). Returns predictions at every target row (NaN elsewhere) and
    the record (global R^2 on the target rows, the kernel's choice and timings)."""
    from curvyprobes.config.prereg_stats import ALPHA_RIDGE
    from curvyprobes.probes.kernel_ridge import fit_kernel_residual, predict_kernel
    from curvyprobes.probes.ridge import global_probe

    t0 = time.monotonic()
    R, T = sets["readout"], sets["target"]
    w, b0 = global_probe(inp.X[R], inp.y[R], ALPHA_RIDGE)
    ws, bs = global_probe(inp.X[R], inp.y[R], alpha_star)
    res = inp.y[R] - inp.X[R] @ ws - bs
    seeds = {k: seed_base + OFFSETS[k] for k in ("landmarks", "cv_folds", "distance_pairs")}
    fit = fit_kernel_residual(
        inp.X[R], res, cfg.n_landmarks, cfg.gamma_c, cfg.lam_k, cfg.n_cv_folds, cfg.n_pairs, seeds
    )
    t_fit = time.monotonic() - t0
    pred = {k: np.full(inp.y.size, np.nan) for k in ("lin", "kr", "star")}
    star = inp.X[T] @ ws + bs
    pred["lin"][T] = inp.X[T] @ w + b0
    pred["star"][T] = star
    pred["kr"][T] = star + predict_kernel(fit, inp.X[T])
    yT = inp.y[T]
    r2 = {k: float(1.0 - np.mean((yT - pred[k][T]) ** 2) / np.var(yT)) for k in pred}
    rec = {
        **fit["record"],
        "r2_target": r2,
        "fit_s": round(t_fit, 1),
        "n_readout": int(R.sum()),
        "n_target": int(T.sum()),
    }
    return {"pred": pred, "record": rec}


def anchor_targets(
    y: np.ndarray,
    pred: Dict[str, np.ndarray],
    T: np.ndarray,
    nbrs: np.ndarray,
    V: np.ndarray,
    var_y: float,
    min_target: int,
) -> Dict[str, np.ndarray]:
    """Per anchor (b,), from its neighbours nbrs (b, k) in the target rows T: ΔMSE = MSE_alpha* - MSE_kr, the primary
    ΔR² = ΔMSE / V (V the anchor's local label variance from the feature part), ΔR² over the global label variance,
    and the gain over the alpha = 100 probe (MSE_100 - MSE_kr) / V; NaN where fewer than min_target target points. Also
    the count."""
    b = nbrs.shape[0]
    out = {k: np.full(b, np.nan) for k in ("dmse", "dr2", "dr2_global", "dr2_100", "n")}
    for a in range(b):
        idx = nbrs[a][T[nbrs[a]]]
        out["n"][a] = idx.size
        if idx.size < min_target:
            continue
        m = {k: float(np.mean((y[idx] - pred[k][idx]) ** 2)) for k in pred}
        out["dmse"][a] = m["star"] - m["kr"]
        out["dr2"][a] = (m["star"] - m["kr"]) / V[a]
        out["dr2_global"][a] = (m["star"] - m["kr"]) / var_y
        out["dr2_100"][a] = (m["lin"] - m["kr"]) / V[a]
    return out


def target_gate(dr2: Dict[Tuple[int, int], np.ndarray]) -> Dict[str, Any]:
    """Gate 2: Spearman across anchors of ΔR² between the two directions with disjoint target sets in the same part
    ((e, 0) against (e, 1)), for e = 0 and 1, averaged; at least GATE_TARGET."""
    rhos = []
    for e in (0, 1):
        a, b = dr2[(e, 0)], dr2[(e, 1)]
        ok = np.isfinite(a) & np.isfinite(b)
        rhos.append(cs._spearman(a[ok], b[ok]))
    return {"rho_by_feature_part": rhos, "rho": float(np.mean(rhos)), "ok": bool(np.mean(rhos) >= GATE_TARGET)}


MODELS = {"A_base": list(range(7)), "A_full": list(range(8)), "B_base": list(range(6)), "B_full": list(range(6)) + [7]}


def ranked_features(feats: np.ndarray, valid_d: Dict[Tuple[int, int], np.ndarray]) -> Dict[Tuple[int, int], np.ndarray]:
    """Per direction (b, 8): the feature part's features rank-transformed over the direction's valid anchors."""
    out = {}
    for (e, j), v in valid_d.items():
        r = np.full(feats[e].shape, np.nan)
        r[v] = cs._rank(feats[e][v])
        out[(e, j)] = r
    return out


def contrast_scores(
    ranked: Dict[Tuple[int, int], np.ndarray],
    target: Dict[Tuple[int, int], np.ndarray],
    valid_d: Dict[Tuple[int, int], np.ndarray],
    blocks: np.ndarray,
    halvings: np.ndarray,
    weights: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """(n_scorings, 4) held-out Spearman of each model in MODELS: fitted on one block half of a direction's valid
    anchors and scored on the other, over every halving, direction and half (anchors repeated by their weights)."""
    rows = []
    for hv in range(halvings.shape[0]):
        side = halvings[hv][blocks]
        for d in directions():
            v = valid_d[d]
            for half in (0, 1):
                tr = np.repeat(np.flatnonzero(v & (side == half)), weights[v & (side == half)].astype(np.int64))
                te = np.repeat(np.flatnonzero(v & (side != half)), weights[v & (side != half)].astype(np.int64))
                rows.append(
                    [
                        cs.rank_ridge_score(
                            ranked[d][tr][:, m], target[d][tr], ranked[d][te][:, m], target[d][te], alpha
                        )
                        for m in MODELS.values()
                    ]
                )
    return np.array(rows)


def deltas(scores: np.ndarray) -> Tuple[float, float]:
    """Δρ_A, Δρ_B: the mean over the scorings of (A_full - A_base) and (B_full - B_base)."""
    return float((scores[:, 1] - scores[:, 0]).mean()), float((scores[:, 3] - scores[:, 2]).mean())


def radius_bins(log_radius: np.ndarray, valid: np.ndarray, n_bins: int) -> np.ndarray:
    """(b,) quantile bins of the patch radius over the valid anchors."""
    edges = np.quantile(log_radius[valid], np.linspace(0, 1, n_bins + 1)[1:-1])
    return np.searchsorted(edges, log_radius)


def permute_within_bins(x: np.ndarray, bins: np.ndarray, valid: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """x with its valid anchors' values permuted within each bin (invalid anchors untouched)."""
    out = x.copy()
    for k in np.unique(bins[valid]):
        idx = np.flatnonzero(valid & (bins == k))
        out[idx] = x[idx[rng.permutation(idx.size)]]
    return out


def associations(
    feats: np.ndarray,
    desc: np.ndarray,
    target: Dict[Tuple[int, int], np.ndarray],
    valid_d: Dict[Tuple[int, int], np.ndarray],
    blocks: np.ndarray,
    Wb: np.ndarray,
) -> Dict[str, Any]:
    """Raw and partial (given the other baseline-A features; the curvature and the descriptive ones given all of
    baseline A) Spearman of each feature with ΔR², averaged over the directions, with block-bootstrap intervals."""
    from curvyprobes.stats import partial_spearman

    names = list(FEATURES) + list(DESCRIPTIVE)

    def stats(weights: np.ndarray) -> np.ndarray:
        out = np.zeros((len(names), 2))
        for d in directions():
            e = d[0]
            v = valid_d[d]
            idx = np.repeat(np.flatnonzero(v), weights[v].astype(np.int64))
            F = np.concatenate([feats[e], desc[e]], axis=1)[idx]
            t = target[d][idx]
            for i in range(len(names)):
                x = F[:, i]
                ctrl_cols = [c for c in range(7) if c != i]
                ok = np.isfinite(x)
                out[i, 0] += cs._spearman(x[ok], t[ok]) / 4
                try:
                    out[i, 1] += partial_spearman(x[ok], t[ok], F[ok][:, ctrl_cols]) / 4
                except ValueError:  # controls that explain x or y fully: the partial is undefined in this draw
                    out[i, 1] = np.nan
        return out

    point = stats(np.ones(blocks.size))
    boot = np.stack([stats(wb[blocks]) for wb in Wb])
    lo, hi = np.nanpercentile(boot, [LOWER_Q, UPPER_Q], axis=0)
    return {
        n: {
            "raw": float(point[i, 0]),
            "raw_interval": [float(lo[i, 0]), float(hi[i, 0])],
            "partial": float(point[i, 1]),
            "partial_interval": [float(lo[i, 1]), float(hi[i, 1])],
            "partial_undefined_draws": int(np.isnan(boot[:, i, 1]).sum()),
        }
        for i, n in enumerate(names)
    }


def reading(gates: Dict[str, Any], dA: float, lo: float, hi: float) -> str:
    """The spec's reading for one label (contrast A, primary target)."""
    failed = [g["cause"] for g in gates.values() if not g["ok"]]
    if failed:
        return "not interpretable: " + "; ".join(failed)
    if lo > 0:
        return (
            "the residual's curvature adds held-out diagnostic value for where a nonlinear readout gains, beyond "
            "residual size, label noise, variance and density"
        )
    if hi < SESOI:
        return "no added value beyond residual size"
    return f"inconclusive (Δρ_A {dA:+.3f}, interval {lo:+.3f} to {hi:+.3f})"


GATE_CAUSES = {
    "feature": "the residual curvature is not reliably measured per anchor",
    "target": "the gain is not reliably measured",
    "headroom": "no nonlinear headroom",
}


def run(
    inp: Inputs,
    cfg: Config,
    label: str,
    panel: Dict[str, np.ndarray],
    frozen: Dict[str, Any],
    sub: np.ndarray,
    alpha_star: float,
    partial: Optional[Callable[[str, Dict[str, Any]], None]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """The nonlinear-gain analysis for one label: the record and the arrays. ``partial(stage, record)`` is called
    after the pre-pass ("prepass") and after each direction ("direction"). If the feature gate fails the run stops
    after the pre-pass, before any kernel ridge, and returns that record."""
    from curvyprobes.stats import block_weights

    t0 = time.monotonic()
    timings: Dict[str, float] = {}

    def lap(name: str) -> None:
        timings[name] = round(time.monotonic() - t0 - sum(timings.values()), 1)
        print(f"[nlgain] {label} {name} done at {time.monotonic() - t0:.0f}s", flush=True)

    blocks, halvings, part = frozen["blocks"], frozen["halvings"], frozen["part"]
    n_found = int(np.unique(blocks).size)
    if n_found != cfg.n_blocks:
        raise SystemExit(
            f"overlap_blocks found {n_found} blocks, not {cfg.n_blocks}: the bootstrap would be degenerate"
        )
    Q = np.linalg.qr(np.asarray(inp.J, dtype=np.float64))[0]
    rows = np.isfinite(inp.y)
    W, b0 = cs.fit_probes(inp, part, alpha_star)
    f = feature_pass(inp, Q, frozen, panel, panel["knn"], W[:, 0], b0[:, 0], cfg, W[:, 1], b0[:, 1])
    g1 = feature_gate(f)
    lap("pre-pass")
    head: Dict[str, Any] = {
        "experiment": "nonlinear-gain",
        "label": label,
        "n_rows_finite": int(rows.sum()),
        "n_anchors_finite": int(rows[inp.anchor_idx].sum()),
        "n_anchors_valid": int(f["valid"].sum()),
        "n_blocks_found": n_found,
        "y_sha256": sha256_bytes(inp.y),
        "alpha_star": alpha_star,
        "feature_gate": g1,
        "seed_offsets": OFFSETS,
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(cfg).items()},
        "provenance": inp.provenance,
    }
    arrays: Dict[str, Any] = {"anchor_idx": inp.anchor_idx, "valid": f["valid"], "feats": f["feats"], "raw": f["raw"]}
    if partial is not None:
        partial("prepass", {**head, "timings_s": timings})
    if not g1["ok"]:
        head.update(
            {
                "stopped_after_prepass": True,
                "reading": "not interpretable: " + GATE_CAUSES["feature"],
                "timings_s": timings,
                "wall_s": time.monotonic() - t0,
            }
        )
        return head, arrays
    ccfg = cs.Config(n_blocks=cfg.n_blocks, n_splits=cfg.n_splits, min_rows=cfg.min_rows)
    valid = f["valid"]
    h = [cs.label_fits(inp.X, inp.y, rows, inp.anchor_idx, Q, frozen["halves"][p], ccfg) for p in (0, 1)]
    wc = []
    for p in (0, 1):
        z = cs.part_sums(inp.X, rows, inp.anchor_idx, Q, frozen["halves"][p], valid, blocks, h[p], ccfg)
        wc.append(cs.full_fit(z["G"][0], z["r"][0][None], z["s"][0][None], ccfg, 1 + p)["v"][0])
        del z
    desc = feature_pass(
        inp, Q, frozen, panel, panel["knn"], W[:, 0], b0[:, 0], cfg, W[:, 1], b0[:, 1], wc=np.stack(wc)
    )["desc"]
    arrays["desc"] = desc
    lap("descriptive w_curv parts")
    var_y = float(np.var(inp.y[rows]))
    tg: Dict[str, Dict[Tuple[int, int], np.ndarray]] = {}
    dirs: Dict[str, Any] = {}
    for di, (e, j) in enumerate(directions()):
        sets = label_sets(part, sub, rows, e, j)
        ro = readouts(inp, sets, alpha_star, cfg, cfg.seed + 100 * (di + 1))
        V = f["feats"][e, :, FEATURES.index("local_label_var")]
        for name, nbrs in (("panel", panel["indices"]), ("ring", frozen["rings"])):
            t = anchor_targets(inp.y, ro["pred"], sets["target"], nbrs, V, var_y, cfg.min_target)
            for k, x in t.items():
                tg.setdefault(f"{name}_{k}", {})[(e, j)] = x
                arrays[f"{name}_{k}_e{e}{'ab'[j]}"] = x
        dirs[f"e{e}{'ab'[j]}"] = {
            **ro["record"],
            "n_dropped_anchors": int((valid & ~np.isfinite(tg["panel_dr2"][(e, j)])).sum()),
            "median_patch_radius": float(np.median(panel["distances"][valid, -1])),
        }
        lap(f"direction e{e}{'ab'[j]}")
        if partial is not None:
            partial("direction", {**head, "directions": dirs, "timings_s": timings})
    g2 = target_gate(tg["panel_dr2"])
    head_ok = all(d["r2_target"]["kr"] - d["r2_target"]["star"] >= HEADROOM for d in dirs.values())
    gates = {
        "feature": {**g1, "cause": GATE_CAUSES["feature"]},
        "target": {**g2, "cause": GATE_CAUSES["target"]},
        "headroom": {
            "ok": head_ok,
            "gain_by_direction": {k: d["r2_target"]["kr"] - d["r2_target"]["star"] for k, d in dirs.items()},
            "gain_over_alpha100_by_direction": {
                k: d["r2_target"]["kr"] - d["r2_target"]["lin"] for k, d in dirs.items()
            },
            "cause": GATE_CAUSES["headroom"],
        },
    }
    valid_d = {d: valid & np.isfinite(tg["panel_dr2"][d]) for d in directions()}
    ranked = ranked_features(f["feats"], valid_d)
    ones = np.ones(valid.size)
    scores = contrast_scores(ranked, tg["panel_dr2"], valid_d, blocks, halvings, ones, cfg.contrast_ridge)
    dA, dB = deltas(scores)
    Wb = block_weights(np.arange(cfg.n_blocks), cfg.n_boot, cfg.seed + OFFSETS["bootstrap"])
    boot = np.array(
        [
            deltas(contrast_scores(ranked, tg["panel_dr2"], valid_d, blocks, halvings, wb[blocks], cfg.contrast_ridge))
            for wb in Wb
        ]
    )
    loA, hiA = np.percentile(boot[:, 0], [LOWER_Q, UPPER_Q])
    loB, hiB = np.percentile(boot[:, 1], [LOWER_Q, UPPER_Q])
    lap("contrasts and bootstrap")
    rng = np.random.default_rng(cfg.seed + OFFSETS["permutations"])
    bins = radius_bins(f["feats"][0, :, FEATURES.index("log_patch_radius")], valid, cfg.n_radius_bins)
    perm = []
    for _ in range(cfg.n_perm):
        fp = f["feats"].copy()
        for e in (0, 1):
            fp[e, :, CURV] = permute_within_bins(fp[e, :, CURV], bins, valid, rng)
        perm.append(
            deltas(
                contrast_scores(
                    ranked_features(fp, valid_d), tg["panel_dr2"], valid_d, blocks, halvings, ones, cfg.contrast_ridge
                )
            )[0]
        )
    side: Dict[str, float] = {}
    for name in ("panel_dmse", "panel_dr2_global", "panel_dr2_100", "ring_dr2"):
        vd = {d: valid & np.isfinite(tg[name][d]) for d in directions()}
        side[name] = deltas(
            contrast_scores(ranked_features(f["feats"], vd), tg[name], vd, blocks, halvings, ones, cfg.contrast_ridge)
        )[0]
    for name, col in (("traceless_feature", 0), ("alpha_star_feature", 1)):
        ft = f["feats"].copy()
        ft[:, :, CURV] = desc[:, :, col]
        side[name] = deltas(
            contrast_scores(
                ranked_features(ft, valid_d), tg["panel_dr2"], valid_d, blocks, halvings, ones, cfg.contrast_ridge
            )
        )[0]
    rv, rvs = FEATURES.index("resid_var"), DESCRIPTIVE.index("resid_var_star")
    fs = f["feats"].copy()
    fs[:, :, rv] = desc[:, :, rvs]
    star_check = {
        "spearman_resid_var_alpha100_vs_alpha_star": [
            cs._spearman(f["feats"][e, valid, rv], desc[e, valid, rvs]) for e in (0, 1)
        ],
        "delta_rho_A_alpha_star_resid_var_in_baseline": deltas(
            contrast_scores(
                ranked_features(fs, valid_d), tg["panel_dr2"], valid_d, blocks, halvings, ones, cfg.contrast_ridge
            )
        )[0],
    }  # plan re-review F1: descriptive, not a reading
    assoc = associations(f["feats"], desc, tg["panel_dr2"], valid_d, blocks, Wb)
    lap("null, sensitivity and associations")
    row = {
        **head,
        "directions": dirs,
        "gates": gates,
        "contrast_A": {"delta_rho": dA, "interval": [float(loA), float(hiA)]},
        "contrast_B": {"delta_rho": dB, "interval": [float(loB), float(hiB)]},
        "model_rho_mean": dict(zip(MODELS, scores.mean(axis=0).tolist())),
        "permutation_delta_rho_A": [float(v) for v in np.percentile(perm, [LOWER_Q, 50, UPPER_Q])],
        "sensitivity_delta_rho_A": side,
        "alpha_star_residual_check": star_check,
        "associations": assoc,
        "reading": reading(gates, dA, float(loA), float(hiA)),
        "timings_s": timings,
        "wall_s": time.monotonic() - t0,
    }
    arrays.update({"boot_delta_rho": boot, "perm_delta_rho_A": np.array(perm), "scores": scores})
    return row, arrays


KSPLIT = "/path/to/data/EffDim/curvyprobes-ksplit/out/frozen_split.npz"
KSPLIT_SHA = "9b2d4df2018c59439e6d6328ce1f9884eca26762d8ccaa2909020fd817180236"  # ksplit's frozen split


def load_ksplit_split(
    path: Path, inp: Inputs, panel_sha: str, want_sha: str = KSPLIT_SHA
) -> Tuple[Dict[str, Any], str]:
    """ksplit's frozen split, read only: refused unless its sha, anchors, X and Test 1 panel are the expected ones."""
    from curvyprobes.storage.records import sha256_file

    got = sha256_file(str(path))
    if got != want_sha:
        raise SystemExit(f"sha256 {got} != expected {want_sha}: {path}")
    z = np.load(path)
    frozen = {k: z[k] for k in z.files}
    if not np.array_equal(frozen["anchor_idx"], inp.anchor_idx) or str(frozen["x_sha256"]) != sha256_bytes(inp.X):
        raise SystemExit(f"{path}: ksplit's split belongs to other anchors or another X")
    if str(frozen["panel_sha256"]) != panel_sha:
        raise SystemExit(f"{path}: ksplit's split was frozen from another Test 1 panel")
    return frozen, got


def load_or_freeze_subsplit(
    path: Path, inp: Inputs, frozen: Dict[str, Any], ksplit_sha: str, cfg: Config
) -> Tuple[np.ndarray, str]:
    """The a/b sub-split of each part: written once through a temporary file, then only read, after checking that it
    belongs to these anchors, this X and ksplit's split."""
    from curvyprobes.storage.records import sha256_file

    if not path.exists():
        f: Dict[str, Any] = {
            "sub": freeze_subsplit(frozen["part"], cfg),
            "anchor_idx": np.asarray(inp.anchor_idx),
            "x_sha256": np.array(sha256_bytes(inp.X)),
            "ksplit_sha256": np.array(ksplit_sha),
        }
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez(tmp, **f)
        os.replace(tmp, path)
    z = np.load(path)
    if not np.array_equal(z["anchor_idx"], inp.anchor_idx):
        raise SystemExit(f"{path}: frozen for other anchors")
    if str(z["x_sha256"]) != sha256_bytes(inp.X):
        raise SystemExit(f"{path}: frozen for another X")
    if str(z["ksplit_sha256"]) != ksplit_sha:
        raise SystemExit(f"{path}: frozen from another ksplit split")
    return np.asarray(z["sub"]), sha256_file(str(path))


def main(argv: Optional[Sequence[str]] = None, prog: Optional[str] = None) -> None:
    from curvyprobes.experiments.curvature_capacity import (
        COLUMN,
        GEOMETRY,
        LABEL_TABLE,
        LABELS,
        PARQUET,
        SPECTRA,
        load_inputs,
    )

    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--label", required=True, choices=LABELS)
    p.add_argument("--out", required=True, help="output directory (records, arrays, the frozen a/b sub-split)")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--panel", default=cs.PANEL, help="Test 1's frozen panel (read only)")
    p.add_argument("--ksplit", default=KSPLIT, help="ksplit's frozen split (read only)")
    p.add_argument("--parquet-path", default=PARQUET)
    p.add_argument("--embedding-column", default=COLUMN)
    p.add_argument("--label-table", default=LABEL_TABLE)
    p.add_argument("--geometry", default=GEOMETRY)
    p.add_argument("--spectra", default=str(SPECTRA))
    if prog is not None:
        p.prog = prog
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = Config()
    inp = load_inputs(a)
    panel, panel_sha = cs.load_test1_panel(Path(a.panel), inp)
    frozen, ks_sha = load_ksplit_split(Path(a.ksplit), inp, panel_sha)
    sub, sub_sha = load_or_freeze_subsplit(out / "frozen_subsplit.npz", inp, frozen, ks_sha, cfg)
    inp.provenance.update(
        {"panel_sha256": panel_sha, "ksplit_split_sha256": ks_sha, "subsplit_sha256": sub_sha, "threads": a.threads}
    )

    def partial(stage: str, rec: Dict[str, Any]) -> None:
        name = "prepass" if stage == "prepass" else "partial"
        (out / f"nlgain_{a.label}_{name}.json").write_text(json.dumps(rec, indent=1) + "\n")

    row, arrays = run(inp, cfg, a.label, panel, frozen, sub, cs.ALPHA_STAR[a.label], partial)
    (out / f"nlgain_{a.label}.json").write_text(json.dumps(row, indent=1) + "\n")
    with open(out / "nlgain.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")
    np.savez_compressed(out / f"nlgain_{a.label}_arrays.npz", **arrays)
    g = row["feature_gate"]
    print(f"{a.label} feature gate: rho {g['rho_P0_P1']:.3f} ok {g['ok']}", flush=True)
    if "contrast_A" in row:
        cA, cB = row["contrast_A"], row["contrast_B"]
        print(
            f"{a.label}: target gate {row['gates']['target']['rho']:.3f}, headroom {row['gates']['headroom']['ok']}; "
            f"Δρ_A {cA['delta_rho']:+.3f} [{cA['interval'][0]:+.3f}, {cA['interval'][1]:+.3f}], "
            f"Δρ_B {cB['delta_rho']:+.3f}",
            flush=True,
        )
    print(f"{a.label}: {row['reading']} ({row['wall_s']:.0f}s)", flush=True)
    print("NLGAIN_DONE", flush=True)
