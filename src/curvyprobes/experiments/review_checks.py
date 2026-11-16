"""Review checks for the camera-ready, ViT-B (parts 2 to 5): does removing the probe's inherited bending beat keeping
it where the label's curvature does not line up with it, measured on independent rows?

At each anchor the patch is split into hess-denoise's two halves. On half A we fit the label's chart quadratic,
remove its noise floor (HC2) and measure how well it lines up with the bending the probe inherits from the decoder's
sheet; on half B we score keep (t = 1) against remove (t = 0) with each row scored by the fold fit that never saw it.
The same sums are kept for the label's linear twin and, for the Gamma checks, for the label permuted within the patch;
a random in-sphere bend gives the selection a null. The run also stores part 3's neighbourhood types and part 4's
shrinkage numbers. Every statistic is computed afterwards from the stored sums (review_checks_summary.py).

The run is gated: it stops before writing any per-anchor sum unless the paper's out-of-fold R^2, the committed
geom-control intervention sums and hess-denoise's Gamma reproduce (PREREGISTRATION.md section 4).
Numpy, scipy and scikit-learn only: no torch import, which stalls on a cold pod venv.
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import scipy
import sklearn
from threadpoolctl import threadpool_limits

from curvyprobes.config import prereg_stats
from curvyprobes.data.embeddings import read_unit_rows
from curvyprobes.data.sampling import anchor_indices
from curvyprobes.experiments import review_checks_fit as rf
from curvyprobes.experiments.normal_scaling_controls import fold_fits
from curvyprobes.experiments.planted_labels import boot_weights
from curvyprobes.experiments.real_r1_inputs import load_labels
from curvyprobes.experiments.ridge_shrinkage import shrinkage_row
from curvyprobes.geometry.local_fit import local_pca_frames
from curvyprobes.probes.alpha_star import oof_fold_alphas
from curvyprobes.probes.panels import knn_panel
from curvyprobes.probes.ridge import global_probe, oof_predictions_finite
from curvyprobes.storage.paths import experiment_root
from curvyprobes.storage.records import append, git_rev_parse, read_rows, sha256_file, utc_now


EXPERIMENT = "review-checks"
LABELS = ("mag_r", "photo_z", "smooth_fraction", "stellar_mass")
NEIGHBOURHOOD = ("mag_r", "photo_z", "smooth_fraction")  # the catalogue labels that name a neighbourhood's type
TARGETS = ("label", "twin", "perm")
GATE_R2 = 1e-6  # out-of-fold R^2 against the alpha-select record
GATE_REL = 1e-8  # intervention sums against the geom-control arrays, relative
GATE_SHARE = 0.002  # Gamma > 0 share against hess-denoise


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--embeddings", required=True, help="an .npz holding X, or a parquet read with --embedding-column")
    p.add_argument("--embedding-column", default=None)
    p.add_argument("--geometry", required=True, help="stored geometry at the committed anchors: J, Hess, image")
    labels = p.add_mutually_exclusive_group(required=True)
    labels.add_argument("--label-table", default=None, help="the label parquet (read once, after the inputs check)")
    labels.add_argument("--synthetic", type=int, default=None, help="label-free smoke run: synthetic labels, seed")
    p.add_argument("--anchors", default=None, help="positions in the anchor draw, START:STOP (default all 512)")
    p.add_argument("--out", required=True)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--commit", default=None, help="the code's commit, for a tree deployed without its git directory")
    results = experiment_root() / "results"
    p.add_argument("--alpha-table", default=str(results / "alpha-star" / "records" / "12_alpha_select_vit_base.jsonl"))
    p.add_argument("--geom-control", default=str(results / "geom-control" / "records"))
    p.add_argument("--hess-denoise", default=str(results / "hess-denoise" / "records"))
    return p


def _log(message: str) -> None:
    print(f"[{EXPERIMENT} {utc_now()}] {message}", flush=True)


def synthetic_labels(X: np.ndarray, seed: int) -> Dict[str, np.ndarray]:
    """Label-free stand-ins for the smoke run: a linear part, a squared linear part and noise; the two labels that
    have missing values in the catalogue lose 7% of rows."""
    rng = np.random.default_rng(seed)
    out = {}
    for i, name in enumerate(LABELS):
        a, b = rng.standard_normal((2, X.shape[1])) / np.sqrt(X.shape[1])
        y = 20.0 * (X @ a) + 40.0 * (X @ b) ** 2 + 0.3 * rng.standard_normal(X.shape[0])
        if i in (1, 3):
            y[rng.random(X.shape[0]) < 0.07] = np.nan
        out[name] = y
    return out


def alpha_rows(path: str) -> Dict[str, Dict[str, Any]]:
    return {r["label"]: r for r in read_rows(Path(path)) if r.get("row") == "result"}


def probes_for(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[rf.Probe, np.ndarray]:
    """The full fit and the five fold fits (``normal_scaling_controls.fold_fits``) at one penalty, and the fold that
    excluded each row (-1 where y is not finite)."""
    w, b = global_probe(X, y, alpha)
    W, bf, fold = fold_fits(X, y, alpha, prereg_stats.N_OOF_FOLDS, prereg_stats.OOF_FOLD_SEED)
    return rf.Probe(w=w, b=b, W=W, bf=bf), fold


def linear_twin(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float, seed: Sequence[int]) -> np.ndarray:
    """The label's tuned full fit plus its residuals over the finite rows in a random order."""
    fin = np.isfinite(y)
    fit = X[fin] @ w + b
    twin = np.full(y.shape, np.nan)
    twin[fin] = fit + (y[fin] - fit)[np.random.default_rng(list(seed)).permutation(int(fin.sum()))]
    return twin


def part4(
    X: np.ndarray, y: np.ndarray, row: Dict[str, Any], frames: Dict[str, np.ndarray]
) -> tuple[Dict[str, Any], np.ndarray]:
    """Part 4 and gate check 1: the paper's out-of-fold predictions and R^2, the full fits at alpha = 100 and at the
    median fold penalty, and the shrinkage numbers. Returns the row and the two weights (2, D)."""
    oof_fixed = oof_predictions_finite(
        X, y, prereg_stats.ALPHA_RIDGE, prereg_stats.N_OOF_FOLDS, prereg_stats.OOF_FOLD_SEED
    )
    oof_tuned = oof_fold_alphas(X, y, row["fold_alphas"])
    fin = np.isfinite(y)

    def r2(p: np.ndarray) -> float:
        return float(1.0 - ((y[fin] - p[fin]) ** 2).sum() / ((y[fin] - y[fin].mean()) ** 2).sum())

    alpha_med = float(np.median(row["fold_alphas"]))
    w_fixed, _ = global_probe(X, y, prereg_stats.ALPHA_RIDGE)
    w_tuned, _ = global_probe(X, y, alpha_med)
    out = {
        "oof_r2_fixed": r2(oof_fixed),
        "oof_r2_tuned": r2(oof_tuned),
        "record_oof_r2_fixed": float(row["oof_r2_at_100"]),
        "record_oof_r2_tuned": float(row["oof_r2"]),
        "alpha_median_fold": alpha_med,
        **shrinkage_row(X, y, oof_fixed, oof_tuned, w_fixed, w_tuned, frames),
    }
    return out, np.stack([w_fixed, w_tuned])


def reference_gaps(
    sums: Dict[str, np.ndarray], positions: np.ndarray, gc_dir: str, hd_dir: str, full_run: bool
) -> Dict[str, Any]:
    """Gate checks 2 and 3: the full-patch intervention sums against the committed geom-control arrays (relative, at
    every anchor) and the Gamma > 0 share against hess-denoise (a full run only)."""
    gaps: Dict[str, Any] = {"S_model": [], "oof_S_model": [], "gamma_share": []}
    for p, pen in enumerate(("alpha100", "alphastar")):
        z = np.load(Path(gc_dir) / f"09_physics_normal_scaling_controls_{pen}_vit_base_d16.npz")
        hd = {
            r["label"]: r["floor"]["gamma_positive_share"]
            for r in read_rows(Path(hd_dir) / f"09_physics_probe_facing_split_denoise_{pen}_vit_base.jsonl")
            if r.get("row") == "denoise"
        }
        for li, name in enumerate(LABELS):
            for key, ref in (("S_model", "S_model"), ("oof_S_model", "ctl:oof:S_model")):
                ours = (sums["eq_in"], sums["qq"]) if key == "S_model" else (sums["eq_oof"], sums["qq_oof"])
                for mine, theirs in zip(ours, (z[f"{name}:{ref}:eq"], z[f"{name}:{ref}:qq"])):
                    a, b = mine[li, p, 0, 0], theirs[positions]
                    m = np.isfinite(b)
                    gaps[key].append(float(np.max(np.abs(a[m] - b[m]) / np.maximum(np.abs(b[m]), 1e-12))))
            if full_run:
                g = 2.0 * sums["HK"][li, p, 0, 0] - sums["KK"][li, p, 0, 0]
                m = np.isfinite(g)
                gaps["gamma_share"].append(abs(float((g[m] > 0).mean()) - hd[name]))
    return {k: float(np.max(v)) if v else None for k, v in gaps.items()}  # np.max keeps a NaN, so the gate fails on it


def _run(args: argparse.Namespace) -> Path:
    out = Path(args.out)
    record, arrays_path = out / "review_checks_vit_base_d16.jsonl", out / "review_checks_vit_base_d16.npz"
    for path in (record, arrays_path):
        if path.exists():
            raise SystemExit(f"refusing to write over an existing record: {path}")
    repo = experiment_root().parent
    prereg = experiment_root() / "results" / EXPERIMENT / "PREREGISTRATION.md"
    cfg = rf.ChecksConfig()
    t0 = time.monotonic()

    X = (
        np.asarray(np.load(args.embeddings)["X"], dtype=np.float64)
        if args.embeddings.endswith(".npz")
        else read_unit_rows(args.embeddings, args.embedding_column)
    )
    draw = anchor_indices(
        X.shape[0],
        prereg_stats.SPLIT_SEED,
        prereg_stats.HOLDOUT_FRACTION,
        prereg_stats.N_ANCHORS,
        prereg_stats.ANCHOR_DRAW_SEED,
    )["anchor_idx"]
    geo = np.load(args.geometry)
    if not np.array_equal(geo["anchor_idx"], draw):
        raise SystemExit("gate check 4 failed: the stored geometry's anchors differ from the committed draw")
    if args.anchors is None:
        positions = np.arange(len(draw))
    else:
        start, stop = (int(v) for v in args.anchors.split(":"))
        positions = np.arange(len(draw))[start:stop]
    full_run = positions.size == len(draw)
    neigh_all = knn_panel(X, draw, prereg_stats.K_NEIGHBOURS)["indices"]
    in_A = rf.patch_halves(len(draw), neigh_all.shape[1], cfg.xfit_seed)[positions]
    neigh = neigh_all[positions]
    boot = boot_weights(neigh_all, cfg.n_blocks, cfg.n_boot, cfg.boot_seed)
    _log(f"{X.shape[0]} rows, {positions.size} anchors, patches of {neigh.shape[1]}")

    J, Hess, image = (np.asarray(geo[k][positions], dtype=np.float64) for k in ("J", "Hess", "image"))
    Q_dec = np.linalg.qr(J)[0]  # the frame of local_fit._ii_on
    Q_pca = local_pca_frames(X, neigh, Q_dec.shape[2])
    _log("frames ready")

    table = alpha_rows(args.alpha_table)
    labels = synthetic_labels(X, args.synthetic) if args.synthetic is not None else None
    env: Dict[str, Any] = {
        "experiment": EXPERIMENT,
        "row": "environment",
        "encoder": "vit_base",
        "d": int(Q_dec.shape[2]),
        "timestamp": utc_now(),
        "repo_head": args.commit or git_rev_parse(repo),
        "preregistration_sha256": sha256_file(prereg) if prereg.exists() else None,
        "embeddings": str(args.embeddings),
        "embeddings_sha256": sha256_file(args.embeddings),
        "geometry": str(args.geometry),
        "geometry_sha256": sha256_file(args.geometry),
        "alpha_table_sha256": sha256_file(args.alpha_table),
        "label_table_sha256": sha256_file(args.label_table) if args.label_table else None,
        "synthetic": args.synthetic,
        "n": int(X.shape[0]),
        "positions": args.anchors or "all",
        "constants": {k: getattr(cfg, k) for k in cfg.__slots__},
        "threads": args.threads,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "python": sys.version.split()[0],
    }
    append(env, record)
    if labels is None:
        labels = load_labels(args.label_table, LABELS, X)
        _log("label table read")

    alphas = {name: (prereg_stats.ALPHA_RIDGE, float(table[name]["alpha_star"])) for name in LABELS}
    probes: Dict[str, List[tuple[rf.Probe, rf.Probe]]] = {}
    twins: Dict[str, np.ndarray] = {}
    folds: Dict[str, np.ndarray] = {}
    p4: Dict[str, Any] = {}
    weights = np.zeros((len(LABELS), 2, X.shape[1]))
    for li, name in enumerate(LABELS):
        y = labels[name]
        p4[name], weights[li] = part4(X, y, table[name], {"pca": Q_pca, "decoder": Q_dec})
        real = [probes_for(X, y, a) for a in alphas[name]]
        twins[name] = linear_twin(X, y, real[1][0].w, real[1][0].b, (cfg.twin_seed, li))
        twin = [probes_for(X, twins[name], a)[0] for a in alphas[name]]
        probes[name] = [(real[p][0], twin[p]) for p in range(2)]
        folds[name] = real[0][1]  # the twin has the label's finite rows, so the same folds
        _log(f"{name}: probes fitted; out-of-fold R2 {p4[name]['oof_r2_fixed']:.5f} / {p4[name]['oof_r2_tuned']:.5f}")

    strengths = np.zeros((positions.size, Q_dec.shape[2] * (Q_dec.shape[2] + 1) // 2), dtype=np.float32)
    sums = {s: np.full((len(LABELS), 2, len(TARGETS), len(rf.ROWSETS), positions.size), np.nan) for s in rf.STATS}
    nbhd = np.full((len(NEIGHBOURHOOD), positions.size), np.nan)
    for i, pos in enumerate(positions):
        idx = neigh[i]
        Xn, x0 = X[idx], X[draw[pos]]
        frame = rf.anchor_frame(J[i], Hess[i], image[i])
        strengths[i] = frame["s"]
        kv = rf.random_direction(frame, np.random.default_rng([cfg.direction_seed, int(pos)]))
        for li, name in enumerate(LABELS):
            y = labels[name][idx]
            fin = np.isfinite(y)
            perm = y.copy()
            perm[fin] = y[fin][np.random.default_rng([cfg.perm_seed, int(pos), li]).permutation(int(fin.sum()))]
            T = np.column_stack([y, twins[name][idx], perm])
            got = rf.anchor_label(Xn, x0, frame, T, folds[name][idx], in_A[i], tuple(probes[name]), kv, cfg)
            for s, v in got.items():
                sums[s][li, :, :, :, i] = v
        for j, name in enumerate(NEIGHBOURHOOD):
            nbhd[j, i] = float(np.nanmean(labels[name][idx]))
        if i % 64 == 0:
            _log(f"anchor {i + 1}/{positions.size}")

    gates: Dict[str, Any] = {
        "oof_r2": max(
            max(abs(r["oof_r2_fixed"] - r["record_oof_r2_fixed"]), abs(r["oof_r2_tuned"] - r["record_oof_r2_tuned"]))
            for r in p4.values()
        )
    }
    if args.synthetic is None:
        gates.update(reference_gaps(sums, positions, args.geom_control, args.hess_denoise, full_run))
    tol = {"oof_r2": GATE_R2, "S_model": GATE_REL, "oof_S_model": GATE_REL, "gamma_share": GATE_SHARE}
    held = all(v is None or v <= tol[k] for k, v in gates.items()) if args.synthetic is None else True
    append({"experiment": EXPERIMENT, "row": "gate", "gaps": gates, "tolerances": tol, "held": held}, record)
    _log(f"gate {'held' if held else 'FAILED'}: {gates}")
    if not held:
        raise SystemExit("a gate check failed: no per-anchor sum was written")

    for name, row in p4.items():
        append({"experiment": EXPERIMENT, "row": "part4", "label": name, **row, "timestamp": utc_now()}, record)
    arrays: Dict[str, Any] = {
        "positions": positions,
        "anchor_idx": draw[positions],
        "boot_counts": (boot[:, positions] if full_run else boot[:, :0]).astype(np.uint16),
        "neighbourhood": nbhd,
        "weights": weights,
        "strengths": strengths,
        **sums,
    }
    np.savez_compressed(arrays_path, **arrays)
    append({"experiment": EXPERIMENT, "row": "done", "wall_s": time.monotonic() - t0, "timestamp": utc_now()}, record)
    _log(f"wrote {record} and {arrays_path}")
    return record


def main(argv: Optional[Sequence[str]] = None, prog: Optional[str] = None) -> None:
    args = build_parser().parse_args(argv)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=args.threads):
        _run(args)


if __name__ == "__main__":
    main()
