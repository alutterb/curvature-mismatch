"""Held-out additive curvature test (cp-curv-additive; design and bars in
curvature-experiment/results/curv-additive/PREREGISTRATION.md). `python -m curvyprobes curv-additive`.

readout(x) = b + x.w + gamma * q(x), q = (1/2) <w_S, II^S>(u, u) in an anchor's chart. Everything is fitted on four
folds and scored on the fifth: the ridge weight, the feature built from it, gamma and the patch intercept.

Per label, penalty setting, anchor and fold this command stores the centred cross-product (Gram) matrices of
[residual, features] over the patch's training rows and over its test rows (centred with the training means), which is
all any least-squares add-on needs; curv_additive_analyse.py turns them into gains, intervals and tables.

The pod run of 2026-11-11 used this code as a standalone script; it is brought in with its numbers unchanged (the
numerics are in curv_additive_fit.py). No GPU is used and torch is never imported.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from curvyprobes.config import prereg_stats
from curvyprobes.data.sampling import anchor_indices
from curvyprobes.experiments import curv_additive_fit as cf
from curvyprobes.experiments.normal_scaling_controls import in_sphere, pick_partners
from curvyprobes.probes.panels import knn_panel
from curvyprobes.stats import overlap_blocks, overlap_matrix
from curvyprobes.storage.records import sha256_file


def run_label(
    X: np.ndarray,
    y: np.ndarray,
    alphas: np.ndarray,
    a: np.ndarray,
    neigh: np.ndarray,
    geo: Dict[str, np.ndarray],
    xhat: np.ndarray,
    partner: np.ndarray,
    draws: List[Dict[str, np.ndarray]],
    eig: Any,
    n_folds: int,
    fold_seed: int,
    min_finite: int,
    ceilings: bool = True,
) -> Dict[str, Any]:
    """One label at one penalty setting: the per-anchor statistics stacked over anchors."""
    W, b, fold, n_train, _ = cf.fold_fits(X, y, list(alphas), n_folds, fold_seed, want_eig=False)
    B, F, p = len(a), n_folds, 1 + len(cf.FEATURES)
    st: Dict[str, Any] = {k: np.full((B, F, p, p), np.nan) for k in ("GT", "GS", "GTo", "GSo")}
    st.update(
        Go_all=np.full((B, p, p), np.nan),
        nT=np.full((B, F), np.nan),
        nS=np.full((B, F), np.nan),
        sstT=np.full((B, F), np.nan),
        sse_raw=np.full((B, F), np.nan),
        ceil=np.full((B, F, 6), np.nan),
        sst=np.full(B, np.nan),
        n=np.full(B, np.nan),
    )
    diags = []
    for i in range(B):
        idx = neigh[i]
        m = fold[idx] >= 0
        if m.sum() < max(min_finite, 5 * 40):
            continue
        j = partner[i]
        s = cf.anchor_stats(
            X[idx][m], y[idx][m], fold[idx][m], X[a[i]], W, b, alphas, n_train,
            geo["J"][i], geo["g"][i], geo["ginv"][i], geo["II"][i], xhat[i],
            in_sphere(geo["II"][j], xhat[j]), draws[i], eig, ceilings,
        )  # fmt: skip
        for k in cf.KEYS:
            st[k][i] = s[k]
        diags.append(s["diag"])
    st["oof_r2"] = cf.oof_r2(X, y, W, b, fold)
    st["w_norm"] = float(np.linalg.norm(W, axis=1).mean())
    st["diag"] = {
        k: (np.median([dd[k] for dd in diags], axis=0).tolist() if diags else None) for k in (diags[0] if diags else {})
    }
    return st


def load_inputs(args: argparse.Namespace) -> tuple[np.ndarray, Dict[str, np.ndarray]]:
    """X (n, D) unit rows and the real labels {name: y}. With --x-npz (local dry run) there are no real labels."""
    if args.x_npz:
        return np.asarray(np.load(args.x_npz)["X"], dtype=np.float64), {}
    import pandas as pd

    from curvyprobes.config.schema import data_config
    from curvyprobes.data.embeddings import physics_readers
    from curvyprobes.data.labels import load_physics

    data = data_config(
        args.labels, args.parquet_path, args.embedding_column, args.label_table, None, "galaxy", None, "local_call_time"
    )
    frame = pd.read_parquet(args.label_table)
    loaded = load_physics(
        args.labels, *physics_readers(data, frame), dict(data.labels.column_map), data.labels.sentinels,
        data.assumed_offset, prereg_stats.AE_IN_DIM, data.labels.revision,
    )  # fmt: skip
    return np.asarray(loaded["X"]), {k: np.asarray(v, dtype=np.float64) for k, v in loaded["labels"].items()}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--encoder", required=True)
    p.add_argument("--geometry-npz", required=True)
    p.add_argument("--parquet-path")
    p.add_argument("--embedding-column")
    p.add_argument("--label-table")
    p.add_argument("--x-npz", help="local dry run: embeddings from an npz with key X; synthetic labels only")
    p.add_argument("--labels", default="mag_r,photo_z,smooth_fraction,stellar_mass")
    p.add_argument("--alpha-table", help="committed 12_alpha_select record (fold alphas of the real labels)")
    p.add_argument("--synthetic", type=int, default=2, help="number of linear synthetic labels")
    p.add_argument("--synthetic-rho", type=float, default=0.70)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=20261111)
    p.add_argument("--max-anchors", type=int, default=0, help="debug: only the first N anchors")
    p.add_argument("--no-ceilings", action="store_true")
    p.add_argument("--no-twins", action="store_true", help="skip the linear-null twin of each real label")
    return p


def _labels(
    args: argparse.Namespace, X: np.ndarray, real: Dict[str, np.ndarray], table: Dict[str, Any]
) -> Dict[str, np.ndarray]:
    labels = dict(real)
    if not args.no_twins:
        for j, (name, y) in enumerate(real.items()):
            a_star = float(np.median(table[name]["fold_alphas"]))
            labels[f"null_{name}"] = cf.linear_null_twin(X, y, a_star, [args.seed, cf.STREAM_NULL, j])
    for s in range(args.synthetic):
        labels[f"syn_lin{s}"] = cf.synthetic_linear(X, args.synthetic_rho, [args.seed, cf.STREAM_SYN, s])
    return labels


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=args.threads):
        _main(args)


def _main(args: argparse.Namespace) -> None:
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()

    X, real = load_inputs(args)
    n, D = X.shape
    n_folds, fold_seed = prereg_stats.N_OOF_FOLDS, prereg_stats.OOF_FOLD_SEED
    split = anchor_indices(n, prereg_stats.SPLIT_SEED, prereg_stats.HOLDOUT_FRACTION, prereg_stats.N_ANCHORS, prereg_stats.ANCHOR_DRAW_SEED)  # fmt: skip
    a = split["anchor_idx"]
    z = np.load(args.geometry_npz)
    if not np.array_equal(z["anchor_idx"], a):
        raise SystemExit("anchor draw differs from the stored geometry")
    geo = cf.geometry_from_arrays(z["J"], z["Hess"], z["image"])
    d = geo["J"].shape[2]
    xhat = geo["image"] / np.linalg.norm(geo["image"], axis=1, keepdims=True)
    cos_img = np.einsum("ba,ba->b", xhat, X[a])
    neigh = knn_panel(X, a, prereg_stats.K_NEIGHBOURS)["indices"]
    ov = overlap_matrix(neigh)
    blocks = overlap_blocks(ov, cf.N_BLOCKS)
    partner = pick_partners(ov, np.random.default_rng([args.seed, cf.STREAM_PARTNER]))
    B = len(a) if not args.max_anchors else min(args.max_anchors, len(a))
    a, neigh, partner_ok = a[:B], neigh[:B], partner[:B]
    draws = [
        cf.control_draws(D, d, geo["J"][i], geo["ginv"][i], xhat[i], geo["g"][i], np.random.default_rng([args.seed, cf.STREAM_DRAWS, i]))
        for i in range(B)
    ]  # fmt: skip
    print(
        f"[{args.encoder}] n={n} D={D} d={d} anchors={B} k={neigh.shape[1]} threads={args.threads}; "
        f"cos(decoder image, data row) p05/p50 {np.percentile(cos_img, 5):.6f}/{np.median(cos_img):.6f}; "
        f"blocks found {np.unique(blocks).size}; partner overlap max {ov[np.arange(len(partner)), partner].max():.3f}",
        flush=True,
    )

    table: Dict[str, Any] = {}
    if args.alpha_table:
        from curvyprobes.storage.records import read_rows

        table = {r["label"]: r for r in read_rows(Path(args.alpha_table)) if r.get("row") == "result"}
    labels = _labels(args, X, real, table)
    env = {
        "row": "environment", "encoder": args.encoder, "n": n, "D": D, "d": d, "n_anchors": B, "k": int(neigh.shape[1]),
        "threads": args.threads, "seed": args.seed, "features": list(cf.FEATURES), "n_folds": n_folds, "fold_seed": fold_seed,
        "geometry_npz": args.geometry_npz, "geometry_sha256": sha256_file(args.geometry_npz),
        "label_table": args.label_table, "label_table_sha256": sha256_file(args.label_table) if args.label_table else None,
        "alpha_table": args.alpha_table, "alpha_table_sha256": sha256_file(args.alpha_table) if args.alpha_table else None,
        "parquet_path": args.parquet_path, "x_npz": args.x_npz, "labels": list(labels),
        "cos_image_data_p05_p50": [float(np.percentile(cos_img, 5)), float(np.median(cos_img))],
        "numpy": np.__version__, "python": sys.version.split()[0], "argv": sys.argv[1:],
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }  # fmt: skip
    rec_path = out / f"curv_additive_{args.encoder}.jsonl"
    with open(rec_path, "a") as fh:
        fh.write(json.dumps(env) + "\n")

    arrays: Dict[str, Any] = {
        "anchor_idx": a,
        "blocks": blocks[:B],
        "partner": partner_ok,
        "features": np.array(cf.FEATURES),
    }
    for name, y in labels.items():
        t0 = time.monotonic()
        if name in table:
            fold_alphas = [float(v) for v in table[name]["fold_alphas"]]
            ref = {"alpha100": table[name]["oof_r2_at_100"], "alphastar": table[name]["oof_r2"]}
        else:
            from curvyprobes.probes.alpha_star import nested_select

            sel = nested_select(X, y)
            fold_alphas = [float(v) for v in sel["fold_alphas"]]
            ref = {"alpha100": sel["oof_r2_at_100"], "alphastar": sel["oof_r2"]}
        settings = {"alpha100": [100.0] * n_folds, "alphastar": fold_alphas}
        # the folds and each fold's training Gram do not depend on the penalty: eigen-decompose once per label
        _, _, _, _, eig = cf.fold_fits(X, y, settings["alpha100"], n_folds, fold_seed)
        print(f"[{name}] finite {int(np.isfinite(y).sum())}; fold alphas {fold_alphas}; setup {time.monotonic() - t0:.0f}s", flush=True)  # fmt: skip
        for setting, alphas in settings.items():
            t1 = time.monotonic()
            st = run_label(
                X, y, np.asarray(alphas), a, neigh, geo, xhat, partner_ok, draws, eig, n_folds, fold_seed,
                prereg_stats.MIN_FINITE_NEIGHBOURS, not args.no_ceilings,
            )  # fmt: skip
            diff = st["oof_r2"] - ref[setting]
            print(
                f"[{name}] {setting}: global out-of-fold R2 {st['oof_r2']:.6f} (reference {ref[setting]:.6f}, diff {diff:+.1e}); "
                f"anchors scored {int(np.isfinite(st['sst']).sum())}; {time.monotonic() - t1:.0f}s",
                flush=True,
            )
            if name in table and abs(diff) > 1e-6:
                raise SystemExit(f"{name} {setting}: out-of-fold R2 differs from the committed alpha-select record")
            for k in cf.KEYS:
                arrays[f"{name}:{setting}:{k}"] = st[k].astype(np.float32) if k in ("GT", "GS", "GTo", "GSo") else st[k]
            with open(rec_path, "a") as fh:
                fh.write(json.dumps({
                    "row": "label", "encoder": args.encoder, "label": name, "setting": setting, "alphas": list(alphas),
                    "oof_r2": st["oof_r2"], "oof_r2_reference": ref[setting], "w_norm": st["w_norm"],
                    "diag": st["diag"], "seconds": time.monotonic() - t1,
                }) + "\n")  # fmt: skip
    np.savez_compressed(out / f"curv_additive_{args.encoder}.npz", **arrays)
    print(f"arrays -> {out / f'curv_additive_{args.encoder}.npz'}; total {time.monotonic() - t_start:.0f}s\nDONE", flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
