"""Review robustness: the reviewer's concerns 2-5 on the published five encoders, from their stored decoder geometry.

Moved from runners/11_review_robustness_run.py (P3 step 10), whose docstring describes the experiment; that file stays
as its entry script. build_parser, config_from_args (no IO) and run(cfg), whose body is the runner's main in its original
statement order.

Since the alpha* amendment (probes/alpha_star.py): every partial, bootstrap, thinned partial and the guard also
cover the paper's own column hess_mismatch_dec (COLUMNS), and --alpha-table replaces the tuned (RidgeCV) mode with
alpha_star, the committed per-label alpha* and fold alphas of an alpha-select record.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union, cast

import numpy as np

from curvyprobes import runtime
from curvyprobes.config import prereg_labels, prereg_stats
from curvyprobes.config.schema import (
    DataConfig,
    DomainFlags,
    EmbeddingSource,
    LabelSource,
    RobustnessConfig,
    RuntimeConfig,
)
from curvyprobes.data.embeddings import physics_readers
from curvyprobes.data.labels import load_physics
from curvyprobes.data.sampling import anchor_indices
from curvyprobes.experiments import normal_scaling as ns
from curvyprobes.experiments.probe_facing_split import add_domain_args, domain_env
from curvyprobes.fixtures import SMOKE, SMOKE_EPOCHS, load_smoke
from curvyprobes.geometry.algebra import local_quadratics
from curvyprobes.geometry.decoder import decoder_geometry, geometry_from_arrays
from curvyprobes.models.fit import fit_decoder
from curvyprobes.probes.alpha_star import load_table
from curvyprobes.probes.panels import knn_panel, probe_panel
from curvyprobes.probes.probe_facing import split_columns
from curvyprobes.probes.ridge import ALPHA_GRID, global_probe, select_alpha
from curvyprobes.reports import extract
from curvyprobes.stats import controlled_partial, min_degree_independent, overlap_matrix, partial_row, spearman_finite
from curvyprobes.storage.paths import experiment_root
from curvyprobes.storage.records import append, git_rev_parse, sha256_file, utc_now


PRODUCTION_STEMS = ("09_physics_curvature", "09_instrument_adjudication")


EXPERIMENT = "review-robustness"


PUBLISHED_ALPHA = 100.0


N_BOOT = 2000


BLOCKS_MAIN = 32


BLOCKS_SENS = (16, 64)


N_SPLITS = 20


THIN_THR = 0.10


SIGN_THR = 0.05


BOOT_SEED = 20260930


CF_SEED = 20260915


MISMATCH, ALIGN = "hess_mismatch_emp", "align_cos_tan"


MISMATCH_DEC = "hess_mismatch_dec"  # the paper's own mismatch column


COLUMNS = (MISMATCH, MISMATCH_DEC, ALIGN)  # partials, bootstraps, thinned partials and the guard; held-out: emp, align


def split_quantities(
    X: np.ndarray,
    y: np.ndarray,
    a: np.ndarray,
    panel: Dict[str, np.ndarray],
    geo: Dict[str, np.ndarray],
    w: np.ndarray,
    b0: float,
    d: int,
) -> Dict[str, Any]:
    lq = local_quadratics(X, a, panel["indices"], geo, {"y": y, "p": X @ w}, prereg_stats.MIN_FINITE_NEIGHBOURS)
    cols = split_columns(geo, w, b0, lq["hess"]["y"], lq["hess"]["p"], d)["cols"]
    return {"cols": cols, "roughness": 1.0 - lq["r2_lin"]["y"]}


def extended_controls(Z_multi: np.ndarray, cols: Dict[str, np.ndarray], roughness: np.ndarray) -> np.ndarray:
    return np.column_stack([Z_multi, cols["hess_label"], roughness])


def partials(cols: Dict[str, np.ndarray], r2: np.ndarray, Z: np.ndarray, n_perm: int) -> Dict[str, Dict[str, Any]]:
    return {c: partial_row(cols[c], r2, Z, n_perm) for c in COLUMNS}


def overlap_blocks(ov: np.ndarray, n_blocks: int) -> np.ndarray:
    """Average-linkage clustering of the anchors on 1 - neighbourhood overlap, cut into n_blocks clusters."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    D = 1.0 - np.asarray(ov, float)
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)
    return cast(
        np.ndarray, fcluster(linkage(squareform(D, checks=False), "average"), n_blocks, criterion="maxclust") - 1
    )


def cluster_bootstrap(
    x: np.ndarray, r2: np.ndarray, Z: np.ndarray, blocks: np.ndarray, n_boot: int, seed: int
) -> Dict[str, Any]:
    """Resample whole blocks with replacement; 95% percentile interval of the controlled partial Spearman."""
    x, r2, Z = np.asarray(x, float), np.asarray(r2, float), np.asarray(Z, float)
    if Z.ndim == 1:
        Z = Z[:, None]
    ok = np.isfinite(x) & np.isfinite(r2) & np.all(np.isfinite(Z), axis=1)
    ub = np.unique(blocks)
    members = [np.where(blocks == b)[0] for b in ub]
    rng = np.random.default_rng(seed)
    vals: List[float] = []
    skipped = 0
    for _ in range(n_boot):
        ii = np.concatenate([members[j] for j in rng.integers(0, len(ub), len(ub))])
        ii = ii[ok[ii]]
        if ii.size < Z.shape[1] + 4:
            skipped += 1
            continue
        try:
            v = float(controlled_partial(x[ii], r2[ii], Z[ii]))
        except ValueError, np.linalg.LinAlgError:
            skipped += 1
            continue
        if np.isfinite(v):
            vals.append(v)
        else:
            skipped += 1
    if not vals:
        return {"lo": float("nan"), "hi": float("nan"), "excludes_zero": False, "n_ok": 0, "n_skipped": skipped}
    lo, hi = (float(v) for v in np.percentile(vals, [2.5, 97.5]))
    return {"lo": lo, "hi": hi, "excludes_zero": bool(lo > 0 or hi < 0), "n_ok": len(vals), "n_skipped": skipped}


def thinned_partial(
    x: np.ndarray, r2: np.ndarray, Z: np.ndarray, ov: np.ndarray, thr: float, n_perm: int
) -> Dict[str, Any]:
    keep = min_degree_independent(np.asarray(ov, float), thr)
    out = partial_row(np.asarray(x, float)[keep], np.asarray(r2, float)[keep], np.asarray(Z, float)[keep], n_perm)
    out["n_kept"] = int(keep.sum())
    return out


def _ols_r2_heldout(yA: np.ndarray, XA: np.ndarray, yB: np.ndarray, XB: np.ndarray) -> float:
    A = np.column_stack([np.ones(len(yA)), XA])
    B = np.column_stack([np.ones(len(yB)), XB])
    beta, *_ = np.linalg.lstsq(A, yA, rcond=None)
    resid = yB - B @ beta
    return 1.0 - float(resid @ resid) / max(float(((yB - yB.mean()) ** 2).sum()), 1e-300)


def heldout_delta_r2(
    r2: np.ndarray, Z_base: np.ndarray, Z_geo: np.ndarray, blocks: np.ndarray, n_splits: int, seed: int
) -> Dict[str, Any]:
    """Out-of-sample R^2 of (base + geometry) minus (base), fitting on half the blocks and scoring on the rest."""
    from scipy.stats import rankdata

    Zb = np.asarray(Z_base, float)
    Zg = np.asarray(Z_geo, float)
    Zb = Zb[:, None] if Zb.ndim == 1 else Zb
    Zg = Zg[:, None] if Zg.ndim == 1 else Zg
    m = np.isfinite(r2) & np.all(np.isfinite(Zb), axis=1) & np.all(np.isfinite(Zg), axis=1)
    y = rankdata(np.asarray(r2, float)[m])
    Zb = np.column_stack([rankdata(c) for c in Zb[m].T])
    Zg = np.column_stack([rankdata(c) for c in Zg[m].T])
    bl = np.asarray(blocks)[m]
    ub = np.unique(bl)
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_splits):
        inA = np.isin(bl, rng.permutation(ub)[: len(ub) // 2])
        inB = ~inA
        base = _ols_r2_heldout(y[inA], Zb[inA], y[inB], Zb[inB])
        full = _ols_r2_heldout(y[inA], np.column_stack([Zb, Zg])[inA], y[inB], np.column_stack([Zb, Zg])[inB])
        deltas.append(full - base)
    d = np.asarray(deltas)
    return {
        "median": float(np.median(d)),
        "p05": float(np.percentile(d, 5)),
        "p95": float(np.percentile(d, 95)),
        "frac_pos": float(np.mean(d > 0)),
        "n_splits": int(n_splits),
    }


TOLERANCE = {"exact": 1e-6, "refit": 0.02}


CF_KEYS = ("help", "hurt", "d_r2_plus", "d_r2_minus", "t_star")


def counterfactual(
    X: np.ndarray,
    y: np.ndarray,
    a: np.ndarray,
    neigh: np.ndarray,
    geo: Dict[str, np.ndarray],
    w: np.ndarray,
    b0: float,
    d: int,
    seed: int = CF_SEED,
) -> Dict[str, np.ndarray]:
    """The published counterfactual runner's per-anchor loop (its main, lines 226-246) for one label and readout w."""
    y = np.asarray(y, dtype=np.float64)
    n_anchors = len(a)
    image = geo["image"]
    xhat = image / np.linalg.norm(image, axis=1, keepdims=True)
    rng = np.random.default_rng(seed)
    out = {f"{v}:{key}": np.full(n_anchors, np.nan) for v in ns.VARIANTS for key in ("t_star", "dR2", "eq", "qq")}
    out.update({f"{v}:r2_curve": np.full((n_anchors, len(ns.T_GRID)), np.nan) for v in ns.VARIANTS})
    for i in range(n_anchors):
        idx = neigh[i]
        yn = y[idx]
        m = np.isfinite(yn)
        if m.sum() < prereg_stats.MIN_FINITE_NEIGHBOURS:
            continue
        sc = ns.scaling_at_anchor(
            X[idx][m], yn[m], X[a[i]], w, geo["J"][i], geo["g"][i], geo["ginv"][i], geo["II"][i], xhat[i], rng
        )
        for v in ns.VARIANTS:
            for key in ("t_star", "dR2", "eq", "qq"):
                out[f"{v}:{key}"][i] = sc[v][key]
            out[f"{v}:r2_curve"][i] = sc[v]["r2_curve"]
    return out


def cf_tables(
    arrays_by_label: Dict[str, Dict[str, np.ndarray]],
    ov: np.ndarray,
    tmpdir: Union[str, Path],
    labels: Sequence[str] = extract.LABELS,
) -> Dict[str, Any]:
    tmpdir = Path(tmpdir)
    tmpdir.mkdir(parents=True, exist_ok=True)
    cf_npz, thin_npz = tmpdir / "cf.npz", tmpdir / "thin.npz"
    np.savez(cf_npz, **{f"{lab}:{k}": v for lab, arr in arrays_by_label.items() for k, v in arr.items()})  # type: ignore[arg-type]
    np.savez(thin_npz, overlap=np.asarray(ov, np.float32))
    return {
        "summary": extract.cf_summary(cf_npz, labels=labels),
        "sign": extract.sign_test(cf_npz, thin_npz, thr=SIGN_THR, labels=labels),
    }


def surrogate_fidelity(arrays: Dict[str, np.ndarray]) -> Dict[str, Any]:
    ds = arrays["S:r2_curve"][:, 4] - arrays["S:r2_curve"][:, 2]
    dm = arrays["S_model:r2_curve"][:, 4] - arrays["S_model:r2_curve"][:, 2]
    m = np.isfinite(ds) & np.isfinite(dm)
    return {
        "spearman": spearman_finite(dm[m], ds[m]),
        "median_abs_diff": float(np.median(np.abs(dm[m] - ds[m]))),
        "n": int(m.sum()),
    }


EXPECTED_LABELS = ("mag_r", "photo_z", "smooth_fraction", "stellar_mass")


CF_VARIANTS = ("S_model", "random_qmatched")


def published_reference(
    split_record: Optional[str], cf_npz: Optional[str], d: int = 16, labels: Sequence[str] = extract.LABELS
) -> Dict[str, Any]:
    for f in (split_record, cf_npz):
        if f is None or not Path(f).exists():
            raise SystemExit(f"published reference missing: {f}")
    rows = [r for r in extract.read_rows(split_record) if r.get("row") != "result" or r.get("d") == d]  # type: ignore[arg-type, attr-defined]
    return {
        "split": {
            k: {"partial": v["partial"], "p": v["p"]} for k, v in extract.split_cells(rows).items() if k[1] in COLUMNS
        },
        "cf": extract.cf_summary(cf_npz, labels=labels),  # type: ignore[arg-type]
    }


def reproduction_diffs(ours: Dict[str, Any], ref: Dict[str, Any], mode: str) -> List[str]:
    tol = TOLERANCE[mode]
    out: List[str] = []
    for key, r in ref["split"].items():
        o = ours["split"].get(key)
        if o is None:
            out.append(f"{key[0]} {key[1]}: missing")
            continue
        if not abs(o["partial"] - r["partial"]) <= tol:
            out.append(f"{key[0]} {key[1]}: partial {o['partial']:+.6f} vs published {r['partial']:+.6f}")
        if mode == "exact" and not abs(o["p"] - r["p"]) <= tol:
            out.append(f"{key[0]} {key[1]}: p {o['p']:.6f} vs published {r['p']:.6f}")
    for lab, by_var in ref["cf"].items():
        for var, r in by_var.items():
            for k in CF_KEYS:
                if k in r and not abs(ours["cf"][lab][var][k] - r[k]) <= 1e-12:
                    out.append(f"{lab} {var}: {k} {ours['cf'][lab][var][k]!r} vs published {r[k]!r}")
    return out


def reference_gaps(ref: Dict[str, Any], labels: Sequence[str]) -> List[str]:
    """Cells the guard must compare but the reference lacks: a guard over an empty reference proves nothing."""
    gaps = [
        f"{lab} {c}: not in the published split record"
        for lab in labels
        for c in COLUMNS
        if (lab, c) not in ref["split"]
    ]
    gaps += [
        f"{lab} {v}: not in the published counterfactual"
        for lab in labels
        for v in CF_VARIANTS
        if v not in ref["cf"].get(lab, {})
    ]
    return gaps


def guard_summary(ours: Dict[str, Any], ref: Dict[str, Any]) -> Dict[str, Any]:
    ds = [abs(ours["split"][k]["partial"] - r["partial"]) for k, r in ref["split"].items()]
    dc = [
        abs(ours["cf"][lab][var][k] - r[k])
        for lab, by in ref["cf"].items()
        for var, r in by.items()
        for k in CF_KEYS
        if k in r
    ]
    return {
        "n_split": len(ds),
        "n_cf": len(dc),
        "max_abs_diff_split": float(max(ds, default=0.0)),
        "max_abs_diff_cf": float(max(dc, default=0.0)),
    }


def enforce_reproduction(
    ours: Dict[str, Any], ref: Dict[str, Any], mode: str, labels: Sequence[str] = EXPECTED_LABELS
) -> Dict[str, Any]:
    diffs = reference_gaps(ref, labels) + reproduction_diffs(ours, ref, mode)
    if diffs:
        raise SystemExit("reproduction guard FAILED at alpha = 100 (no new numbers written):\n  " + "\n  ".join(diffs))
    return guard_summary(ours, ref)


def analyse_label(
    X: np.ndarray,
    y: np.ndarray,
    a: np.ndarray,
    panel: Dict[str, np.ndarray],
    geo: Dict[str, np.ndarray],
    d: int,
    ov: np.ndarray,
    blocks: Dict[int, np.ndarray],
    alpha_mode: str,
    n_perm: int,
    n_boot: int,
    tmpdir: str,
    star: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """alpha_mode published (100), tuned (RidgeCV) or alpha_star (star: this label's committed alpha-select entry)."""
    grid = (PUBLISHED_ALPHA, PUBLISHED_ALPHA) if alpha_mode == "published" else ALPHA_GRID
    pp = probe_panel(X, y, a, panel, grid, fold_alphas=star["fold_alphas"] if star else None)
    alpha = star["alpha"] if star else PUBLISHED_ALPHA if alpha_mode == "published" else select_alpha(X, y)
    w, b0 = global_probe(X, y, alpha)
    sq = split_quantities(X, y, a, panel, geo, w, b0, d)
    cols, r2 = sq["cols"], pp["r2"]
    Z_ext = extended_controls(pp["Z_multi"], cols, sq["roughness"])
    arrays = counterfactual(X, y, a, panel["indices"], geo, w, b0, d)
    row = {
        "alpha_mode": alpha_mode,
        "alpha": float(alpha),
        "fold_alphas": pp["fold_alphas"],
        "global_oof_r2": pp["global_oof_r2"],
        "partials": {
            "published_controls": partials(cols, r2, pp["Z_multi"], n_perm),
            "extended_controls": partials(cols, r2, Z_ext, n_perm),
        },
        "bootstrap": {
            str(G): {c: cluster_bootstrap(cols[c], r2, pp["Z_multi"], blocks[G], n_boot, BOOT_SEED) for c in COLUMNS}
            for G in (BLOCKS_SENS[0], BLOCKS_MAIN, BLOCKS_SENS[1])
        },
        "thinned": {c: thinned_partial(cols[c], r2, pp["Z_multi"], ov, THIN_THR, n_perm) for c in COLUMNS},
        "heldout": heldout_delta_r2(
            r2, Z_ext, np.column_stack([cols[MISMATCH], cols[ALIGN]]), blocks[BLOCKS_MAIN], N_SPLITS, BOOT_SEED
        ),
        "surrogate": surrogate_fidelity(arrays),
    }
    return row, arrays


def threads_of(record_path: Union[str, Path]) -> int:
    for line in Path(record_path).read_text().splitlines():
        r = json.loads(line)
        if r.get("row") == "environment":
            return int(r["threads"])
    raise SystemExit(f"no environment row in {record_path}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--encoder", type=str, default="smoke")
    p.add_argument("--geometry-npz")
    p.add_argument("--geometry-sha256")
    p.add_argument("--parquet-path")
    p.add_argument("--embedding-column")
    p.add_argument("--label-table")
    p.add_argument("--label-table-sha256")
    p.add_argument("--published-split")
    p.add_argument("--published-cf")
    p.add_argument("--published-cf-record")
    p.add_argument("--guard", choices=["exact", "refit"], default="exact")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--record-path", type=str, required=True)
    p.add_argument("--n-perm", type=int, default=2000)
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    p.add_argument("--smoke", action="store_true")
    p.add_argument(
        "--labels", type=str, default=",".join((prereg_labels.PRIMARY_LABEL,) + prereg_labels.SECONDARY_LABELS)
    )
    p.add_argument(
        "--d", type=int, default=16, help="latent dimension of the stored geometry and of the reference rows"
    )
    p.add_argument("--alpha-table", type=str, default=None, help="committed alpha-select record: alpha_star mode")
    add_domain_args(p)
    return p


def run(cfg: RobustnessConfig) -> None:
    import tempfile

    record_path = Path(cfg.record_path).resolve()
    for stem in PRODUCTION_STEMS:
        if record_path.name.startswith(stem):
            raise SystemExit(f"refusing to write to a Phase 9 production record path: {record_path}")
    assert runtime.applied_threads() == cfg.threads, (runtime.applied_threads(), cfg.threads)
    if cfg.published_cf_record:
        cf_threads = threads_of(cfg.published_cf_record)
        if cf_threads != cfg.threads:
            raise SystemExit(
                f"threads {cfg.threads} != the cf run's threads {cf_threads}: the counterfactual guard "
                "compares at 1e-12, which needs the same BLAS thread count"
            )
    t0 = time.monotonic()
    if cfg.smoke:
        import torch

        data = load_smoke(argparse.Namespace(seed=20260905))
        X, labels = data["X"], data["labels"]
        k, n_anchors, d = SMOKE["k"], SMOKE["n_anchors"], SMOKE["d"]
        a = anchor_indices(
            X.shape[0],
            cfg.split.split_seed,
            cfg.split.holdout_fraction,
            n_anchors,
            cfg.anchors.anchor_seed,
        )["anchor_idx"]
        fit = fit_decoder(
            X,
            d,
            X.shape[1],
            SMOKE_EPOCHS,
            ae=cfg.ae,
            split=cfg.split,
            projection=cfg.geometry.projection,
        )
        with torch.no_grad():
            z = fit["model"].encode(fit["x64"][torch.as_tensor(a, dtype=torch.long)])
        geo = decoder_geometry(fit["curvature_model"], z)
        geo_sha = lab_sha = None
    else:
        geo_sha = sha256_file(cfg.geometry_npz)  # type: ignore[arg-type]
        if cfg.geometry_sha256 is not None and geo_sha != cfg.geometry_sha256:
            raise SystemExit(f"geometry sha256 {geo_sha} != expected {cfg.geometry_sha256}: {cfg.geometry_npz}")
        lab_sha = sha256_file(cfg.label_table)  # type: ignore[arg-type]
        if lab_sha != cfg.label_table_sha256:
            raise SystemExit(f"label table sha256 {lab_sha} != expected {cfg.label_table_sha256}")
        import pandas as pd  # install_shims read the label table here (rr:316)

        _frame = pd.read_parquet(cfg.label_table)
        data = load_physics(
            cfg.labels,
            *physics_readers(cfg.data, _frame),
            dict(cfg.data.labels.column_map),
            cfg.data.labels.sentinels,
            cfg.data.assumed_offset,
            prereg_stats.AE_IN_DIM,
            cfg.data.labels.revision,
        )
        X, labels = data["X"], data["labels"]
        k, n_anchors, d = cfg.anchors.k, cfg.anchors.n_anchors, cfg.d
        a = anchor_indices(
            X.shape[0], cfg.split.split_seed, cfg.split.holdout_fraction, n_anchors, cfg.anchors.anchor_seed
        )["anchor_idx"]
        z = np.load(cfg.geometry_npz)  # type: ignore[arg-type]
        assert np.array_equal(z["anchor_idx"], a), "anchor draw differs from the stored geometry"
        geo = geometry_from_arrays(z["J"], z["Hess"], z["image"])
    table = load_table(cfg.alpha_table, list(labels), X, cfg.embedding_column, cfg.encoder) if cfg.alpha_table else None
    modes = ("published", "alpha_star") if table else ("published", "tuned")
    panel = knn_panel(X, a, k)
    ov = overlap_matrix(panel["indices"])
    blocks = {G: overlap_blocks(ov, G) for G in (BLOCKS_SENS[0], BLOCKS_MAIN, BLOCKS_SENS[1])}
    import sklearn, scipy

    env = {
        "experiment": EXPERIMENT,
        "row": "environment",
        "encoder": cfg.encoder,
        "timestamp": utc_now(),
        "repo_head": git_rev_parse(experiment_root().parent),
        "threads": cfg.threads,
        "guard": cfg.guard,
        "geometry_npz": cfg.geometry_npz,
        "geometry_sha256": geo_sha,
        "parquet_path": cfg.parquet_path,
        "embedding_column": cfg.embedding_column,
        "label_table": cfg.label_table,
        "label_table_sha256": lab_sha,
        "published_split": cfg.published_split,
        "published_cf": cfg.published_cf,
        "published_cf_record": cfg.published_cf_record,
        "n_perm": cfg.n_perm,
        "n_boot": cfg.n_boot,
        "alpha_grid": list(ALPHA_GRID),
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "scipy": scipy.__version__,
        "python": sys.version.split()[0],
        "pre_registered": False,
        "gates": "nothing",
        **domain_env(cfg),
        **({"alpha_table": cfg.alpha_table, "alpha_table_sha256": table["_sha256"]} if table else {}),
    }
    rows_by_mode: Dict[str, List[Dict[str, Any]]] = {m: [] for m in modes}
    cf_by_mode: Dict[str, Dict[str, Any]] = {m: {} for m in modes}
    with tempfile.TemporaryDirectory() as tmp:
        for mode in modes:
            for name, y in labels.items():
                row, arrays = analyse_label(
                    X,
                    np.asarray(y, float),
                    a,
                    panel,
                    geo,
                    d,
                    ov,
                    blocks,
                    mode,
                    cfg.n_perm,
                    cfg.n_boot,
                    tmp,
                    star=table[name] if table and mode == "alpha_star" else None,
                )
                row.update({"experiment": EXPERIMENT, "row": "result", "encoder": cfg.encoder, "label": name})
                rows_by_mode[mode].append(row)
                cf_by_mode[mode][name] = arrays
                print(
                    f"[{mode}] {name}: alpha {row['alpha']:g} OOF R2 {row['global_oof_r2']:.3f} "
                    f"mismatch {row['partials']['published_controls'][MISMATCH]['partial']:+.3f} "
                    f"align {row['partials']['published_controls'][ALIGN]['partial']:+.3f} ({time.monotonic() - t0:.0f}s)",
                    flush=True,
                )
            tables = cf_tables(
                cf_by_mode[mode], ov, Path(tmp) / mode, labels=extract.LABELS if cfg.smoke else tuple(labels)
            )
            for row in rows_by_mode[mode]:
                row["cf"] = tables["summary"].get(row["label"])
                row["sign_test"] = tables["sign"].get(row["label"])
            if mode == "published" and not cfg.smoke:
                ours = {
                    "split": {
                        (r["label"], c): r["partials"]["published_controls"][c]
                        for r in rows_by_mode[mode]
                        for c in COLUMNS
                    },
                    "cf": tables["summary"],
                }
                guard = enforce_reproduction(
                    ours,
                    published_reference(cfg.published_split, cfg.published_cf, d=d, labels=tuple(labels)),
                    cfg.guard,
                    labels=tuple(labels),
                )
                guard.update(
                    {
                        "published_split_sha256": sha256_file(cfg.published_split),  # type: ignore[arg-type]
                        "published_cf_sha256": sha256_file(cfg.published_cf),  # type: ignore[arg-type]
                    }
                )
    append(env, record_path)
    if not cfg.smoke:
        append(
            {
                "experiment": EXPERIMENT,
                "row": "guard",
                "encoder": cfg.encoder,
                "mode": cfg.guard,
                "passed": True,
                "tolerance": TOLERANCE[cfg.guard],
                **guard,
                "timestamp": utc_now(),
            },
            record_path,
        )
    for mode in modes:
        for row in rows_by_mode[mode]:
            row["timestamp"] = utc_now()
            append(row, record_path)
    print(f"DONE {cfg.encoder} in {time.monotonic() - t0:.0f}s")


def config_from_args(args: argparse.Namespace) -> RobustnessConfig:
    """The parsed flags and the values rr's global assignments made: apply_domain_flags, and in a non-smoke run the
    shims install_shims always installs (rr:406), with the embeddings column exactly as given. No IO."""
    expected = int(args.expected_rows) if args.expected_rows is not None else prereg_labels.EXPECTED_N_PHYSICS_ROWS
    names = tuple(args.labels.split(","))
    identity = args.label_map == "identity"
    column_map = tuple((n, n) for n in names) if identity else tuple(prereg_labels.LABEL_COLUMN_MAP.items())
    sentinels = () if identity else prereg_labels.SENTINEL_VALUES
    data = DataConfig(
        EmbeddingSource("parquet_shim_rr", args.parquet_path, args.embedding_column, expected),
        LabelSource("local_call_time", args.label_table, column_map, sentinels, expected_rows=expected),
        names,
        domain=DomainFlags(args.expected_rows, args.label_map, args.d_file_sha256),
    )
    return RobustnessConfig(
        encoder=args.encoder,
        geometry_npz=args.geometry_npz,
        geometry_sha256=args.geometry_sha256,
        parquet_path=args.parquet_path,
        embedding_column=args.embedding_column,
        label_table=args.label_table,
        label_table_sha256=args.label_table_sha256,
        published_split=args.published_split,
        published_cf=args.published_cf,
        published_cf_record=args.published_cf_record,
        guard=args.guard,
        threads=args.threads,
        record_path=args.record_path,
        n_perm=args.n_perm,
        n_boot=args.n_boot,
        smoke=args.smoke,
        labels=args.labels,
        d=args.d,
        alpha_table=args.alpha_table,
        expected_rows=args.expected_rows,
        label_map=args.label_map,
        d_file_sha256=args.d_file_sha256,
        data=data,
        runtime=RuntimeConfig(args.threads),
    )


def main(argv: Optional[Sequence[str]] = None, prog: Optional[str] = None) -> None:
    """Parse, build the config, run. cli.py passes prog (the runner file's name), so --help and argparse errors read
    as they did; a runner file calls main() and argparse names that file itself."""
    parser = build_parser()
    if prog is not None:
        parser.prog = prog
    run(config_from_args(parser.parse_args(argv)))
