"""Counterfactual normal-scaling test: does the probe's normal component help or hurt, patch by patch?

Moved from runners/09_physics_normal_scaling_run.py (P3 step 10), whose docstring describes the experiment; that file
stays as its entry script. build_parser, config_from_args (no IO) and run(cfg), whose body is the runner's main in its
original statement order.
"""

import argparse
import hashlib
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

from curvyprobes import runtime
from curvyprobes.config import prereg_labels, prereg_stats
from curvyprobes.config.schema import NormalScalingConfig, RuntimeConfig, data_config
from curvyprobes.data.embeddings import physics_readers
from curvyprobes.data.labels import load_physics
from curvyprobes.data.sampling import anchor_indices
from curvyprobes.experiments import normal_scaling_controls as controls
from curvyprobes.experiments.probe_facing_split import add_domain_args, domain_env
from curvyprobes.fixtures import SMOKE, SMOKE_EPOCHS, load_smoke
from curvyprobes.geometry.algebra import local_quadratics
from curvyprobes.geometry.decoder import decoder_geometry, geometry_from_arrays
from curvyprobes.models.fit import fit_decoder
from curvyprobes.probes.alpha_star import load_table
from curvyprobes.probes.panels import knn_panel
from curvyprobes.probes.probe_facing import split_columns
from curvyprobes.storage.paths import default_record_path, experiment_root
from curvyprobes.storage.records import append, git_rev_parse, utc_now


PRODUCTION_STEMS = ("09_physics_curvature", "09_instrument_adjudication")


EXPERIMENT = "physics-normal-scaling"


DEFAULT_RECORD_PATH = default_record_path("09_physics_normal_scaling.jsonl")


T_GRID = (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0)


VARIANTS = ("S", "full", "random_wnorm", "random_matched", "random_qmatched", "S_model", "S_proj", "full_model")


def scaling_at_anchor(
    Xn: np.ndarray,
    yn: np.ndarray,
    x0: np.ndarray,
    w: np.ndarray,
    J: np.ndarray,
    g: np.ndarray,
    ginv: np.ndarray,
    II: np.ndarray,
    xhat: np.ndarray,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """Exact quadratic-in-t local sum of squares for the readout variants at one anchor.

    Data variants scale the normal part of the readout evaluated on the data (which includes the off-manifold part of
    x, first order in the reconstruction residual). Model variants replace the scaled term by the decoder's own
    second-order term (1/2) <w_S, II^S>(u,u) in the anchor's chart coordinates u = g^-1 J^T (x - x0): the quantity the
    residual expansion is about. S_proj also replaces the base by the model's first-order term plus the sphere term."""
    wT = J @ (ginv @ (J.T @ w))
    wN = w - wT
    w_rad = (wN @ xhat) * xhat
    wS = wN - w_rad
    r = rng.standard_normal(w.shape[0])
    r -= J @ (ginv @ (J.T @ r))  # type: ignore[assignment]
    r -= (r @ xhat) * xhat
    r *= np.linalg.norm(wS) / max(np.linalg.norm(r), 1e-300)
    sst = float(((yn - yn.mean()) ** 2).sum())
    u = (Xn - x0[None, :]) @ J @ ginv  # chart coordinates, as local_quadratics
    II_tan = II - np.einsum("a,ij->aij", xhat, np.einsum("aij,a->ij", II, xhat))
    A_S = np.einsum("aij,a->ij", II_tan, wS)
    A_N = np.einsum("aij,a->ij", II, wN)
    qS = 0.5 * np.einsum("ki,ij,kj->k", u, A_S, u)
    qN = 0.5 * np.einsum("ki,ij,kj->k", u, A_N, u)
    # random control matched on what the theory says matters: the contracted tensor's metric Frobenius norm |<v, II^S>|_g,
    # not |v| (in codimension ~750 a random normal direction is nearly orthogonal to the <= d(d+1)/2 directions II^S spans)
    gnorm: Callable[[np.ndarray], float] = lambda A: float(
        np.sqrt(max(np.einsum("ij,jk,kl,li->", ginv, A, ginv, A), 0.0))
    )
    A_r = np.einsum("aij,a->ij", II_tan, r)
    rand_ratio = gnorm(A_r) / max(gnorm(A_S), 1e-300)  # |<r,II^S>|_g / |<w_S,II^S>|_g at equal |r| = |w_S|
    q_rm = 0.5 * np.einsum(
        "ki,ij,kj->k", u, A_r / max(rand_ratio, 1e-300), u
    )  # rescaled so |<v,II^S>|_g = |<w_S,II^S>|_g
    # strongest finite-sample control: same centred quadratic amplitude on the actual neighbours, |q_v - mean|_2 = |q_S - mean|_2
    q_rq = q_rm * (np.linalg.norm(qS - qS.mean()) / max(np.linalg.norm(q_rm - q_rm.mean()), 1e-300))
    base_proj = u @ (J.T @ wT) - 0.5 * float(wN @ xhat) * np.einsum(
        "ki,ij,kj->k", u, g, u
    )  # model first order + sphere term
    out: Dict[str, Any] = {
        "sst": sst,
        "wS_norm": float(np.linalg.norm(wS)),
        "wN_norm": float(np.linalg.norm(wN)),
        "rand_ratio": rand_ratio,
    }
    for name, base, q in (
        ("S", Xn @ (wT + w_rad), Xn @ wS),
        ("full", Xn @ wT, Xn @ wN),
        ("random_wnorm", Xn @ (wT + w_rad), Xn @ r),
        ("random_matched", Xn @ (wT + w_rad), q_rm),
        ("random_qmatched", Xn @ (wT + w_rad), q_rq),
        ("S_model", Xn @ (wT + w_rad), qS),
        ("S_proj", base_proj, qS),
        ("full_model", Xn @ wT, qN),
    ):
        e0 = yn - base
        e0 = e0 - e0.mean()
        q = q - q.mean()
        ee, eq, qq = float(e0 @ e0), float(e0 @ q), float(q @ q)
        out[name] = {
            "t_star": eq / max(qq, 1e-300),
            "dR2": (2 * eq - qq) / max(sst, 1e-300),
            "eq": eq,
            "qq": qq,
            "r2_curve": [1.0 - (ee - 2 * t * eq + t * t * qq) / max(sst, 1e-300) for t in T_GRID],
        }
    return out


def summarise(
    name: str, v: Dict[str, np.ndarray], cross_dec: np.ndarray, t_dec: np.ndarray, log_r: np.ndarray
) -> Dict[str, Any]:
    m = np.isfinite(v["t_star"]) & np.isfinite(cross_dec)
    pos, neg = m & (cross_dec > 0), m & (cross_dec < 0)
    s = {
        "n": int(m.sum()),
        "frac_t_star_pos": float(np.mean(v["t_star"][m] > 0)),
        "frac_helps": float(np.mean(v["dR2"][m] > 0)),
        "dR2_p25_p50_p75": [float(x) for x in np.percentile(v["dR2"][m], [25, 50, 75])],
        "t_star_p25_p50_p75": [float(x) for x in np.percentile(v["t_star"][m], [25, 50, 75])],
        "r2_curve_median": [float(x) for x in np.nanmedian(v["r2_curve"][m], axis=0)],
        "n_dec_pos": int(pos.sum()),
        "n_dec_neg": int(neg.sum()),
        "frac_helps_dec_pos": float(np.mean(v["dR2"][pos] > 0)) if pos.any() else None,
        "frac_helps_dec_neg": float(np.mean(v["dR2"][neg] > 0)) if neg.any() else None,
        "dR2_median_dec_pos": float(np.median(v["dR2"][pos])) if pos.any() else None,
        "dR2_median_dec_neg": float(np.median(v["dR2"][neg])) if neg.any() else None,
        "frac_t_star_pos_dec_pos": float(np.mean(v["t_star"][pos] > 0)) if pos.any() else None,
        "frac_t_star_pos_dec_neg": float(np.mean(v["t_star"][neg] > 0)) if neg.any() else None,
        "sign_concordance_eq_vs_dec_cross": float(np.mean(np.sign(v["eq"][m]) == np.sign(cross_dec[m]))),
        "rho_t_star_vs_t_dec": float(spearmanr(v["t_star"][m], t_dec[m]).statistic)
        if not name.startswith("random")
        else None,
        "rho_dR2_vs_log_r": float(spearmanr(v["dR2"][m], log_r[m]).statistic),
        "rho_dR2_vs_dec_cross": float(spearmanr(v["dR2"][m], cross_dec[m]).statistic),
    }
    return s


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mode", choices=["smoke", "physics"], required=True)
    p.add_argument("--d", type=int, default=16)
    p.add_argument(
        "--labels", type=str, default=",".join((prereg_labels.PRIMARY_LABEL,) + prereg_labels.SECONDARY_LABELS)
    )
    p.add_argument(
        "--geometry-npz", type=str, default=None, help="physics: npz with anchor_idx, J, Hess, image at the anchors"
    )
    p.add_argument("--parquet-path", type=str, default=None)
    p.add_argument("--embedding-column", type=str, default=None)
    p.add_argument("--label-table", type=str, default=None)
    p.add_argument("--record-path", type=str, default=str(DEFAULT_RECORD_PATH))
    p.add_argument("--arrays-out", type=str, default=None, help="npz of the per-anchor arrays")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=20260915)
    p.add_argument("--alpha-table", type=str, default=None, help="committed alpha-select record: per-label alpha*")
    p.add_argument(
        "--controls",
        action="store_true",
        help="add the control rows of normal_scaling_controls.py (geometry shuffle, rotations, placebo, out-of-fold)",
    )
    add_domain_args(p)
    return p


def run(cfg: NormalScalingConfig) -> None:
    assert runtime.applied_threads() == cfg.threads, (runtime.applied_threads(), cfg.threads)
    record_path = Path(cfg.record_path).resolve()
    for stem in PRODUCTION_STEMS:
        if record_path.name.startswith(stem):
            raise SystemExit(f"refusing to write to a Phase 9 production record path: {record_path}")

    label_table_sha = None
    _frame = None  # the label table, read where the old runner installed its shim
    if cfg.mode == "physics":
        if cfg.label_table:
            import pandas as pd

            label_table_sha = hashlib.sha256(open(cfg.label_table, "rb").read()).hexdigest()
            _frame = pd.read_parquet(cfg.label_table)
            print(f"label table <- {cfg.label_table} sha256 {label_table_sha[:16]} rows {len(_frame)}")

    print(f"record -> {record_path}\nNOT PRE-REGISTERED; GATES NOTHING.\nmode={cfg.mode} d={cfg.d}")
    data = (
        load_physics(
            cfg.labels,
            *physics_readers(cfg.data, _frame),
            dict(cfg.data.labels.column_map),
            cfg.data.labels.sentinels,
            cfg.data.assumed_offset,
            prereg_stats.AE_IN_DIM,
            cfg.data.labels.revision,
        )
        if cfg.mode == "physics"
        else load_smoke(cfg)
    )
    X, labels = data["X"], data["labels"]
    n, in_dim = X.shape
    table = load_table(cfg.alpha_table, list(labels), X, cfg.embedding_column) if cfg.alpha_table else None
    k = cfg.anchors.k if cfg.mode == "physics" else SMOKE["k"]
    n_anchors = cfg.anchors.n_anchors if cfg.mode == "physics" else SMOKE["n_anchors"]
    d = cfg.d if cfg.mode == "physics" else SMOKE["d"]
    split = anchor_indices(n, cfg.split.split_seed, cfg.split.holdout_fraction, n_anchors, cfg.anchors.anchor_seed)
    a = split["anchor_idx"]
    panel = knn_panel(X, a, k)
    neigh, log_r = panel["indices"], panel["log_knn_radius"]
    prep = controls.prepare(neigh, cfg.seed) if cfg.controls else None

    if cfg.mode == "physics":
        z = np.load(cfg.geometry_npz)  # type: ignore[arg-type]
        assert np.array_equal(z["anchor_idx"], a), "anchor draw differs from the stored geometry"
        geo = geometry_from_arrays(z["J"], z["Hess"], z["image"])
        geometry_sha = hashlib.sha256(open(cfg.geometry_npz, "rb").read()).hexdigest()  # type: ignore[arg-type]
    else:
        fit = fit_decoder(X, d, in_dim, SMOKE_EPOCHS, ae=cfg.ae, split=cfg.split, projection=cfg.geometry.projection)
        with torch.no_grad():
            z_anchor = fit["model"].encode(fit["x64"][torch.as_tensor(a, dtype=torch.long)])
        geo = decoder_geometry(fit["curvature_model"], z_anchor)
        geometry_sha = None
        print(f"[geometry] smoke decoder var_explained={fit['var_explained']:.4f}")
    image = geo["image"]
    xhat = image / np.linalg.norm(image, axis=1, keepdims=True)
    cos_img = np.einsum("ba,ba->b", xhat, X[a] / np.linalg.norm(X[a], axis=1, keepdims=True))
    print(
        f"[geometry] anchors={n_anchors} d={d} k={k}; cos(decoder image, data row) p05/p50 {np.percentile(cos_img, 5):.3f}/{np.median(cos_img):.3f}",
        flush=True,
    )

    append(
        {
            "experiment": EXPERIMENT,
            "row": "environment",
            "mode": cfg.mode,
            "timestamp": utc_now(),
            "repo_head": git_rev_parse(experiment_root().parent),
            "threads": cfg.threads,
            "d": d,
            "labels": list(labels),
            "n": n,
            "in_dim": int(in_dim),
            "k": k,
            "n_anchors": n_anchors,
            "t_grid": list(T_GRID),
            "alpha": None if table else cfg.probe.alpha,
            "geometry_npz": cfg.geometry_npz,
            "geometry_sha256": geometry_sha,
            "parquet_path": cfg.parquet_path,
            "embedding_column": cfg.embedding_column,
            "label_table": cfg.label_table,
            "label_table_sha256": label_table_sha,
            "cos_image_data_p05_p50": [float(np.percentile(cos_img, 5)), float(np.median(cos_img))],
            "seed": cfg.seed,
            "numpy": np.__version__,
            "python": sys.version.split()[0],
            "pre_registered": False,
            "gates": "nothing",
            **domain_env(cfg),
            **({"alpha_table": cfg.alpha_table, "alpha_table_sha256": table["_sha256"]} if table else {}),
            **({"controls": controls.environment(prep, cfg.probe.n_folds, cfg.probe.fold_seed)} if prep else {}),
        },
        record_path,
    )

    arrays: Dict[str, np.ndarray] = {"anchor_idx": a, "log_r": log_r}
    for label_index, (name, y) in enumerate(labels.items()):
        y = np.asarray(y, dtype=np.float64)
        fin = np.isfinite(y)
        ridge = Ridge(alpha=table[name]["alpha"] if table else cfg.probe.alpha).fit(X[fin], y[fin])
        w, b0 = ridge.coef_.astype(np.float64), float(ridge.intercept_)
        t0 = time.monotonic()
        lq = local_quadratics(X, a, neigh, geo, {"y": y}, cfg.probe.min_finite)
        hess_y = lq["hess"]["y"]
        # decoder-side columns: only the in-sphere cross term, its norm and the alignment are used (probe_emp slot is a dummy)
        cols = split_columns(geo, w, b0, hess_y, hess_y, d)["cols"]
        cross_dec, pf_tan, align = cols["cross_tan"], cols["pf_tan"], cols["align_cos_tan"]
        t_dec = cross_dec / np.maximum(pf_tan**2, 1e-300)  # decoder-predicted best scaling
        rng = np.random.default_rng(cfg.seed)
        per = {
            v: {
                "t_star": np.full(n_anchors, np.nan),
                "dR2": np.full(n_anchors, np.nan),
                "eq": np.full(n_anchors, np.nan),
                "qq": np.full(n_anchors, np.nan),
                "r2_curve": np.full((n_anchors, len(T_GRID)), np.nan),
            }
            for v in VARIANTS
        }
        wS_norm = np.full(n_anchors, np.nan)
        wN_norm = np.full(n_anchors, np.nan)
        rand_ratio = np.full(n_anchors, np.nan)
        for i in range(n_anchors):
            idx = neigh[i]
            yn = y[idx]
            m = np.isfinite(yn)
            if m.sum() < cfg.probe.min_finite:
                continue
            sc = scaling_at_anchor(
                X[idx][m], yn[m], X[a[i]], w, geo["J"][i], geo["g"][i], geo["ginv"][i], geo["II"][i], xhat[i], rng
            )
            wS_norm[i], wN_norm[i], rand_ratio[i] = sc["wS_norm"], sc["wN_norm"], sc["rand_ratio"]
            for v in VARIANTS:
                for key in ("t_star", "dR2", "eq", "qq"):
                    per[v][key][i] = sc[v][key]
                per[v]["r2_curve"][i] = sc[v]["r2_curve"]
        summ = {v: summarise(v, per[v], cross_dec, t_dec, log_r) for v in VARIANTS}
        print(
            f"\n[{name}] global in-sample R2 {ridge.score(X[fin], y[fin]):.3f}; |w_S|/|w| p50 {np.nanmedian(wS_norm) / np.linalg.norm(w):.3f}; "
            f"|w_N|/|w| p50 {np.nanmedian(wN_norm) / np.linalg.norm(w):.3f}; random |<r,II>|/|<w_S,II>| at equal norm p50 {np.nanmedian(rand_ratio):.3f}; decoder cross term > 0 at {summ['S']['n_dec_pos']} anchors, < 0 at {summ['S']['n_dec_neg']}; {time.monotonic() - t0:.0f}s"
        )
        print(
            f"{'variant':8s} {'t*>0':>6s} {'helps':>6s} {'dR2 p50':>9s} | {'helps|dec+':>10s} {'helps|dec-':>10s} {'dR2|dec+':>9s} {'dR2|dec-':>9s} | {'t*>0|dec+':>9s} {'t*>0|dec-':>9s} | {'sgn agree':>9s} {'rho t*':>7s} | median R2 curve over t="
            + ",".join(f"{t:g}" for t in T_GRID)
        )
        for v in VARIANTS:
            s = summ[v]
            f: Callable[[Any], str] = lambda x: (
                "   --" if x is None else f"{x:+.3f}" if isinstance(x, float) and abs(x) < 10 else str(x)
            )
            print(
                f"{v:8s} {s['frac_t_star_pos']:6.2f} {s['frac_helps']:6.2f} {s['dR2_p25_p50_p75'][1]:+9.4f} | {f(s['frac_helps_dec_pos']):>10s} {f(s['frac_helps_dec_neg']):>10s} "
                f"{f(s['dR2_median_dec_pos']):>9s} {f(s['dR2_median_dec_neg']):>9s} | {f(s['frac_t_star_pos_dec_pos']):>9s} {f(s['frac_t_star_pos_dec_neg']):>9s} | "
                f"{s['sign_concordance_eq_vs_dec_cross']:9.2f} {f(s['rho_t_star_vs_t_dec']):>7s} | "
                + " ".join(f"{x:.3f}" for x in s["r2_curve_median"]),
                flush=True,
            )
        append(
            {
                "experiment": EXPERIMENT,
                "row": "result",
                "mode": cfg.mode,
                "d": d,
                "label": name,
                "timestamp": utc_now(),
                "global_insample_r2": float(ridge.score(X[fin], y[fin])),
                **({"alpha": table[name]["alpha"]} if table else {}),
                "wS_over_w_p50": float(np.nanmedian(wS_norm) / np.linalg.norm(w)),
                "wN_over_w_p50": float(np.nanmedian(wN_norm) / np.linalg.norm(w)),
                "random_contracted_norm_ratio_p25_p50_p75": [
                    float(v) for v in np.nanpercentile(rand_ratio, [25, 50, 75])
                ],
                "align_cos_tan_p50": float(np.nanmedian(align)),
                "variants": summ,
            },
            record_path,
        )
        for v in VARIANTS:
            for key in ("t_star", "dR2", "eq", "qq", "r2_curve"):
                arrays[f"{name}:{v}:{key}"] = per[v][key]
        arrays[f"{name}:rand_ratio"] = rand_ratio
        arrays[f"{name}:dec_cross_tan"] = cross_dec
        arrays[f"{name}:dec_t_star"] = t_dec
        arrays[f"{name}:align_cos_tan"] = align
        if prep:
            t0 = time.monotonic()
            row, ctl = controls.run_label(
                X,
                y,
                w,
                float(ridge.alpha),
                a,
                neigh,
                geo,
                xhat,
                prep,
                cfg.probe.n_folds,
                cfg.probe.fold_seed,
                cfg.probe.min_finite,
                np.random.default_rng([cfg.seed, controls.STREAM, label_index]),
            )
            assert np.allclose(ctl["S_model:eq"], per["S_model"]["eq"], equal_nan=True), "controls score another q"
            print(controls.table(name, row, time.monotonic() - t0), flush=True)
            append(
                {"experiment": EXPERIMENT, "row": "control", "mode": cfg.mode, "d": d, "label": name}
                | {"timestamp": utc_now(), "alpha": float(ridge.alpha)}
                | row,
                record_path,
            )
            arrays.update({f"{name}:ctl:{key}": v for key, v in ctl.items()})
    if cfg.arrays_out:
        Path(cfg.arrays_out).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cfg.arrays_out, **arrays)  # type: ignore[arg-type]
        print(f"arrays -> {cfg.arrays_out}")
    print("\nDONE")


def config_from_args(args: argparse.Namespace) -> NormalScalingConfig:
    """The parsed flags and the values ns's global assignments made (apply_domain_flags, the loader shims). No IO."""
    physics = args.mode == "physics"  # ns installs its shims in physics mode only (ns:156)
    data = data_config(
        args.labels,
        args.parquet_path if physics else None,
        args.embedding_column,
        args.label_table if physics else None,
        args.expected_rows,
        args.label_map,
        args.d_file_sha256,
        "local_call_time",
    )
    return NormalScalingConfig(
        mode=args.mode,
        d=args.d,
        labels=args.labels,
        geometry_npz=args.geometry_npz,
        parquet_path=args.parquet_path,
        embedding_column=args.embedding_column,
        label_table=args.label_table,
        record_path=args.record_path,
        arrays_out=args.arrays_out,
        threads=args.threads,
        seed=args.seed,
        alpha_table=args.alpha_table,
        controls=args.controls,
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
