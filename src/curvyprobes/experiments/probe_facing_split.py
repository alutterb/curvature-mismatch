"""Probe-facing curvature on the Physics anchors, decomposed, with the label's intrinsic Hessian from data.

Moved from runners/09_physics_probe_facing_split_run.py (P3 step 10), whose docstring describes the experiment; that
file stays as its entry script. The second-domain flags shared with normal-scaling and review-robustness, then
build_parser, config_from_args (no IO) and run(cfg), whose body is the runner's main in its original statement order.
"""

import argparse
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence

import numpy as np
import torch
from sklearn.linear_model import Ridge

from curvyprobes import runtime
from curvyprobes.config import prereg_labels, prereg_stats
from curvyprobes.config.schema import AEConfig, ProbeConfig, RuntimeConfig, SplitRunConfig, data_config
from curvyprobes.data.embeddings import physics_readers
from curvyprobes.data.labels import load_physics
from curvyprobes.data.sampling import anchor_indices
from curvyprobes.fixtures import SMOKE, SMOKE_EPOCHS, load_smoke
from curvyprobes.geometry.algebra import g_inner, local_quadratics, metric_norms
from curvyprobes.geometry.decoder import decoder_geometry, geometry_forward_mode, geometry_from_arrays, scored_geometry
from curvyprobes.models.fit import fit_decoder
from curvyprobes.probes.panels import knn_panel, local_r2_panel
from curvyprobes.probes.probe_facing import split_columns
from curvyprobes.probes.ridge import oof_predictions_finite
from curvyprobes.stats import partial_row, spearman_finite
from curvyprobes.storage.paths import cache_dir, default_record_path, experiment_root, output_root
from curvyprobes.storage.records import append, git_rev_parse, utc_now


if TYPE_CHECKING:
    from curvyprobes.config.schema import NormalScalingConfig, RobustnessConfig


PRODUCTION_STEMS = ("09_physics_curvature", "09_instrument_adjudication")


def add_domain_args(p: argparse.ArgumentParser) -> None:
    """Flags for a second data domain (QM9 molecules); every default keeps the galaxy behaviour."""
    p.add_argument(
        "--expected-rows",
        type=int,
        default=None,
        help="row count of the embeddings and the label table (default: the galaxy constant pl.EXPECTED_N_PHYSICS_ROWS)",
    )
    p.add_argument(
        "--label-map",
        choices=["galaxy", "identity"],
        default="galaxy",
        help="identity: each --labels name is its own label-table column and there are no sentinel values",
    )
    p.add_argument(
        "--d-file-sha256", type=str, default=None, help="sha256 of the d file this job's d came from (recorded)"
    )


def domain_env(args: SplitRunConfig | NormalScalingConfig | RobustnessConfig) -> Dict[str, Any]:
    """Environment-row keys for the non-default domain flags only, so galaxy records are unchanged."""
    out: Dict[str, Any] = {}
    if args.expected_rows is not None:
        out["expected_rows"] = int(args.expected_rows)
    if args.label_map != "galaxy":
        out["label_map"] = args.label_map
    if args.d_file_sha256 is not None:
        out["d_file_sha256"] = args.d_file_sha256
    return out


EXPERIMENT = "physics-probe-facing-split"


DEFAULT_RECORD_PATH = default_record_path("09_physics_probe_facing_split.jsonl")


COLUMNS = (
    "H_tan_norm",
    "pf_full",
    "pf_tan",
    "pf_rad",
    "pf_trace_tan",
    "hess_label",
    "hess_mismatch_dec",
    "hess_mismatch_emp",
    "probe_emp",
    "align_cos_full",
    "align_cos_tan",
    "cross_full",
    "cross_tan",
    "bias_sq",
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mode", choices=["smoke", "physics"], required=True)
    p.add_argument("--d-values", type=str, default="16,20")
    p.add_argument(
        "--labels", type=str, default=",".join((prereg_labels.PRIMARY_LABEL,) + prereg_labels.SECONDARY_LABELS)
    )
    p.add_argument(
        "--geometry-root", type=str, default=None, help="dir holding 09_probe_facing_geometry_d{d}.npz (physics)"
    )
    p.add_argument("--record-path", type=str, default=str(DEFAULT_RECORD_PATH))
    p.add_argument("--threads", type=int, default=8)
    p.add_argument(
        "--device", type=str, default="cpu", help="torch device for the decoder fit and geometry (e.g. cuda)"
    )
    p.add_argument(
        "--deterministic",
        action="store_true",
        help="torch.use_deterministic_algorithms(True) + CUBLAS_WORKSPACE_CONFIG=:4096:8",
    )
    p.add_argument("--seed", type=int, default=20260905, help="smoke fixture seed only")
    p.add_argument("--n-permutations", type=int, default=None)
    p.add_argument(
        "--fit-seed",
        type=int,
        default=None,
        help="physics: refit the decoder with this torch init seed instead of loading stored geometry",
    )
    p.add_argument(
        "--hidden", type=str, default=None, help="physics: decoder hidden widths, e.g. 400,400,400 (with --fit-seed)"
    )
    p.add_argument("--geometry-out", type=str, default=None, help="physics: where to save the refit geometry npz")
    p.add_argument(
        "--parquet-path", type=str, default=None, help="physics: embeddings parquet (local path) for another encoder"
    )
    p.add_argument(
        "--embedding-column",
        type=str,
        default=None,
        help="physics: column name in that parquet (e.g. clip_base_galaxies)",
    )
    p.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="override the probe ridge alpha (sealed: 100); sensitivity to shrinkage",
    )
    p.add_argument(
        "--hessian-xfit",
        action="store_true",
        help="split each patch into halves; fit Hess_M y on one half, score local R^2 on the other",
    )
    p.add_argument(
        "--label-table",
        type=str,
        default=None,
        help="parquet of the label columns (LABEL_REPO@LABEL_REVISION shards, column-projected, concatenated in "
        "shard order) to read instead of streaming the shards over hf://; sha256 is recorded",
    )
    add_domain_args(p)
    return p


def run(cfg: SplitRunConfig) -> None:
    if cfg.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
    if cfg.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but CUDA is not available on this machine")
    gpu_name = torch.cuda.get_device_name(cfg.device) if cfg.device.startswith("cuda") else None
    if cfg.parquet_path:
        print(f"embeddings <- {cfg.data.embeddings.parquet_path} column {cfg.data.embeddings.column}")
    if cfg.alpha is not None:
        print(f"probe ridge alpha overridden -> {cfg.probe.alpha}")
    label_table_sha = None
    _frame = None  # the label table, read where the old runner installed its shim
    if cfg.label_table:
        import hashlib

        import pandas as pd

        label_table_sha = hashlib.sha256(open(cfg.label_table, "rb").read()).hexdigest()
        _frame = pd.read_parquet(cfg.label_table)
        print(f"label table <- {cfg.label_table} sha256 {label_table_sha[:16]} rows {len(_frame)}")
    assert runtime.applied_threads() == cfg.threads, (runtime.applied_threads(), cfg.threads)
    record_path = Path(cfg.record_path).resolve()
    for stem in PRODUCTION_STEMS:
        if record_path.name.startswith(stem):
            raise SystemExit(f"refusing to write to a Phase 9 production record path: {record_path}")
    n_perm = cfg.n_permutations if cfg.n_permutations is not None else (200 if cfg.mode == "smoke" else 2000)
    d_values = [int(v) for v in cfg.d_values.split(",")] if cfg.mode == "physics" else [SMOKE["d"]]
    geometry_root = Path(cfg.geometry_root) if cfg.geometry_root else output_root(cache_dir()) / "probe-facing"
    print(
        f"record -> {record_path}\nNOT PRE-REGISTERED; GATES NOTHING.\nmode={cfg.mode} d={d_values} n_perm={n_perm} geometry={geometry_root}"
    )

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
    X, labels, in_dim = data["X"], data["labels"], data["X"].shape[1]
    n = X.shape[0]
    k = cfg.anchors.k if cfg.mode == "physics" else SMOKE["k"]
    n_anchors = cfg.anchors.n_anchors if cfg.mode == "physics" else SMOKE["n_anchors"]
    ks = [kk for kk in cfg.anchors.multiscale_ks if kk <= k]
    append(
        {
            "experiment": EXPERIMENT,
            "row": "environment",
            "mode": cfg.mode,
            "timestamp": utc_now(),
            "repo_head": git_rev_parse(experiment_root().parent),
            "threads": cfg.threads,
            "d_values": d_values,
            "labels": list(labels),
            "n": n,
            "k": k,
            "n_anchors": n_anchors,
            "multiscale_ks": ks,
            "n_permutations": n_perm,
            "geometry_root": str(geometry_root),
            "columns": COLUMNS,
            "label_table": cfg.label_table,
            "label_table_sha256": label_table_sha,
            "fit_seed": cfg.fit_seed,
            "hidden": cfg.hidden,
            "alpha": cfg.probe.alpha,
            "hessian_xfit": cfg.hessian_xfit,
            "parquet_path": cfg.parquet_path,
            "embedding_column": cfg.embedding_column,
            "in_dim": int(data["X"].shape[1]),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "python": sys.version.split()[0],
            "pre_registered": False,
            "gates": "nothing",
            "device": cfg.device,
            "deterministic": cfg.deterministic,
            "gpu_name": gpu_name,
            "cuda_version": torch.version.cuda,
            **domain_env(cfg),
        },
        record_path,
    )

    split = anchor_indices(n, cfg.split.split_seed, cfg.split.holdout_fraction, n_anchors, cfg.anchors.anchor_seed)
    a = split["anchor_idx"]
    t0 = time.monotonic()
    panel = knn_panel(X, a, k)
    log_r = panel["log_knn_radius"]
    log_r_multi = np.column_stack([np.log(panel["distances"][:, kk - 1]) for kk in ks])
    print(f"[knn] k={k} anchors={n_anchors} {time.monotonic() - t0:.1f}s", flush=True)

    per_label: Dict[str, Dict[str, Any]] = {}
    for name, y in labels.items():
        y = np.asarray(y, dtype=np.float64)
        y_hat = oof_predictions_finite(X, y, cfg.probe.alpha, cfg.probe.n_folds, cfg.probe.fold_seed)
        loc = local_r2_panel(y, y_hat, panel["indices"], cfg.probe.min_finite)
        fin = np.isfinite(y)
        ridge = Ridge(alpha=cfg.probe.alpha).fit(X[fin], y[fin])
        per_label[name] = {
            "y": y,
            "r2": loc["r2"],
            "Z_sealed": np.column_stack([log_r, loc["local_label_variance"], loc["local_evaluation_count"]]),
            "Z_multi": np.column_stack([log_r_multi, loc["local_label_variance"], loc["local_evaluation_count"]]),
            "w": ridge.coef_.astype(np.float64),
            "b0": float(ridge.intercept_),
            "bias_sq": (y[a] - y_hat[a]) ** 2,
            "n_masked": int(loc["n_masked_anchors"]),
            "global_oof_r2": 1.0 - float(np.nansum((y - y_hat) ** 2) / np.nansum((y - np.nanmean(y)) ** 2)),
        }
        print(
            f"[probe] {name}: global OOF R2 {per_label[name]['global_oof_r2']:.3f}, masked anchors {loc['n_masked_anchors']}",
            flush=True,
        )

    for d in d_values:
        print("\n" + "=" * 78 + f"\nd={d}\n" + "=" * 78, flush=True)
        if cfg.mode == "physics" and cfg.fit_seed is not None:
            fit = fit_decoder(
                X,
                d,
                in_dim,
                cfg.ae.max_epochs,
                device=cfg.device,
                ae=cfg.ae,
                split=cfg.split,
                projection=cfg.geometry.projection,
            )
            with torch.no_grad():
                z_anchor = fit["model"].encode(
                    fit["x64"][torch.as_tensor(a, dtype=torch.long, device=fit["x64"].device)]
                )
            geo = decoder_geometry(fit["curvature_model"], z_anchor, forward_mode=geometry_forward_mode(cfg.device))
            geo = scored_geometry(geo, cfg.device)
            print(
                f"[geometry] refit seed={cfg.fit_seed} hidden={cfg.ae.hidden} var_explained={fit['var_explained']:.5f} fit {fit['wallclock_fit_s']:.0f}s",
                flush=True,
            )
            npz_sha = None
            if cfg.geometry_out:
                Path(cfg.geometry_out).mkdir(parents=True, exist_ok=True)
                out_npz = Path(cfg.geometry_out) / f"09_probe_facing_geometry_d{d}_seed{cfg.fit_seed}.npz"
                np.savez_compressed(
                    out_npz,
                    anchor_idx=a,
                    J=geo["J"].astype(np.float32),
                    Hess=geo["Hess"].astype(np.float32),
                    image=geo["image"].astype(np.float32),
                )
                import hashlib

                npz_sha = hashlib.sha256(out_npz.read_bytes()).hexdigest()
            append(
                {
                    "experiment": EXPERIMENT,
                    "row": "fit",
                    "mode": cfg.mode,
                    "d": d,
                    "fit_seed": cfg.fit_seed,
                    "hidden": list(cfg.ae.hidden),
                    "var_explained": fit["var_explained"],
                    "wallclock_fit_s": fit["wallclock_fit_s"],
                    "geometry_npz_sha256": npz_sha,
                    "timestamp": utc_now(),
                },
                record_path,
            )
        elif cfg.mode == "physics":
            path = geometry_root / f"09_probe_facing_geometry_d{d}.npz"
            z = np.load(path)
            assert np.array_equal(z["anchor_idx"], a), "anchor draw differs from the stored geometry"
            geo = geometry_from_arrays(z["J"], z["Hess"], z["image"])
            print(f"[geometry] loaded {path.name}", flush=True)
        else:
            fit = fit_decoder(
                X,
                d,
                in_dim,
                SMOKE_EPOCHS,
                device=cfg.device,
                ae=cfg.ae,
                split=cfg.split,
                projection=cfg.geometry.projection,
            )
            with torch.no_grad():
                z_anchor = fit["model"].encode(
                    fit["x64"][torch.as_tensor(a, dtype=torch.long, device=fit["x64"].device)]
                )
            geo = decoder_geometry(fit["curvature_model"], z_anchor, forward_mode=geometry_forward_mode(cfg.device))
            geo = scored_geometry(geo, cfg.device)
            print(f"[geometry] smoke decoder var_explained={fit['var_explained']:.4f}", flush=True)

        # local quadratics: label and the probe's own prediction, per label (the probe differs per label)
        targets: Dict[str, np.ndarray] = {}
        for name, L in per_label.items():
            targets[f"y:{name}"] = L["y"]
            targets[f"p:{name}"] = X @ L["w"]
        t0 = time.monotonic()
        lq = local_quadratics(X, a, panel["indices"], geo, targets, cfg.probe.min_finite)
        print(
            f"[quadratics] {len(targets)} targets x {n_anchors} anchors in {time.monotonic() - t0:.0f}s; "
            f"u_scale p50 {np.nanmedian(lq['u_scale']):.3g}",
            flush=True,
        )

        for name, L in per_label.items():
            sc = split_columns(geo, L["w"], L["b0"], lq["hess"][f"y:{name}"], lq["hess"][f"p:{name}"], d)
            cols = sc["cols"]
            cols["bias_sq"] = L["bias_sq"]
            r2 = L["r2"]
            rows = {}
            print(f"\n[d={d}] {name}: checks {', '.join(f'{k_}={v:+.3g}' for k_, v in sc['checks'].items())}")
            print(
                f"   quadratic fit R2 gain (label) p50 {np.nanmedian(lq['r2_quad'][f'y:{name}'] - lq['r2_lin'][f'y:{name}']):.3f}; "
                f"probe target quadratic R2 p50 {np.nanmedian(lq['r2_quad'][f'p:{name}']):.4f} (linear {np.nanmedian(lq['r2_lin'][f'p:{name}']):.4f})"
            )
            print(
                f"{'column':18s} {'raw rho':>8s} {'sealed':>8s} {'p':>7s} {'multi':>8s} {'p':>7s} | {'vs H_tan':>9s} {'vs log r':>9s} {'vs pf_full':>10s} {'median':>10s}"
            )
            for c in COLUMNS:
                x = cols[c]
                ps = partial_row(x, r2, L["Z_sealed"], n_perm)
                pm = partial_row(x, r2, L["Z_multi"], n_perm)
                rows[c] = {
                    "raw_rho": spearman_finite(x, r2),
                    "sealed": ps,
                    "multiscale": pm,
                    "rho_vs_H_tan_norm": spearman_finite(x, cols["H_tan_norm"]),
                    "rho_vs_log_r": spearman_finite(x, log_r),
                    "rho_vs_pf_full": spearman_finite(x, cols["pf_full"]),
                    "median": float(np.nanmedian(x)),
                }
                print(
                    f"{c:18s} {rows[c]['raw_rho']:+8.3f} {ps['partial']:+8.3f} {ps['p']:7.4f} {pm['partial']:+8.3f} {pm['p']:7.4f} | "
                    f"{rows[c]['rho_vs_H_tan_norm']:+9.3f} {rows[c]['rho_vs_log_r']:+9.3f} {rows[c]['rho_vs_pf_full']:+10.3f} {rows[c]['median']:10.4g}",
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
                    "global_oof_r2": L["global_oof_r2"],
                    "n_masked_anchors": L["n_masked"],
                    "local_r2_p05_p50_p95": [float(v) for v in np.nanpercentile(r2, [5, 50, 95])],
                    "checks": sc["checks"],
                    "u_scale_p50": float(np.nanmedian(lq["u_scale"])),
                    "label_quad_r2_gain_p50": float(
                        np.nanmedian(lq["r2_quad"][f"y:{name}"] - lq["r2_lin"][f"y:{name}"])
                    ),
                    "probe_quad_r2_p50": float(np.nanmedian(lq["r2_quad"][f"p:{name}"])),
                    "probe_lin_r2_p50": float(np.nanmedian(lq["r2_lin"][f"p:{name}"])),
                    "align_cos_full_p25_p50_p75": [
                        float(v) for v in np.nanpercentile(cols["align_cos_full"], [25, 50, 75])
                    ],
                    "align_cos_tan_p25_p50_p75": [
                        float(v) for v in np.nanpercentile(cols["align_cos_tan"], [25, 50, 75])
                    ],
                    "columns": rows,
                },
                record_path,
            )
        if cfg.hessian_xfit:
            rng = np.random.default_rng(20260913)
            idx = panel["indices"]
            perm = np.array([rng.permutation(idx.shape[1]) for _ in range(idx.shape[0])])
            half = idx.shape[1] // 2
            neigh_A = np.take_along_axis(idx, perm[:, :half], axis=1)
            neigh_B = np.take_along_axis(idx, perm[:, half:], axis=1)
            targets_y = {f"y:{name}": L["y"] for name, L in per_label.items()}
            lqA = local_quadratics(X, a, neigh_A, geo, targets_y, cfg.probe.min_finite)
            lqB = local_quadratics(X, a, neigh_B, geo, targets_y, cfg.probe.min_finite)

            def r2_half(y: np.ndarray, y_hat: np.ndarray, neigh: np.ndarray) -> np.ndarray:
                out = np.full(neigh.shape[0], np.nan)
                for i in range(neigh.shape[0]):
                    yy = y[neigh[i]]
                    hh = y_hat[neigh[i]]
                    m = np.isfinite(yy) & np.isfinite(hh)
                    if m.sum() >= cfg.probe.min_finite:
                        out[i] = 1.0 - float(
                            ((yy[m] - hh[m]) ** 2).sum() / max(((yy[m] - yy[m].mean()) ** 2).sum(), 1e-300)
                        )
                return out

            for name, L in per_label.items():
                y_hat = oof_predictions_finite(X, L["y"], cfg.probe.alpha, cfg.probe.n_folds, cfg.probe.fold_seed)
                r2A, r2B = r2_half(L["y"], y_hat, neigh_A), r2_half(L["y"], y_hat, neigh_B)
                HA, HB = lqA["hess"][f"y:{name}"], lqB["hess"][f"y:{name}"]
                scA = split_columns(geo, L["w"], L["b0"], HA, lq["hess"][f"p:{name}"], d)["cols"]
                scB = split_columns(geo, L["w"], L["b0"], HB, lq["hess"][f"p:{name}"], d)["cols"]
                rel = g_inner(HA, HB, geo["ginv"]) / np.maximum(
                    metric_norms(HA, geo["ginv"])["fro"] * metric_norms(HB, geo["ginv"])["fro"], 1e-300
                )
                xrows = {}
                for c in ("hess_mismatch_dec", "align_cos_tan", "hess_label"):
                    pAB = partial_row(scA[c], r2B, L["Z_multi"], n_perm)
                    pBA = partial_row(scB[c], r2A, L["Z_multi"], n_perm)
                    same = partial_row(scA[c], r2A, L["Z_multi"], n_perm)
                    xrows[c] = {"fitA_scoreB": pAB, "fitB_scoreA": pBA, "fitA_scoreA": same}
                    print(
                        f"[xfit d={d}] {name:16s} {c:18s} A->B {pAB['partial']:+.3f} (p={pAB['p']:.3f})  B->A {pBA['partial']:+.3f} (p={pBA['p']:.3f})  A->A {same['partial']:+.3f}",
                        flush=True,
                    )
                print(
                    f"[xfit d={d}] {name:16s} split-half Hessian cosine p25/p50/p75 {np.nanpercentile(rel, 25):+.2f}/{np.nanpercentile(rel, 50):+.2f}/{np.nanpercentile(rel, 75):+.2f}; "
                    f"rho(||Hess_A||,||Hess_B||) {spearman_finite(scA['hess_label'], scB['hess_label']):+.2f}; rho(r2_A, r2_B) {spearman_finite(r2A, r2B):+.2f}",
                    flush=True,
                )
                append(
                    {
                        "experiment": EXPERIMENT,
                        "row": "xfit",
                        "mode": cfg.mode,
                        "d": d,
                        "label": name,
                        "timestamp": utc_now(),
                        "half": int(half),
                        "hessian_split_half_cos_p25_p50_p75": [float(v) for v in np.nanpercentile(rel, [25, 50, 75])],
                        "rho_hess_norm_A_B": spearman_finite(scA["hess_label"], scB["hess_label"]),
                        "rho_r2_A_B": spearman_finite(r2A, r2B),
                        "columns": xrows,
                    },
                    record_path,
                )
    print("\nDONE")


def config_from_args(args: argparse.Namespace) -> SplitRunConfig:
    """The parsed flags and the values pfs's global assignments made, as config (spec 5.3). No IO."""
    data = data_config(
        args.labels,
        args.parquet_path,
        args.embedding_column,
        args.label_table,
        args.expected_rows,
        args.label_map,
        args.d_file_sha256,
        "local_install_time",
    )
    probe = ProbeConfig() if args.alpha is None else replace(ProbeConfig(), alpha=float(args.alpha))
    ae = AEConfig()
    if args.mode == "physics" and args.fit_seed is not None:  # pfs:335-338: physics refits only
        ae = replace(ae, torch_init_seed=int(args.fit_seed))
        if args.hidden:
            ae = replace(ae, hidden=tuple(int(v) for v in args.hidden.split(",")))
    return SplitRunConfig(
        mode=args.mode,
        d_values=args.d_values,
        labels=args.labels,
        geometry_root=args.geometry_root,
        record_path=args.record_path,
        threads=args.threads,
        device=args.device,
        deterministic=args.deterministic,
        seed=args.seed,
        n_permutations=args.n_permutations,
        fit_seed=args.fit_seed,
        hidden=args.hidden,
        geometry_out=args.geometry_out,
        parquet_path=args.parquet_path,
        embedding_column=args.embedding_column,
        alpha=args.alpha,
        hessian_xfit=args.hessian_xfit,
        label_table=args.label_table,
        expected_rows=args.expected_rows,
        label_map=args.label_map,
        d_file_sha256=args.d_file_sha256,
        data=data,
        runtime=RuntimeConfig(args.threads, args.device, args.deterministic),
        probe=probe,
        ae=ae,
    )


def main(argv: Optional[Sequence[str]] = None, prog: Optional[str] = None) -> None:
    """Parse, build the config, run. cli.py passes prog (the runner file's name), so --help and argparse errors read
    as they did; a runner file calls main() and argparse names that file itself."""
    parser = build_parser()
    if prog is not None:
        parser.prog = prog
    run(config_from_args(parser.parse_args(argv)))
