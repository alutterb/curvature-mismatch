"""Probe-facing curvature on the Physics anchors: <w_N, II> from the decoder instrument against local R^2.

Moved from runners/09_physics_probe_facing_run.py (P3 step 10), whose docstring describes the experiment; that file stays
as its entry script. build_parser, config_from_args (no IO) and run(cfg), whose body is the runner's main.
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch
from sklearn.linear_model import Ridge

from curvyprobes import runtime
from curvyprobes.config import prereg_labels, prereg_stats
from curvyprobes.config.schema import ProbeFacingConfig, RuntimeConfig, data_config
from curvyprobes.data.embeddings import physics_readers
from curvyprobes.data.labels import load_physics
from curvyprobes.data.sampling import anchor_indices
from curvyprobes.fixtures import SMOKE, SMOKE_EPOCHS, load_smoke
from curvyprobes.geometry.algebra import decompose_radial_tangential
from curvyprobes.geometry.conventions import CURVATURE_CONVENTION
from curvyprobes.geometry.decoder import decoder_geometry, plain_decoder_curvature
from curvyprobes.models.fit import fit_decoder
from curvyprobes.probes.panels import knn_panel, local_r2_panel
from curvyprobes.probes.probe_facing import decoder_probe_facing
from curvyprobes.probes.ridge import oof_predictions_finite
from curvyprobes.stats import partial_row, spearman_finite
from curvyprobes.storage.paths import cache_dir, default_record_path, experiment_root, output_root
from curvyprobes.storage.records import append, git_rev_parse, utc_now


EXPERIMENT = "physics-probe-facing"


DEFAULT_RECORD_PATH = default_record_path("09_physics_probe_facing.jsonl")


PRODUCTION_STEMS = ("09_physics_curvature", "09_instrument_adjudication")


def run(cfg: ProbeFacingConfig) -> None:
    assert runtime.applied_threads() == cfg.threads, (runtime.applied_threads(), cfg.threads)
    record_path = Path(cfg.record_path).resolve()
    for stem in PRODUCTION_STEMS:
        if record_path.name.startswith(stem):
            raise SystemExit(f"refusing to write to a Phase 9 production record path: {record_path}")
    n_perm = cfg.n_permutations if cfg.n_permutations is not None else (200 if cfg.mode == "smoke" else 2000)
    max_epochs = (
        cfg.max_epochs if cfg.max_epochs is not None else (SMOKE_EPOCHS if cfg.mode == "smoke" else cfg.ae.max_epochs)
    )
    d_values = [int(v) for v in cfg.d_values.split(",")] if cfg.mode == "physics" else [SMOKE["d"]]
    out_root = output_root(cache_dir()) / "probe-facing"
    out_root.mkdir(parents=True, exist_ok=True)
    print(
        f"record -> {record_path}\nNOT PRE-REGISTERED; GATES NOTHING.\nmode={cfg.mode} d={d_values} max_epochs={max_epochs} n_perm={n_perm} out={out_root}"
    )

    data = (
        load_physics(
            cfg.labels,
            *physics_readers(cfg.data),
            dict(cfg.data.labels.column_map),
            cfg.data.labels.sentinels,
            cfg.data.assumed_offset,
            prereg_stats.AE_IN_DIM,
            cfg.data.labels.revision,
        )
        if cfg.mode == "physics"
        else load_smoke(cfg)
    )
    X, labels, in_dim = data["X"], data["labels"], data["in_dim"]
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
            "device": cfg.device,
            "d_values": d_values,
            "labels": list(labels),
            "n": n,
            "k": k,
            "n_anchors": n_anchors,
            "multiscale_ks": ks,
            "n_permutations": n_perm,
            "max_epochs": max_epochs,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "python": sys.version.split()[0],
            "decoder_image_projection": cfg.geometry.projection,
            "curvature_convention": CURVATURE_CONVENTION,
            "pre_registered": False,
            "gates": "nothing",
        },
        record_path,
    )

    split = anchor_indices(n, cfg.split.split_seed, cfg.split.holdout_fraction, n_anchors, cfg.anchors.anchor_seed)
    a = split["anchor_idx"]
    t0 = time.monotonic()
    panel = knn_panel(X, a, k)
    log_r = panel["log_knn_radius"]
    log_r_multi = np.column_stack([np.log(panel["distances"][:, kk - 1]) for kk in ks])
    print(f"[knn] k={k} anchors={n_anchors} {time.monotonic() - t0:.1f}s; multiscale ks={ks}", flush=True)

    # per label: outcome, controls, probe weight, bias at the anchor
    per_label: Dict[str, Dict[str, Any]] = {}
    for name, y in labels.items():
        y = np.asarray(y, dtype=np.float64)
        y_hat = oof_predictions_finite(X, y, cfg.probe.alpha, cfg.probe.n_folds, cfg.probe.fold_seed)
        loc = local_r2_panel(y, y_hat, panel["indices"], cfg.probe.min_finite)
        Z_sealed = np.column_stack([log_r, loc["local_label_variance"], loc["local_evaluation_count"]])
        Z_multi = np.column_stack([log_r_multi, loc["local_label_variance"], loc["local_evaluation_count"]])
        fin = np.isfinite(y)
        ridge = Ridge(alpha=cfg.probe.alpha).fit(X[fin], y[fin])
        per_label[name] = {
            "r2": loc["r2"],
            "Z_sealed": Z_sealed,
            "Z_multi": Z_multi,
            "w": ridge.coef_.astype(np.float64),
            "bias_sq": (y[a] - y_hat[a]) ** 2,
            "n_masked": int(loc["n_masked_anchors"]),
            "global_oof_r2": 1.0 - float(np.nansum((y - y_hat) ** 2) / np.nansum((y - np.nanmean(y)) ** 2)),
        }
        print(
            f"[probe] {name}: global OOF R2 {per_label[name]['global_oof_r2']:.3f}, masked anchors {loc['n_masked_anchors']}, "
            f"local R2 p05/p50 {np.nanpercentile(loc['r2'], 5):.3f}/{np.nanpercentile(loc['r2'], 50):.3f}",
            flush=True,
        )

    for d in d_values:
        print("\n" + "=" * 78 + f"\nd={d}\n" + "=" * 78, flush=True)
        fit = fit_decoder(X, d, in_dim, max_epochs, ae=cfg.ae, split=cfg.split, projection=cfg.geometry.projection)
        with torch.no_grad():
            z_anchor = fit["model"].encode(fit["x64"][torch.as_tensor(a, dtype=torch.long)])
        t0 = time.monotonic()
        geo = decoder_geometry(fit["curvature_model"], z_anchor)
        t_geo = time.monotonic() - t0
        sealed = plain_decoder_curvature(fit["curvature_model"], z_anchor)
        H_sealed = sealed["H_vec"].detach().cpu().numpy()
        cos_check = float(
            np.median(
                np.einsum("ba,ba->b", geo["H"], H_sealed)
                / (np.linalg.norm(geo["H"], axis=1) * np.linalg.norm(H_sealed, axis=1))
            )
        )
        dec = decompose_radial_tangential(H_sealed, geo["image"], cfg.geometry.min_image_norm)
        print(
            f"[decoder] var_explained={fit['var_explained']:.5f} fit {fit['wallclock_fit_s']:.0f}s; geometry {t_geo:.0f}s; "
            f"median cos(H_geo, H_sealed)={cos_check:.9f}; H_rad median {np.nanmedian(dec['H_rad']):.4f}; cond(g) p50/p95 "
            f"{np.percentile(geo['cond_g'], 50):.2f}/{np.percentile(geo['cond_g'], 95):.2f}",
            flush=True,
        )
        np.savez_compressed(
            out_root / f"09_probe_facing_geometry_d{d}.npz",
            anchor_idx=a,
            J=geo["J"].astype(np.float32),
            Hess=geo["Hess"].astype(np.float32),
            image=geo["image"].astype(np.float32),
            z_anchor=z_anchor.detach().cpu().numpy(),
        )

        append(
            {
                "experiment": EXPERIMENT,
                "row": "fit",
                "mode": cfg.mode,
                "d": d,
                "timestamp": utc_now(),
                "var_explained": fit["var_explained"],
                "wallclock_fit_s": fit["wallclock_fit_s"],
                "wallclock_geometry_s": t_geo,
                "median_cos_H_geo_vs_sealed": cos_check,
                "H_rad_median": float(np.nanmedian(dec["H_rad"])),
                "cond_g_p50_p95": [float(np.percentile(geo["cond_g"], q)) for q in (50, 95)],
            },
            record_path,
        )

        for name, L in per_label.items():
            cols: Dict[str, np.ndarray] = {"H_tan_norm": dec["H_tan_norm"]}
            dpf = decoder_probe_facing(geo, L["w"], d)
            cols.update({c: dpf[c] for c in ("pf_curv_dec", "pf_trace_tan_dec", "pf_trace_rad_dec")})
            cols["bias_sq"] = L["bias_sq"]
            r2 = L["r2"]
            rows = {}
            print(
                f"\n[d={d}] {name}: global OOF R2 {L['global_oof_r2']:.3f}; |w_N|/|w| median (decoder frame) "
                f"{np.median(dpf['w_N_norm']) / np.linalg.norm(L['w']):.3f}"
            )
            print(
                f"{'column':18s} {'raw rho':>8s} {'sealed':>8s} {'p':>7s} {'multi':>8s} {'p':>7s} | {'vs H_tan':>9s} {'vs log r':>9s} {'vs pf_dec':>10s}"
            )
            for c, x in cols.items():
                ps = partial_row(x, r2, L["Z_sealed"], n_perm)
                pm = partial_row(x, r2, L["Z_multi"], n_perm)
                rows[c] = {
                    "raw_rho": spearman_finite(x, r2),
                    "sealed": ps,
                    "multiscale": pm,
                    "rho_vs_H_tan_norm": spearman_finite(x, dec["H_tan_norm"]),
                    "rho_vs_log_r": spearman_finite(x, log_r),
                    "rho_vs_pf_curv_dec": spearman_finite(x, cols["pf_curv_dec"]),
                    "median": float(np.nanmedian(x)),
                }
                print(
                    f"{c:18s} {rows[c]['raw_rho']:+8.3f} {ps['partial']:+8.3f} {ps['p']:7.4f} {pm['partial']:+8.3f} {pm['p']:7.4f} | "
                    f"{rows[c]['rho_vs_H_tan_norm']:+9.3f} {rows[c]['rho_vs_log_r']:+9.3f} {rows[c]['rho_vs_pf_curv_dec']:+10.3f}",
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
                    "w_N_fraction_median_decoder": float(np.median(dpf["w_N_norm"]) / np.linalg.norm(L["w"])),
                    "columns": rows,
                },
                record_path,
            )
    print("\nDONE")


def build_parser() -> argparse.ArgumentParser:
    """ppf's parser, built inside its main (ppf:208-217), with the same flags and defaults."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mode", choices=["smoke", "physics"], required=True)
    p.add_argument("--d-values", type=str, default="16,20")
    p.add_argument(
        "--labels", type=str, default=",".join((prereg_labels.PRIMARY_LABEL,) + prereg_labels.SECONDARY_LABELS)
    )
    p.add_argument("--record-path", type=str, default=str(DEFAULT_RECORD_PATH))
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--seed", type=int, default=20260905, help="smoke fixture seed only")
    p.add_argument("--max-epochs", type=int, default=None)
    p.add_argument("--n-permutations", type=int, default=None)
    return p


def config_from_args(args: argparse.Namespace) -> ProbeFacingConfig:
    data = data_config(args.labels, None, None, None, None, "galaxy", None, "local_call_time")
    return ProbeFacingConfig(
        mode=args.mode,
        d_values=args.d_values,
        labels=args.labels,
        record_path=args.record_path,
        threads=args.threads,
        device=args.device,
        seed=args.seed,
        max_epochs=args.max_epochs,
        n_permutations=args.n_permutations,
        data=data,
        runtime=RuntimeConfig(args.threads, args.device),
    )


def main(argv: Optional[Sequence[str]] = None, prog: Optional[str] = None) -> None:
    """Parse, build the config, run. cli.py passes prog (the runner file's name), so --help and argparse errors read
    as they did; a runner file calls main() and argparse names that file itself."""
    parser = build_parser()
    if prog is not None:
        parser.prog = prog
    run(config_from_args(parser.parse_args(argv)))
