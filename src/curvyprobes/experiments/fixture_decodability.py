"""Curvature versus density on a known surface: the Phase 9 probe pipeline on the sphere fixture.

Moved from runners/09_fixture_probe_decodability_run.py (P3 step 10), whose docstring describes the experiment; that
file stays as its entry script. build_arg_parser, config_from_args (no IO) and run(cfg), whose body is the runner's main.
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch

from curvyprobes import fixtures, runtime
from curvyprobes.config import prereg_stats
from curvyprobes.config.schema import FixtureDecodabilityConfig, RuntimeConfig
from curvyprobes.data.sampling import anchor_indices
from curvyprobes.experiments.adjudication import exact_truth_at_anchors, score_ours
from curvyprobes.fixtures import (
    InSphereGenerator,
    draw_latents,
    generate_points,
    make_decodability_labels,
    weighted_subsample,
)
from curvyprobes.geometry.algebra import tangential
from curvyprobes.geometry.conventions import CURVATURE_CONVENTION
from curvyprobes.geometry.fidelity import measure_r_over_R
from curvyprobes.geometry.finite_difference import FD_STEP, fd_H_tan_norm
from curvyprobes.models.fit import fit_and_field_at_anchors
from curvyprobes.probes.panels import knn_panel, probe_outcome
from curvyprobes.stats import partial_row_with_raw, spearman_masked
from curvyprobes.storage.paths import default_record_path, experiment_root
from curvyprobes.storage.records import append, git_rev_parse, refuse_production_record, utc_now


EXPERIMENT = "fixture-probe-decodability"


DEFAULT_RECORD_PATH = default_record_path("09_fixture_probe_decodability.jsonl")


PRODUCTION_STEMS = ("09_physics_curvature", "09_instrument_adjudication")


FULL: Dict[str, Any] = {**fixtures.FIXTURE}


SMOKE: Dict[str, Any] = {**fixtures.SMOKE}


LABEL_NAMES = ("ambient_linear_null", "intrinsic_linear", "nonlinear")


COLUMN_NAMES = ("exact_point", "exact_patch", "decoder_H_tan")


def run_gamma(
    gamma: float,
    cfg: Dict[str, Any],
    pool: Dict[str, Any],
    G: Any,
    args: FixtureDecodabilityConfig,
    record_path: Path,
    max_epochs: int,
    n_perm: int,
) -> None:
    d, D, n, k, n_anchors = cfg["d"], cfg["D"], cfg["n"], cfg["k"], cfg["n_anchors"]
    print(
        "\n"
        + "=" * 78
        + f"\ngamma={gamma:+g}: weighted subsample of the pool, n={n}, d={d}, D={D}, k={k}, anchors={n_anchors}\n"
        + "=" * 78,
        flush=True,
    )
    rng = np.random.default_rng(args.seed + 100 + int(round(10 * gamma)))
    sel = weighted_subsample(pool["H_tan_norm"], gamma, n, rng)
    z = pool["z"][sel]
    H_fd = pool["H_tan_norm"][sel]
    X = generate_points(G, z)

    split = anchor_indices(n, args.split.split_seed, args.split.holdout_fraction, n_anchors, args.anchors.anchor_seed)
    a = split["anchor_idx"]
    panel = knn_panel(X, a, k)
    log_r = panel["log_knn_radius"]
    rr = measure_r_over_R(X, panel["distances"][:, -1])

    t0 = time.monotonic()
    truth = exact_truth_at_anchors(G, z[a])
    t_truth = time.monotonic() - t0
    fd_vs_auto_rel = np.abs(H_fd[a] - truth["H_tan_norm"]) / np.maximum(truth["H_tan_norm"], 1e-12)
    print(
        f"truth at anchors {t_truth:.1f}s; FD vs autodiff ||H_tan||: max rel err {fd_vs_auto_rel.max():.2e}, "
        f"rank rho {spearman_masked(H_fd[a], truth['H_tan_norm']):.6f}; FD H_rad max|.+d| {np.max(np.abs(pool['H_rad'][sel][a] + d)):.2e}"
    )

    columns: Dict[str, np.ndarray] = {
        "exact_point": truth["H_tan_norm"],
        "exact_patch": H_fd[panel["indices"]].mean(axis=1),
    }
    fit_info: Dict[str, Any] = {}
    if not args.skip_decoder:
        print(f"[decoder] fit_and_field_at_anchors d={d} in_dim={D} max_epochs={max_epochs} ...", flush=True)
        ours = fit_and_field_at_anchors(
            X,
            d,
            a,
            in_dim=D,
            hidden=args.ae.hidden,
            activation=args.ae.activation,
            train_cfg=args.ae.train.as_cfg(max_epochs),
            max_epochs=max_epochs,
            torch_init_seed=args.ae.torch_init_seed,
            split_seed=args.split.split_seed,
            holdout_fraction=args.split.holdout_fraction,
            projection=args.geometry.projection,
        )
        columns["decoder_H_tan"] = np.linalg.norm(tangential(ours["H_vec"], ours["image"]), axis=1)
        fit_info["decoder"] = {
            "var_explained": float(ours["var_explained"]),
            "wallclock_fit_s": float(ours["wallclock_fit_s"]),
            "wallclock_field_s": float(ours["wallclock_field_s"]),
            "max_epochs": max_epochs,
            "metric_condition_number_p50_p95": [
                float(v) for v in np.percentile(ours["metric_condition_number"], [50, 95])
            ],
            "fidelity_vs_truth": score_ours(tangential(ours["H_vec"], ours["image"]), truth["H_tan_vec"], log_r),
        }
        print(
            f"[decoder] var_explained={ours['var_explained']:.5f} fit {ours['wallclock_fit_s']:.0f}s; "
            f"rank vs truth {fit_info['decoder']['fidelity_vs_truth']['rank_spearman_rho']:.3f}",
            flush=True,
        )

    coupling = {name: spearman_masked(col, log_r) for name, col in columns.items()}
    cross = {
        f"{p}_vs_{q}": spearman_masked(columns[p], columns[q])
        for i, p in enumerate(columns)
        for q in list(columns)[i + 1 :]
    }
    sample_row = {
        "experiment": EXPERIMENT,
        "row": "sample",
        "mode": args.mode,
        "gamma": gamma,
        "timestamp": utc_now(),
        "d": d,
        "D": D,
        "n": n,
        "k": k,
        "n_anchors": n_anchors,
        "pool_size": int(pool["z"].shape[0]),
        **{f"regime_{k_}": v for k_, v in rr.items()},
        "truth_H_tan_norm_p05_p50_p95": [float(v) for v in np.percentile(truth["H_tan_norm"], [5, 50, 95])],
        "sample_H_tan_norm_fd_p05_p50_p95": [float(v) for v in np.percentile(H_fd, [5, 50, 95])],
        "fd_vs_autodiff_max_rel_err": float(fd_vs_auto_rel.max()),
        "fd_vs_autodiff_rank_rho": spearman_masked(H_fd[a], truth["H_tan_norm"]),
        "truth_max_abs_H_rad_plus_d": float(truth["max_abs_H_rad_plus_d"]),
        "wallclock_truth_s": t_truth,
        "coupling_rho_vs_log_knn_radius": coupling,
        "column_cross_rank_rho": cross,
        "fit_info": fit_info,
    }
    append(sample_row, record_path)
    print("coupling rho(column, log r): " + "  ".join(f"{k_}={v:+.3f}" for k_, v in coupling.items()))
    print("cross-column rank rho:       " + "  ".join(f"{k_}={v:+.3f}" for k_, v in cross.items()))

    labels = make_decodability_labels(z, X, np.random.default_rng(args.seed + 7))
    hdr = f"{'label':22s} {'global R2':>9s} {'r2 p05/p50':>13s} | " + " | ".join(f"{c:>21s}" for c in columns)
    print("\n" + hdr)
    for name in LABEL_NAMES:
        out = probe_outcome(X, labels[name], panel, args.probe)
        cells = []
        for col_name, col in columns.items():
            pr = partial_row_with_raw(col, out["r2"], out["Z"], n_perm)
            append(
                {
                    "experiment": EXPERIMENT,
                    "row": "partial",
                    "mode": args.mode,
                    "gamma": gamma,
                    "label": name,
                    "column": col_name,
                    "timestamp": utc_now(),
                    "global_oof_r2": out["global_oof_r2"],
                    "local_r2_p05_p50_p95": [float(v) for v in np.nanpercentile(out["r2"], [5, 50, 95])],
                    "n_masked_anchors": out["n_masked"],
                    "coupling_rho_vs_log_knn_radius": coupling[col_name],
                    **pr,
                },
                record_path,
            )
            cells.append(
                f"{pr['raw_rho']:+6.3f} {pr['partial']:+7.3f} p={pr['p']:.4f}"
                if not pr["undefined"]
                else f"{'undefined':>21s}"
            )
        q = np.nanpercentile(out["r2"], [5, 50])
        print(f"{name:22s} {out['global_oof_r2']:9.3f} {q[0]:6.3f}/{q[1]:6.3f} | " + " | ".join(cells), flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mode", choices=["smoke", "full"], required=True)
    p.add_argument("--gammas", type=str, default="-1,0,1", help="comma-separated density exponents")
    p.add_argument("--pool-multiple", type=int, default=3, help="pool size as a multiple of n")
    p.add_argument("--skip-decoder", action="store_true")
    p.add_argument("--record-path", type=str, default=str(DEFAULT_RECORD_PATH))
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument(
        "--seed", type=int, default=20260905, help="fixture seed; the generator is the adjudication generator"
    )
    p.add_argument("--max-epochs", type=int, default=None)
    p.add_argument(
        "--n-permutations",
        type=int,
        default=None,
        help=f"default frozen N_PERMUTATIONS={prereg_stats.N_PERMUTATIONS} (smoke: 200)",
    )
    return p


def run(args: FixtureDecodabilityConfig) -> None:
    assert runtime.applied_threads() == args.threads, (runtime.applied_threads(), args.threads)
    record_path = Path(args.record_path).resolve()
    refuse_production_record(record_path, PRODUCTION_STEMS)
    cfg = SMOKE if args.mode == "smoke" else FULL
    max_epochs = (
        args.max_epochs
        if args.max_epochs is not None
        else (fixtures.SMOKE_EPOCHS if args.mode == "smoke" else args.ae.max_epochs)
    )
    n_perm = (
        args.n_permutations
        if args.n_permutations is not None
        else (200 if args.mode == "smoke" else prereg_stats.N_PERMUTATIONS)
    )
    gammas = [float(g) for g in args.gammas.split(",")]
    print(
        f"record -> {record_path}\nNOT PRE-REGISTERED; GATES NOTHING.\nmode={args.mode} gammas={gammas} max_epochs={max_epochs} n_perm={n_perm}"
    )

    append(
        {
            "experiment": EXPERIMENT,
            "row": "environment",
            "mode": args.mode,
            "timestamp": utc_now(),
            "repo_head": git_rev_parse(experiment_root().parent),
            "threads": args.threads,
            "device": args.device,
            "seed": args.seed,
            "gammas": gammas,
            "pool_multiple": args.pool_multiple,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "python": sys.version.split()[0],
            "decoder_image_projection": args.geometry.projection,
            "curvature_convention": CURVATURE_CONVENTION,
            "fd_step": FD_STEP,
            "label_names": LABEL_NAMES,
            "pre_registered": False,
            "gates": "nothing",
        },
        record_path,
    )

    d, D = cfg["d"], cfg["D"]
    G = InSphereGenerator(d, D, cfg["a"], cfg["bump_widths"], cfg["bump_amps"], seed=args.seed)
    n_pool = args.pool_multiple * cfg["n"]
    z_pool = draw_latents(n_pool, d, cfg["scale_choices"], cfg["scale_probs"], seed=args.seed + 1)
    t0 = time.monotonic()
    fd = fd_H_tan_norm(G, z_pool)
    print(
        f"pool: {n_pool} latents, FD ||H_tan|| in {time.monotonic() - t0:.1f}s; p05/p50/p95 = "
        f"{np.percentile(fd['H_tan_norm'], [5, 50, 95]).round(4)}; max|H_rad + d| = {np.max(np.abs(fd['H_rad'] + d)):.2e}",
        flush=True,
    )
    pool = {"z": z_pool, **fd}

    for gamma in gammas:
        run_gamma(gamma, cfg, pool, G, args, record_path, max_epochs, n_perm)
    print("\nDONE")


def config_from_args(args: argparse.Namespace) -> FixtureDecodabilityConfig:
    return FixtureDecodabilityConfig(
        mode=args.mode,
        gammas=args.gammas,
        pool_multiple=args.pool_multiple,
        skip_decoder=args.skip_decoder,
        record_path=args.record_path,
        threads=args.threads,
        device=args.device,
        seed=args.seed,
        max_epochs=args.max_epochs,
        n_permutations=args.n_permutations,
        runtime=RuntimeConfig(args.threads, args.device),
    )


def main(argv: Optional[Sequence[str]] = None, prog: Optional[str] = None) -> None:
    """Parse, build the config, run. cli.py passes prog (the runner file's name), so --help and argparse errors read
    as they did; a runner file calls main() and argparse names that file itself."""
    parser = build_arg_parser()
    if prog is not None:
        parser.prog = prog
    run(config_from_args(parser.parse_args(argv)))
