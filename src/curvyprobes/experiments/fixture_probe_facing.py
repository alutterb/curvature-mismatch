"""Probe-facing curvature on the sphere fixture: the local-residual theorem, term by term.

Moved from runners/09_fixture_probe_facing_run.py (P3 step 10), whose docstring describes the experiment; that file stays
as its entry script. build_parser, config_from_args (no IO) and run(cfg), whose body is the runner's main.
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

from curvyprobes import runtime
from curvyprobes.config.schema import FixtureProbeFacingConfig, RuntimeConfig
from curvyprobes.data.sampling import anchor_indices
from curvyprobes.experiments import fixture_decodability as fx
from curvyprobes.fixtures import (
    InSphereGenerator,
    draw_latents,
    generate_points,
    label_derivatives,
    make_decodability_labels,
    weighted_subsample,
)
from curvyprobes.geometry.finite_difference import fd_geometry, fd_H_tan_norm
from curvyprobes.probes.panels import knn_panel, probe_outcome
from curvyprobes.probes.probe_facing import probe_facing_columns
from curvyprobes.stats import partial_row_with_raw, spearman_masked
from curvyprobes.storage.paths import default_record_path, experiment_root
from curvyprobes.storage.records import append, git_rev_parse, refuse_production_record, utc_now


EXPERIMENT = "fixture-probe-facing"


DEFAULT_RECORD_PATH = default_record_path("09_fixture_probe_facing.jsonl")


COLUMNS = (
    "exact_H_tan",
    "pf_curv",
    "pf_trace_tan",
    "pf_trace_rad",
    "hess_mismatch",
    "grad_mismatch",
    "bias_sq",
    "pred_resid",
    "pred_local_r2",
)


def run_gamma(
    gamma: float,
    cfg: Dict[str, Any],
    pool: Dict[str, Any],
    G: Any,
    args: FixtureProbeFacingConfig,
    record_path: Path,
    n_perm: int,
) -> None:
    d, D, n, k, n_anchors = cfg["d"], cfg["D"], cfg["n"], cfg["k"], cfg["n_anchors"]
    print(
        "\n" + "=" * 78 + f"\ngamma={gamma:+g}: n={n}, d={d}, D={D}, k={k}, anchors={n_anchors}\n" + "=" * 78,
        flush=True,
    )
    rng = np.random.default_rng(args.seed + 100 + int(round(10 * gamma)))  # identical to the fixture runner
    sel = weighted_subsample(pool["H_tan_norm"], gamma, n, rng)
    z = pool["z"][sel]
    X = generate_points(G, z)
    split = anchor_indices(n, args.split.split_seed, args.split.holdout_fraction, n_anchors, args.anchors.anchor_seed)
    a = split["anchor_idx"]
    panel = knn_panel(X, a, k)
    log_r = panel["log_knn_radius"]
    r_k = panel["distances"][:, -1]

    geo = fd_geometry(G, z[a])
    Q = G.Q.numpy()
    Qt18 = Q.T[: d + 2]  # rows: unrotated coords
    x18 = geo["x0"]
    assert np.max(np.abs(x18 - (Qt18 @ X[a].T).T)) < 1e-9
    H_fd_norm = np.linalg.norm(geo["H"] - np.einsum("ba,ba->b", geo["H"], x18)[:, None] * x18, axis=1)
    print(
        f"geometry at anchors: FD ||H_tan|| vs pool FD rank {spearmanr(H_fd_norm, pool['H_tan_norm'][sel][a]).statistic:.6f}; "
        f"H_rad max|.+d| {np.max(np.abs(np.einsum('ba,ba->b', geo['H'], x18) + d)):.2e}; "
        f"coupling rho(||H_tan||, log r) = {spearmanr(H_fd_norm, log_r).statistic:+.3f}",
        flush=True,
    )

    # labels exactly as the fixture runner draws them
    lrng = np.random.default_rng(args.seed + 7)
    a1 = lrng.standard_normal(d)
    a1 /= np.linalg.norm(a1)
    a2 = lrng.standard_normal(d)
    a2 /= np.linalg.norm(a2)
    w_true = lrng.standard_normal(D)
    w_true /= np.linalg.norm(w_true)
    labels = make_decodability_labels(z, X, np.random.default_rng(args.seed + 7))

    for name in args.labels.split(","):
        y = labels[name]
        out = probe_outcome(X, y, panel, args.probe)
        r2, Z = out["r2"], out["Z"]
        ridge = Ridge(alpha=args.probe.alpha).fit(X, y)
        w18 = Qt18 @ ridge.coef_
        lab = label_derivatives(name, z[a], X[a], geo, Qt18, a1, a2, w_true)
        cols = probe_facing_columns(geo, w18, float(ridge.intercept_), y[a], x18, lab, r_k, d)
        m = np.isfinite(r2)
        rho_r2 = {c: spearman_masked(cols[c][m], r2[m]) for c in COLUMNS}
        rho_H = {c: spearman_masked(cols[c], cols["exact_H_tan"]) for c in COLUMNS}
        rho_logr = {c: spearman_masked(cols[c], log_r) for c in COLUMNS}
        partials = {c: partial_row_with_raw(cols[c], r2, Z, n_perm) for c in COLUMNS}
        wn_frac = float(
            np.median(
                np.linalg.norm(
                    w18[None, :]
                    - np.einsum("bai,bij,bj->ba", geo["J"], geo["ginv"], np.einsum("bai,a->bi", geo["J"], w18)),
                    axis=1,
                )
            )
            / np.linalg.norm(w18)
        )
        print(
            f"\n[{name}] global OOF R2 {out['global_oof_r2']:.3f}; local R2 p05/p50 {np.nanpercentile(r2, 5):.3f}/{np.nanpercentile(r2, 50):.3f}; "
            f"|w_N|/|w| median {wn_frac:.3f}; theorem check rho(pred_local_r2, measured local R2) = {rho_r2['pred_local_r2']:+.3f}"
        )
        print(
            f"{'column':15s} {'rho vs R2':>10s} {'partial':>8s} {'p':>8s} | {'rho vs ||H_tan||':>16s} {'rho vs log r':>12s} | {'p50':>10s}"
        )
        for c in COLUMNS:
            pr = partials[c]
            print(
                f"{c:15s} {rho_r2[c]:+10.3f} {pr['partial']:+8.3f} {pr['p']:8.4f} | {rho_H[c]:+16.3f} {rho_logr[c]:+12.3f} | {np.nanmedian(cols[c]):10.4g}"
            )
        append(
            {
                "experiment": EXPERIMENT,
                "row": "result",
                "mode": args.mode,
                "gamma": gamma,
                "label": name,
                "timestamp": utc_now(),
                "d": d,
                "D": D,
                "n": n,
                "k": k,
                "n_anchors": n_anchors,
                "global_oof_r2": out["global_oof_r2"],
                "local_r2_p05_p50_p95": [float(v) for v in np.nanpercentile(r2, [5, 50, 95])],
                "coupling_rho_H_tan_log_r": spearman_masked(cols["exact_H_tan"], log_r),
                "w_N_fraction_median": wn_frac,
                "rho_vs_local_r2": rho_r2,
                "rho_vs_exact_H_tan": rho_H,
                "rho_vs_log_r": rho_logr,
                "partials": {c: {k_: v for k_, v in partials[c].items() if k_ != "reason"} for c in COLUMNS},
                "column_medians": {c: float(np.nanmedian(cols[c])) for c in COLUMNS},
                "s2_p50": float(np.median(cols["_s2"])),
            },
            record_path,
        )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mode", choices=["smoke", "full"], required=True)
    p.add_argument("--gammas", type=str, default="-1,0,0.4,0.6,0.8,1")
    p.add_argument("--labels", type=str, default="intrinsic_linear,nonlinear,ambient_linear_null")
    p.add_argument("--pool-multiple", type=int, default=3)
    p.add_argument("--record-path", type=str, default=str(DEFAULT_RECORD_PATH))
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=20260905)
    p.add_argument("--n-permutations", type=int, default=None)
    return p


def run(args: FixtureProbeFacingConfig) -> None:
    assert runtime.applied_threads() == args.threads, (runtime.applied_threads(), args.threads)
    record_path = Path(args.record_path).resolve()
    refuse_production_record(record_path, fx.PRODUCTION_STEMS)
    cfg = fx.SMOKE if args.mode == "smoke" else fx.FULL
    n_perm = args.n_permutations if args.n_permutations is not None else (200 if args.mode == "smoke" else 2000)
    gammas = [float(g) for g in args.gammas.split(",")]
    print(
        f"record -> {record_path}\nNOT PRE-REGISTERED; GATES NOTHING.\nmode={args.mode} gammas={gammas} n_perm={n_perm}"
    )
    append(
        {
            "experiment": EXPERIMENT,
            "row": "environment",
            "mode": args.mode,
            "timestamp": utc_now(),
            "repo_head": git_rev_parse(experiment_root().parent),
            "threads": args.threads,
            "seed": args.seed,
            "gammas": gammas,
            "n_permutations": n_perm,
            "numpy": np.__version__,
            "python": sys.version.split()[0],
            "fd_step": fx.FD_STEP,  # type: ignore[attr-defined]
            "columns": COLUMNS,
            "pre_registered": False,
            "gates": "nothing",
        },
        record_path,
    )
    d, D = cfg["d"], cfg["D"]
    G = InSphereGenerator(d, D, cfg["a"], cfg["bump_widths"], cfg["bump_amps"], seed=args.seed)
    z_pool = draw_latents(
        args.pool_multiple * cfg["n"],
        d,
        cfg["scale_choices"],
        cfg["scale_probs"],
        seed=args.seed + 1,
    )
    t0 = time.monotonic()
    pool = {"z": z_pool, **fd_H_tan_norm(G, z_pool)}
    print(f"pool: {len(z_pool)} latents, FD ||H_tan|| in {time.monotonic() - t0:.1f}s", flush=True)
    for gamma in gammas:
        run_gamma(gamma, cfg, pool, G, args, record_path, n_perm)
    print("\nDONE")


def config_from_args(args: argparse.Namespace) -> FixtureProbeFacingConfig:
    return FixtureProbeFacingConfig(
        mode=args.mode,
        gammas=args.gammas,
        labels=args.labels,
        pool_multiple=args.pool_multiple,
        record_path=args.record_path,
        threads=args.threads,
        seed=args.seed,
        n_permutations=args.n_permutations,
        runtime=RuntimeConfig(args.threads),
    )


def main(argv: Optional[Sequence[str]] = None, prog: Optional[str] = None) -> None:
    """Parse, build the config, run. cli.py passes prog (the runner file's name), so --help and argparse errors read
    as they did; a runner file calls main() and argparse names that file itself."""
    parser = build_parser()
    if prog is not None:
        parser.prog = prog
    run(config_from_args(parser.parse_args(argv)))
