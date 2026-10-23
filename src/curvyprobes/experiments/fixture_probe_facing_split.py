"""Probe-facing curvature on the sphere fixture, decomposed into in-sphere and radial parts, with alignment.

Moved from runners/09_fixture_probe_facing_split_run.py (P3 step 10), whose docstring describes the experiment; that file
stays as its entry script. build_parser, config_from_args (no IO) and run(cfg), whose body is the runner's main.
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
from curvyprobes.config.schema import FixtureProbeFacingSplitConfig, RuntimeConfig
from curvyprobes.data.sampling import anchor_indices
from curvyprobes.experiments import fixture_decodability as fx
from curvyprobes.fixtures import (
    InSphereGenerator,
    bumpalt,
    draw_latents,
    generate_points,
    label_derivatives,
    make_decodability_labels,
    weighted_subsample,
)
from curvyprobes.geometry.finite_difference import fd_geometry, fd_H_tan_norm
from curvyprobes.probes.panels import knn_panel, probe_outcome
from curvyprobes.probes.probe_facing import fixture_split_columns
from curvyprobes.stats import partial_row_with_raw, spearman_masked
from curvyprobes.storage.paths import default_record_path, experiment_root
from curvyprobes.storage.records import append, git_rev_parse, refuse_production_record, utc_now


EXPERIMENT = "fixture-probe-facing-split"


DEFAULT_RECORD_PATH = default_record_path("09_fixture_probe_facing_split.jsonl")


COLUMNS = (
    "exact_H_tan",
    "pf_full",
    "pf_tan",
    "pf_rad",
    "hess_label",
    "hess_mismatch",
    "align_cos_full",
    "align_cos_tan",
    "cross_full",
    "cross_tan",
    "bias_sq",
)


def run_gamma(
    gamma: float,
    cfg: Dict[str, Any],
    pool: Dict[str, Any],
    G: Any,
    args: FixtureProbeFacingSplitConfig,
    record_path: Path,
    n_perm: int,
) -> None:
    d, D, n, k, n_anchors = cfg["d"], cfg["D"], cfg["n"], cfg["k"], cfg["n_anchors"]
    print(
        "\n" + "=" * 78 + f"\ngamma={gamma:+g}: n={n}, d={d}, D={D}, k={k}, anchors={n_anchors}\n" + "=" * 78,
        flush=True,
    )
    rng = np.random.default_rng(args.seed + 100 + int(round(10 * gamma)))
    sel = weighted_subsample(pool["H_tan_norm"], gamma, n, rng)
    z = pool["z"][sel]
    X = generate_points(G, z)
    split = anchor_indices(n, args.split.split_seed, args.split.holdout_fraction, n_anchors, args.anchors.anchor_seed)
    a = split["anchor_idx"]
    panel = knn_panel(X, a, k)
    log_r = panel["log_knn_radius"]
    geo = fd_geometry(G, z[a])
    Q = G.Q.numpy()
    Qt18 = Q.T[: d + 2]
    x18 = geo["x0"]
    H_fd_norm = np.linalg.norm(geo["H"] - np.einsum("ba,ba->b", geo["H"], x18)[:, None] * x18, axis=1)
    print(f"coupling rho(||H_tan||, log r) = {spearmanr(H_fd_norm, log_r).statistic:+.3f}", flush=True)
    lrng = np.random.default_rng(args.seed + 7)
    a1 = lrng.standard_normal(d)
    a1 /= np.linalg.norm(a1)
    a2 = lrng.standard_normal(d)
    a2 /= np.linalg.norm(a2)
    w_true = lrng.standard_normal(D)
    w_true /= np.linalg.norm(w_true)
    labels = make_decodability_labels(z, X, np.random.default_rng(args.seed + 7))
    s_lin = float(np.std(labels["ambient_linear_null"]))
    s_bump = float(np.std(bumpalt(G, z, 1.0)["val"]))
    for name in args.labels.split(","):
        if name.startswith("bumpalt_"):
            beta = float(name.split("_", 1)[1])
            labels[name] = z @ a1 + bumpalt(G, z, beta)["val"]
        if name.startswith("bumpamb_"):
            # ambient-linear part (exactly linearly readable; its Hess_M equals <w_N, II> identically) plus the
            # bump-alt part, both standardised so beta is the bump-to-linear standard-deviation ratio.
            beta = float(name.split("_", 1)[1])
            labels[name] = labels["ambient_linear_null"] / s_lin + beta * bumpalt(G, z, 1.0)["val"] / s_bump
        y = labels[name]
        out = probe_outcome(X, y, panel, args.probe)
        r2, Z = out["r2"], out["Z"]
        ridge = Ridge(alpha=args.probe.alpha).fit(X, y)
        w18 = Qt18 @ ridge.coef_
        if name.startswith("bumpalt_"):
            ba = bumpalt(G, z[a], float(name.split("_", 1)[1]))
            lab = {"grad": ba["grad"] + a1[None, :], "hess": ba["hess"]}
        elif name.startswith("bumpamb_"):
            beta = float(name.split("_", 1)[1])
            la = label_derivatives("ambient_linear_null", z[a], X[a], geo, Qt18, a1, a2, w_true)
            ba = bumpalt(G, z[a], 1.0)
            lab = {
                "grad": la["grad"] / s_lin + beta * ba["grad"] / s_bump,
                "hess": la["hess"] / s_lin + beta * ba["hess"] / s_bump,
            }
            print(f"[{name}] label scales: std(lin)={s_lin:.4g} std(bump)={s_bump:.4g}", flush=True)
        else:
            lab = label_derivatives(name, z[a], X[a], geo, Qt18, a1, a2, w_true)
        sc = fixture_split_columns(geo, w18, float(ridge.intercept_), y[a], x18, lab, d)
        cols = sc["cols"]
        m = np.isfinite(r2)
        rho_r2 = {c: spearman_masked(cols[c][m], r2[m]) for c in COLUMNS}
        rho_H = {c: spearman_masked(cols[c], cols["exact_H_tan"]) for c in COLUMNS}
        rho_logr = {c: spearman_masked(cols[c], log_r) for c in COLUMNS}
        partials = {c: partial_row_with_raw(cols[c], r2, Z, n_perm) for c in COLUMNS}
        print(
            f"\n[{name}] global OOF R2 {out['global_oof_r2']:.3f}; checks {', '.join(f'{k_}={v:+.3g}' for k_, v in sc['checks'].items())}"
        )
        print(
            f"{'column':15s} {'rho vs R2':>10s} {'partial':>8s} {'p':>8s} | {'rho vs ||H_tan||':>16s} {'rho vs log r':>12s} | {'p50':>10s}"
        )
        for c in COLUMNS:
            pr = partials[c]
            print(
                f"{c:15s} {rho_r2[c]:+10.3f} {pr['partial']:+8.3f} {pr['p']:8.4f} | {rho_H[c]:+16.3f} {rho_logr[c]:+12.3f} | {np.nanmedian(cols[c]):10.4g}",
                flush=True,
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
                "coupling_rho_H_tan_log_r": spearman_masked(cols["exact_H_tan"], log_r),
                "checks": sc["checks"],
                "rho_vs_local_r2": rho_r2,
                "rho_vs_exact_H_tan": rho_H,
                "rho_vs_log_r": rho_logr,
                "partials": {c: {k_: v for k_, v in partials[c].items() if k_ != "reason"} for c in COLUMNS},
                "column_medians": {c: float(np.nanmedian(cols[c])) for c in COLUMNS},
                "align_cos_full_p25_p50_p75": [
                    float(v) for v in np.nanpercentile(cols["align_cos_full"], [25, 50, 75])
                ],
                "align_cos_tan_p25_p50_p75": [float(v) for v in np.nanpercentile(cols["align_cos_tan"], [25, 50, 75])],
            },
            record_path,
        )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mode", choices=["smoke", "full"], required=True)
    p.add_argument("--gammas", type=str, default="-1,0.6")
    p.add_argument("--labels", type=str, default="intrinsic_linear,nonlinear")
    p.add_argument("--pool-multiple", type=int, default=3)
    p.add_argument("--record-path", type=str, default=str(DEFAULT_RECORD_PATH))
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=20260905)
    p.add_argument("--n-permutations", type=int, default=None)
    p.add_argument(
        "--scale-mult",
        type=float,
        default=1.0,
        help="multiply the fixture's latent scale_choices (alignment-demo redesign)",
    )
    p.add_argument(
        "--amp-mult", type=float, default=1.0, help="multiply the fixture's bump_amps (alignment-demo redesign)"
    )
    p.add_argument(
        "--width-mult", type=float, default=1.0, help="multiply the fixture's bump_widths (alignment-demo redesign)"
    )
    return p


def run(args: FixtureProbeFacingSplitConfig) -> None:
    assert runtime.applied_threads() == args.threads, (runtime.applied_threads(), args.threads)
    record_path = Path(args.record_path).resolve()
    refuse_production_record(record_path, fx.PRODUCTION_STEMS)
    cfg = dict(fx.SMOKE if args.mode == "smoke" else fx.FULL)
    cfg["scale_choices"] = tuple(float(v) * args.scale_mult for v in cfg["scale_choices"])
    cfg["bump_amps"] = tuple(float(v) * args.amp_mult for v in cfg["bump_amps"])
    cfg["bump_widths"] = tuple(float(v) * args.width_mult for v in cfg["bump_widths"])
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
            "scale_mult": args.scale_mult,
            "amp_mult": args.amp_mult,
            "width_mult": args.width_mult,
            "scale_choices": cfg["scale_choices"],
            "bump_amps": cfg["bump_amps"],
            "bump_widths": cfg["bump_widths"],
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


def config_from_args(args: argparse.Namespace) -> FixtureProbeFacingSplitConfig:
    return FixtureProbeFacingSplitConfig(
        mode=args.mode,
        gammas=args.gammas,
        labels=args.labels,
        pool_multiple=args.pool_multiple,
        record_path=args.record_path,
        threads=args.threads,
        seed=args.seed,
        n_permutations=args.n_permutations,
        scale_mult=args.scale_mult,
        amp_mult=args.amp_mult,
        width_mult=args.width_mult,
        runtime=RuntimeConfig(args.threads),
    )


def main(argv: Optional[Sequence[str]] = None, prog: Optional[str] = None) -> None:
    """Parse, build the config, run. cli.py passes prog (the runner file's name), so --help and argparse errors read
    as they did; a runner file calls main() and argparse names that file itself."""
    parser = build_parser()
    if prog is not None:
        parser.prog = prog
    run(config_from_args(parser.parse_args(argv)))
