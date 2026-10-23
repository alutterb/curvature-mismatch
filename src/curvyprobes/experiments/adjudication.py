"""Known-answer validation of the Phase 9 curvature instrument on identical points.

Moved from runners/09_instrument_adjudication_run.py (P3 step 10), whose docstring describes the experiment; that file
stays as its entry script. build_arg_parser, config_from_args (no IO) and run(cfg), whose body is the runner's main.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.stats import spearmanr

from curvyprobes import runtime
from curvyprobes.config import prereg_stats
from curvyprobes.config.schema import AdjudicationConfig, RuntimeConfig
from curvyprobes.data.sampling import anchor_indices
from curvyprobes.fixtures import FIXTURE, SMOKE, SMOKE_EPOCHS, InSphereGenerator, draw_latents, generate_points
from curvyprobes.geometry.algebra import decompose_radial_tangential, tangential
from curvyprobes.geometry.conventions import CURVATURE_CONVENTION
from curvyprobes.geometry.decoder import plain_decoder_curvature
from curvyprobes.geometry.fidelity import fidelity_axes, measure_r_over_R
from curvyprobes.models.fit import fit_and_field_at_anchors
from curvyprobes.probes.panels import knn_panel
from curvyprobes.storage.paths import default_record_path, experiment_root
from curvyprobes.storage.records import git_rev_parse, refuse_production_record, utc_now


EXPERIMENT = "instrument-adjudication"


DEFAULT_RECORD_PATH = default_record_path("09_instrument_adjudication.jsonl")


PRODUCTION_STEMS = ("09_physics_curvature",)


# Decision rules, fixed in source before any run.
REGIME_RANK_RHO_PASS = 0.7


REGIME_DIRECTION_COS_PASS = 0.8


NOISE_FRACTION_OF_PATCH_RADIUS = 0.25


def _finite_pair(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
    m = np.isfinite(a) & np.isfinite(b)
    return a[m], b[m], int(m.sum())


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    x, y, n = _finite_pair(np.asarray(a, float), np.asarray(b, float))
    if n < 3:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def _append(row: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(row, default=str) + "\n")


def exact_truth_at_anchors(G: InSphereGenerator, z_anchor: np.ndarray) -> Dict[str, np.ndarray]:
    """Sealed autodiff curvature of the explicit generator at the anchors' OWN latents, then the
    sealed radial/tangential decomposition. Asserts the in-sphere exactness H_rad == -d."""
    zt = torch.as_tensor(z_anchor, dtype=torch.float64)
    field = plain_decoder_curvature(G, zt)
    with torch.no_grad():
        image = G.decode(zt).numpy()
    H_vec = field["H_vec"].numpy()
    dec = decompose_radial_tangential(H_vec, image, prereg_stats.MIN_IMAGE_NORM)
    max_dev = float(np.max(np.abs(dec["H_rad"] + G.d)))
    if not max_dev < 1e-8:
        raise AssertionError(f"exactness check failed: max|H_rad + d| = {max_dev:.3e} (expected < 1e-8)")
    return {
        "H_vec": H_vec,
        "image": image,
        "H_tan_vec": tangential(H_vec, image),
        "H_tan_norm": dec["H_tan_norm"],
        "H_rad": dec["H_rad"],
        "max_abs_H_rad_plus_d": max_dev,
        "metric_condition_number": field["metric_condition_number"].numpy(),
    }


def score_ours(H_tan_est: np.ndarray, H_tan_true: np.ndarray, log_knn_radius: np.ndarray) -> Dict[str, Any]:
    axes = fidelity_axes(H_tan_est, H_tan_true)
    est_norm = np.linalg.norm(H_tan_est, axis=1)
    axes["rho_vs_log_knn_radius"] = _spearman(est_norm, log_knn_radius)
    return axes


def _fmt(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def _print_table(rows: Sequence[Dict[str, Any]], keys: Sequence[str]) -> None:
    widths = [max(len(k), *(len(_fmt(r.get(k))) for r in rows)) for k in keys]
    print("  ".join(k.ljust(w) for k, w in zip(keys, widths)))
    for r in rows:
        print("  ".join(_fmt(r.get(k)).ljust(w) for k, w in zip(keys, widths)))


def _environment_row(args: AdjudicationConfig) -> Dict[str, Any]:
    return {
        "experiment": EXPERIMENT,
        "row": "environment",
        "mode": args.mode,
        "timestamp": utc_now(),
        "repo_head": git_rev_parse(experiment_root().parent),
        "threads": args.threads,
        "device": args.device,
        "seed": args.seed,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "python": sys.version.split()[0],
        "decoder_image_projection": args.geometry.projection,
        "curvature_convention": CURVATURE_CONVENTION,
        "pre_registered": False,
        "gates": "nothing",
    }


def run_fixture(
    cfg: Dict[str, Any], noise: str, max_epochs: int, args: AdjudicationConfig, record_path: Path, mode: str
) -> Dict[str, Any]:
    d, D, n, k, n_anchors = cfg["d"], cfg["D"], cfg["n"], cfg["k"], cfg["n_anchors"]
    print(
        "\n"
        + "=" * 78
        + f"\n{mode}: in-sphere fixture d={d} D={D} n={n} k={k} anchors={n_anchors} noise={noise}\n"
        + "=" * 78
    )
    print(
        f"DECISION RULE (fixed before the numbers): validated in regime iff rank rho vs truth >= {REGIME_RANK_RHO_PASS}"
        f" and, for ours, direction median cosine >= {REGIME_DIRECTION_COS_PASS}."
    )
    assert args.geometry.projection == "sphere", args.geometry.projection

    G = InSphereGenerator(d, D, cfg["a"], cfg["bump_widths"], cfg["bump_amps"], seed=args.seed)
    z = draw_latents(n, d, cfg["scale_choices"], cfg["scale_probs"], seed=args.seed + 1)
    t0 = time.monotonic()
    X0 = generate_points(G, z)
    print(
        f"generated X0 {X0.shape} in {time.monotonic() - t0:.1f}s; row norms max|.-1|={np.max(np.abs(np.linalg.norm(X0, axis=1) - 1)):.2e}"
    )

    split = anchor_indices(n, args.split.split_seed, args.split.holdout_fraction, n_anchors, args.anchors.anchor_seed)
    anchor_idx = split["anchor_idx"]
    panel0 = knn_panel(X0, anchor_idx, k)
    r_med0 = float(np.median(panel0["distances"][:, -1]))
    rr = measure_r_over_R(X0, panel0["distances"][:, -1])
    print(
        f"noiseless k-NN radius at anchors: median={r_med0:.4f}, spread p05/p95={np.percentile(panel0['distances'][:, -1], 5):.4f}/"
        f"{np.percentile(panel0['distances'][:, -1], 95):.4f}; r/R={rr['r_over_R']:.4f}"
    )

    noise_info: Dict[str, Any] = {"sigma": 0.0, "median_displacement": 0.0, "noiseless_median_patch_radius": r_med0}
    if noise == "patch":
        target = NOISE_FRACTION_OF_PATCH_RADIUS * r_med0
        sigma = target / np.sqrt(D)
        eps = np.random.default_rng(args.seed + 2).standard_normal((n, D)) * sigma
        disp = float(np.median(np.linalg.norm(eps, axis=1)))
        X = X0 + eps
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        noise_info.update({"sigma": float(sigma), "median_displacement": disp, "target_displacement": float(target)})
        print(
            f"noise=patch: sigma per coord={sigma:.5f}, median ||eps||={disp:.4f} (target {target:.4f} = "
            f"{NOISE_FRACTION_OF_PATCH_RADIUS:.2f} x median patch radius {r_med0:.4f}); X re-normalised to the sphere"
        )
        del eps
    else:
        X = X0
    panel = knn_panel(X, anchor_idx, k)
    log_r = panel["log_knn_radius"]

    t0 = time.monotonic()
    truth = exact_truth_at_anchors(G, z[anchor_idx])
    print(
        f"truth at {n_anchors} anchors in {time.monotonic() - t0:.1f}s: max|H_rad+d|={truth['max_abs_H_rad_plus_d']:.2e} (<1e-8 OK), "
        f"||H_tan|| median={np.median(truth['H_tan_norm']):.4f} p05/p95={np.percentile(truth['H_tan_norm'], 5):.4f}/"
        f"{np.percentile(truth['H_tan_norm'], 95):.4f}, spread p95/p05={np.percentile(truth['H_tan_norm'], 95) / np.percentile(truth['H_tan_norm'], 5):.2f}"
    )
    truth_rho_radius = _spearman(truth["H_tan_norm"], log_r)

    print(
        f"[ours] fit_and_field_at_anchors d={d} in_dim={D} max_epochs={max_epochs} (frozen {args.ae.max_epochs}) ...",
        flush=True,
    )
    ours = fit_and_field_at_anchors(
        X,
        d,
        anchor_idx,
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
    H_tan_est = tangential(ours["H_vec"], ours["image"])
    ours_scores = score_ours(H_tan_est, truth["H_tan_vec"], log_r)
    print(
        f"[ours] var_explained={ours['var_explained']:.4f} fit {ours['wallclock_fit_s']:.1f}s field {ours['wallclock_field_s']:.1f}s"
    )

    rows = [
        {
            "instrument": "ours_H_tan",
            **{
                k_: ours_scores.get(k_)
                for k_ in (
                    "rank_spearman_rho",
                    "direction_median_cosine",
                    "magnitude_median_ratio",
                    "magnitude_ratio_cv",
                    "calibration_slope",
                    "calibration_intercept",
                    "calibration_r2",
                    "rho_vs_log_knn_radius",
                )
            },
        },
        {"instrument": "truth_H_tan", "rho_vs_log_knn_radius": truth_rho_radius},
    ]
    print()
    _print_table(
        rows,
        [
            "instrument",
            "rank_spearman_rho",
            "direction_median_cosine",
            "magnitude_median_ratio",
            "magnitude_ratio_cv",
            "calibration_slope",
            "calibration_intercept",
            "calibration_r2",
            "rho_vs_log_knn_radius",
        ],
    )
    print(f"AE var_explained={ours['var_explained']:.4f}   truth rho(||H_tan||, log r)={truth_rho_radius:.4f}\n")

    def _ok(v: Any, thr: float) -> bool:
        return v is not None and np.isfinite(v) and v >= thr

    ours_pass = _ok(ours_scores["rank_spearman_rho"], REGIME_RANK_RHO_PASS) and _ok(
        ours_scores["direction_median_cosine"], REGIME_DIRECTION_COS_PASS
    )
    print(
        f"ours: rank rho={_fmt(ours_scores['rank_spearman_rho'])} >= {REGIME_RANK_RHO_PASS} and direction cos="
        f"{_fmt(ours_scores['direction_median_cosine'])} >= {REGIME_DIRECTION_COS_PASS}: {'PASS' if ours_pass else 'FAIL'} [noise={noise}]"
    )

    base = {
        "experiment": EXPERIMENT,
        "mode": mode,
        "noise": noise,
        "timestamp": utc_now(),
        "d": d,
        "D": D,
        "n": n,
        "k": k,
        "n_anchors": n_anchors,
        "fixture": {k_: v for k_, v in cfg.items() if k_ not in ("d", "D", "n", "k", "n_anchors")},
        "noise_info": noise_info,
        **{f"regime_{k_}": v for k_, v in rr.items()},
        "truth_max_abs_H_rad_plus_d": truth["max_abs_H_rad_plus_d"],
        "truth_rho_vs_log_knn_radius": truth_rho_radius,
        "truth_H_tan_norm_p05_p50_p95": [float(np.percentile(truth["H_tan_norm"], q)) for q in (5, 50, 95)],
        "decision_rule": f"rank_rho >= {REGIME_RANK_RHO_PASS}; ours also direction_median_cosine >= {REGIME_DIRECTION_COS_PASS}",
    }
    _append(
        {
            **base,
            "instrument": "ours_H_tan",
            "max_epochs": max_epochs,
            "var_explained": ours["var_explained"],
            "wallclock_fit_s": ours["wallclock_fit_s"],
            "scores": ours_scores,
            "verdict": "PASS" if ours_pass else "FAIL",
        },
        record_path,
    )
    return {"ours": ours_scores, "ours_pass": ours_pass, "var_explained": ours["var_explained"], "truth": truth}


def run_smoke(args: AdjudicationConfig, record_path: Path) -> bool:
    print(
        "\n" + "=" * 78 + "\nSMOKE: tiny fixture, both noise levels. Verdict lines are informational;\n"
        "SMOKE PASS means the path ran end to end with finite scores and the exactness check held.\n" + "=" * 78
    )
    ok = True
    for noise in ("0", "patch"):
        res = run_fixture(SMOKE, noise, SMOKE_EPOCHS, args, record_path, mode="smoke")
        finite = all(np.isfinite(res["ours"][k_]) for k_ in ("rank_spearman_rho", "direction_median_cosine"))
        print(
            f"stage=smoke_noise_{noise} finite_scores={finite} exactness={res['truth']['max_abs_H_rad_plus_d']:.2e} "
            f"{'PASS' if finite else 'FAIL'}"
        )
        ok = ok and finite
    return ok


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mode", choices=["smoke", "sphere-fixture"], required=True)
    p.add_argument("--noise", choices=["0", "patch"], default="0", help="sphere-fixture only")
    p.add_argument("--record-path", type=str, default=str(DEFAULT_RECORD_PATH))
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--seed", type=int, default=20260905, help="fixture seed (generator, latents, noise)")
    p.add_argument(
        "--max-epochs",
        type=int,
        default=None,
        help=f"AE epoch budget; default frozen MAX_EPOCHS={prereg_stats.MAX_EPOCHS} for sphere-fixture",
    )
    return p


def run(args: AdjudicationConfig) -> None:
    assert runtime.applied_threads() == args.threads, (runtime.applied_threads(), args.threads)
    record_path = Path(args.record_path).resolve()
    refuse_production_record(record_path, PRODUCTION_STEMS)
    print(f"record -> {record_path}\nNOT PRE-REGISTERED; GATES NOTHING.")

    _append(_environment_row(args), record_path)

    if args.mode == "smoke":
        ok = run_smoke(args, record_path)
        print("SMOKE PASS" if ok else "SMOKE FAIL")
        sys.exit(0 if ok else 1)
    max_epochs = args.max_epochs if args.max_epochs is not None else args.ae.max_epochs
    run_fixture(FIXTURE, args.noise, max_epochs, args, record_path, mode="sphere-fixture")
    sys.exit(0)


def config_from_args(args: argparse.Namespace) -> AdjudicationConfig:
    return AdjudicationConfig(
        mode=args.mode,
        noise=args.noise,
        record_path=args.record_path,
        threads=args.threads,
        device=args.device,
        seed=args.seed,
        max_epochs=args.max_epochs,
        runtime=RuntimeConfig(args.threads, args.device),
    )


def main(argv: Optional[Sequence[str]] = None, prog: Optional[str] = None) -> None:
    """Parse, build the config, run. cli.py passes prog (the runner file's name), so --help and argparse errors read
    as they did; a runner file calls main() and argparse names that file itself."""
    parser = build_arg_parser()
    if prog is not None:
        parser.prog = prog
    run(config_from_args(parser.parse_args(argv)))
