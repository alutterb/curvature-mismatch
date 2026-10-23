"""Tensor fidelity: the split runner's full probe-facing tensors against exact truth on the in-sphere fixture.

Moved from runners/10_tensor_fidelity_run.py (P3 step 10), whose docstring describes the experiment; that file stays as
its entry script. build_parser, config_from_args (no IO) and run(cfg), whose body is the runner's main in its original
statement order.
"""

import argparse
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from sklearn.linear_model import Ridge

from curvyprobes import runtime
from curvyprobes.config.schema import (
    AEConfig,
    AnchorConfig,
    GeometryConfig,
    ProbeConfig,
    RuntimeConfig,
    SplitConfig,
    TensorFidelityConfig,
)
from curvyprobes.config.tensor_fidelity import (
    FIXTURE_SEED,
    LAMBDAS,
    MISMATCH_FLOOR,
    MISMATCH_RHO_PASS,
    TENSOR_COS_PASS,
    TENSORS,
    label_name,
)
from curvyprobes.data.sampling import anchor_indices
from curvyprobes.fixtures import (
    FIXTURE,
    SMOKE,
    InSphereGenerator,
    covariant_hessian,
    draw_latents,
    generate_points,
    make_tf_labels,
)
from curvyprobes.geometry.algebra import _norm, local_quadratics, relative_error, tensor_cosine
from curvyprobes.geometry.decoder import decoder_geometry
from curvyprobes.models.fit import fit_decoder
from curvyprobes.probes.panels import knn_panel
from curvyprobes.probes.probe_facing import probe_facing_tensors, split_columns
from curvyprobes.stats import spearman_finite
from curvyprobes.storage.paths import default_record_path, experiment_root
from curvyprobes.storage.records import append, git_rev_parse, utc_now


PRODUCTION_STEMS = ("09_physics_curvature", "09_instrument_adjudication")


EXPERIMENT = "tensor-fidelity"


DEFAULT_RECORD_PATH = default_record_path("10_tensor_fidelity.jsonl")


def truth_geometry(G: InSphereGenerator, z_anchor: np.ndarray) -> Dict[str, Any]:
    """Exact geometry of the generator at the anchors' own latents (float64, CPU)."""
    geo: Dict[str, Any] = decoder_geometry(G, torch.as_tensor(z_anchor, dtype=torch.float64))
    xhat = geo["image"] / np.linalg.norm(geo["image"], axis=1, keepdims=True)
    dev = float(np.max(np.abs(np.einsum("ba,ba->b", geo["H"], xhat) + G.d)))
    if not dev < 1e-8:
        raise AssertionError(f"exactness check failed: max|H_rad + d| = {dev:.3e} (expected < 1e-8)")
    geo["max_abs_H_rad_plus_d"] = dev
    return geo


def score_tensors(
    est: Dict[str, np.ndarray],
    truth: Dict[str, np.ndarray],
    geo_est: Dict[str, np.ndarray],
    geo_true: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    """Per tensor: cosine p25/p50, relative-error p50 and valid-anchor count; NaN anchors excluded.
    The mismatch is normalised by |hess_y_true| and its cosine dropped where the true mismatch is ~0."""
    out: Dict[str, Any] = {}
    hess_ref = _norm(truth["hess_y"], geo_true)
    for t in TENSORS:
        cos = tensor_cosine(est[t], geo_est, truth[t], geo_true)
        rel = relative_error(est[t], geo_est, truth[t], geo_true, ref_norm=hess_ref if t == "mismatch" else None)
        if t == "mismatch":
            cos = np.where(_norm(truth[t], geo_true) < MISMATCH_FLOOR * hess_ref, np.nan, cos)
        ok = np.isfinite(cos)
        out[f"n_valid_{t}"] = int(ok.sum())
        out[f"cos_{t}_p25"] = float(np.percentile(cos[ok], 25)) if ok.any() else float("nan")
        out[f"cos_{t}_p50"] = float(np.median(cos[ok])) if ok.any() else float("nan")
        okr = np.isfinite(rel)
        out[f"relerr_{t}_p50"] = float(np.median(rel[okr])) if okr.any() else float("nan")
    return out


def config_for(mode: str, n: Optional[int]) -> Dict[str, Any]:
    if mode == "full":
        return dict(FIXTURE)
    n = int(n) if n is not None else int(SMOKE["n"])
    return {**SMOKE, "n": n, "k": 128 if n <= 4000 else n // 32, "n_anchors": 64}


def run_config(
    cfg: Dict[str, Any],
    noise_frac: float,
    seed: int,
    max_epochs: int,
    device: str,
    mode: str,
    record_path: Path,
    *,
    ae: AEConfig = AEConfig(),
    split: SplitConfig = SplitConfig(),
    anchors: AnchorConfig = AnchorConfig(),
    probe: ProbeConfig = ProbeConfig(),
    geometry: GeometryConfig = GeometryConfig(),
) -> List[Dict[str, Any]]:
    d, D, n, k, n_anchors = cfg["d"], cfg["D"], cfg["n"], cfg["k"], cfg["n_anchors"]
    print(
        f"\n[config] mode={mode} d={d} D={D} n={n} k={k} anchors={n_anchors} noise={noise_frac} seed={seed}", flush=True
    )
    G = InSphereGenerator(d, D, cfg["a"], cfg["bump_widths"], cfg["bump_amps"], seed=FIXTURE_SEED)
    z = draw_latents(n, d, cfg["scale_choices"], cfg["scale_probs"], seed=FIXTURE_SEED + 1 + 1000 * seed)
    X0 = generate_points(G, z)
    a = anchor_indices(n, split.split_seed, split.holdout_fraction, n_anchors, anchors.anchor_seed)["anchor_idx"]
    panel = knn_panel(X0, a, k)
    if noise_frac > 0:
        # the adjudication runner's patch-noise protocol, at a chosen fraction of the median patch radius
        sigma = noise_frac * float(np.median(panel["distances"][:, -1])) / np.sqrt(D)
        X = X0 + np.random.default_rng(FIXTURE_SEED + 2 + 1000 * seed).standard_normal((n, D)) * sigma
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        panel = knn_panel(X, a, k)
    else:
        X = X0
    labels = make_tf_labels(G, z)
    truth = truth_geometry(G, z[a])

    fit = fit_decoder(
        X,
        d,
        D,
        max_epochs,
        device=device,
        ae=replace(ae, torch_init_seed=int(ae.torch_init_seed) + int(seed)),
        split=split,
        projection=geometry.projection,
    )
    with torch.no_grad():
        z_hat = fit["model"].encode(fit["x64"][torch.as_tensor(a, dtype=torch.long, device=fit["x64"].device)])
    est = decoder_geometry(fit["curvature_model"], z_hat)
    print(f"[fit] var_explained={fit['var_explained']:.4f} in {fit['wallclock_fit_s']:.0f}s", flush=True)

    rows = []
    for name, y in labels["y"].items():
        ridge = Ridge(alpha=probe.alpha).fit(X, y)
        w, b0 = ridge.coef_.astype(np.float64), float(ridge.intercept_)
        lq = local_quadratics(X, a, panel["indices"], est, {"y": y, "p": X @ w}, probe.min_finite)
        pf_e, pf_t = probe_facing_tensors(est, w), probe_facing_tensors(truth, w)
        hess_e = lq["hess"]["y"]
        hess_t = covariant_hessian(labels["f"][name], truth, z[a])
        T_e = {
            "pf_full": pf_e["pf_full"],
            "pf_tan": pf_e["pf_tan"],
            "hess_y": hess_e,
            "mismatch": hess_e - pf_e["pf_full"],
        }
        T_t = {
            "pf_full": pf_t["pf_full"],
            "pf_tan": pf_t["pf_tan"],
            "hess_y": hess_t,
            "mismatch": hess_t - pf_t["pf_full"],
        }
        c_e = split_columns(est, w, b0, hess_e, lq["hess"]["p"], d)["cols"]
        c_t = split_columns(truth, w, b0, hess_t, pf_t["pf_full"], d)["cols"]
        row = {
            "experiment": EXPERIMENT,
            "row": "result",
            "mode": mode,
            "n": n,
            "k": k,
            "n_anchors": n_anchors,
            "noise_frac": float(noise_frac),
            "seed": int(seed),
            "label": name,
            "lam": next((lam for lam in LAMBDAS if label_name(lam) == name), None),
            "device": device,
            "var_explained": float(fit["var_explained"]),
            "max_abs_H_rad_plus_d": truth["max_abs_H_rad_plus_d"],
            "rho_mismatch": spearman_finite(c_e["hess_mismatch_dec"], c_t["hess_mismatch_dec"]),
            "rho_align": spearman_finite(c_e["align_cos_full"], c_t["align_cos_full"]),
            **score_tensors(T_e, T_t, est, truth),
            "timestamp": utc_now(),
        }
        append(row, record_path)
        rows.append(row)
        print(
            f"  {name:8s} cos pf_full {row['cos_pf_full_p50']:+.3f} pf_tan {row['cos_pf_tan_p50']:+.3f} "
            f"hess_y {row['cos_hess_y_p50']:+.3f} mismatch {row['cos_mismatch_p50']:+.3f} | "
            f"rho mismatch {row['rho_mismatch']:+.3f} align {row['rho_align']:+.3f}",
            flush=True,
        )
    return rows


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mode", choices=["small", "full"], required=True)
    p.add_argument("--n", type=int, default=None, help="small mode only; default 4000")
    p.add_argument("--noise", type=float, default=0.0, help="fraction of the median k-NN patch radius")
    p.add_argument("--seed", type=int, default=0, help="latent draw, noise and decoder init")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument(
        "--deterministic",
        action="store_true",
        help="torch.use_deterministic_algorithms(True) + CUBLAS_WORKSPACE_CONFIG=:4096:8",
    )
    p.add_argument("--max-epochs", type=int, default=None, help="test override only; default pcp.MAX_EPOCHS")
    p.add_argument("--record-path", type=str, default=str(DEFAULT_RECORD_PATH))
    return p


def run(config: TensorFidelityConfig) -> None:
    record_path = Path(config.record_path).resolve()
    for stem in PRODUCTION_STEMS:
        if record_path.name.startswith(stem):
            raise SystemExit(f"refusing to write to a Phase 9 production record path: {record_path}")
    assert runtime.applied_threads() == config.threads, (runtime.applied_threads(), config.threads)
    if config.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
    if config.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but CUDA is not available on this machine")
    gpu_name = torch.cuda.get_device_name(config.device) if config.device.startswith("cuda") else None
    cfg = config_for(config.mode, config.n)
    max_epochs = config.max_epochs if config.max_epochs is not None else config.ae.max_epochs
    print(
        f"record -> {record_path}\nNOT PRE-REGISTERED FOR THE PAPER; GATES NOTHING.\n"
        f"DECISION RULE: noise-free small fixture, median pf_full cosine >= {TENSOR_COS_PASS} and "
        f"mismatch Spearman >= {MISMATCH_RHO_PASS}."
    )
    append(
        {
            "experiment": EXPERIMENT,
            "row": "environment",
            "mode": config.mode,
            "timestamp": utc_now(),
            "repo_head": git_rev_parse(experiment_root().parent),
            "threads": config.threads,
            "cfg": cfg,
            "noise_frac": config.noise,
            "seed": config.seed,
            "max_epochs": max_epochs,
            "numpy": np.__version__,
            "torch": torch.__version__,
            "python": sys.version.split()[0],
            "device": config.device,
            "deterministic": config.deterministic,
            "gpu_name": gpu_name,
            "cuda_version": torch.version.cuda,
        },
        record_path,
    )
    t0 = time.monotonic()
    run_config(
        cfg,
        config.noise,
        config.seed,
        max_epochs,
        config.device,
        config.mode,
        record_path,
        ae=config.ae,
        split=config.split,
        anchors=config.anchors,
        probe=config.probe,
        geometry=config.geometry,
    )
    print(f"DONE in {time.monotonic() - t0:.0f}s")


def config_from_args(args: argparse.Namespace) -> TensorFidelityConfig:
    return TensorFidelityConfig(
        mode=args.mode,
        n=args.n,
        noise=args.noise,
        seed=args.seed,
        threads=args.threads,
        device=args.device,
        deterministic=args.deterministic,
        max_epochs=args.max_epochs,
        record_path=args.record_path,
        runtime=RuntimeConfig(args.threads, args.device, args.deterministic),
    )


def main(argv: Optional[Sequence[str]] = None, prog: Optional[str] = None) -> None:
    """Parse, build the config, run. cli.py passes prog (the runner file's name), so --help and argparse errors read
    as they did; a runner file calls main() and argparse names that file itself."""
    parser = build_parser()
    if prog is not None:
        parser.prog = prog
    run(config_from_args(parser.parse_args(argv)))
