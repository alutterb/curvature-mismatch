"""Planted labels on the real embeddings (stage K): how much of a label's curvature does a linear probe capture?

A real label's true curvature is unknown, and the decoder bends in every pattern at every anchor, so the angle between
manifold bending and label Hessian cannot be set by hand on galaxies. So the manifold is kept real and the label is
written: a planted label has a curvature we know. K1 (planted_k1.py) asks which curvatures a probe on one
neighbourhood reads. K2 (planted_k2.py) asks what one weight for all neighbourhoods costs against a probe per
neighbourhood. No real label is read.

This command loads the embeddings and the seed-0 decoder (weights by path, or a refit by the production call), takes
the decoder's geometry at the committed anchors, and refuses to go on unless its in-sphere bending spectra agree with
the committed ii-rank spectra of the encoder. It then runs the stages and writes one record: an environment row, a
result row per stage, a row per pre-registered statement marked held or failed, and the per-anchor arrays.

Design, statistics, seeds and predictions: curvature-experiment/results/planted-k/PREREGISTRATION.md.
"""

import argparse
import dataclasses
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, cast

import numpy as np
import scipy
import sklearn
import torch
from threadpoolctl import threadpool_info, threadpool_limits

from curvyprobes.config import prereg_stats
from curvyprobes.config.schema import AEConfig, SplitConfig
from curvyprobes.data.embeddings import read_unit_rows
from curvyprobes.data.sampling import anchor_indices
from curvyprobes.experiments.planted_k1 import K1Config, k1_at_anchor, k1_summary
from curvyprobes.experiments.planted_k2 import (
    K2Config,
    add_noise,
    chart_fit,
    global_oof,
    k2_at_anchor,
    noise_variance,
    plant,
)
from curvyprobes.experiments.planted_k2_summary import k2_summary
from curvyprobes.experiments.planted_labels import BOOT_SEED, N_BLOCKS, N_BOOT, boot_weights
from curvyprobes.geometry.decoder import decoder_geometry
from curvyprobes.geometry.local_fit import ii_frames
from curvyprobes.models.autoencoder import PlainAutoEncoder
from curvyprobes.models.fit import SphereProjectedDecoder, fit_decoder
from curvyprobes.probes.panels import knn_panel
from curvyprobes.storage.paths import experiment_root
from curvyprobes.storage.records import append, git_rev_parse, read_rows, sha256_file, utc_now


EXPERIMENT = "planted-k"


GATE_MEDIAN = 1e-3  # relative difference of the in-sphere singular values against the committed spectra


GATE_P95 = 1e-2


@dataclass(frozen=True, slots=True)
class PlantedConfig:
    """The pre-registered sizes; the unit tests shrink them to run the command on a small synthetic sheet."""

    n_anchors: int = prereg_stats.N_ANCHORS
    k: int = prereg_stats.K_NEIGHBOURS
    n_blocks: int = N_BLOCKS
    n_boot: int = N_BOOT
    k1: K1Config = K1Config()
    k2: K2Config = K2Config()
    ae: AEConfig = AEConfig()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--encoder", required=True, help="encoder name as in the committed records, e.g. vit_base")
    p.add_argument("--embeddings", required=True, help="an .npz holding X, or a parquet read with --embedding-column")
    p.add_argument("--embedding-column", default=None)
    p.add_argument(
        "--decoder-weights", default=None, help="state dict of the seed-0 decoder; without it the decoder is refit"
    )
    p.add_argument("--save-decoder", default=None, help="where a refit writes its state dict")
    p.add_argument("--d", type=int, default=16)
    p.add_argument("--stage", choices=("k1", "k2", "both"), default="both")
    p.add_argument(
        "--anchors", default=None, help="positions in the anchor draw, START:STOP or a comma list (smoke runs)"
    )
    p.add_argument("--out", required=True, help="directory for the record and the per-anchor arrays")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--spectra", default=None, help="committed ii-rank spectra of the encoder (the decoder gate)")
    p.add_argument("--alpha-table", default=None, help="committed alpha-select record of the encoder (alpha*)")
    p.add_argument(
        "--noise-record", default=None, help="committed hess-denoise alpha* record of the encoder (noise level)"
    )
    p.add_argument("--anchor-reference", default=None, help="npz holding the committed anchor_idx")
    return p


def reference_paths(args: argparse.Namespace) -> Dict[str, Path]:
    """The committed files the run reads, each overridable by its flag."""
    results = experiment_root() / "results"
    enc = args.encoder
    defaults = {
        "spectra": results / "ii-rank" / f"ii_rank_{enc}_d{args.d}_spectra.npz",
        "alpha_table": results / "alpha-star" / "records" / f"12_alpha_select_{enc}.jsonl",
        "noise_record": results
        / "hess-denoise"
        / "records"
        / f"09_physics_probe_facing_split_denoise_alphastar_{enc}.jsonl",
        "anchor_reference": experiment_root().parent / "results" / "reliability" / "anchor_labels.npz",
    }
    return {k: Path(getattr(args, k) or v) for k, v in defaults.items()}


def load_embeddings(path: str, column: Optional[str]) -> np.ndarray:
    if path.endswith(".npz"):
        return np.asarray(np.load(path)["X"], dtype=np.float64)
    if column is None:
        raise SystemExit("--embedding-column is required for a parquet")
    return read_unit_rows(path, column)


def parse_positions(spec: Optional[str], n_anchors: int) -> np.ndarray:
    """Positions in the anchor draw to run: all of them, a START:STOP range or a comma list."""
    if spec is None:
        return np.arange(n_anchors)
    if ":" in spec:
        start, stop = (int(v) if v else None for v in spec.split(":"))
        return np.arange(n_anchors)[start:stop]
    return np.array([int(v) for v in spec.split(",")])


def read_alpha_stars(path: Path) -> Tuple[float, ...]:
    """The distinct alpha* values the encoder's labels selected (probes/alpha_star.py), ascending."""
    return tuple(sorted({float(r["alpha_star"]) for r in read_rows(path) if r.get("row") == "result"}))


def read_noise_target(path: Path) -> float:
    """The real noise level: the median over the encoder's labels of the committed median over anchors of RSS / SST
    of the label's chart quadratic (``floor.sigma_share_sst_p50`` of the hess-denoise record)."""
    return float(np.median([r["floor"]["sigma_share_sst_p50"] for r in read_rows(path) if r.get("row") == "denoise"]))


def load_decoder(
    args: argparse.Namespace, X: np.ndarray, cfg: PlantedConfig
) -> Tuple[PlainAutoEncoder, Dict[str, Any]]:
    """The seed-0 plain auto-encoder in float64 and where it came from: a state dict by path with its sha256, or a
    refit by the production call."""
    if args.decoder_weights is not None:
        model = PlainAutoEncoder(
            in_dim=X.shape[1], latent_dim=args.d, hidden=cfg.ae.hidden, activation=cfg.ae.activation
        )
        model.load_state_dict(torch.load(args.decoder_weights, map_location="cpu", weights_only=True))
        source = {
            "decoder": "weights",
            "decoder_path": str(args.decoder_weights),
            "decoder_sha256": sha256_file(args.decoder_weights),
        }
        return model.eval().double(), source
    fit = fit_decoder(X, args.d, X.shape[1], cfg.ae.max_epochs, ae=cfg.ae, split=SplitConfig(), projection="sphere")
    source = {"decoder": "refit", "var_explained": fit["var_explained"], "wallclock_fit_s": fit["wallclock_fit_s"]}
    if args.save_decoder is not None:
        torch.save(fit["model"].state_dict(), args.save_decoder)
        source.update({"decoder_path": str(args.save_decoder), "decoder_sha256": sha256_file(args.save_decoder)})
    return fit["model"], source


def decoder_gate(s: np.ndarray, reference: np.ndarray) -> Dict[str, float]:
    """Relative difference of the decoder's in-sphere singular values against the committed ones at the same anchors.
    Stops the run when its median or its 95th percentile is above the pre-registered tolerance."""
    rel = np.abs(s - reference) / reference
    got = {"gate_median": float(np.median(rel)), "gate_p95": float(np.percentile(rel, 95))}
    if not (got["gate_median"] <= GATE_MEDIAN and got["gate_p95"] <= GATE_P95):
        raise SystemExit(
            f"decoder gate failed: relative difference of the in-sphere spectra, median {got['gate_median']:.3g} "
            f"(limit {GATE_MEDIAN:g}), 95th percentile {got['gate_p95']:.3g} (limit {GATE_P95:g}); no label was planted"
        )
    return got


def _log(message: str) -> None:
    print(f"[{EXPERIMENT} {utc_now()}] {message}", flush=True)


def _stack(rows: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def _patch(X: np.ndarray, anchor_idx: np.ndarray, neigh: np.ndarray, i: int) -> np.ndarray:
    """Anchor i's neighbours minus the anchor."""
    return cast(np.ndarray, X[neigh[i]] - X[anchor_idx[i]])


def run_k1(
    X: np.ndarray,
    anchor_idx: np.ndarray,
    neigh: np.ndarray,
    frames: Dict[str, np.ndarray],
    positions: np.ndarray,
    W: np.ndarray,
    cfg: K1Config,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, np.ndarray]]:
    rows = []
    for i in range(len(anchor_idx)):
        rows.append(
            k1_at_anchor(
                _patch(X, anchor_idx, neigh, i), frames["Q"][i], frames["V"][i], frames["s"][i], int(positions[i]), cfg
            )
        )
        if i % 32 == 0:
            _log(f"k1 anchor {i + 1}/{len(anchor_idx)}")
    per = _stack(rows)
    row, marks = k1_summary(per, W, positions, cfg)
    return row, marks, per


def run_k2(
    X: np.ndarray,
    Z: np.ndarray,
    anchor_idx: np.ndarray,
    neigh: np.ndarray,
    Q: np.ndarray,
    positions: np.ndarray,
    W: np.ndarray,
    stars: Sequence[float],
    target: float,
    cfg: K2Config,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, np.ndarray]]:
    Y, side = plant(Z, X, cfg)
    rss, sst = np.empty((len(anchor_idx), Y.shape[1])), np.empty((len(anchor_idx), Y.shape[1]))
    for i in range(len(anchor_idx)):
        fit = chart_fit(_patch(X, anchor_idx, neigh, i) @ Q[i], Y[neigh[i]])
        rss[i], sst[i] = fit["rss"], fit["sst"]
    d = Q.shape[2]
    n_coef = 1 + d + d * (d + 1) // 2
    variance = np.empty(Y.shape[1])
    for j in range(
        cfg.n_draws
    ):  # each even and linear label is calibrated on itself; a flip label takes its partner's level
        for kind in ("even", "linear"):
            t = cfg.column(kind, j)
            variance[t] = noise_variance(rss[:, t], sst[:, t], neigh.shape[1], n_coef, target)
        variance[cfg.column("flip", j)] = variance[cfg.column("even", j)]
    _log(f"k2 noise sd by label: {np.round(np.sqrt(variance), 3).tolist()}")
    Yfit = np.concatenate([Y, add_noise(Y, variance, cfg)], axis=1)
    Pg = global_oof(X, Yfit, (cfg.alpha_fixed, *stars, cfg.alpha_ols), cfg)
    global_r2 = 1.0 - ((Yfit[None] - Pg) ** 2).sum(1) / ((Yfit - Yfit.mean(0)) ** 2).sum(0)
    _log("k2 global probes fitted")
    rows = []
    for i in range(len(anchor_idx)):
        own = side[neigh[i]] == side[anchor_idx[i]]
        rows.append(
            k2_at_anchor(
                _patch(X, anchor_idx, neigh, i),
                Q[i],
                own,
                Y[neigh[i]],
                Yfit[neigh[i]],
                Pg[:, neigh[i]],
                int(positions[i]),
                cfg,
            )
        )
        if i % 32 == 0:
            _log(f"k2 anchor {i + 1}/{len(anchor_idx)}")
    per = _stack(rows)
    row, marks = k2_summary(per, W, stars, variance, target, cfg)
    row["global_oof_r2"] = global_r2.tolist()  # (penalty, fitted column), over all rows
    return row, marks, per


def run(args: argparse.Namespace, cfg: Optional[PlantedConfig] = None) -> Path:
    """Run the stages under the thread cap and return the record's path."""
    with threadpool_limits(limits=args.threads):
        return _run(args, cfg or PlantedConfig())


def _tracked_changes(repo: Path) -> Optional[bool]:
    """Whether tracked files differ from HEAD (None outside a git checkout): the full run is made from a clean tree."""
    r = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=str(repo), capture_output=True, text=True
    )
    return bool(r.stdout.strip()) if r.returncode == 0 else None


def _run(args: argparse.Namespace, cfg: PlantedConfig) -> Path:
    out = Path(args.out)
    base = f"planted_k_{args.encoder}_d{args.d}"
    names = ("k1", "k2") if args.stage == "both" else (args.stage,)
    record = out / (base + ("" if args.stage == "both" else f"_{args.stage}") + ".jsonl")
    for path in (record, *(out / f"{base}_{name}.npz" for name in names)):
        if path.exists():
            raise SystemExit(f"refusing to write over an existing record: {path}")
    refs = reference_paths(args)
    started = utc_now()
    t0 = time.monotonic()

    X = load_embeddings(args.embeddings, args.embedding_column)
    draw = anchor_indices(
        X.shape[0], prereg_stats.SPLIT_SEED, prereg_stats.HOLDOUT_FRACTION, cfg.n_anchors, prereg_stats.ANCHOR_DRAW_SEED
    )
    if not np.array_equal(draw["anchor_idx"], np.load(refs["anchor_reference"])["anchor_idx"]):
        raise SystemExit(f"the anchor draw differs from the committed anchors in {refs['anchor_reference']}")
    positions = parse_positions(args.anchors, cfg.n_anchors)
    anchor_idx = draw["anchor_idx"][positions]

    model, source = load_decoder(args, X, cfg)
    with torch.no_grad():
        Z = model.encode(torch.as_tensor(X, dtype=torch.float64)).numpy()
    geo = decoder_geometry(SphereProjectedDecoder(model).eval(), torch.as_tensor(Z[anchor_idx]), forward_mode=True)
    frames = ii_frames(geo["J"], geo["Hess"], geo["image"], radial=True, traceless=False)
    del geo
    gate = decoder_gate(frames["s"], np.load(refs["spectra"])["s_insphere"][positions].astype(np.float64))
    _log(f"decoder gate passed: median {gate['gate_median']:.3g}, 95th percentile {gate['gate_p95']:.3g}")

    neigh = knn_panel(X, anchor_idx, cfg.k)["indices"]
    W = boot_weights(neigh, cfg.n_blocks, cfg.n_boot, BOOT_SEED)
    stars, target = read_alpha_stars(refs["alpha_table"]), read_noise_target(refs["noise_record"])
    repo = experiment_root().parent
    prereg = experiment_root() / "results" / "planted-k" / "PREREGISTRATION.md"
    env: Dict[str, Any] = {
        "experiment": EXPERIMENT,
        "row": "environment",
        "encoder": args.encoder,
        "d": args.d,
        "stage": args.stage,
        "timestamp": started,
        "repo_head": git_rev_parse(repo),
        "repo_tracked_changes": _tracked_changes(repo),
        "preregistration_sha256": sha256_file(prereg) if prereg.exists() else None,
        "threads": args.threads,
        "threadpools": [{k: p[k] for k in ("user_api", "internal_api", "num_threads")} for p in threadpool_info()],
        "embeddings": str(args.embeddings),
        "embeddings_sha256": sha256_file(args.embeddings),
        "n": int(X.shape[0]),
        "in_dim": int(X.shape[1]),
        **source,
        **gate,
        "gate_limits": [GATE_MEDIAN, GATE_P95],
        "references": {k: {"path": str(v), "sha256": sha256_file(v)} for k, v in refs.items()},
        "n_anchors": int(len(positions)),
        "positions": args.anchors or "all",
        "k": cfg.k,
        "n_blocks": min(cfg.n_blocks, len(positions)),
        "n_boot": cfg.n_boot,
        "boot_seed": BOOT_SEED,
        "alpha_stars": list(stars),
        "noise_target": target,
        "k1": dataclasses.asdict(cfg.k1),
        "k2": dataclasses.asdict(cfg.k2),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "torch": torch.__version__,
        "python": sys.version.split()[0],
    }
    append(env, record)

    stages = {
        "k1": lambda: run_k1(X, anchor_idx, neigh, frames, positions, W, cfg.k1),
        "k2": lambda: run_k2(X, Z, anchor_idx, neigh, frames["Q"], positions, W, stars, target, cfg.k2),
    }
    for name in names:
        t1 = time.monotonic()
        row, marks, per = stages[name]()
        arrays: Dict[str, Any] = {k: v.astype(np.float32) for k, v in per.items()}
        np.savez_compressed(out / f"{base}_{name}.npz", positions=positions, anchor_idx=anchor_idx, **arrays)
        append(
            {
                "experiment": EXPERIMENT,
                "encoder": args.encoder,
                "d": args.d,
                **row,
                "wall_s": time.monotonic() - t1,
                "timestamp": utc_now(),
            },
            record,
        )
        control_failed = any(m["id"].startswith("K2-P1") and m["result"] == "failed" for m in marks)
        for m in marks:
            append({"experiment": EXPERIMENT, "encoder": args.encoder, "stage": name, **m}, record)
            if not control_failed or m["id"].startswith("K2-P1"):
                _log(f"{m['id']}: {m['result']} ({m['statement']}; value {m['value']})")
        if control_failed:  # pre-registration, section 6.7: the pipeline is wrong, so no other K2 number is read yet
            _log(
                "the K2 control failed: the other K2 marks are in the record and are not to be read until the cause is found"
            )
    append({"experiment": EXPERIMENT, "row": "done", "wall_s": time.monotonic() - t0, "timestamp": utc_now()}, record)
    _log(f"wrote {record}")
    return record


def main(argv: Optional[Sequence[str]] = None, prog: Optional[str] = None) -> None:
    p = build_parser()
    if prog is not None:  # cli.py: --help and argparse errors name the runner file
        p.prog = prog
    run(p.parse_args(argv))
