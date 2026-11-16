"""Fit the seed-0 decoder of an encoder on CPU and store what stages R1 and the local probes read from it.

Label-free. The fit is stage K's refit (planted_k.load_decoder: the plain auto-encoder of AEConfig, the paper's
holdout split, sphere projection). The geometry at the paper's 512 anchors is then taken from the saved weights in
float64, by stage R1's loader (real_r1_inputs.load_geometry), so it is the geometry a later run with
--decoder-weights computes. Written to --out: the state dict, the geometry in the layout ii-rank reads
(09_probe_facing_geometry_d{d}_seed0.npz: anchor_idx, J, Hess, image as float32), the in-sphere spectra at the
anchors (ii_rank_{encoder}_d{d}_spectra.npz, the reference a later run is checked against) and a record.
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from curvyprobes import runtime
from curvyprobes.config import prereg_stats
from curvyprobes.config.schema import AEConfig
from curvyprobes.data.sampling import anchor_indices
from curvyprobes.experiments.planted_k import PlantedConfig, load_decoder, load_embeddings
from curvyprobes.experiments.real_r1_inputs import load_geometry
from curvyprobes.geometry.ii_spectrum import ii_spectra
from curvyprobes.storage.paths import experiment_root
from curvyprobes.storage.records import append, git_rev_parse, sha256_file, utc_now


EXPERIMENT = "decoder-fit"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--encoder", required=True, help="encoder name, e.g. molformer_xl")
    p.add_argument("--embeddings", required=True, help="an .npz holding X, or a parquet read with --embedding-column")
    p.add_argument("--embedding-column", default=None)
    p.add_argument("--d", type=int, default=16)
    p.add_argument("--out", required=True, help="directory for the weights, the geometry, the spectra and the record")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--commit", default=None, help="the code's commit, for a tree deployed without its git directory")
    return p


def _log(message: str) -> None:
    print(f"[{EXPERIMENT} {utc_now()}] {message}", flush=True)


def run(args: argparse.Namespace, ae: AEConfig = AEConfig(), n_anchors: int = prereg_stats.N_ANCHORS) -> Path:
    """Fit, save and record; returns the record's path. ``ae`` and ``n_anchors`` are shrunk by the unit tests."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.encoder}_d{args.d}_seed0"
    paths = {
        "weights": out / f"decoder_{stem}.pt",
        "geometry": out / f"09_probe_facing_geometry_d{args.d}_seed0.npz",
        "spectra": out / f"ii_rank_{args.encoder}_d{args.d}_spectra.npz",
        "record": out / f"decoder_fit_{stem}.jsonl",
    }
    for path in paths.values():
        if path.exists():
            raise SystemExit(f"refusing to write over an existing file: {path}")
    t0 = time.monotonic()
    X = load_embeddings(args.embeddings, args.embedding_column)
    draw = anchor_indices(
        X.shape[0], prereg_stats.SPLIT_SEED, prereg_stats.HOLDOUT_FRACTION, n_anchors, prereg_stats.ANCHOR_DRAW_SEED
    )["anchor_idx"]
    _log(f"embeddings {X.shape}, {len(draw)} anchors; fitting the decoder at d = {args.d}")

    fit_args = argparse.Namespace(decoder_weights=None, save_decoder=str(paths["weights"]), d=args.d, geometry=None)
    _, source = load_decoder(fit_args, X, PlantedConfig(ae=ae))
    _log(f"fit done: variance explained {source['var_explained']:.5f}, {source['wallclock_fit_s']:.0f} s")

    geo_args = argparse.Namespace(decoder_weights=str(paths["weights"]), d=args.d, geometry=None)
    geo, _ = load_geometry(geo_args, X, draw, np.arange(len(draw)), ae)
    np.savez_compressed(
        paths["geometry"],
        anchor_idx=draw,
        J=geo["J"].astype(np.float32),
        Hess=geo["Hess"].astype(np.float32),
        image=geo["image"].astype(np.float32),
    )
    spectra = ii_spectra(geo["J"], geo["Hess"], geo["image"])
    np.savez_compressed(paths["spectra"], s_insphere=spectra["s_insphere"].astype(np.float32))
    _log("geometry and spectra written")

    import torch

    append(
        {
            "experiment": EXPERIMENT,
            "row": "fit",
            "encoder": args.encoder,
            "d": args.d,
            "timestamp": utc_now(),
            "repo_head": args.commit or git_rev_parse(experiment_root().parent),
            "embeddings": str(args.embeddings),
            "embeddings_sha256": sha256_file(args.embeddings),
            "embedding_column": args.embedding_column,
            "n": int(X.shape[0]),
            "in_dim": int(X.shape[1]),
            "n_anchors": int(len(draw)),
            "hidden": list(ae.hidden),
            "var_explained": float(source["var_explained"]),
            "wallclock_fit_s": float(source["wallclock_fit_s"]),
            "decoder_sha256": source["decoder_sha256"],
            "geometry_sha256": sha256_file(paths["geometry"]),
            "spectra_sha256": sha256_file(paths["spectra"]),
            "insphere_s_p50": float(np.median(spectra["s_insphere"])),
            "radial_dev_max": float(spectra["radial_dev"].max()),
            "threads": runtime.applied_threads(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "python": sys.version.split()[0],
            "wall_s": time.monotonic() - t0,
        },
        paths["record"],
    )
    _log(f"done in {time.monotonic() - t0:.0f} s -> {out}")
    return paths["record"]


def main(argv: Optional[Sequence[str]] = None, prog: Optional[str] = None) -> None:
    parser = build_parser()
    if prog is not None:
        parser.prog = prog
    run(parser.parse_args(argv))
