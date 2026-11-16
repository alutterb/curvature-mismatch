"""Inputs of stage R1 (real_r1.py): the committed references, the geometry at the anchors, and the label table.

The label table is opened in ``load_labels`` and nowhere else, and real_r1.py calls it only after the gate has passed.

Two domains: the paper's galaxies (the default, every path and check as committed for ViT-B) and QM9 molecules
(``--domain qm9``: the labels gap, mu, alpha, cv; the committed molecule table, one column per label, no sentinels;
the references and the pre-registration under ``results/qm9-local-probes/``).
"""

import argparse
from pathlib import Path
from typing import Any, Dict, Literal, Sequence, Tuple

import numpy as np

from curvyprobes.config.schema import AEConfig
from curvyprobes.geometry.local_fit import ii_frames
from curvyprobes.storage.paths import experiment_root
from curvyprobes.storage.records import read_rows, sha256_file


QM9_LABELS = ("gap", "mu", "alpha", "cv")  # the pre-registered list on QM9; a label's position seeds its twins


QM9_LABEL_TABLE_SHA = "c74aba84d4e623018ac77799af78ca8667963afabc24a42798d538f517206dea"  # molecules.yaml


QM9_RESULTS = "qm9-local-probes"


def add_domain_flag(p: argparse.ArgumentParser) -> None:
    p.add_argument("--domain", choices=("galaxy", "qm9"), default="galaxy", help="the paper's galaxies or QM9")


def domain_labels(domain: str, galaxy: Tuple[str, ...]) -> Tuple[str, ...]:
    """The domain's pre-registered label list; ``galaxy`` is the galaxy list of the calling stage."""
    return QM9_LABELS if domain == "qm9" else galaxy


def preregistration(domain: str, experiment: str) -> Path:
    """The pre-registration a run that reads labels records: the stage's own on galaxies, the QM9 one on QM9."""
    return experiment_root() / "results" / (QM9_RESULTS if domain == "qm9" else experiment) / "PREREGISTRATION.md"


def reference_paths(args: argparse.Namespace) -> Dict[str, Path]:
    """The committed files the run reads, each overridable by its flag."""
    results = experiment_root() / "results"
    if getattr(args, "domain", "galaxy") == "qm9":
        qm9 = results / QM9_RESULTS
        defaults = {
            "spectra": qm9 / "inputs" / f"ii_rank_{args.encoder}_d{args.d}_spectra.npz",
            "alpha_table": qm9 / "records" / f"12_alpha_select_{args.encoder}.jsonl",
            "anchor_reference": qm9 / "inputs" / "anchors_qm9.npz",
        }
    else:
        defaults = {
            "spectra": results / "ii-rank" / f"ii_rank_{args.encoder}_d{args.d}_spectra.npz",
            "alpha_table": results / "alpha-star" / "records" / f"12_alpha_select_{args.encoder}.jsonl",
            "anchor_reference": experiment_root().parent / "results" / "reliability" / "anchor_labels.npz",
        }
    return {k: Path(getattr(args, k) or v) for k, v in defaults.items()}


def read_alpha_table(path: Path, X: np.ndarray) -> Dict[str, Dict[str, Any]]:
    """Per label of the committed alpha-select record: alpha*, its five fold penalties and the label's out-of-fold
    R^2 at them. Stops when the record was made on embeddings of another size."""
    rows = read_rows(path)
    env = next((r for r in rows if r.get("row") == "environment"), {})
    if (env.get("n"), env.get("in_dim")) != X.shape:
        raise SystemExit(f"{path}: selected on embeddings of shape {(env.get('n'), env.get('in_dim'))}, not {X.shape}")
    return {
        r["label"]: {
            "alpha_star": float(r["alpha_star"]),
            "fold_alphas": tuple(float(a) for a in r["fold_alphas"]),
            "oof_r2": float(r["oof_r2"]),
        }
        for r in rows
        if r.get("row") == "result"
    }


def load_geometry(
    args: argparse.Namespace, X: np.ndarray, draw: np.ndarray, positions: np.ndarray, ae: AEConfig
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """The decoder's Jacobian J, Hessian Hess and image at the anchors, and where they came from: the stored geometry
    of the paper's seed-0 decoder, or decoder weights by path (stage K's loader)."""
    if args.geometry is not None:
        z = np.load(args.geometry)
        if not np.array_equal(z["anchor_idx"], draw):
            raise SystemExit(f"the stored geometry's anchors differ from the committed anchors: {args.geometry}")
        geo = {k: z[k][positions] for k in ("J", "Hess", "image")}
        return geo, {"geometry": str(args.geometry), "geometry_sha256": sha256_file(args.geometry)}
    import torch

    from curvyprobes.experiments.planted_k import PlantedConfig, load_decoder  # imports torch: kept off the label path
    from curvyprobes.geometry.decoder import decoder_geometry
    from curvyprobes.models.fit import SphereProjectedDecoder

    model, source = load_decoder(args, X, PlantedConfig(ae=ae))
    with torch.no_grad():
        Z = model.encode(torch.as_tensor(X[draw[positions]], dtype=torch.float64))
    geo = decoder_geometry(SphereProjectedDecoder(model).eval(), Z, forward_mode=True)
    return {k: geo[k] for k in ("J", "Hess", "image")}, source


def load_frames(
    args: argparse.Namespace, X: np.ndarray, draw: np.ndarray, positions: np.ndarray, ae: AEConfig
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """The tangent frame Q, the strengths s and the patterns V at the anchors (``load_geometry``), and their source."""
    geo, source = load_geometry(args, X, draw, positions, ae)
    return ii_frames(geo["J"], geo["Hess"], geo["image"], radial=True, traceless=False), source


def load_labels(label_table: str, names: Sequence[str], X: np.ndarray, domain: str = "galaxy") -> Dict[str, np.ndarray]:
    """The real labels, paired with the rows of X by the repository's own join (``data.labels.load_physics``: column
    map, sentinels, row count and offset as in every paper run; on QM9 the identity map of the October battery, each
    label its own column, no sentinels, rows in the table's order, which is the order the embeddings were made in).
    The label table is opened here and nowhere else."""
    import pandas as pd

    from curvyprobes.config.schema import data_config
    from curvyprobes.data.embeddings import physics_readers
    from curvyprobes.data.labels import load_physics
    from curvyprobes.experiments.curvature_capacity import LABEL_TABLE_SHA

    want = QM9_LABEL_TABLE_SHA if domain == "qm9" else LABEL_TABLE_SHA
    got = sha256_file(label_table)
    if got != want:
        raise SystemExit(f"label table sha256 {got} is not the paper's {want}: {label_table}")
    csv = ",".join(names)
    label_map: Literal["galaxy", "identity"] = "identity" if domain == "qm9" else "galaxy"
    data = data_config(csv, None, None, label_table, X.shape[0], label_map, None, "local_install_time")
    _, read_table = physics_readers(data, pd.read_parquet(label_table))
    loaded = load_physics(
        csv,
        lambda: {"X": X, "n_rows": X.shape[0]},
        read_table,
        dict(data.labels.column_map),
        data.labels.sentinels,
        data.assumed_offset,
        X.shape[1],
        data.labels.revision,
    )
    return {name: np.asarray(loaded["labels"][name], dtype=np.float64) for name in names}
