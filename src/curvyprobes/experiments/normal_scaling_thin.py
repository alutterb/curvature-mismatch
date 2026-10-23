"""Thin the counterfactual's anchors to pairwise-disjoint neighbourhoods, for a sign test with independent units.

Moved from runners/09_physics_normal_scaling_thin_run.py (P3 step 10), whose docstring describes the experiment; that
file stays as its entry script. build_parser, config_from_args (no IO) and run(cfg).
"""

import argparse
from typing import Optional, Sequence

import numpy as np

from curvyprobes.config.schema import ThinConfig
from curvyprobes.data.embeddings import read_unit_rows
from curvyprobes.data.sampling import anchor_indices
from curvyprobes.probes.panels import knn_panel
from curvyprobes.stats import greedy_independent, overlap_matrix


THRESHOLDS = (0.0, 0.01, 0.02, 0.05, 0.10)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--parquet-path", required=True)
    p.add_argument("--embedding-column", required=True)
    p.add_argument(
        "--arrays-npz", required=True, help="per-anchor arrays of the counterfactual run (anchor order check)"
    )
    p.add_argument("--out", required=True)
    p.add_argument("--threads", type=int, default=8)
    return p


def run(cfg: ThinConfig) -> None:
    X = read_unit_rows(cfg.parquet_path, cfg.embedding_column)
    n = X.shape[0]
    split = anchor_indices(
        n, cfg.split.split_seed, cfg.split.holdout_fraction, cfg.anchors.n_anchors, cfg.anchors.anchor_seed
    )
    a = split["anchor_idx"]
    stored = np.load(cfg.arrays_npz)["anchor_idx"]
    assert np.array_equal(stored, a), "anchor draw differs from the stored arrays"
    panel = knn_panel(X, a, cfg.anchors.k)
    ov = overlap_matrix(panel["indices"])
    keeps = {f"keep_{thr:g}": greedy_independent(ov, thr) for thr in THRESHOLDS}
    iu = np.triu_indices(ov.shape[0], 1)
    np.savez_compressed(
        cfg.out,
        anchor_idx=a,
        overlap=ov.astype(np.float32),
        k=cfg.anchors.k,
        thresholds=np.array(THRESHOLDS),
        **keeps,  # type: ignore[arg-type]
    )
    print(
        f"anchors {len(a)}; pairwise overlap median {np.median(ov[iu]):.4f} p90 {np.percentile(ov[iu], 90):.3f} max {ov[iu].max():.3f}; kept at thresholds "
        + ", ".join(f"{thr:g}: {int(m.sum())}" for thr, m in zip(THRESHOLDS, keeps.values()))
        + f"; -> {cfg.out}"
    )


def config_from_args(args: argparse.Namespace) -> ThinConfig:
    return ThinConfig(
        parquet_path=args.parquet_path,
        embedding_column=args.embedding_column,
        arrays_npz=args.arrays_npz,
        out=args.out,
        threads=args.threads,
    )


def main(argv: Optional[Sequence[str]] = None, prog: Optional[str] = None) -> None:
    """Parse, build the config, run. cli.py passes prog (the runner file's name), so --help and argparse errors read
    as they did; a runner file calls main() and argparse names that file itself."""
    parser = build_parser()
    if prog is not None:
        parser.prog = prog
    run(config_from_args(parser.parse_args(argv)))
