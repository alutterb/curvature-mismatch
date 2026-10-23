"""Thin the counterfactual's anchors to pairwise-disjoint neighbourhoods, for a sign test with independent units.

The 512 anchors of ``09_physics_normal_scaling_run.py`` have overlapping 2,048-neighbourhoods on 86,471 points, so a
sign test over all of them is anticonservative. This script recomputes the same anchors and k-NN panel (deterministic:
same seeds, same X), computes the full pairwise neighbourhood-overlap matrix, and keeps anchors greedily in anchor order whenever their
overlap with every kept anchor is at most a threshold fraction of k (thresholds 0, 0.01, 0.02, 0.05, 0.10; exact
disjointness from the union of kept sets keeps only 6-7 anchors, since a few kept sets already cover ~14% of the data). The sign tests themselves are computed offline from the mask and the per-anchor arrays.

NOT PRE-REGISTERED, GATES NOTHING.

Usage:
    python curvature-experiment/runners/09_physics_normal_scaling_thin_run.py --parquet-path <...> --embedding-column vit_base_galaxies \\
        --arrays-npz <09_physics_normal_scaling_<enc>_d<d>.npz> --out <..._thin.npz> --threads 16
"""

import argparse
import sys
from pathlib import Path

import numpy as np

DIAGNOSTICS_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(DIAGNOSTICS_ROOT.parent))
from pu_manifold import physics_curvature_probe as pcp  # noqa: E402


from curvyprobes.data.embeddings import read_unit_rows as load_embeddings  # noqa: E402,F401  (P3 step 10)


from curvyprobes.experiments import normal_scaling_thin as _experiment  # noqa: E402  (P3 step 10)
from curvyprobes.experiments.normal_scaling_thin import THRESHOLDS, build_parser  # noqa: E402,F401  (P3 step 10)


from curvyprobes.stats import greedy_independent, overlap_matrix  # noqa: E402,F401  (P3 step 8)


def main() -> None:
    """Entry (P3 step 10): experiments/normal_scaling_thin.py parses sys.argv and runs."""
    _experiment.main()


if __name__ == "__main__":
    main()
