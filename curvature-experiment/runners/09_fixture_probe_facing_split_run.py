"""Probe-facing curvature on the sphere fixture, decomposed into in-sphere and radial parts, with alignment.

PURPOSE. ``09_fixture_probe_facing_run.py`` computed ``pf_curv = |<w_N, II>|_g`` from the full
second fundamental form of the in-sphere generator. On the unit sphere ``<x0, II_ij> = -g_ij``, so
``<w_N, II> = <w_N, II_tan> - (w.x0) g``; the second term is the prediction level times the metric.
This runner rebuilds the same samples, labels, probe and geometry bit-for-bit (by importing that
runner unchanged) and adds: ``pf_tan = |<w_N, II_tan>|_g``, ``pf_rad = sqrt(d) |w.x0|``, and the
alignment ``align_cos = cos_g(Hess_M y, <w_N, II>)`` (and its in-sphere variant), plus the signed
cross term ``<Hess_M y, <w_N, II>>_g`` that the residual expansion's ``|Delta|^2`` contains.

NOT PRE-REGISTERED, GATES NOTHING.

Usage:
    python curvature-experiment/runners/09_fixture_probe_facing_split_run.py --mode smoke --threads 8
    python curvature-experiment/runners/09_fixture_probe_facing_split_run.py --mode full --gammas -1,0.6 --threads 16
"""

import importlib.util
import os
import sys
from pathlib import Path

DIAGNOSTICS_ROOT = Path(__file__).resolve().parent
NOTEBOOK_ROOT = DIAGNOSTICS_ROOT.parent
_PF_PATH = DIAGNOSTICS_ROOT / "09_fixture_probe_facing_run.py"
_spec = importlib.util.spec_from_file_location("fixture_probe_facing_run", _PF_PATH)
pf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pf)
fx, adj, runner = pf.fx, pf.adj, pf.runner

import argparse  # noqa: E402
import time  # noqa: E402
from typing import Any, Dict  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402

from pu_manifold import physics_curvature_probe as pcp  # noqa: E402


from curvyprobes.experiments import fixture_probe_facing_split as _experiment  # noqa: E402  (P3 step 10)
from curvyprobes.experiments.fixture_probe_facing_split import COLUMNS, DEFAULT_RECORD_PATH, EXPERIMENT, build_parser, run_gamma  # noqa: E402,F401  (P3 step 10)


from curvyprobes.geometry.algebra import g_inner  # noqa: E402,F401  (P3 step 8; merged with pfs's copy)


from curvyprobes.probes.probe_facing import fixture_split_columns as split_columns  # noqa: E402,F401  (P3 step 8)


from curvyprobes.fixtures import BUMP_FLIP, bumpalt  # noqa: E402,F401  (P3 step 9)


def main() -> None:
    """Entry (P3 step 10): experiments/fixture_probe_facing_split.py parses sys.argv and runs."""
    _experiment.main()


if __name__ == "__main__":
    main()
