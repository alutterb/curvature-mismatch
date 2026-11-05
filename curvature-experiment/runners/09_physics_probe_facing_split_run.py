"""Probe-facing curvature on the Physics anchors, decomposed, with the label's intrinsic Hessian from data.

PURPOSE. ``09_physics_probe_facing_run.py`` computed ``pf_curv = |<w_N, II>|_g`` from the decoder's full second
fundamental form. On the unit sphere that II contains the sphere's own radial part,
``<x_hat, II_ij> = -g_ij``, so ``<w_N, II> = <w_N, II_tan> - (w.x_hat) g``: the second term is the
prediction level at the anchor times the metric, not the shape of the embedding manifold. This
runner (i) splits the probe-facing curvature into its in-sphere part ``pf_tan = |<w_N, II_tan>|_g``
and its radial part ``pf_rad = sqrt(d) |w.x_hat|`` and re-runs the partials for each, and (ii)
estimates the label's intrinsic Hessian ``Hess_M y`` per anchor from the data by a local quadratic
regression of ``y`` on the tangent-projected coordinates ``u = g^{-1} J^T (x - x0)`` of the anchor's
k neighbours (in those coordinates the fitted quadratic coefficient IS the covariant Hessian: the
Christoffel correction is absorbed because ``x - x0 = J u + II(u,u)/2 + ...`` and II is normal).
With ``Hess_M y`` in hand the residual expansion's variable ``Delta = Hess_M y - <w_N, II>`` and
the alignment ``cos_g(Hess_M y, <w_N, II>)`` are available on real data; the same regression
applied to the probe's own prediction ``w.x`` gives a data-side estimate of ``<w, II_data>`` that
checks the decoder's II in the probe direction against the point cloud itself.

Geometry at the anchors (J, D^2F, image, latent codes) is read from the npz ``09_physics_probe_facing_run.py`` saved
under ``<output root>/probe-facing/``; the decoder is not refit. Everything else (embeddings,
labels, anchors, k-NN panel, out-of-fold probe, local R^2, controls, Freedman-Lane partial) is the
production pipeline's own call, reached through ``09_physics_probe_facing_run.py`` unchanged.

NOT PRE-REGISTERED, GATES NOTHING. Writes only to its own record.

Usage:
    python curvature-experiment/runners/09_physics_probe_facing_split_run.py --mode smoke --threads 8
    HF_HOME=... EFFDIM_09_OUTPUT_ROOT=... python curvature-experiment/runners/09_physics_probe_facing_split_run.py \\
        --mode physics --d-values 16,20 --threads 16
"""

import importlib.util
import os
import sys
from pathlib import Path

DIAGNOSTICS_ROOT = Path(__file__).resolve().parent
NOTEBOOK_ROOT = DIAGNOSTICS_ROOT.parent
_PPF_PATH = DIAGNOSTICS_ROOT / "09_physics_probe_facing_run.py"
_spec = importlib.util.spec_from_file_location("physics_probe_facing_run", _PPF_PATH)
ppf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ppf)
adj, runner = ppf.adj, ppf.runner

import argparse  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from typing import Any, Dict, List  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402

from pu_manifold import physics_curvature_probe as pcp  # noqa: E402


from curvyprobes.experiments import probe_facing_split as _experiment  # noqa: E402  (P3 step 10)
from curvyprobes.experiments.probe_facing_split import COLUMNS, DEFAULT_RECORD_PATH, EXPERIMENT, build_parser  # noqa: E402,F401  (P3 step 10)


from curvyprobes.geometry.decoder import geometry_forward_mode, scored_geometry  # noqa: E402,F401  (P3 step 8)


from curvyprobes.experiments.probe_facing_split import add_domain_args, domain_env  # noqa: E402,F401  (P3 step 10)


def apply_domain_flags(args: argparse.Namespace) -> None:
    """Set the physics_labels globals the loaders read, before any loader shim is installed. A no-op at the defaults."""
    if args.expected_rows is not None:
        ppf.pl.EXPECTED_N_PHYSICS_ROWS = int(args.expected_rows)
    if args.label_map == "identity":
        ppf.pl.LABEL_COLUMN_MAP = {name: name for name in args.labels.split(",")}
        ppf.pl.SENTINEL_VALUES = ()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


from curvyprobes.geometry.decoder import geometry_from_arrays  # noqa: E402,F401  (P3 step 8)


from curvyprobes.geometry.algebra import local_quadratics, quad_design, unpack_sym  # noqa: E402,F401  (P3 step 8)


from curvyprobes.geometry.algebra import g_inner  # noqa: E402,F401  (P3 step 8)


from curvyprobes.probes.probe_facing import split_columns  # noqa: E402,F401  (P3 step 8)


def main() -> None:
    """Entry (P3 step 10): experiments/probe_facing_split.py parses sys.argv and runs."""
    _experiment.main()


if __name__ == "__main__":
    main()
