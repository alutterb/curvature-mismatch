"""Counterfactual normal-scaling test: does the probe's normal component help or hurt, patch by patch?

PURPOSE. The partials of Supplement 07/11 are rank correlations across anchors and cannot say whether
bending AWAY from the label's curvature hurts relative to a flat readout, because no anchor is flat.
This runner asks that question at each anchor by intervening on the readout instead of the manifold.
The fitted global ridge weight ``w`` is split at the anchor into a tangent part ``w_T = J g^-1 J^T w``,
a radial part ``w_rad = (w.x_hat) x_hat`` (the sphere term) and an in-sphere normal part
``w_S = w - w_T - w_rad``. Over the anchor's k-neighbourhood ``w_T.x`` is first order in the chart
coordinate and ``w_S.x`` is second order, ``(1/2) <w_S, II^S>(u,u)`` plus the off-manifold part of the
data. Scaling ``w(t) = w_T + w_rad + t w_S`` and refitting the local intercept makes the local sum of
squares an exact quadratic in ``t``: ``SS(t) = |e0 - t q|^2`` with ``e0`` the centred residual of the
``t = 0`` readout and ``q`` the centred ``w_S.x``. Hence ``t* = <e0,q>/<q,q>`` is the best scaling and the
fitted normal component (``t = 1``) beats the flat one (``t = 0``) iff ``2<e0,q> > <q,q>``, the data-side
analogue of the improvement condition ``2<Hess_M y, K> > |K|^2`` of the manuscript. Per anchor we record
``t*``, the change in local R^2 from ``t = 0`` to ``t = 1``, the same for the full normal part
(``w(t) = w_T + t w_N``), a random in-sphere normal direction as a null (matched on the contracted tensor's
metric norm ``|<v, II^S>|_g``, not on ``|v|``; the ``|v|``-matched version is kept for comparison), and the
decoder's own cross term ``<Hess_M y, <w_N, II^S>>_g`` so its predicted sign can be checked against
the counterfactual outcome. Predictions: ``t* > 0`` for most anchors; ``2<e0,q> > <q,q>`` more often
where the decoder cross term is positive than where it is negative; the random direction never helps.

Geometry (J, D^2F, image at the anchors) is read from the npz the split runner saved; the decoder is
not refit. Everything else reaches the production pipeline through the split runner unchanged.

NOT PRE-REGISTERED, GATES NOTHING. Writes only to its own record.

Usage:
    python curvature-experiment/runners/09_physics_normal_scaling_run.py --mode smoke --threads 8
    python curvature-experiment/runners/09_physics_normal_scaling_run.py --mode physics --d 16 --threads 16 \\
        --geometry-npz <.../09_probe_facing_geometry_d16.npz> --parquet-path <...> --embedding-column vit_base_galaxies \\
        --label-table <cached labels parquet> --record-path curvature-experiment/.cache/09_physics_normal_scaling_vit_base_d16.jsonl
"""

import importlib.util
import os
import sys
from pathlib import Path

DIAGNOSTICS_ROOT = Path(__file__).resolve().parent
NOTEBOOK_ROOT = DIAGNOSTICS_ROOT.parent
_PFS_PATH = DIAGNOSTICS_ROOT / "09_physics_probe_facing_split_run.py"
_spec = importlib.util.spec_from_file_location("physics_probe_facing_split_run", _PFS_PATH)
pfs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pfs)
ppf, adj, runner = pfs.ppf, pfs.adj, pfs.runner

import argparse  # noqa: E402
import hashlib  # noqa: E402
import time  # noqa: E402
from typing import Any, Dict  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402

from pu_manifold import physics_curvature_probe as pcp  # noqa: E402


from curvyprobes.experiments import normal_scaling as _experiment  # noqa: E402  (P3 step 10)
from curvyprobes.experiments.normal_scaling import (  # noqa: E402,F401  (P3 step 10)
    DEFAULT_RECORD_PATH,
    EXPERIMENT,
    T_GRID,
    VARIANTS,
    build_parser,
    scaling_at_anchor,
    summarise,
)


def main() -> None:
    """Entry (P3 step 10): experiments/normal_scaling.py parses sys.argv and runs."""
    _experiment.main()


if __name__ == "__main__":
    main()
