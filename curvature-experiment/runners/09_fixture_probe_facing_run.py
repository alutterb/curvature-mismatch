"""Probe-facing curvature on the sphere fixture: the local-residual theorem, term by term.

PURPOSE. Supplement 03 and Supplement 04 § 8 measured the sealed Phase 9 statistic (controlled
partial of ``||H_tan||`` against the local R^2 of a global ridge probe) on the adjudication fixture
with exact curvature, and found a curve in the density-curvature coupling: −0.29 at coupling +0.80,
a plateau near +0.22 for coupling below +0.15. Why an intrinsic-linear label reads POSITIVE at
zero coupling was left unresolved. This runner computes, per anchor and from exact geometry, the
quantities the second-order expansion of the residual contains, and asks which of them
carries the association.

THE EXPANSION. Global affine probe ``yhat = w.x + b0`` on a d-manifold M in R^D. At an anchor x0
with orthonormal tangent frame, second fundamental form II and normal part w_N of w:

    Hess_M(yhat) = <w_N, II>                  (restriction of a linear map to a submanifold)
    r = y - yhat,  E_patch[r^2] = c^2 + s^2 |delta|^2 + (s^4/4) [ (tr Delta)^2 + 2 |Delta|_F^2 ] + O(s^5)

with ``c`` the residual at the anchor, ``delta = grad_M y - grad_M yhat`` the gradient mismatch,
``Delta = Hess_M y - <w_N, II>`` the Hessian mismatch, ``s^2`` the isotropic second moment of the
patch, and all norms in the induced metric. Local R^2 = 1 - E[r^2] / Var_patch(y).

EXACT GEOMETRY. The fixture generator is ``G(z) = Q v(z)/|v(z)|`` with ``v`` supported on d+2
coordinates, so all geometry is computed in the unrotated R^(d+2) by central finite differences
(J, second derivatives), and ``w`` is rotated into that frame by ``Q^T``. Christoffel symbols come
from the tangential part of the second derivative, ``Gamma^k_ij = (g^{-1} J^T d_i d_j f)^k``, and
``Hess_M y = d^2 y - Gamma . dy`` for a label given in the chart coordinates z. Supplement 03
verified this finite-difference field against the sealed autodiff at rank 1.000000.

PER-ANCHOR COLUMNS (all exact): ``exact_H_tan`` (reference, the sealed verdict field),
``pf_curv`` = |<w_N, II>|_g, ``pf_trace_tan`` = <w_N, H_tan>, ``pf_trace_rad`` = -d <w, x0>,
``hess_mismatch`` = |Delta|_g, ``grad_mismatch`` = |delta|_g, ``bias_sq`` = c^2, ``pred_resid``
= the expansion's E[r^2] with s^2 = r_k^2/(d+2), ``pred_local_r2`` = 1 - pred_resid / pred_var.
Each is (i) Spearman-correlated with the measured local R^2 and with ``exact_H_tan``, and (ii)
run through the sealed three-control partial against the measured local R^2.

Samples are rebuilt bit-for-bit as ``09_fixture_probe_decodability_run.py`` builds them (same
pool, seeds, weighting, anchors, labels, probe), by importing that runner unchanged.

NOT PRE-REGISTERED, GATES NOTHING.

Usage:
    python curvature-experiment/runners/09_fixture_probe_facing_run.py --mode smoke --threads 8
    python curvature-experiment/runners/09_fixture_probe_facing_run.py --mode full --gammas -1,0,0.4,0.6,0.8,1 --threads 16
"""

import importlib.util
import os
import sys
from pathlib import Path

DIAGNOSTICS_ROOT = Path(__file__).resolve().parent
NOTEBOOK_ROOT = DIAGNOSTICS_ROOT.parent
_FIX_PATH = DIAGNOSTICS_ROOT / "09_fixture_probe_decodability_run.py"
_spec = importlib.util.spec_from_file_location("fixture_probe_decodability_run", _FIX_PATH)
fx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fx)
adj, runner = fx.adj, fx.runner

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from typing import Any, Dict  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402

from pu_manifold import physics_curvature_probe as pcp  # noqa: E402


from curvyprobes.experiments import fixture_probe_facing as _experiment  # noqa: E402  (P3 step 10)
from curvyprobes.experiments.fixture_probe_facing import COLUMNS, DEFAULT_RECORD_PATH, EXPERIMENT, build_parser, run_gamma  # noqa: E402,F401  (P3 step 10)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


# --- exact geometry at a small batch of latents ------------------------------------------------


from curvyprobes.geometry.finite_difference import fd_geometry  # noqa: E402,F401  (P3 step 8)


from curvyprobes.fixtures import label_derivatives  # noqa: E402,F401  (P3 step 9)


from curvyprobes.geometry.algebra import metric_norms  # noqa: E402,F401  (P3 step 8; merged with ppf's copy)


from curvyprobes.probes.probe_facing import probe_facing_columns  # noqa: E402,F401  (P3 step 8)


# --- one gamma ---------------------------------------------------------------------------------


def main() -> None:
    """Entry (P3 step 10): experiments/fixture_probe_facing.py parses sys.argv and runs."""
    _experiment.main()


if __name__ == "__main__":
    main()
