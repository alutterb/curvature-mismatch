"""Phase 02.5 local mean-curvature estimator: arrays in, arrays/dicts out.

No file I/O in any function here; the runners under ``curvature-experiment/runners/`` own
paths and caching. Constants (k, d, tolerances, thresholds) live in
``02.5-PREREGISTRATION.md``, never hardcoded in this module.

No module-level torch import: this package's Phase 1 callers run with numpy/joblib
only (same posture as the sibling ``curvature.py`` and ``geometry_probes.py``).

This module is deliberately separate from ``curvature.py``. That sibling module's four
``NotImplementedError`` stubs (``first_fundamental_form``, ``second_fundamental_form``,
``mean_curvature_vector``, ``metric_condition_number``) are each docstring-labelled
"Implemented in Phase 3 (CURV-0N)" and are never edited, filled, or imported by this
phase; see ``02.5-01-PLAN.md``'s ``<decisions_resolved_here>`` OQ-1. Everything below
is a deliberate, phase-scoped duplication of the underlying mathematics, not a shortcut
around that boundary.

Curvature convention (see ``<decisions_resolved_here>`` OQ-CONV in ``02.5-01-PLAN.md``):
every analytic fixture and every estimator in this module reports the UNNORMALIZED trace
of the second fundamental form, ``H = tr(II)``, never the averaged ``H/d`` convention.
Spearman rank correlation (this phase's gating statistic) is invariant to that constant
factor, but the non-gating median relative error and any cross-estimator agreement check
would silently be wrong by a factor of ``d`` under the wrong convention.
"""

from typing import Optional

import numpy as np
from scipy.special import gammaln
from scipy.stats import spearmanr
from sklearn.datasets import make_swiss_roll
from sklearn.neighbors import NearestNeighbors


from curvyprobes.geometry.conventions import CURVATURE_PROBE_CONVENTION as CURVATURE_CONVENTION  # noqa: E402,F401  (P3 step 3)


# --- Swiss roll analytic ground truth ------------------------------------------------


from curvyprobes.geometry.point_cloud import (  # noqa: E402,F401  (P3 step 2)
    centroid_mean_curvature,
    local_density_weights,
    local_tangent_basis,
    make_swiss_roll_fixture,
    mean_curvature_norm,
    median_relative_error,
    spearman_gate_statistic,
    swiss_roll_analytic_H,
    swiss_roll_analytic_H_scaled,
)


# --- local tangent space --------------------------------------------------------------


# --- D-06 density correction ------------------------------------------------------------


# --- gating estimator (D-05) ------------------------------------------------------------


# --- D-01's gating statistic ------------------------------------------------------------
