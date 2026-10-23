"""Curvature versus density on a known surface: the Phase 9 probe pipeline on the sphere fixture.

PURPOSE. Notebooks 09.1 and 09.2 ran the sealed Phase 9 pipeline (OOF ridge probe, k-NN local
R^2, three controls, controlled partial Spearman, Freedman-Lane null) on the Swiss roll with
EXACT curvature and found (a) an intrinsic-linear label gives a negative curvature partial that
is stable when the density-curvature coupling is flipped, and (b) the ridge null (an
ambient-linear label at alpha=100) carries a partial that tracks the coupling sign for sign:
density leakage past the log-radius control, separable from curvature. The roll cannot go
further: it is a one-parameter surface, so curvature, density and position are the same
variable, and it lives in R^3 where neither production curvature instrument is in regime.

This runner repeats the design on the Phase 9 adjudication fixture (``InSphereGenerator`` from
``09_instrument_adjudication_run.py``, unchanged): unit sphere in R^768, d=16, n=86,471,
k=2048, 512 holdout anchors, the production regime. Three things the roll could not do:

  1. Set the density-curvature coupling by construction. A latent pool of ``pool_multiple * n``
     points is drawn from the fixture's scale mixture; for each ``gamma`` in ``--gammas`` the
     sample is a weighted subsample WITHOUT replacement with weights ``||H_tan||^gamma`` (gamma=0
     is a uniform subsample). Same surface, same generator, only the sampling changes.
  2. Score three curvature columns on the same anchors: exact pointwise ``||H_tan||`` (sealed
     autodiff of the generator at the anchor's own latent), exact PATCH-MEAN ``||H_tan||`` over
     the anchor's k neighbours, and the decoder instrument (Amendment 01, frozen fit protocol).
     Pointwise-vs-patch tests the scale explanation; exact-vs-decoder tests the instrument
     explanation.
  3. Three label arms with known structure: ambient-linear (``y = w . x``, the ridge null),
     intrinsic-linear (``y = a . z``) and a smooth nonlinear function of z whose ridge fit is
     deliberately imperfect, so the "probe fits where data is dense" mechanism can appear.

EXACT CURVATURE FOR THE POOL. The sealed autodiff costs 0.14-0.5 s per point at 16 threads, too
slow for a 260k pool. Curvature is invariant under the fixed rotation Q, and the unrotated map
``f(z) = normalize([stereo(z); a*bumps(z)])`` lives in R^(d+2), so ``||H_tan||`` is computed for
the pool by batched central finite differences of f in R^(d+2) with an independent numpy
implementation of ``H = tr_g(II)``. At the 512 anchors the run compares that number with the
sealed autodiff value and records the agreement; the anchor column ``exact_point`` is the sealed
autodiff value, the pool weights and the ``exact_patch`` column use the finite-difference field.

NOT PRE-REGISTERED, GATES NOTHING. Diagnostic, additive to the record; no sealed constant is
reinterpreted and no Phase 9 verdict depends on it.

Usage:
    python curvature-experiment/runners/09_fixture_probe_decodability_run.py --mode smoke
    python curvature-experiment/runners/09_fixture_probe_decodability_run.py --mode full --gammas -1,0,1 \\
        --threads 16
    python curvature-experiment/runners/09_fixture_probe_decodability_run.py --mode full --skip-decoder
"""

import importlib.util
import os
import sys
from pathlib import Path

DIAGNOSTICS_ROOT = Path(__file__).resolve().parent
NOTEBOOK_ROOT = DIAGNOSTICS_ROOT.parent
_ADJ_PATH = DIAGNOSTICS_ROOT / "09_instrument_adjudication_run.py"

# The adjudication runner loads the production runner, which applies the `--threads` cap before
# numpy/torch are imported. Same mechanism, called not copied.
_spec = importlib.util.spec_from_file_location("instrument_adjudication_run", _ADJ_PATH)
adj = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(adj)
runner = adj.runner

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from typing import Any, Dict, List  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from pu_manifold import decoder_curvature  # noqa: E402
from pu_manifold import physics_curvature_probe as pcp  # noqa: E402


from curvyprobes.experiments import fixture_decodability as _experiment  # noqa: E402  (P3 step 10)
from curvyprobes.experiments.fixture_decodability import (  # noqa: E402,F401  (P3 step 10)
    COLUMN_NAMES,
    DEFAULT_RECORD_PATH,
    EXPERIMENT,
    FULL,
    LABEL_NAMES,
    PRODUCTION_STEMS,
    SMOKE,
    build_arg_parser,
    run_gamma,
)


from curvyprobes.geometry.finite_difference import FD_CHUNK, FD_STEP  # noqa: E402,F401  (P3 step 8)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _append(row: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(row, default=float) + "\n")


def _refuse_production_record(path: Path) -> None:
    for stem in PRODUCTION_STEMS:
        if path.name.startswith(stem):
            raise SystemExit(f"refusing to write to a Phase 9 production record path: {path}")


from curvyprobes.stats import spearman_masked as _spearman  # noqa: E402,F401  (P3 step 8)


# --- exact curvature of the unrotated map by finite differences ------------------------------


from curvyprobes.geometry.finite_difference import _unrotated_map, fd_H_tan_norm  # noqa: E402,F401  (P3 step 8)


# --- sampling, labels, columns ----------------------------------------------------------------


from curvyprobes.fixtures import make_decodability_labels as make_labels, weighted_subsample  # noqa: E402,F401  (P3 step 9)


from curvyprobes.config.schema import ProbeConfig  # noqa: E402  (P3 step 8)
from curvyprobes.probes import panels as _panels  # noqa: E402  (P3 step 8)


def probe_outcome(X: np.ndarray, y: np.ndarray, panel: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """Adapter (P3 step 8): the probe constants read from pcp at call time."""
    return _panels.probe_outcome(X, y, panel, ProbeConfig(alpha=pcp.ALPHA_RIDGE, n_folds=pcp.N_OOF_FOLDS,
                                                          fold_seed=pcp.OOF_FOLD_SEED,
                                                          min_finite=pcp.MIN_FINITE_NEIGHBOURS))


from curvyprobes.stats import partial_row_with_raw as partial_row  # noqa: E402,F401  (P3 step 8)


# --- one gamma ---------------------------------------------------------------------------------


# --- main ----------------------------------------------------------------------------------------


def main() -> None:
    """Entry (P3 step 10): experiments/fixture_decodability.py parses sys.argv and runs."""
    _experiment.main()


if __name__ == "__main__":
    main()
