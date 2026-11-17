"""Known-answer validation of the Phase 9 curvature instrument on identical points.

Scores the plain-autoencoder decoder curvature ``H_tan`` (sphere-projected decoder,
``09_physics_curvature_run.fit_and_field_at_anchors``) against an exact answer in the Phase 9
regime: unit sphere in R^768, chart rank d=16, k=2048 neighbourhoods, n=86,471, noisy samples,
the same anchors. ``--mode swiss-roll`` is a coarse low-d check.

Fixture (``--mode sphere-fixture``), an explicit in-sphere generator

    G(z) = normalize([stereo(z); a * bumps(z); 0, ..., 0]) @ Q^T,   z in R^d, G(z) in S^(D-1)

with d=16, D=768, a=0.8, stereo the inverse stereographic map R^d -> S^d, four Gaussian bumps
(centres seeded, widths (0.7, 0.9, 0.8, 1.0), amplitudes (1.0, -0.8, 0.6, -0.5)) and Q a fixed
seeded rotation of R^D. Latents are a scale mixture z ~ N(0, s^2 I), s in {0.4, 0.6, 0.9} with
probabilities {0.2, 0.5, 0.3}, so the k-NN radius varies about 3x across points. ``--noise 0``
uses X = G(z); ``--noise patch`` uses X = normalize(G(z) + eps) with eps isotropic Gaussian in
R^D scaled so its median displacement is 25% of the median k=2048 patch radius of the noiseless
cloud.

Truth: G is a ``torch.nn.Module`` with a ``.decode`` method, so
``decoder_curvature.plain_decoder_curvature`` (float64 autodiff Jacobian and Hessian,
H = tr_g(II)) differentiates it exactly at each anchor's own latent z. G maps into the unit
sphere, so H_rad = -d identically and H_tan is the sphere-intrinsic mean curvature vector of the
image; the run asserts max|H_rad + d| < 1e-8.

This checks the instrument as a curvature estimator only (ordering and direction of a known
field, with and without noise). It does not reinterpret the Physics result or the Phase 9
verdict, and it writes no Phase 9 record.

Scoring: ``synthetic_control_run._fidelity_axes`` (direction median cosine, magnitude median
ratio and CV, calibration slope/intercept/R^2, rank Spearman) of estimated against true
``H_tan``, both projected to the tangent of their own sphere image, plus Spearman with
``log_knn_radius`` beside the truth's own Spearman with log radius.

Decision rules, fixed before any number is printed:
  swiss-roll   : rank rho vs analytic truth >= 0.5           -> SWISS ROLL PASS (coarse anchor)
  sphere-fixture: rank rho vs truth >= 0.7, and direction median cosine >= 0.8
                 -> "validated in regime" per noise level.

Diagnostic, not pre-registered; gates nothing.

Usage:
    python curvature-experiment/runners/09_instrument_adjudication_run.py --mode smoke
    python curvature-experiment/runners/09_instrument_adjudication_run.py --mode sphere-fixture --noise 0 --threads 16
    python curvature-experiment/runners/09_instrument_adjudication_run.py --mode sphere-fixture --noise patch --threads 16
"""

import importlib.util
import os
import sys
from pathlib import Path

DIAGNOSTICS_ROOT = Path(__file__).resolve().parent
NOTEBOOK_ROOT = DIAGNOSTICS_ROOT.parent
_RUNNER_PATH = DIAGNOSTICS_ROOT / "09_physics_curvature_run.py"

# Load the production runner FIRST, before numpy/torch are imported anywhere in this process:
# its module-level code applies the `--threads` cap (OMP/MKL/NUMEXPR env vars, then
# `torch.set_num_threads`) from `sys.argv`, and puts `curvature-experiment/` and `curvature-experiment/runners/`
# on `sys.path` for the imports below.
_spec = importlib.util.spec_from_file_location("physics_curvature_run", _RUNNER_PATH)
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from typing import Any, Dict, Optional, Sequence  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from pu_manifold import chart_curvature  # noqa: E402
from pu_manifold import curvature_probe  # noqa: E402
from pu_manifold import decoder_curvature  # noqa: E402
from pu_manifold import physics_curvature_probe as pcp  # noqa: E402


from curvyprobes.geometry.fidelity import CONSTANT_TRUTH_REL_TOL, MIN_TRUE_NORM, fidelity_axes as _fidelity_axes  # noqa: E402,F401  (P3 step 8)


from curvyprobes.experiments import adjudication as _experiment  # noqa: E402  (P3 step 10)
from curvyprobes.experiments.adjudication import (  # noqa: E402,F401  (P3 step 10)
    DEFAULT_RECORD_PATH,
    EXPERIMENT,
    NOISE_FRACTION_OF_PATCH_RADIUS,
    PRODUCTION_STEMS,
    REGIME_DIRECTION_COS_PASS,
    REGIME_RANK_RHO_PASS,
    _append,
    _environment_row,
    _finite_pair,
    _fmt,
    _print_table,
    _spearman,
    build_arg_parser,
    exact_truth_at_anchors,
    run_fixture,
    run_smoke,
    score_ours,
)


from curvyprobes.fixtures import FIXTURE  # noqa: E402,F401  (P3 step 9)


from curvyprobes.fixtures import SMOKE, SMOKE_EPOCHS  # noqa: E402,F401  (P3 step 9)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


from curvyprobes.geometry.algebra import tangential as _tangential  # noqa: E402,F401  (P3 step 8)


from curvyprobes.geometry.fidelity import measure_r_over_R  # noqa: E402,F401  (P3 step 8)


def _refuse_production_record(path: Path) -> None:
    for stem in PRODUCTION_STEMS:
        if path.name.startswith(stem):
            raise SystemExit(f"refusing to write to a Phase 9 production record path: {path}")


def _git_head(cwd: Path) -> Optional[str]:
    r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(cwd), capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


# --- the generator ------------------------------------------------------------------------


from curvyprobes.fixtures import InSphereGenerator, draw_latents, generate_points, stereo  # noqa: E402,F401  (P3 step 9)


# --- scoring ---------------------------------------------------------------------------------


# --- modes: sphere-fixture and smoke -------------------------------------------------------


def main() -> None:
    """Entry (P3 step 10): experiments/adjudication.py parses sys.argv and runs."""
    _experiment.main()


if __name__ == "__main__":
    main()
