"""Tensor fidelity: the split runner's full probe-facing tensors against exact truth on the in-sphere fixture.

PURPOSE. ``09_instrument_adjudication_run.py`` validated only the trace of the second fundamental
form (``H_tan``). The paper's diagnostic uses the full contraction of II with the probe. This runner
estimates, exactly as the split runner does, ``pf_full = <w_N, II>``, its in-sphere part ``pf_tan``,
the label Hessian ``hess_y`` (local quadratic in tangent-projected coordinates) and the mismatch
``hess_y - pf_full``, and compares each with exact truth from the generator.

CHART INVARIANCE. The decoder's chart is not the generator's. Every (0,2) tensor T with chart
Jacobian J is compared through its ambient lift ``J ginv T ginv J^T`` (the tangent-plane tensor,
chart-free); inner products are formed as ``tr(M_a C M_b C^T)`` with ``M = ginv T ginv`` and
``C = J_a^T J_b``, never materialising D x D matrices.

TRUTH. float64 autodiff of the generator on CPU at each anchor's own latent: J, Hess, II by
``ppf.decoder_geometry(G, z)``; covariant label Hessian ``d^2 f - Gamma^k d_k f``.

DECISION RULES (fixed here, before any number is printed): on the noise-free small fixture,
median pf_full cosine >= TENSOR_COS_PASS and mismatch-norm Spearman >= MISMATCH_RHO_PASS.

NOT PRE-REGISTERED FOR THE PAPER, GATES NOTHING.

Usage:
    python curvature-experiment/runners/10_tensor_fidelity_run.py --mode small --n 4000 --noise 0 --seed 0 --threads 8
    python curvature-experiment/runners/10_tensor_fidelity_run.py --mode full --noise 0.25 --seed 0 --threads 8 \\
        --device cuda --deterministic
"""

import importlib.util
import os
import sys
from pathlib import Path

DIAGNOSTICS_ROOT = Path(__file__).resolve().parent
NOTEBOOK_ROOT = DIAGNOSTICS_ROOT.parent
_SPLIT_PATH = DIAGNOSTICS_ROOT / "09_physics_probe_facing_split_run.py"
_spec = importlib.util.spec_from_file_location("physics_probe_facing_split_run", _SPLIT_PATH)
_split = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_split)
ppf, adj, runner = _split.ppf, _split.adj, _split.runner
local_quadratics, split_columns = _split.local_quadratics, _split.split_columns

import argparse  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from typing import Any, Dict  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.func import hessian, jacrev, vmap  # noqa: E402

from sklearn.linear_model import Ridge  # noqa: E402

from pu_manifold import physics_curvature_probe as pcp  # noqa: E402


from curvyprobes.experiments import tensor_fidelity as _experiment  # noqa: E402  (P3 step 10)
from curvyprobes.experiments.tensor_fidelity import (  # noqa: E402,F401  (P3 step 10)
    DEFAULT_RECORD_PATH,
    EXPERIMENT,
    build_parser,
    config_for,
    run_config,
    score_tensors,
    truth_geometry,
)


from curvyprobes.config.tensor_fidelity import MISMATCH_FLOOR, MISMATCH_RHO_PASS, TENSOR_COS_PASS, TENSORS  # noqa: E402,F401  (P3 step 4)


from curvyprobes.geometry.algebra import _M, ambient_inner, relative_error, tensor_cosine  # noqa: E402,F401  (P3 step 8)


from curvyprobes.probes.probe_facing import probe_facing_tensors  # noqa: E402,F401  (P3 step 8)


from curvyprobes.geometry.algebra import _norm  # noqa: E402,F401  (P3 step 8)


from curvyprobes.config.tensor_fidelity import BUMP_WIDTH, LABEL_SEED, LAMBDAS, label_name  # noqa: E402,F401  (P3 step 4)


from curvyprobes.fixtures import _batched, covariant_hessian, make_tf_labels as make_labels  # noqa: E402,F401  (P3 step 9)


from curvyprobes.config.tensor_fidelity import FIXTURE_SEED  # noqa: E402,F401  (P3 step 4)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def main() -> None:
    """Entry (P3 step 10): experiments/tensor_fidelity.py parses sys.argv and runs."""
    _experiment.main()


if __name__ == "__main__":
    main()
