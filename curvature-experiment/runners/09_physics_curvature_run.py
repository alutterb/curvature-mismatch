"""Phase 9 production-runner helpers, loaded by the kept `09_*` runners as the module `runner`.

It provides `fit_and_field_at_anchors` (autoencoder fit, then the sphere-projected decoder's
curvature field at the anchor latent codes), `SphereProjectedDecoder` (Amendment 01's decoder map
`F(z) / ||F(z)||`), `_oof_predictions_for_label` (out-of-fold ridge predictions on a label's finite
rows) and `_THREADS`. It has no CLI of its own. Importing it has side effects: it reads
`--threads` from `sys.argv` (default 8), sets `OMP_NUM_THREADS`, `MKL_NUM_THREADS`,
`NUMEXPR_NUM_THREADS` and `torch.set_num_threads` before any numerical work, and puts `curvature-experiment/`
and `curvature-experiment/runners/` on `sys.path`.
"""

import os
import sys


from curvyprobes import runtime  # noqa: E402  (P3 step 9; imports nothing numerical)

_flag_value_from_argv = runtime.flag_value_from_argv

# Thread cap MUST be set before any import pulling in torch/numpy (07_crossmodal_curvature_run.py
# precedent: concurrent torch jobs measured driving load up ~10x). The RUNNER policy: OMP/MKL/NUMEXPR from
# --threads (default 8), then numpy, then torch, then torch.set_num_threads.
_THREADS = runtime.apply_runner_policy(sys.argv)

import time
from pathlib import Path
from typing import Any, Dict

NOTEBOOK_ROOT = Path(__file__).resolve().parents[1]
if str(NOTEBOOK_ROOT) not in sys.path:
    sys.path.insert(0, str(NOTEBOOK_ROOT))
DIAGNOSTICS_ROOT = Path(__file__).resolve().parent
if str(DIAGNOSTICS_ROOT) not in sys.path:
    sys.path.insert(0, str(DIAGNOSTICS_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from pu_manifold import cae  # noqa: E402
from pu_manifold import crossmodal_curvature  # noqa: E402
from pu_manifold import decoder_curvature  # noqa: E402
from pu_manifold import physics_curvature_probe as pcp  # noqa: E402


from curvyprobes.probes.ridge import oof_predictions_finite as _oof_predictions_for_label  # noqa: E402,F401  (P3 step 9)


from curvyprobes.models.fit import SphereProjectedDecoder  # noqa: E402,F401  (P3 step 9)


from curvyprobes.models import fit as _fit  # noqa: E402  (P3 step 9)


def fit_and_field_at_anchors(
    X: np.ndarray,
    d: int,
    anchor_idx: np.ndarray,
    in_dim: int,
    hidden: Any,
    activation: str,
    train_cfg: Dict[str, Any],
    max_epochs: int,
    torch_init_seed: int,
    split_seed: int,
    holdout_fraction: float,
) -> Dict[str, Any]:
    """Adapter (P3 step 9): pcp.DECODER_IMAGE_PROJECTION read at call time."""
    return _fit.fit_and_field_at_anchors(X, d, anchor_idx, in_dim, hidden, activation, train_cfg, max_epochs,
                                         torch_init_seed, split_seed, holdout_fraction,
                                         projection=pcp.DECODER_IMAGE_PROJECTION)
