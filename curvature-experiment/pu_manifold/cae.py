"""
Pure torch functions and ``nn.Module``s for Phase 02.2's Chart Auto-Encoder
(arXiv:1912.10094). Tensors in, tensors and dicts out. No file I/O, no cache handling;
the runners under ``curvature-experiment/runners/`` own paths. Constants live in
``02.2-PREREGISTRATION.md``.

Unlike its sibling modules, this one imports torch at module level: Phase 02.2's model
needs it. For the same reason ``curvature.py`` and ``mknn.py`` are excluded from
``pu_manifold/__init__.py``'s eager imports (so Phase 1-only callers do not need torch
installed to import the package), this module is deliberately NOT re-exported there either.
"""

import time
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
from torch import nn


# --- activations ----------------------------------------------------------------------


from curvyprobes.models.autoencoder import (  # noqa: E402,F401  (P3 step 3)
    PlainAutoEncoder,
    _train_decoder_protocol,
    activation_module,
    mlp_stack,
    reconstruction_stats,
    train_plain_ae,
)


# --- reconstruction statistics (eq. 19 + CAE-03 per-dim distribution) -------------------


# --- CAE-03 matched-capacity baseline controls --------------------------------------------
