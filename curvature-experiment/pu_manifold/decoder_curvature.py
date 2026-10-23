"""
Phase 02.6 decoder-substrate screening: EXACT mean curvature through a decoder that has no
chart routing, computed by ``torch.func`` autodiff. This module is ``chart_curvature.py``
with the ``chart_decoders[chart_idx]`` two-hop composition removed, a strict
simplification of already-reviewed code, not a new derivation. Where
``chart_curvature.chart_decoder_map`` composes a per-chart decoder and the shared embedding
decoder through a chart index, both free candidate substrates screened by Phase 02.6 (a
plain autoencoder, and a ``PlainAutoEncoder`` trained under ``topoae.train_topoae``) decode
through ONE smooth MLP end to end and have no chart index at all.

Tensors in, tensors and dicts out. No file I/O, no cache handling; the runners under
``curvature-experiment/runners/`` own paths and cache stems.

Like ``cae.py``, ``chart_curvature.py`` and ``curvature_probe.py``'s torch-dependent
siblings, this module imports ``torch`` at module level. For the same reason those modules
are excluded from ``pu_manifold/__init__.py``'s eager imports (so Phase-1-only callers do
not need torch installed to import the package), this module is deliberately NOT
re-exported there either.

Curvature convention: every quantity here is the UNNORMALIZED trace ``H = tr_g(II)``,
identical to ``chart_curvature.CURVATURE_CONVENTION`` and ``curvature_probe.CURVATURE_CONVENTION``.
This module declares its own ``CURVATURE_CONVENTION`` constant (rather than merely
importing the sealed one) and asserts at import time that all three agree, so a future
edit to either sealed module that silently drifted the convention would break this module's
import rather than propagate a factor-of-``d`` error downstream.

**The critical finding this module exists to fix (see 02.6-01-PLAN.md
<critical_finding_from_planning>).** ``chart_curvature.assert_c2_activation`` requires a
``model.activation`` attribute. ``cae.ChartAutoEncoder.__init__`` sets ``self.activation``;
``cae.PlainAutoEncoder.__init__`` does NOT. Verified during planning: measured
``has .activation: False`` and the sealed guard raises on every ``PlainAutoEncoder``,
silu or otherwise. :func:`assert_c2_decoder` below is the fix: it delegates to the sealed
guard when an ``activation`` attribute is present (so CAE-shaped and duck-typed models keep
the sealed behaviour exactly), and otherwise inspects the decoder's own activation
submodules directly, reaching the same sealed ``ZERO_SECOND_DERIVATIVE_ACTIVATIONS``
frozenset by structural inspection rather than a recorded attribute.
"""

from typing import Any, Callable, Dict

import numpy as np
import torch
from torch.func import hessian, jacrev, vmap

from . import curvature_probe
from .chart_curvature import (
    CURVATURE_CONVENTION as _CHART_CURVATURE_CONVENTION,
    VMAP_CHUNK,
    ZERO_SECOND_DERIVATIVE_ACTIVATIONS,
    _assert_float64,
    _pad_to_chunk,
    assert_c2_activation,
)


from curvyprobes.geometry.conventions import CURVATURE_CONVENTION  # noqa: E402,F401  (P3 step 3)


# The convention check runs in geometry/conventions.py at import from P3 step 3 on.


# --- C2 smoothness guard, reaching cae.PlainAutoEncoder's missing .activation ------------


from curvyprobes.geometry.decoder import assert_c2_decoder, plain_decoder_curvature, plain_decoder_map  # noqa: E402,F401  (P3 step 3)


# --- the map that is differentiated ------------------------------------------------------


# --- the gating computation: exact g-trace of the normal-projected Hessian ----------------


# --- analytic Swiss roll mean curvature VECTOR (direction, never a new magnitude) --------


from curvyprobes.geometry.point_cloud import swiss_roll_analytic_H_vector  # noqa: E402,F401  (P3 step 3)
