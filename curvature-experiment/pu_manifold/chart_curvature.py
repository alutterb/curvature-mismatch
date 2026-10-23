"""
Phase 02.5 stage-2 Arm B: EXACT mean curvature through a CAE chart decoder, computed by
``torch.func`` autodiff rather than estimated statistically. Tensors in, tensors and dicts
out. No file I/O, no cache handling; the runners under ``curvature-experiment/runners/`` own
paths and cache stems. Constants live in ``02.5-PREREGISTRATION-STAGE2.md``.

Like ``cae.py`` and unlike every other module in this package, this one imports ``torch``
at module level: differentiating a trained decoder needs it. For the same reason
``cae.py``, ``curvature.py`` and ``mknn.py`` are excluded from ``pu_manifold/__init__.py``'s
eager imports (so Phase-1-only callers do not need torch installed to import the package),
this module is deliberately NOT re-exported there either.

RESEARCH Open Question 1, resolved and recorded here rather than left implicit: this module
computes the same mathematics as ``archive/notebooks/pu_manifold/curvature.py``'s
``first_fundamental_form``, ``second_fundamental_form``, ``mean_curvature_vector`` and
``metric_condition_number`` stubs, and it does **not** fill, edit, or import them. Those four
stubs are each docstring-labelled "Implemented in Phase 3 (CURV-0N)" and ``REQUIREMENTS.md``
maps CURV-01..08 to Phase 3, so filling them here would silently deliver Phase 3 requirements
ahead of schedule under a phase-02.5 commit. The duplication is deliberate, is recorded in
``02.5-01-PLAN.md``'s ``<decisions_resolved_here>`` OQ-1, and is pinned from the other side by
``test_phase3_curvature_stubs_remain_unimplemented``, which asserts all four still raise.

Why this arm exists, in one paragraph, because it is easy to restate wrongly. Stage 1's
point-cloud estimator returned ``CURVATURE_VERDICT = FAIL`` for a measured structural reason:
at ``d = 20, n = 10^4, k = 30`` the k-NN ball radius is **90.6% of the manifold's own radius**
(11.5% at ``d = 2``), and ``r/R ~ (k/n)^(1/d)``, so halving it would need ~10^6 times more
data. No local neighbourhood exists in the point cloud at that intrinsic dimension. The
decoder arm escapes this by forming no neighbourhood at all; ``r -> 0`` is achieved
analytically by autodiff, so ``r/R`` never enters its error. **That escape is statistical,
not computational**; the arm's advantage is not that a trace is cheaper than a full second
fundamental form. See ``02.5-NOTE-high-d-curvature-approaches.md`` Section 1 and
``02.5-NOTE-randomized-trace.md`` Addendum B.

What the arm pays for that escape, and what this module therefore also measures: ``H_F`` is
the exact curvature of the LEARNED manifold ``M_F = F(R^d)``, not of the data manifold. A
reconstruction objective asks ``F(E(x)) ~= x``; it never asks ``D^2 F ~= D^2 F_true``.
Reconstruction quality can therefore never validate a curvature estimate. A decoder that
learns ``y = 0.7 a x^2`` where the truth is ``y = a x^2`` has tiny reconstruction error
wherever the sampled ``x`` sit near zero while its second derivative is ``1.4a`` instead of
``2a``, i.e. 30% curvature attenuation with no reconstruction signal at all. Both stage-1
gating statistics are rank-based and are exactly blind to this. :func:`curvature_fidelity_report`
is the countermeasure and it reports direction, magnitude and calibration SEPARATELY, never
collapsed into one scalar.

The curvature convention is the single most expensive thing in this file to get wrong. Every
quantity here is the UNNORMALIZED trace ``H = tr_g(II)``, matching ``curvature_probe.py``'s
:data:`~pu_manifold.curvature_probe.CURVATURE_CONVENTION` and ``curvature.py``'s own stub
docstring ("g-trace of the second fundamental form"). The external source material circulating
on this topic uses the AVERAGED convention ``H = (1/d) tr_g(II)``; transcribing it verbatim
introduces a factor-of-``d`` = 20 error against every fixture, every 02.5 SUMMARY number, and
the sealed stage-1 gate. Under the trace convention the Laplace-Beltrami identity reads
``Delta_g F = H``, **not** ``Delta_g F = d H``. This codebase has already shipped and then
fixed exactly one factor-of-``d`` scale bug (``2*(d+2)/r2 -> 2*d/r2``, plan 02.5-01), which is
why the convention carries a regression guard
(``test_chart_curvature_uses_trace_convention_not_averaged``) rather than a comment.
"""

from typing import Any, Dict

import numpy as np
import torch

# CURVATURE_CONVENTION is geometry/conventions.py's CHART_CURVATURE_CONVENTION from P3 step 3 (re-exported below).


from curvyprobes.geometry.conventions import (  # noqa: E402,F401  (P3 step 3)
    CHART_CURVATURE_CONVENTION as CURVATURE_CONVENTION,
    VMAP_CHUNK,
    ZERO_SECOND_DERIVATIVE_ACTIVATIONS,
)


# --- C2 smoothness guard (RESEARCH Pitfall 4, threat T-02.5-06) --------------------------


from curvyprobes.geometry.decoder import _assert_float64, _pad_to_chunk, assert_c2_activation  # noqa: E402,F401  (P3 step 3)


# --- the map that is differentiated ------------------------------------------------------


# --- amplitude and orientation fidelity: the checks a rank statistic cannot make ---------


from curvyprobes.geometry.fidelity import curvature_fidelity_report  # noqa: E402,F401  (P3 step 3)
