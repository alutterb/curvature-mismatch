"""Curvature conventions and the autodiff chunk width (spec 5.4 geometry/conventions.py). Constant definitions and the
import-time convention check of pu_manifold/decoder_curvature.py:61-71 only (spec 5.2 principle 7).

The three modules that computed curvature each declared CURVATURE_CONVENTION and decoder_curvature refused to import
when they disagreed. The three constants stay, each under its module's name (CURVATURE_CONVENTION is decoder_curvature's
own), and the check compares them as before (spec section 7 risk 7).
"""

CURVATURE_CONVENTION = "trace"
"""``H = tr_g(II)``, the unnormalized ``g``-trace of the second fundamental form, never
the averaged ``(1/d) tr_g(II)``. Declared here (rather than merely imported) so that a
drift in either sealed module's own convention constant breaks this module's import instead
of silently propagating a factor-of-``d`` error into a decoder-substrate screening run."""


VMAP_CHUNK = 32
"""The FIXED autodiff batch width. Every ``vmap``'d derivative in this module is taken over
exactly this many rows, with a short final chunk padded up to it and the padding discarded.

This is a reproducibility constant, not a tuning knob, and it is not caller-overridable on
purpose. Measured during plan 02.5-08: ``vmap(hessian(f))`` is **not** bit-reproducible across
differing batch widths; the same row computed in a batch of 8 and in a batch of 24 differs by
~1.7e-18, because torch selects different batched-matmul kernels by batch size. Propagated
through the metric solve and the normal projection, that grew to ~5e-15 in ``H_norm``.

**Correction, verified independently after this module was written:** an earlier draft of this
docstring stated that ``jacrev`` was bit-identical under the same comparison and that "only the
doubly-nested Hessian transform moved." **That is not generally true, and must not be relied
on.** On a decoder-shaped map (``W2 @ silu(W1 z + b1) + b2``, ``chart_dim=20``, ``out_dim=768``)
``vmap(jacrev(f))`` at width 8 versus width 64 differs by ``1.07e-14``, the same order as
``vmap(hessian(f))`` on the identical construction. Whether ``jacrev`` moves is
construction-dependent, which is precisely why it cannot be assumed stable.

Consequence for anyone editing this module: the chunking around the ``jacrev`` call in
:func:`_chunked_jacobian` is **load-bearing and must not be removed as redundant**. Every
``vmap``'d derivative here is chunked, and that is deliberate rather than defensive uniformity.

Measured in the same session and load-bearing for this fix: at a FIXED width the result for a
given row is bit-identical regardless of which other rows share its chunk, and regardless of
whether the chunk is filled with real rows or with repeated padding. Fixing the width therefore
buys exact reproducibility of the whole field across any caller-side batching, which is what
makes ``test_chart_curvature_field_reassembles_in_row_order``'s ``torch.equal`` assertion a
genuine row-order check rather than a tolerance in disguise. The cost is at most one padded
chunk per call.

It also sets peak memory, since the Hessian dominates: ``VMAP_CHUNK * out_dim * chart_dim^2``
float64 entries. At the sealed 02.2 architecture (``out_dim = 768``, ``chart_dim = 20``) that is
``32 * 768 * 400 * 8 B = 78.6 MB``, with true peak a small multiple of it (``torch.func`` holds
intermediate ``jacfwd``/``jacrev`` buffers of comparable size)."""


ZERO_SECOND_DERIVATIVE_ACTIVATIONS = frozenset(
    {
        "relu",
        "relu6",
        "leaky_relu",
        "leakyrelu",
        "prelu",
        "rrelu",
        "elu",
        "hardtanh",
        "hardshrink",
        "softshrink",
        "threshold",
    }
)
"""Activations whose second derivative is identically zero wherever autodiff evaluates it,
or which are C1-but-not-C2 at a kink. ``"elu"`` is included on the second ground: it is
smooth away from the origin but its second derivative jumps there, so it is not a C2 map and
must not be differentiated twice for curvature. ``cae.activation_module`` reaches ``"relu"``
only for the deliberate CAE-06 ReLU control fit; the other names are listed so that a future
decoder built outside ``cae.py`` cannot slip past this guard."""


CHART_CURVATURE_CONVENTION = "trace"
"""pu_manifold/chart_curvature.py's CURVATURE_CONVENTION."""

CURVATURE_PROBE_CONVENTION = "trace"
"""pu_manifold/curvature_probe.py's CURVATURE_CONVENTION."""

for _module, _convention in (
    ("chart_curvature", CHART_CURVATURE_CONVENTION),
    ("curvature_probe", CURVATURE_PROBE_CONVENTION),
):
    if CURVATURE_CONVENTION != _convention:
        raise ValueError(
            f"decoder_curvature.CURVATURE_CONVENTION={CURVATURE_CONVENTION!r} disagrees "
            f"with {_module}.CURVATURE_CONVENTION={_convention!r}. Two modules computing "
            f"the same mathematics must never silently diverge on which convention they "
            f"report under."
        )
