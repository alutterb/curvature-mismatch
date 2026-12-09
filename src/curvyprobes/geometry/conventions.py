"""Curvature conventions and the autodiff chunk width (spec 5.4 geometry/conventions.py). Constant definitions and the
import-time convention check of pu_manifold/decoder_curvature.py:61-71 only (spec 5.2 principle 7).

The three modules that computed curvature each declared CURVATURE_CONVENTION and decoder_curvature refused to import
when they disagreed. The three constants stay, each under its module's name (CURVATURE_CONVENTION is decoder_curvature's
own), and the check compares them as before (spec section 7 risk 7).
"""

CURVATURE_CONVENTION = "trace"
"""H = tr_g(II): the unnormalised g-trace of the second fundamental form, never the averaged (1/d) tr_g(II)."""

VMAP_CHUNK = 32
"""The FIXED autodiff batch width: every vmap'd derivative is taken over exactly this many rows; a short final chunk is
padded up to it and the padding discarded. A reproducibility constant, not a tuning knob, deliberately not
caller-overridable.

Measured during plan 02.5-08: vmap(hessian(f)) is not bit-reproducible across batch widths (the same row in a batch of 8
vs 24 differs by ~1.7e-18; torch picks batched-matmul kernels by batch size), growing to ~5e-15 in H_norm.

Correction, verified independently: jacrev is NOT generally bit-identical either: on a decoder-shaped map
(W2 @ silu(W1 z + b1) + b2, chart_dim=20, out_dim=768) vmap(jacrev(f)) at width 8 vs 64 differs by 1.07e-14. So the
chunking around the jacrev call is load-bearing and must not be removed as redundant.

At a fixed width a row's result is bit-identical regardless of which other rows share its chunk and whether the chunk is
filled with real rows or repeated padding; this is what makes test_chart_curvature_field_reassembles_in_row_order's
torch.equal assertion a genuine row-order check.

Peak memory: VMAP_CHUNK * out_dim * chart_dim^2 float64 entries; at the sealed 02.2 architecture (out_dim = 768,
chart_dim = 20) 32 * 768 * 400 * 8 B = 78.6 MB, true peak a small multiple.
"""

ZERO_SECOND_DERIVATIVE_ACTIVATIONS = frozenset(
    {"relu", "relu6", "leaky_relu", "leakyrelu", "prelu", "rrelu", "elu", "hardtanh", "hardshrink", "softshrink",
     "threshold"}
)
"""Activations whose second derivative is identically zero where autodiff evaluates it, or C1-but-not-C2 at a kink
("elu": smooth away from 0 but its second derivative jumps there). cae.activation_module reaches "relu" only for the
deliberate CAE-06 ReLU control fit; the other names are listed so that a decoder built outside cae.py cannot slip past
the guard."""

CHART_CURVATURE_CONVENTION = "trace"
"""pu_manifold/chart_curvature.py's CURVATURE_CONVENTION."""

CURVATURE_PROBE_CONVENTION = "trace"
"""pu_manifold/curvature_probe.py's CURVATURE_CONVENTION."""


def _check_conventions() -> None:
    for module, constant in (("chart_curvature", CHART_CURVATURE_CONVENTION),
                             ("curvature_probe", CURVATURE_PROBE_CONVENTION)):
        if CURVATURE_CONVENTION != constant:
            raise ValueError(
                f"decoder_curvature.CURVATURE_CONVENTION={CURVATURE_CONVENTION!r} disagrees with "
                f"{module}.CURVATURE_CONVENTION={constant!r}. Two modules computing the same mathematics must never "
                "silently diverge on which convention they report under."
            )


_check_conventions()
