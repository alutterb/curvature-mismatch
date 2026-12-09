"""The tensor-fidelity constants (spec 5.4 config/tensor_fidelity.py): tensor names, the pass lines fixed before any
run, the label family and seeds of runners/10_tensor_fidelity_run.py, without torch, so the TF report needs no torch
stack."""

TENSORS = ("pf_full", "pf_tan", "hess_y", "mismatch")

# Decision rules, fixed in source before any run.
TENSOR_COS_PASS = 0.8
MISMATCH_RHO_PASS = 0.7

MISMATCH_FLOOR = 1e-6
"""Mismatch cosine is undefined where |mismatch_true| < MISMATCH_FLOOR * |hess_y_true| (label lam0)."""

LAMBDAS = (0.0, 0.5, 1.0, 2.0)
BUMP_WIDTH = 0.8
LABEL_SEED = 20260930
FIXTURE_SEED = 20260905


def label_name(lam: float) -> str:
    """The label name of one lambda: 0.5 -> lam0.5, 2.0 -> lam2."""
    return f"lam{lam:g}"
