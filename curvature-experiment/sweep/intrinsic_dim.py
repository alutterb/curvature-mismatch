"""Intrinsic dimension of each molecule encoder's embeddings, and the estimators' bias on unit spheres; moved to curvyprobes.qm9.intrinsic_dim (P3 step 11).

This module is that module: importing it puts the package module in its place in sys.modules, and `python -m
sweep.intrinsic_dim` runs its main.
"""
import sys

from curvyprobes.qm9 import intrinsic_dim as _module  # noqa: E402

if __name__ == "__main__":
    _module.main()
else:
    sys.modules[__name__] = _module
