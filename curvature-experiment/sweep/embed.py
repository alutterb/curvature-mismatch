"""Embed the QM9 molecule table with one SMILES encoder; moved to curvyprobes.qm9.embed.

This module is that module: importing it puts the package module in its place in sys.modules, and `python -m
sweep.embed` runs its main.
"""
import sys

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # before torch initialises CUDA (SW/embed.py:15-17)

from curvyprobes.qm9 import embed as _module  # noqa: E402

if __name__ == "__main__":
    _module.main()
else:
    sys.modules[__name__] = _module
