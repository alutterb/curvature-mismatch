"""Build the QM9 molecule table: yairschiff/qm9 at a pinned revision, the 3,054 uncharacterized molecules dropped; moved to curvyprobes.qm9.prepare (P3 step 11).

This module is that module: importing it puts the package module in its place in sys.modules, and `python -m
sweep.qm9_prepare` runs its main.
"""
import sys

from curvyprobes.qm9 import prepare as _module  # noqa: E402

if __name__ == "__main__":
    _module.main()
else:
    sys.modules[__name__] = _module
