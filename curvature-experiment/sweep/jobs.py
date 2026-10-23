"""Expand an encoder manifest x the per-encoder battery into job specs for run_queue; moved to curvyprobes.sweep.jobs (P3 step 11).

This module is that module: importing it puts the package module in its place in sys.modules, and `python -m
sweep.jobs` runs its main.
"""
import sys

from curvyprobes.sweep import jobs as _module  # noqa: E402

if __name__ == "__main__":
    _module.main()
else:
    sys.modules[__name__] = _module
