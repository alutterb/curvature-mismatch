"""Run sweep jobs on free GPUs, one job per GPU, with done-markers so a pod restart only loses; moved to curvyprobes.sweep.queue (P3 step 11).

This module is that module: importing it puts the package module in its place in sys.modules, and `python -m
sweep.run_queue` runs its main.
"""
import sys

from curvyprobes.sweep import queue as _module  # noqa: E402

if __name__ == "__main__":
    _module.main()
else:
    sys.modules[__name__] = _module
