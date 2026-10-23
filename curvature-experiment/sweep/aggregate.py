"""Aggregate the scaling-sweep records into LaTeX tables, figures and a computed report; moved to curvyprobes.sweep.aggregate (tables, figures, orchestration) and
curvyprobes.sweep.report (the two reports) (P3 step 11).

This module re-exports the public names of both; `python -m sweep.aggregate` runs the aggregate main.
"""
from curvyprobes.sweep.aggregate import *  # noqa: F401,F403
from curvyprobes.sweep.aggregate import main
from curvyprobes.sweep.report import *  # noqa: F401,F403

if __name__ == "__main__":
    main()
