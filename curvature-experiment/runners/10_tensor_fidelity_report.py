"""Tensor fidelity report: records -> REPORT.md + fig_tensor_fidelity.png.

Usage:
    python curvature-experiment/runners/10_tensor_fidelity_report.py \\
        --record-path curvature-experiment/results/tensor-fidelity/records/*.jsonl
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

DIAGNOSTICS_ROOT = Path(__file__).resolve().parent


from curvyprobes.reports import tensor_fidelity as _report  # noqa: E402  (P3 step 10)
from curvyprobes.reports.tensor_fidelity import (  # noqa: E402,F401  (P3 step 10)
    DEFAULT_OUT,
    KEY,
    LABELS,
    NI,
    _f,
    _full_readout,
    _med,
    _table,
    load_rows,
    pass_lines,
    write_report,
)


def main() -> None:
    """Entry (P3 step 10): reports/tensor_fidelity.py parses sys.argv and writes the report."""
    _report.main()


_spec = importlib.util.spec_from_file_location("tensor_fidelity_run", DIAGNOSTICS_ROOT / "10_tensor_fidelity_run.py")
tf = importlib.util.module_from_spec(_spec)
_argv, sys.argv = sys.argv, [sys.argv[0]]
try:
    _spec.loader.exec_module(tf)
finally:
    sys.argv = _argv


if __name__ == "__main__":
    main()
