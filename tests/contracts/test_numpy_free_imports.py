"""Modules that load no numpy, torch, pandas, scipy or sklearn when imported (P3 review M7). The commands with the NONE
thread policy whose old entry point never loaded numpy (the review-robustness report, `sweep jobs`) import them, and
the golden thread dumps record every BLAS pool a process loaded; the prototype once lost this through one import in
storage/paths.py (plan ruling 12). Each module is imported in a fresh process."""
import subprocess
import sys

import pytest

NUMPY_FREE = ["curvyprobes", "curvyprobes.cli", "curvyprobes.runtime", "curvyprobes.config.schema",
              "curvyprobes.config.prereg_stats", "curvyprobes.config.prereg_labels", "curvyprobes.config.tensor_fidelity",
              "curvyprobes.storage.paths", "curvyprobes.storage.records", "curvyprobes.reports.review_robustness",
              "curvyprobes.sweep.manifest", "curvyprobes.sweep.jobs"]
HEAVY = ("numpy", "torch", "pandas", "scipy", "sklearn")


@pytest.mark.parametrize("module", NUMPY_FREE)
def test_importing_loads_no_numerical_library(module):
    code = f"import sys, {module}; print(sorted(m for m in {HEAVY!r} if m in sys.modules))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"
