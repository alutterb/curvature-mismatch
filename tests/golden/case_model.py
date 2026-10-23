"""The golden case model and the argv building blocks the case groups share (spec 4.2 steps 1-2).

A case is a list of steps run in one fresh directory <case> with the production-like environment of
tests/golden/harness.py; every file the case leaves there (except _env/ and _logs/) is its golden. A step's argv is a
template: "PY" is the case's python; {tree} {ce} {runners} {case} {fx} {golden} {inputs} {ci_inputs} are paths
(str.format_map, so argv tokens must not contain other braces); a token "sha256:<path>" becomes that file's sha256 when
the step starts. Two pseudo-steps exist: "@copy SRC DST" and "@cmp A B" (byte equality, else the case fails). A step
with exit != 0 is an error path: its exit code and the last stderr line go to <case>/errors/<step>.txt, and every path
in `absent` must not exist afterwards ("no file written"). A step with stdout=True keeps its stdout as
<case>/stdout/<step>.txt.

The argv are the entry points of the layout P2 pins: runner scripts and `python -m sweep.*` run from
curvature-experiment/. harness.entry_argv is where P3 maps them per ref when the layout changes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple


@dataclass(frozen=True)
class Step:
    name: str
    argv: Tuple[str, ...]
    env: Tuple[Tuple[str, Optional[str]], ...] = ()
    exit: int = 0
    absent: Tuple[str, ...] = ()
    stdout: bool = False


@dataclass(frozen=True)
class Case:
    name: str
    tier: str                      # "local": stored goldens compared on the workstation; "ci": also in CI
    steps: Tuple[Step, ...]
    outputs: Tuple[str, ...] = ()  # files that must exist and be non-empty after the case


def S(name: str, *argv: str, env: Optional[Dict[str, Optional[str]]] = None, exit: int = 0,
      absent: Tuple[str, ...] = (), stdout: bool = False) -> Step:
    """A step; env values of None unset that variable."""
    return Step(name, tuple(argv), tuple(sorted((env or {}).items())), exit, tuple(absent), stdout)


R = "{runners}"
D = "{golden}/drivers"
PFS = f"{R}/09_physics_probe_facing_split_run.py"
PPF = f"{R}/09_physics_probe_facing_run.py"
NS = f"{R}/09_physics_normal_scaling_run.py"
THIN = f"{R}/09_physics_normal_scaling_thin_run.py"
RR = f"{R}/11_review_robustness_run.py"
TF = f"{R}/10_tensor_fidelity_run.py"
FX = f"{R}/09_fixture_probe_decodability_run.py"
FPF = f"{R}/09_fixture_probe_facing_run.py"
FPFS = f"{R}/09_fixture_probe_facing_split_run.py"
ADJ = f"{R}/09_instrument_adjudication_run.py"
II = f"{R}/12_ii_rank_run.py"
TF_REPORT = f"{R}/10_tensor_fidelity_report.py"
RR_REPORT = f"{R}/11_review_robustness_report.py"

STEM = "{case}/09_physics_curvature_golden.jsonl"     # a Phase 9 production record name: must be refused
DUP_THREADS = ("--threads", "4", "--threads", "8")     # the pre-parse takes 4, argparse 8: the threads assert fires

# CI tier: single-threaded, OpenBLAS Haswell kernels, NumPy X86_V3 dispatch, so a CI machine reproduces the bytes
CI_ENV: Dict[str, str] = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                          "OPENBLAS_CORETYPE": "Haswell", "NPY_DISABLE_CPU_FEATURES": "X86_V4 AVX512_ICL AVX512_SPR"}
# figures are compared byte for byte on the workstation and in the differential job, not against stored goldens in CI
CI_STORED_EXCLUDE = ("*.png", "*.pdf")
