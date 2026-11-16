"""`python -m curvyprobes <command> [flags]` and the `curvyprobes` console script (spec 5.5).

The command name selects the module and its thread policy (runtime.py); the policy is applied before the command module
(and with it numpy, torch, sklearn) is imported, then the module's main runs. Every flag and default is the old entry
point's. COMMANDS maps a command to (module, function, policy, prog): prog is the runner file whose name argparse used
in --help and error messages, passed on so they read as before. LEGACY_MODULES maps each `python -m sweep.<name>` entry
to its command (tests/golden/harness.py reads both tables to run a tree's goldens in module form).
"""

import importlib
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

from curvyprobes import runtime

COMMANDS: Dict[str, Tuple[str, str, str, Optional[str]]] = {
    "ii-rank": ("curvyprobes.experiments.ii_rank", "main", "II_RANK", "12_ii_rank_run.py"),
    "capacity": ("curvyprobes.experiments.curvature_capacity", "main", "II_RANK", None),
    "ksplit": ("curvyprobes.experiments.curvature_split", "main", "II_RANK", None),
    "nlgain": ("curvyprobes.experiments.nonlinear_gain", "main", "II_RANK", None),
    "reliability": ("curvyprobes.experiments.split_reliability", "main", "II_RANK", None),
    "floor": ("curvyprobes.experiments.linear_floor", "main", "II_RANK", None),
    "bending": ("curvyprobes.experiments.bending_intervention", "main", "II_RANK", None),
    "witness": ("curvyprobes.experiments.affine_witness", "main", "RUNNER", None),
    "tensor-fidelity-report": ("curvyprobes.reports.tensor_fidelity", "main", "NONE", "10_tensor_fidelity_report.py"),
    "review-robustness-report": (
        "curvyprobes.reports.review_robustness",
        "main",
        "NONE",
        "11_review_robustness_report.py",
    ),
    "hess-denoise-report": ("curvyprobes.reports.hess_denoise", "main", "NONE", None),
    "normal-scaling-thin": (
        "curvyprobes.experiments.normal_scaling_thin",
        "main",
        "NONE",
        "09_physics_normal_scaling_thin_run.py",
    ),
    "adjudicate": ("curvyprobes.experiments.adjudication", "main", "RUNNER", "09_instrument_adjudication_run.py"),
    "fixture-decodability": (
        "curvyprobes.experiments.fixture_decodability",
        "main",
        "RUNNER",
        "09_fixture_probe_decodability_run.py",
    ),
    "fixture-probe-facing": (
        "curvyprobes.experiments.fixture_probe_facing",
        "main",
        "RUNNER",
        "09_fixture_probe_facing_run.py",
    ),
    "fixture-probe-facing-split": (
        "curvyprobes.experiments.fixture_probe_facing_split",
        "main",
        "RUNNER",
        "09_fixture_probe_facing_split_run.py",
    ),
    "tensor-fidelity": ("curvyprobes.experiments.tensor_fidelity", "main", "RUNNER", "10_tensor_fidelity_run.py"),
    "probe-facing": ("curvyprobes.experiments.probe_facing", "main", "RUNNER", "09_physics_probe_facing_run.py"),
    "normal-scaling": ("curvyprobes.experiments.normal_scaling", "main", "RUNNER", "09_physics_normal_scaling_run.py"),
    "probe-facing-split": (
        "curvyprobes.experiments.probe_facing_split",
        "main",
        "RUNNER",
        "09_physics_probe_facing_split_run.py",
    ),
    "review-robustness": ("curvyprobes.experiments.review_robustness", "main", "RUNNER", "11_review_robustness_run.py"),
    "alpha-select": ("curvyprobes.experiments.alpha_select", "main", "RUNNER", None),
    "planted-k": ("curvyprobes.experiments.planted_k", "main", "RUNNER", None),
    "real-r1": ("curvyprobes.experiments.real_r1", "main", "RUNNER", None),
    "local-probes": ("curvyprobes.experiments.local_probes", "main", "RUNNER", None),
    "decoder-fit": ("curvyprobes.experiments.decoder_fit", "main", "RUNNER", None),
    "review-checks": ("curvyprobes.experiments.review_checks", "main", "NONE", None),
    "curv-additive": ("curvyprobes.experiments.curv_additive", "main", "NONE", None),
    "curv-additive-analyse": ("curvyprobes.experiments.curv_additive_analyse", "main", "NONE", None),
    "review-checks-summary": ("curvyprobes.experiments.review_checks_summary", "main", "NONE", None),
    "sweep jobs": ("curvyprobes.sweep.jobs", "main", "NONE", None),
    "sweep queue": ("curvyprobes.sweep.queue", "main", "NONE", None),
    "sweep aggregate": ("curvyprobes.sweep.aggregate", "main", "NONE", None),
    "qm9 prepare": ("curvyprobes.qm9.prepare", "main", "NONE", None),
    "qm9 embed": ("curvyprobes.qm9.embed", "main", "NONE", None),
    "qm9 intrinsic-dim": ("curvyprobes.qm9.intrinsic_dim", "main", "NONE", None),
    "qm9 duplicates": ("curvyprobes.qm9.intrinsic_dim", "duplicates_main", "NONE", None),
}

LEGACY_MODULES: Dict[str, str] = {
    "sweep.jobs": "sweep jobs",
    "sweep.run_queue": "sweep queue",
    "sweep.aggregate": "sweep aggregate",
    "sweep.qm9_prepare": "qm9 prepare",
    "sweep.embed": "qm9 embed",
    "sweep.intrinsic_dim": "qm9 intrinsic-dim",
    "sweep.embedding_duplicates": "qm9 duplicates",
}

GROUPS = ("sweep", "qm9")


def _usage() -> str:
    return "usage: python -m curvyprobes <command> [flags]\ncommands:\n" + "\n".join(f"  {c}" for c in COMMANDS)


def resolve(argv: Sequence[str]) -> Tuple[str, List[str]]:
    """(command, its arguments) from argv without the program name; a group command takes two words."""
    if not argv:
        raise SystemExit(_usage())
    if argv[0] in GROUPS and len(argv) > 1:
        name, rest = f"{argv[0]} {argv[1]}", list(argv[2:])
    else:
        name, rest = argv[0], list(argv[1:])
    if name not in COMMANDS:
        raise SystemExit(f"unknown command {name!r}\n" + _usage())
    return name, rest


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if args in ([], ["-h"], ["--help"]):
        print(_usage())
        return
    name, rest = resolve(args)
    module, function, policy, prog = COMMANDS[name]
    sys.argv = [prog or f"curvyprobes {name}", *rest]  # the thread pre-parse and argparse read sys.argv
    if policy == "RUNNER":
        runtime.apply_runner_policy(sys.argv)
    elif policy == "II_RANK":
        runtime.apply_ii_rank_policy(sys.argv)
    if name == "qm9 embed":  # SW/embed.py:15-17, before torch initialises CUDA
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    entry = getattr(importlib.import_module(module), function)
    if prog is not None:
        entry(prog=prog)
    else:
        entry()


def legacy_entry(command: str) -> None:
    """For a runner file that is only an entry script (after P4, spec 5.8): run `command` with this process's flags."""
    main([*command.split(), *sys.argv[1:]])
