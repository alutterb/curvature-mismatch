"""cli.py (spec 5.5): every command of the table with its module and thread policy; the policy acts before the command
module is imported (checked in fresh processes); --help and argparse errors name the runner file as before."""
import ast
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from curvyprobes import cli

ROOT = Path(__file__).resolve().parents[2]
RUNNERS = ROOT / "curvature-experiment" / "runners"
SPEC = {  # spec 5.5: command -> (old entry point, thread policy)
    "probe-facing-split": ("09_physics_probe_facing_split_run.py", "RUNNER"),
    "probe-facing": ("09_physics_probe_facing_run.py", "RUNNER"),
    "normal-scaling": ("09_physics_normal_scaling_run.py", "RUNNER"),
    "normal-scaling-thin": ("09_physics_normal_scaling_thin_run.py", "NONE"),
    "review-robustness": ("11_review_robustness_run.py", "RUNNER"),
    "review-robustness-report": ("11_review_robustness_report.py", "NONE"),
    "hess-denoise-report": ("hess-denoise-report", "NONE"),
    "tensor-fidelity": ("10_tensor_fidelity_run.py", "RUNNER"),
    "tensor-fidelity-report": ("10_tensor_fidelity_report.py", "NONE"),
    "ii-rank": ("12_ii_rank_run.py", "II_RANK"),
    "capacity": ("capacity", "II_RANK"),  # Test 1: a new command, no old entry point
    "ksplit": ("ksplit", "II_RANK"),  # the curvature split: a new command, no old entry point
    "nlgain": ("nlgain", "II_RANK"),  # nonlinear gain: a new command, no old entry point
    "reliability": ("reliability", "II_RANK"),  # published-statistic reliability: a new command
    "floor": ("floor", "II_RANK"),  # the linear-readout error split: a new command
    "bending": ("bending", "II_RANK"),  # the bending intervention: a new command
    "witness": ("witness", "RUNNER"),  # the affine witness: a new command (torch in its prepare stage)
    "alpha-select": ("alpha-select", "RUNNER"),  # the alpha* selection of probes/alpha_star.py
    "planted-k": ("planted-k", "RUNNER"),  # the planted-label test, stage K (torch for the decoder geometry)
    "real-r1": ("real-r1", "RUNNER"),  # real labels by band of decoder bending, stage R1 (stage K's loaders import torch)
    "local-probes": ("local-probes", "RUNNER"),  # local probes on the real labels (stage K's loaders import torch)
    "decoder-fit": ("decoder-fit", "RUNNER"),  # the seed-0 decoder, its anchor geometry and spectra (torch)
    "review-checks": ("review-checks", "NONE"),  # held-out keep against remove, split-half Gamma (never imports torch)
    "curv-additive": ("curv-additive", "NONE"),  # the held-out additive curvature test (never imports torch)
    "curv-additive-analyse": ("curv-additive-analyse", "NONE"),  # its gains and intervals from the stored arrays
    "review-checks-summary": ("review-checks-summary", "NONE"),  # the review checks' statistics from the sums
    "adjudicate": ("09_instrument_adjudication_run.py", "RUNNER"),
    "fixture-decodability": ("09_fixture_probe_decodability_run.py", "RUNNER"),
    "fixture-probe-facing": ("09_fixture_probe_facing_run.py", "RUNNER"),
    "fixture-probe-facing-split": ("09_fixture_probe_facing_split_run.py", "RUNNER"),
    "sweep jobs": ("sweep.jobs", "NONE"), "sweep queue": ("sweep.run_queue", "NONE"),
    "sweep aggregate": ("sweep.aggregate", "NONE"), "qm9 prepare": ("sweep.qm9_prepare", "NONE"),
    "qm9 embed": ("sweep.embed", "NONE"), "qm9 intrinsic-dim": ("sweep.intrinsic_dim", "NONE"),
    "qm9 duplicates": ("sweep.embedding_duplicates", "NONE"),
}
VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OPENBLAS_NUM_THREADS", "CUBLAS_WORKSPACE_CONFIG")


def test_registered_commands_match_the_spec_table():
    for c, (module, function, policy, prog) in cli.COMMANDS.items():
        old = prog or next((k for k, n in cli.LEGACY_MODULES.items() if n == c), c)
        assert SPEC[c] == (old, policy), c
        assert callable(getattr(importlib.import_module(module), function))
    assert set(cli.LEGACY_MODULES.values()) <= set(cli.COMMANDS)


@pytest.mark.parametrize("command", [c for c, (old, _) in SPEC.items() if old.endswith(".py") and c in cli.COMMANDS])
def test_the_module_describes_itself_as_its_runner_did(command):
    module = importlib.import_module(cli.COMMANDS[command][0])
    runner_doc = ast.get_docstring(ast.parse((RUNNERS / SPEC[command][0]).read_text()))
    assert module.__doc__.splitlines()[0] == runner_doc.splitlines()[0]


def _run(args):
    code = ("import atexit, json, os, sys\n"
            f"atexit.register(lambda: print('ENV ' + json.dumps([{{k: os.environ.get(k) for k in {VARS!r}}}, "
            "sys.modules['torch'].get_num_threads() if 'torch' in sys.modules else None])))\n"
            f"from curvyprobes.cli import main\nmain({args!r})\n")
    env = {k: v for k, v in os.environ.items() if k not in VARS + ("FORCE_COLOR", "PYTHON_COLORS")}
    env["NO_COLOR"] = "1"                                   # argparse 3.14 colours --help on request
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("ENV ")][-1]
    return r, json.loads(line[4:])


def test_usage_and_unknown_command(capsys):
    cli.main([])
    assert "commands:" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="unknown command 'nope'"):
        cli.main(["nope"])
    with pytest.raises(SystemExit, match="unknown command 'sweep nope'"):
        cli.main(["sweep", "nope"])


def test_capacity_takes_the_ii_rank_policy():
    r, (env, torch_threads) = _run(["capacity", "--threads", "3", "--help"])
    assert r.returncode == 0 and r.stdout.startswith("usage: curvyprobes capacity")
    assert env["OPENBLAS_NUM_THREADS"] == env["OMP_NUM_THREADS"] == env["MKL_NUM_THREADS"] == "3" and torch_threads is None


def test_ksplit_takes_the_ii_rank_policy():
    r, (env, torch_threads) = _run(["ksplit", "--threads", "3", "--help"])
    assert r.returncode == 0 and r.stdout.startswith("usage: curvyprobes ksplit")
    assert env["OPENBLAS_NUM_THREADS"] == env["OMP_NUM_THREADS"] == env["MKL_NUM_THREADS"] == "3" and torch_threads is None


def test_nlgain_takes_the_ii_rank_policy():
    r, (env, torch_threads) = _run(["nlgain", "--threads", "3", "--help"])
    assert r.returncode == 0 and r.stdout.startswith("usage: curvyprobes nlgain")
    assert env["OPENBLAS_NUM_THREADS"] == env["OMP_NUM_THREADS"] == env["MKL_NUM_THREADS"] == "3" and torch_threads is None


def test_reliability_takes_the_ii_rank_policy():
    r, (env, torch_threads) = _run(["reliability", "--threads", "3", "--help"])
    assert r.returncode == 0 and r.stdout.startswith("usage: curvyprobes reliability")
    assert env["OPENBLAS_NUM_THREADS"] == env["OMP_NUM_THREADS"] == env["MKL_NUM_THREADS"] == "3"


def test_floor_takes_the_ii_rank_policy():
    r, (env, torch_threads) = _run(["floor", "--threads", "3", "--help"])
    assert r.returncode == 0 and r.stdout.startswith("usage: curvyprobes floor")
    assert env["OPENBLAS_NUM_THREADS"] == env["OMP_NUM_THREADS"] == env["MKL_NUM_THREADS"] == "3"


def test_ii_rank_policy():
    r, (env, torch_threads) = _run(["ii-rank", "--threads", "2", "--help"])
    assert r.returncode == 0 and env["OPENBLAS_NUM_THREADS"] == env["OMP_NUM_THREADS"] == "2" and torch_threads is None


def test_none_policy_and_the_runner_s_usage_line():
    r, (env, torch_threads) = _run(["normal-scaling-thin", "--help"])
    assert r.returncode == 0 and r.stdout.startswith("usage: 09_physics_normal_scaling_thin_run.py")
    assert set(env.values()) == {None} and torch_threads is None


def test_runner_policy_before_import():
    r, (env, torch_threads) = _run(["fixture-probe-facing", "--threads", "3", "--help"])
    assert r.returncode == 0 and r.stdout.startswith("usage: 09_fixture_probe_facing_run.py")
    assert env == {"OMP_NUM_THREADS": "3", "MKL_NUM_THREADS": "3", "NUMEXPR_NUM_THREADS": "3",
                   "OPENBLAS_NUM_THREADS": None, "CUBLAS_WORKSPACE_CONFIG": None} and torch_threads == 3


def test_qm9_embed_sets_the_cublas_workspace_before_torch():
    r, (env, _) = _run(["qm9", "embed", "--help"])
    assert r.returncode == 0 and env["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"


def test_every_command_of_the_spec_is_registered():
    assert set(cli.COMMANDS) == set(SPEC)
