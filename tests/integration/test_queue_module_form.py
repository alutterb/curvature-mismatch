"""run_queue's real launcher (subprocess.Popen, the inherited environment) runs a module-form job (P3 final review M2).

Every queue test before P4 used a fake launcher or --dry-run. Here one real `python -m curvyprobes tensor-fidelity`
job (a 5-epoch small cell, about 10 s) goes through run_queue's subprocess.Popen with the inherited environment,
PYTHONPATH=<tree>/src:<tree>/curvature-experiment as the pod runbook sets it, and a cwd outside the tree. On the
workstation the venv's editable install also provides the package, so this proves the launcher and the module form,
not the pod's no-install setup: the pod launcher canary (plan P4b Task 4) proves that (P4 review M10)."""
import json
import os
import sys
from pathlib import Path

from curvyprobes.sweep.jobs import JobSpec
from curvyprobes.sweep.manifest import Layout
from curvyprobes.sweep.queue import is_done, run_queue

TREE = Path(__file__).resolve().parents[2]


def test_a_module_form_job_runs_through_the_real_launcher(tmp_path, monkeypatch):
    lay = Layout(tmp_path / "root")
    rec = lay.records / "scaling__toy__main_xfit.jsonl"
    argv = (sys.executable, "-m", "curvyprobes", "tensor-fidelity", "--mode", "small", "--n", "1000", "--noise", "0",
            "--seed", "0", "--max-epochs", "5", "--threads", "1", "--record-path", str(rec))
    job = JobSpec("toy__main_xfit", "toy", "main_xfit", argv, (str(rec),), (), "split")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(TREE / "src"), str(TREE / "curvature-experiment")]))
    monkeypatch.setenv("EFFDIM_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("EFFDIM_09_OUTPUT_ROOT", str(tmp_path / "outroot"))
    monkeypatch.chdir(tmp_path)
    res = run_queue([job], lay, gpus=["0"], poll_s=0.2, min_free_gb=0)
    assert res["done"] == ["toy__main_xfit"], (lay.logs / "toy__main_xfit.log").read_text()[-2000:]
    assert is_done(job, lay)
    rows = [json.loads(line) for line in rec.read_text().splitlines()]
    assert rows[0]["row"] == "environment" and rows[0]["threads"] == 1 and len(rows) > 1
    assert json.loads((lay.timing / "toy__main_xfit.json").read_text())["exit"] == 0
