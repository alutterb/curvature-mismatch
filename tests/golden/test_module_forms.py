"""The commands whose goldens keep the runner form (harness.RUNNER_FORM_ONLY: the tensor-fidelity report, whose thread
policy is NONE by design, spec 5.5, while its runner file loads the TF runner and 8 threads): the module form writes
the same outputs as the stored goldens, and its thread dump shows that it set nothing."""
import json
import sys
from pathlib import Path

import pytest

GOLDEN = Path(__file__).resolve().parent
sys.path.insert(0, str(GOLDEN))
import cases as ct  # noqa: E402
import harness  # noqa: E402

THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OPENBLAS_NUM_THREADS")


@pytest.mark.parametrize("name", ["ci_report_tf"])
def test_module_form_of_a_runner_form_only_command(name, tmp_path, monkeypatch):
    monkeypatch.setattr(harness, "RUNNER_FORM_ONLY", ())
    case = ct.by_name()[name]
    assert harness.entry_argv(case.steps[0], harness.REPO)[1:4] == ("-m", "curvyprobes", "tensor-fidelity-report")
    canon, res = harness.run_tree(harness.REPO, tmp_path / "work", sys.executable, case.tier, [name])
    assert res[name] == []
    exclude = ("threads.jsonl",) + (ct.CI_STORED_EXCLUDE if harness.platform_mismatch() else ())
    assert harness.compare_canon(harness.DATA, canon, [name], exclude) == []
    (row,) = [json.loads(ln) for ln in (canon / name / "threads.jsonl").read_text().splitlines()]
    assert row["torch_threads"] is None
    assert {k: row["env"][k] for k in THREAD_VARS} == {k: ct.CI_ENV.get(k) for k in THREAD_VARS}
