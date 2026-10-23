"""The golden harness itself: case table invariants, environment, step semantics, thread dump, line trace, stored
goldens' platform check. Each case group adds its own coverage test at the end of this file."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

GOLDEN = Path(__file__).resolve().parent
ROOT = GOLDEN.parents[1]
sys.path.insert(0, str(GOLDEN))
import cases as ct  # noqa: E402
import harness  # noqa: E402

def test_case_names_are_unique_and_tiers_known():
    names = [c.name for c in ct.CASES]
    assert len(names) == len(set(names))
    assert {c.tier for c in ct.CASES} <= {"local", "ci"}


def test_every_case_declares_what_it_must_produce():
    for c in ct.CASES:
        errors = [s for s in c.steps if s.exit != 0]
        assert c.outputs or errors, c.name
        assert all(s.exit == 1 for s in errors), c.name
        assert len({s.name for s in c.steps}) == len(c.steps), c.name


def test_every_script_a_case_runs_exists_in_this_tree(tmp_path):
    paths = harness.paths_for(ROOT, tmp_path / "case", tmp_path / "fx")
    for c in ct.CASES:
        for s in c.steps:
            if s.argv[0] == "PY" and s.argv[1] != "-m":
                assert Path(harness.expand(s.argv[1], paths)).is_file(), (c.name, s.name, s.argv[1])
            if s.argv[0] == "PY" and s.argv[1] == "-m":
                mod = s.argv[2].replace(".", "/") + ".py"
                assert (ROOT / "curvature-experiment" / mod).is_file(), (c.name, mod)


def test_expand_fills_paths_and_hashes_files(tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(b"abc")
    paths = {"case": str(tmp_path)}
    assert harness.expand("{case}/x.bin", paths) == str(f)
    assert harness.expand("sha256:{case}/x.bin", paths) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def _fake_tree(tmp_path):
    (tmp_path / "tree" / "curvature-experiment").mkdir(parents=True)
    return tmp_path / "tree"


def test_environment_is_built_from_scratch(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "3")
    monkeypatch.setenv("EFFDIM_CACHE_DIR", "/somewhere/else")
    case = ct.Case("x", "local", (ct.S("s", "PY", "-c", "pass"),))
    env = harness.case_env(case, tmp_path / "x", case.steps[0], {}, [])
    assert "OPENBLAS_NUM_THREADS" not in env and "OMP_NUM_THREADS" not in env
    assert env["EFFDIM_CACHE_DIR"] == str(tmp_path / "x" / "cache") and env["PYTHONHASHSEED"] == "0"
    assert env["HF_HUB_OFFLINE"] == "1" and env["PYTHONPATH"].split(os.pathsep)[0] == str(GOLDEN / "site")
    ci = ct.Case("y", "ci", case.steps)
    env_ci = harness.case_env(ci, tmp_path / "y", case.steps[0], {}, [])
    assert env_ci["OPENBLAS_NUM_THREADS"] == "1" and env_ci["OPENBLAS_CORETYPE"] == "Haswell"
    unset = ct.S("s", "PY", "-c", "pass", env={"EFFDIM_CACHE_DIR": None, "OMP_NUM_THREADS": "8"})
    env_u = harness.case_env(case, tmp_path / "x", unset, {}, [])
    assert "EFFDIM_CACHE_DIR" not in env_u and env_u["OMP_NUM_THREADS"] == "8"


def test_steps_errors_absent_and_outputs(tmp_path):
    tree = _fake_tree(tmp_path)
    case = ct.Case("demo", "local", (
        ct.S("write", "PY", "-c", "open('{case}/out.txt', 'w').write('hi')"),
        ct.S("fail", "PY", "-c", "raise SystemExit('refusing to write: {case}/never.jsonl')", exit=1,
             absent=("{case}/never.jsonl",)),
        ct.S("multi", "PY", "-c", "import sys; print('a warning first', file=sys.stderr); "
                                  "raise SystemExit('guard FAILED:' + chr(10) + '  first diff' + chr(10) + '  second diff')",
             exit=1),
        ct.S("trace", "PY", "-c", "assert 1 == 2, (4, 8)", exit=1),
        ct.S("echo", "PY", "-c", "print('stdout kept')", stdout=True),
        ct.S("copy", "@copy", "{case}/out.txt", "{case}/sub/copy.txt"),
        ct.S("same", "@cmp", "{case}/out.txt", "{case}/sub/copy.txt"),
    ), ("{case}/out.txt", "{case}/sub/copy.txt"))
    assert harness.run_case(case, tree, tmp_path / "work", tmp_path / "fx", sys.executable) == []
    d = tmp_path / "work" / "demo"
    assert (d / "errors" / "fail.txt").read_text() == f"exit=1\nrefusing to write: {d}/never.jsonl\n"
    assert (d / "errors" / "multi.txt").read_text() == "exit=1\nguard FAILED:\n  first diff\n  second diff\n"
    assert (d / "errors" / "trace.txt").read_text() == "exit=1\nAssertionError: (4, 8)\n"   # no frames, no paths
    assert (d / "stdout" / "echo.txt").read_text() == "stdout kept\n"


def test_unexpected_exit_missing_output_and_written_file_are_problems(tmp_path):
    tree = _fake_tree(tmp_path)
    bad_exit = ct.Case("a", "local", (ct.S("s", "PY", "-c", "raise SystemExit(3)"),), ("{case}/x",))
    assert "exit 3, expected 0" in harness.run_case(bad_exit, tree, tmp_path / "w1", tmp_path, sys.executable)[0]
    no_out = ct.Case("b", "local", (ct.S("s", "PY", "-c", "pass"),), ("{case}/x",))
    assert "expected output missing" in harness.run_case(no_out, tree, tmp_path / "w2", tmp_path, sys.executable)[0]
    wrote = ct.Case("c", "local", (ct.S("s", "PY", "-c", "open('{case}/x','w').write('1'); raise SystemExit(1)",
                                        exit=1, absent=("{case}/x",)),))
    assert "was written" in harness.run_case(wrote, tree, tmp_path / "w3", tmp_path, sys.executable)[0]


def test_cmp_against_a_committed_file_holds_only_on_the_golden_platform(tmp_path, monkeypatch):
    # id_synthetic.json was made on the golden workstation; elsewhere (the CI runner of the differential job) the byte
    # check would fail on both trees and drop the case from the old-vs-new comparison, so it is skipped with a log line
    tree = _fake_tree(tmp_path)
    (tmp_path / "a").write_text("1")
    (tmp_path / "b").write_text("2")
    case = ct.Case("c", "local", (ct.S("same", "@cmp", str(tmp_path / "a"), str(tmp_path / "b")),))
    monkeypatch.setattr(harness, "platform_mismatch", lambda: None)
    assert "c/same:" in harness.run_case(case, tree, tmp_path / "w1", tmp_path, sys.executable)[0]
    monkeypatch.setattr(harness, "platform_mismatch", lambda: "CPU model 'Other' differs")
    assert harness.run_case(case, tree, tmp_path / "w2", tmp_path, sys.executable) == []
    assert "CPU model 'Other' differs" in (tmp_path / "w2" / "c" / "_logs" / "same.skipped").read_text()


def test_sitecustomize_dumps_thread_state_at_exit(tmp_path):
    out = tmp_path / "threads.jsonl"
    env = {"PATH": os.environ["PATH"], "PYTHONPATH": str(GOLDEN / "site"), "GOLDEN_THREADS_OUT": str(out),
           "OMP_NUM_THREADS": "2"}
    subprocess.run([sys.executable, "-c", "import numpy; numpy.ones(3).sum()"], env=env, check=True)
    row = json.loads(out.read_text())
    assert row["env"]["OMP_NUM_THREADS"] == "2" and row["torch_threads"] is None
    assert any(p["internal_api"] == "openblas" for p in row["threadpools"])
    env.pop("GOLDEN_THREADS_OUT")
    out.unlink()
    subprocess.run([sys.executable, "-c", "pass"], env=env, check=True)
    assert not out.exists()


def test_sitecustomize_line_trace(tmp_path):
    script = tmp_path / "prog.py"
    script.write_text("x = 1\nif x:\n    y = 2\nelse:\n    y = 3\n")
    env = {"PATH": os.environ["PATH"], "PYTHONPATH": str(GOLDEN / "site"), "GOLDEN_TRACE_DIR": str(tmp_path),
           "GOLDEN_TRACE_MATCH": "prog.py"}
    subprocess.run([sys.executable, str(script)], env=env, check=True)
    (rec,) = tmp_path.glob("lines-*.json")
    assert json.loads(rec.read_text()) == {str(script): [1, 2, 3]}


def test_sitecustomize_warms_torch_vml_once_after_import(tmp_path):
    (tmp_path / "torch").mkdir()
    (tmp_path / "torch" / "__init__.py").write_text(
        "float64 = 'f8'\ncalls = []\ndef ones(n, dtype): calls.append(('ones', n, dtype)); return n\n"
        "def exp(x): calls.append(('exp', x))\n")
    env = {"PATH": os.environ["PATH"], "PYTHONPATH": os.pathsep.join([str(GOLDEN / "site"), str(tmp_path)])}
    out = subprocess.run([sys.executable, "-c", "import sys, torch; print(torch.calls, "
                          "any(type(f).__name__ == '_TorchVmlWarmup' for f in sys.meta_path))"],
                         env=env, check=True, capture_output=True, text=True).stdout
    assert out.strip() == "[('ones', 16, 'f8'), ('exp', 16)] False"


def test_sitecustomize_warms_torch_even_if_torch_is_looked_up_before_import(tmp_path):
    # transformers and datasets call importlib.util.find_spec("torch") at import time; the warm-up must survive that
    (tmp_path / "torch").mkdir()
    (tmp_path / "torch" / "__init__.py").write_text(
        "float64 = 'f8'\ncalls = []\ndef ones(n, dtype): calls.append(('ones', n, dtype)); return n\n"
        "def exp(x): calls.append(('exp', x))\n")
    env = {"PATH": os.environ["PATH"], "PYTHONPATH": os.pathsep.join([str(GOLDEN / "site"), str(tmp_path)])}
    out = subprocess.run([sys.executable, "-c", "import importlib.util, sys; importlib.util.find_spec('torch'); "
                          "import torch; print(torch.calls, "
                          "any(type(f).__name__ == '_TorchVmlWarmup' for f in sys.meta_path))"],
                         env=env, check=True, capture_output=True, text=True).stdout
    assert out.strip() == "[('ones', 16, 'f8'), ('exp', 16)] False"


def test_the_tree_s_own_src_comes_first_and_foreign_modules_fail_the_step(tmp_path):
    tree = _fake_tree(tmp_path)
    paths = harness.paths_for(tree, tmp_path / "x", tmp_path / "fx")
    case = ct.Case("x", "local", (ct.S("s", "PY", "-c", "pass"),))
    assert harness.case_env(case, tmp_path / "x", case.steps[0], paths, [])["PYTHONPATH"] == str(GOLDEN / "site")
    (tree / "src" / "curvyprobes").mkdir(parents=True)
    (tree / "src" / "curvyprobes" / "__init__.py").write_text("WHERE = 'tree'\n")
    env = harness.case_env(case, tmp_path / "x", case.steps[0], paths, [])
    assert env["PYTHONPATH"].split(os.pathsep)[:2] == [str(GOLDEN / "site"), str(tree / "src")]
    other = tmp_path / "other" / "curvature-experiment"
    other.mkdir(parents=True)
    (other / "elsewhere.py").write_text("X = 1\n")
    ok = ct.Case("ok", "local", (ct.S("s", "PY", "-c", "import curvyprobes; assert curvyprobes.WHERE == 'tree'"),))
    assert harness.run_case(ok, tree, tmp_path / "w1", tmp_path, sys.executable) == []
    bad = ct.Case("bad", "local", (ct.S("s", "PY", "-c", f"import sys; sys.path.insert(0, {str(other)!r}); import elsewhere"),))
    problems = harness.run_case(bad, tree, tmp_path / "w2", tmp_path, sys.executable)
    assert len(problems) == 1 and "modules loaded from outside the tree" in problems[0] and "elsewhere.py" in problems[0]


def test_entry_argv_maps_runner_scripts_and_sweep_modules_to_the_tree_s_commands(tmp_path, monkeypatch):
    tree = _fake_tree(tmp_path)
    run = ct.S("r", "PY", "{runners}/09_physics_normal_scaling_run.py", "--mode", "smoke")
    sweep = ct.S("s", "PY", "-m", "sweep.run_queue", "--dry-run")
    report = ct.S("t", "PY", "{runners}/10_tensor_fidelity_report.py", "--record-path", "x")
    assert [harness.entry_argv(s, tree) for s in (run, sweep, report)] == [run.argv, sweep.argv, report.argv]
    (tree / "src" / "curvyprobes").mkdir(parents=True)
    (tree / "src" / "curvyprobes" / "cli.py").write_text(
        'COMMANDS = {"normal-scaling": ("m", "main", "RUNNER", "09_physics_normal_scaling_run.py"),\n'
        '            "tensor-fidelity-report": ("r", "main", "NONE", "10_tensor_fidelity_report.py")}\n'
        'LEGACY_MODULES = {"sweep.run_queue": "sweep queue"}\n')
    assert harness.entry_argv(run, tree) == ("PY", "-m", "curvyprobes", "normal-scaling", "--mode", "smoke")
    assert harness.entry_argv(sweep, tree) == ("PY", "-m", "curvyprobes", "sweep", "queue", "--dry-run")
    assert harness.entry_argv(report, tree) == report.argv          # thread policy changes: runner form (spec 5.5)
    assert harness.entry_argv(run, tree, module_form=False) == run.argv
    monkeypatch.setenv("GOLDEN_RUNNER_FORM", "1")
    assert [harness.entry_argv(s, tree) for s in (run, sweep, report)] == [run.argv, sweep.argv, report.argv]


def test_canonical_form_tokenises_case_and_tree(tmp_path):
    tree = _fake_tree(tmp_path)
    case = ct.Case("tok", "local", (ct.S("w", "PY", "-c",
                                         "import json; open('{case}/r.jsonl','w').write(json.dumps(dict(p='{case}/a', "
                                         "t='{tree}/b', timestamp='now')) + chr(10))"),), ("{case}/r.jsonl",))
    work = tmp_path / "work"
    work.mkdir()
    assert harness.run_case(case, tree, work, tmp_path / "fx", sys.executable) == []
    harness.compare_records.canonicalise(work / "tok", tmp_path / "canon",
                                         harness.tokens_for(tree, work / "tok", tmp_path / "fx", work), "golden",
                                         harness.CANON_EXCLUDE)
    assert (tmp_path / "canon" / "r.jsonl").read_text() == '{"p": "<CASE>/a", "t": "<TREE>/b", "timestamp": "<VOLATILE>"}\n'
    assert not (tmp_path / "canon" / "_logs").exists()


def test_platform_mismatch_names_the_reason(tmp_path, monkeypatch):
    monkeypatch.setattr(harness, "DATA", tmp_path)
    assert "MANIFEST.json is missing" in harness.platform_mismatch()
    (tmp_path / "MANIFEST.json").write_text(json.dumps({"cpu_model": harness.cpu_model(),
                                                        "deps_sha256": harness.deps_sha256()}))
    assert harness.platform_mismatch() is None
    monkeypatch.setenv("CURVYPROBES_GOLDEN_CPU_OVERRIDE", "Some Other CPU")
    assert "CPU model 'Some Other CPU' differs" in harness.platform_mismatch()
    monkeypatch.delenv("CURVYPROBES_GOLDEN_CPU_OVERRIDE")
    (tmp_path / "MANIFEST.json").write_text(json.dumps({"cpu_model": harness.cpu_model(), "deps_sha256": "0" * 64}))
    assert "locked dependencies" in harness.platform_mismatch()


def test_store_copies_cases_once_and_writes_the_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(harness, "DATA", tmp_path / "data")
    canon = tmp_path / "canon"
    (canon / "case_a").mkdir(parents=True)
    (canon / "case_a" / "r.jsonl").write_text("{}\n")
    assert harness.main(["store", str(canon), "--note", "test"]) == 0
    m = json.loads((tmp_path / "data" / "MANIFEST.json").read_text())
    assert m["cases"] == ["case_a"] and m["cpu_model"] == harness.cpu_model() and m["note"] == "test"
    assert m["deps_sha256"] == harness.deps_sha256()
    assert m["uv_lock_sha256"] == hashlib.sha256((harness.REPO / "uv.lock").read_bytes()).hexdigest()
    with pytest.raises(SystemExit, match="stored goldens exist for: case_a"):
        harness.main(["store", str(canon), "--note", "again"])


def test_compare_reports_each_difference(tmp_path, capsys):
    for side, text in (("a", "{}\n"), ("b", "[]\n")):
        (tmp_path / side / "case_x").mkdir(parents=True)
        (tmp_path / side / "case_x" / "r.jsonl").write_text(text)
        (tmp_path / side / "case_y").mkdir()
        (tmp_path / side / "case_y" / "same.txt").write_text("same\n")
    (tmp_path / "a" / "case_z").mkdir()
    (tmp_path / "a" / "case_z" / "only.txt").write_text("1\n")
    assert harness.main(["compare", str(tmp_path / "a"), str(tmp_path / "b")]) == 1
    out = capsys.readouterr().out.splitlines()
    assert out == ["ONLY_IN_A case_z", "DIFF case_x/r.jsonl: line 1: '{}' != '[]'", "COMPARE DIFFERENT: 2 cases"]


def test_deps_fingerprint_ignores_the_project_entry(tmp_path, monkeypatch):
    lock = (harness.REPO / "uv.lock").read_text()
    monkeypatch.setattr(harness, "REPO", tmp_path)
    (tmp_path / "uv.lock").write_text(lock)
    base = harness.deps_sha256()
    old = 'name = "curvyprobes"\nversion = "0.0.0"\nsource = { editable = "." }'      # P3 step 0 on: a package
    assert lock.count(old) == 1
    (tmp_path / "uv.lock").write_text(lock.replace(old, 'name = "curvyprobes"\nversion = "0.1.0"\nsource = { virtual = "." }'))
    assert harness.deps_sha256() == base                       # the project's own entry never voids the goldens
    (tmp_path / "uv.lock").write_text(lock.replace('name = "numpy"\nversion = "2.5.1"', 'name = "numpy"\nversion = "2.5.2"'))
    assert harness.deps_sha256() != base                       # a dependency change voids them


def test_diff_compares_both_trees_and_never_passes_vacuously(tmp_path, monkeypatch, capsys):
    tree = _fake_tree(tmp_path)
    case = ct.Case("tiny", "local", (ct.S("w", "PY", "-c", "open('{case}/r.txt', 'w').write('same')"),), ("{case}/r.txt",))
    monkeypatch.setattr(harness.case_table, "CASES", (case,))
    assert harness.main(["diff", "--baseline", str(tree), "--current", str(tree), "--work", str(tmp_path / "d1")]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "DIFF IDENTICAL: 1 cases compared"
    monkeypatch.setattr(harness.case_table, "CASES", ())
    assert harness.main(["diff", "--baseline", str(tree), "--current", str(tree), "--work", str(tmp_path / "d2")]) == 1
    assert capsys.readouterr().out.splitlines()[-2:] == ["COMPARED 0 of 0 selected cases", "DIFF DIFFERENT: 0 cases compared"]


def test_smoke_cases_cover_the_gate_and_the_10_11_smokes():
    smoke = {c.name for c in ct.CASES if c.name.startswith("smoke_")}
    assert smoke == {"smoke_adj", "smoke_fx", "smoke_fx_skip_decoder", "smoke_fpf", "smoke_fpfs", "smoke_ppf", "smoke_pfs",
                     "smoke_pfs_xfit", "smoke_pfs_alpha1", "smoke_ns", "smoke_tf", "smoke_rr"}
    assert {"thin_help", "adj_stem_not_refused"} <= set(ct.by_name())


def test_chain_steps_cover_the_spec_paths():
    steps = {(c.name, s.name) for c in ct.CASES for s in c.steps}
    for need in [("chain_galaxy", s) for s in ("fit", "stored", "alpha1", "ns", "thin", "rr", "rr_report", "ii", "sealed",
                                               "mostly_nan", "err_anchor", "err_manifest", "err_shim_rows", "err_rr_guard",
                                               "prec_pfs_cuda", "prec_pfs_shim", "prec_pfs_threads", "prec_pfs_stem",
                                               "prec_rr_stem", "prec_rr_threads", "prec_rr_cf_threads",
                                               "prec_rr_geometry_sha", "prec_rr_label_sha", "err_ns_shim_rows",
                                               "err_ns_label_rows")] + \
                [("chain_cpu0", s) for s in ("fit", "ns", "rr")] + [("chain_molecule", s) for s in ("fit", "ns", "thin", "rr")]:
        assert need in steps, need
    cpu0 = ct.by_name()["chain_cpu0"].steps[0].argv
    assert "cpu:0" in cpu0 and "--deterministic" in cpu0
    mol = ct.by_name()["chain_molecule"].steps[0].argv
    assert "identity" in mol and "--d-file-sha256" in mol


def test_error_and_branch_cases():
    by = ct.by_name()
    assert [s.name for s in by["errors_misc"].steps] == ["stem_ppf", "stem_ns", "stem_fx", "stem_fpfs", "stem_adj",
                                                         "prec_tf_stem", "prec_tf_threads", "prec_tf_cuda"]
    assert all(s.exit == 1 and s.absent for s in by["errors_misc"].steps)
    assert {"conditional_keys", "sealed_labels"} <= set(by)


def test_sweep_and_data_driver_cases():
    by = ct.by_name()
    assert {"embed_offline", "default_paths", "intrinsic_dim", "intrinsic_synthetic", "duplicates", "qm9_battery_toy",
            "sweep_jobs"} <= set(by)
    for name in ("intrinsic_dim", "intrinsic_synthetic"):
        assert dict(by[name].steps[0].env) == {"OMP_NUM_THREADS": "8"}, name
    assert dict(by["default_paths"].steps[0].env) == {"EFFDIM_CACHE_DIR": None, "EFFDIM_09_OUTPUT_ROOT": None}
    assert by["intrinsic_synthetic"].steps[1].argv[0] == "@cmp"


def test_ci_cases_are_the_spec_stages():
    assert {c.name for c in ct.CASES if c.tier == "ci"} == {
        "ci_ii_spectrum", "ci_scaling_at_anchor", "ci_local_quadratics", "ci_report_tf", "ci_report_rr",
        "ci_aggregate_galaxy", "ci_aggregate_qm9"}


def test_ci_inputs_come_from_local_cases():
    local = {c.name for c in ct.CASES if c.tier == "local"}
    assert len(ct.CI_INPUTS) == 14
    for src, _ in ct.CI_INPUTS:
        assert src.split("/")[0] in local, src
