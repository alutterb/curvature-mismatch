"""Golden harness (spec 4.2 steps 1, 4, 6): run the case table of tests/golden/cases.py against a source tree, write
the canonical form of every case's outputs, and compare two runs or a run with the stored goldens.

Each step runs in a subprocess with a production-like environment built from scratch: PYTHONHASHSEED=0,
HF_HUB_OFFLINE=1, EFFDIM_CACHE_DIR=<case>/cache, EFFDIM_09_OUTPUT_ROOT=<case>/outroot, private HOME/TMPDIR/HF_HOME/
MPLCONFIGDIR under <case>/_env, and OPENBLAS_NUM_THREADS / OMP_NUM_THREADS / MKL_NUM_THREADS unset (pinning them would
hide a thread-count regression, spec section 7 risk 1); CI-tier cases add CI_ENV. tests/golden/site is first on
PYTHONPATH, so its sitecustomize.py dumps the thread state at exit into <case>/threads.jsonl.

Usage:
  harness.py run  --tree T --work W [--python PY] [--extra-pythonpath P] [--tier local|ci|all] [--cases a,b]
  harness.py diff --baseline T1 --current T2 --work W [--python PY] [--tier ...] [--cases ...]
  harness.py compare A B [--exclude-figures]          (A, B: directories of canonical case directories)
  harness.py ci-inputs CANON                           (copy CI_INPUTS from canonical local goldens into data/ci_inputs)
  harness.py store CANON --note TEXT                   (copy canonical case dirs into data/, write data/MANIFEST.json)
A run writes raw outputs to W/<case> and the canonical form to W/_canon/<case>; W must not exist yet.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

GOLDEN = Path(__file__).resolve().parent
REPO = GOLDEN.parents[1]
sys.path.insert(0, str(GOLDEN))
sys.path.insert(0, str(REPO / "tools"))
import cases as case_table  # noqa: E402
import compare_records  # noqa: E402
import fixtures  # noqa: E402

ENV_DIRS = ("home", "tmp", "hf", "mpl", "xdg", "torch")
CANON_EXCLUDE = ("_env/*", "_logs/*")
TIMEOUT_S = 3 * 3600
TRACE_MATCH = "/curvature-experiment/runners/"


DATA = GOLDEN / "data"


def cpu_model() -> str:
    """The CPU model name the stored goldens are tied to (first "model name" line of /proc/cpuinfo)."""
    override = os.environ.get("CURVYPROBES_GOLDEN_CPU_OVERRIDE")     # tests of the skip path only
    if override:
        return override
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return "unknown"


def deps_sha256() -> str:
    """sha256 of the locked dependency set: sorted (name, version, source) of every [[package]] in uv.lock except the
    project itself, so P3 making the project a package (its own entry turns editable) does not void the goldens."""
    import json
    import tomllib
    lock = tomllib.loads((REPO / "uv.lock").read_text())
    rows = sorted((p["name"], p.get("version", ""), json.dumps(p.get("source", {}), sort_keys=True))
                  for p in lock["package"] if p["name"] != "curvyprobes")
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def platform_mismatch() -> Optional[str]:
    """None when this machine's CPU model and the locked dependencies match tests/golden/data/MANIFEST.json, else the
    reason the stored local goldens do not apply here."""
    mf = DATA / "MANIFEST.json"
    if not mf.is_file():
        return f"no stored goldens: {mf} is missing"
    import json
    m = json.loads(mf.read_text())
    if m["cpu_model"] != cpu_model():
        return f"CPU model {cpu_model()!r} differs from the goldens' {m['cpu_model']!r}"
    if m["deps_sha256"] != deps_sha256():
        return f"locked dependencies (deps_sha256 {deps_sha256()}) differ from the goldens' {m['deps_sha256']}"
    return None


def select(tier: str = "all", names: Optional[Sequence[str]] = None) -> List[case_table.Case]:
    picked = [c for c in case_table.CASES if tier == "all" or c.tier == tier]
    if names:
        known = {c.name for c in picked}
        unknown = sorted(set(names) - known)
        if unknown:
            raise SystemExit(f"unknown cases for tier {tier}: {', '.join(unknown)}")
        picked = [c for c in picked if c.name in set(names)]
    return picked


def paths_for(tree: Path, case_dir: Path, fx: Path) -> Dict[str, str]:
    ce = tree / "curvature-experiment"
    return {"tree": str(tree), "ce": str(ce), "runners": str(ce / "runners"), "case": str(case_dir), "fx": str(fx),
            "golden": str(GOLDEN), "inputs": str(GOLDEN / "inputs"), "ci_inputs": str(GOLDEN / "data" / "ci_inputs")}


def expand(token: str, paths: Dict[str, str]) -> str:
    if token.startswith("sha256:"):
        return hashlib.sha256(Path(token[len("sha256:"):].format_map(paths)).read_bytes()).hexdigest()
    return token.format_map(paths)


def tree_src(paths: Dict[str, str]) -> List[str]:
    """[<tree>/src] when the tree has the package (P3 on), so a case imports the tree's own curvyprobes even when the
    venv's editable install points at another checkout; [] for trees without it (p2-baseline)."""
    tree = paths.get("tree")
    return [str(Path(tree) / "src")] if tree and (Path(tree) / "src" / "curvyprobes").is_dir() else []


def case_env(case: case_table.Case, case_dir: Path, step: case_table.Step, paths: Dict[str, str],
             extra_pythonpath: Sequence[str], trace: Optional[Path] = None) -> Dict[str, str]:
    e = case_dir / "_env"
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LANG": "C.UTF-8", "TZ": "UTC", "PYTHONHASHSEED": "0",
           "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1", "HOME": str(e / "home"), "TMPDIR": str(e / "tmp"),
           "HF_HOME": str(e / "hf"), "MPLCONFIGDIR": str(e / "mpl"), "XDG_CACHE_HOME": str(e / "xdg"),
           "TORCH_HOME": str(e / "torch"), "EFFDIM_CACHE_DIR": str(case_dir / "cache"),
           "EFFDIM_09_OUTPUT_ROOT": str(case_dir / "outroot"),
           "PYTHONPATH": os.pathsep.join([str(GOLDEN / "site"), *tree_src(paths), *extra_pythonpath]),
           "GOLDEN_THREADS_OUT": str(case_dir / "threads.jsonl")}
    if paths.get("tree"):          # sitecustomize lists modules loaded from another tree (P3: the baseline worktree must
        env.update({"GOLDEN_TREE": paths["tree"],          # import nothing from the current src/, nor the reverse)
                    "GOLDEN_FOREIGN_OUT": str(case_dir / "_logs" / f"{step.name}.foreign")})
    if case.tier == "ci":
        env.update(case_table.CI_ENV)
    if trace is not None:                    # tests/golden/check_lines.py only; never while goldens are compared
        env.update({"GOLDEN_TRACE_DIR": str(trace), "GOLDEN_TRACE_MATCH": TRACE_MATCH})
    for k, v in step.env:
        if v is None:
            env.pop(k, None)
        else:
            env[k] = expand(v, paths)
    return env


# P3 step 13: the tensor-fidelity report's thread policy changes by design (spec 5.5: NONE; the runner file loads the TF
# runner and with it 8 threads), so its goldens keep the runner form; tests/golden/test_module_forms.py checks the
# module form's outputs against the same stored goldens.
RUNNER_FORM_ONLY = ("10_tensor_fidelity_report.py",)


def tree_commands(tree: Path) -> Tuple[Dict[str, str], Dict[str, str]]:
    """({runner file: command}, {legacy `-m` module: command}) of the tree's src/curvyprobes/cli.py, read with ast
    (the harness never imports a tree's code); ({}, {}) for a tree without the package (p2-baseline)."""
    import ast
    cli = Path(tree) / "src" / "curvyprobes" / "cli.py"
    if not cli.is_file():
        return {}, {}
    tables = {}
    for node in ast.parse(cli.read_text()).body:
        target = node.target if isinstance(node, ast.AnnAssign) else (node.targets[0] if isinstance(node, ast.Assign) else None)
        if isinstance(target, ast.Name) and target.id in ("COMMANDS", "LEGACY_MODULES"):
            tables[target.id] = ast.literal_eval(node.value)
    runners = {v[3]: k for k, v in tables.get("COMMANDS", {}).items() if v[3]}
    return runners, tables.get("LEGACY_MODULES", {})


def entry_argv(step: case_table.Step, tree: Path, module_form: bool = True) -> Tuple[str, ...]:
    """The step's argv for this tree's layout. The case table is written in the p2-baseline layout (runner scripts,
    `python -m sweep.*` run from curvature-experiment/). For a tree whose cli.py has the command (P3 step 13 on), a runner
    script becomes `python -m curvyprobes <command>` and `python -m sweep.<name>` its command, with the same flags; the
    baseline tree keeps its scripts. GOLDEN_RUNNER_FORM=1 keeps the scripts on every tree (the runner-form pass of the
    P3b and P3c close-outs: the runner files stay documented entry points, spec 5.8)."""
    argv = step.argv
    if not module_form or os.environ.get("GOLDEN_RUNNER_FORM") == "1" or len(argv) < 2 or argv[0] != "PY":
        return argv
    runners, legacy = tree_commands(tree)
    if argv[1].startswith("{runners}/"):
        name = argv[1][len("{runners}/"):]
        if name in runners and name not in RUNNER_FORM_ONLY:
            return ("PY", "-m", "curvyprobes", *runners[name].split(), *argv[2:])
    if argv[1] == "-m" and len(argv) > 2 and argv[2] in legacy:
        return ("PY", "-m", "curvyprobes", *legacy[argv[2]].split(), *argv[3:])
    return argv


def _last_line(text: str) -> str:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def _exception_text(text: str) -> str:
    """The error as the user sees it: the last stderr line that does not start with whitespace, and every line after
    it. That is `Type: message` after a traceback (whose frames, with paths and line numbers, are left out), the whole
    message of a multi-line SystemExit, and an argparse error."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    starts = [i for i, ln in enumerate(lines) if not ln[0].isspace()]
    return "\n".join(lines[starts[-1]:]) if starts else "\n".join(lines)


def run_case(case: case_table.Case, tree: Path, work: Path, fx: Path, python: str,
             extra_pythonpath: Sequence[str] = (), trace: Optional[Path] = None) -> List[str]:
    """Run one case into work/<name>; returns the problems (empty when every step behaved as declared)."""
    case_dir = work / case.name
    case_dir.mkdir(parents=True)
    for d in ENV_DIRS:
        (case_dir / "_env" / d).mkdir(parents=True)
    (case_dir / "_logs").mkdir()
    paths = paths_for(tree, case_dir, fx)
    problems: List[str] = []
    for step in case.steps:
        argv = [expand(t, paths) for t in entry_argv(step, tree)]
        if argv[0] == "@copy":
            Path(argv[2]).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(argv[1], argv[2])
            continue
        if argv[0] == "@cmp":
            # a byte check against a committed file made on the golden workstation holds only on that platform;
            # elsewhere (the differential CI job) both trees still run and are compared with each other
            why = platform_mismatch()
            if why is not None:
                (case_dir / "_logs" / f"{step.name}.skipped").write_text(f"@cmp skipped: {why}\n")
            elif Path(argv[1]).read_bytes() != Path(argv[2]).read_bytes():
                problems.append(f"{case.name}/{step.name}: {argv[1]} != {argv[2]}")
            continue
        cmd = [python if a == "PY" else a for a in argv]
        r = subprocess.run(cmd, cwd=paths["ce"], env=case_env(case, case_dir, step, paths, extra_pythonpath, trace),
                           capture_output=True, text=True, timeout=TIMEOUT_S)
        (case_dir / "_logs" / f"{step.name}.out").write_text(r.stdout)
        (case_dir / "_logs" / f"{step.name}.err").write_text(r.stderr)
        if step.stdout:
            (case_dir / "stdout").mkdir(exist_ok=True)
            (case_dir / "stdout" / f"{step.name}.txt").write_text(r.stdout)
        if step.exit != 0:
            (case_dir / "errors").mkdir(exist_ok=True)
            (case_dir / "errors" / f"{step.name}.txt").write_text(f"exit={r.returncode}\n{_exception_text(r.stderr)}\n")
        if r.returncode != step.exit:
            problems.append(f"{case.name}/{step.name}: exit {r.returncode}, expected {step.exit}; "
                            f"stderr: {_last_line(r.stderr)[:300]}")
            if step.exit == 0:
                break
        foreign = case_dir / "_logs" / f"{step.name}.foreign"
        if foreign.exists():
            problems.append(f"{case.name}/{step.name}: modules loaded from outside the tree: {foreign.read_text().strip()}")
        for p in step.absent:
            if Path(expand(p, paths)).exists():
                problems.append(f"{case.name}/{step.name}: {expand(p, paths)} was written")
    if not problems:
        for p in case.outputs:
            f = Path(expand(p, paths))
            if not f.is_file() or f.stat().st_size == 0:
                problems.append(f"{case.name}: expected output missing or empty: {f}")
    return problems


def tokens_for(tree: Path, case_dir: Path, fx: Path, work: Path) -> List[Tuple[str, str]]:
    pairs = [(case_dir, "<CASE>"), (fx, "<FX>"), (GOLDEN, "<GOLDEN>"), (tree, "<TREE>"), (work, "<WORK>")]
    out = []
    for p, tok in pairs:
        for s in {str(p), str(Path(p).resolve())}:
            out.append((s, tok))
    return out


def run_tree(tree: Path, work: Path, python: str, tier: str = "all", names: Optional[Sequence[str]] = None,
             extra_pythonpath: Sequence[str] = (), fx: Optional[Path] = None,
             trace: Optional[Path] = None) -> Tuple[Path, Dict[str, List[str]]]:
    """Run the selected cases against tree; returns (canonical dir, {case: problems})."""
    tree, work = Path(tree).resolve(), Path(work).resolve()
    work.mkdir(parents=True)
    if fx is None:
        fx = work / "_fixtures"
        fixtures.write_fixtures(fx)
    canon = work / "_canon"
    results: Dict[str, List[str]] = {}
    for case in select(tier, names):
        t0 = time.monotonic()
        problems = run_case(case, tree, work, fx, python, extra_pythonpath, trace)
        if not problems:
            try:
                compare_records.canonicalise(work / case.name, canon / case.name,
                                             tokens_for(tree, work / case.name, fx, work), "golden", CANON_EXCLUDE)
            except compare_records.CanonError as e:
                problems.append(f"{case.name}: {e}")
        results[case.name] = problems
        print(f"CASE {case.name} {'ok' if not problems else 'FAIL'} {time.monotonic() - t0:.0f}s", flush=True)
        for p in problems:
            print(f"  {p}", flush=True)
    return canon, results


def compare_canon(a: Path, b: Path, names: Sequence[str], exclude: Sequence[str] = ()) -> List[str]:
    lines = []
    for name in names:
        res = compare_records.compare_dirs(Path(a) / name, Path(b) / name, exclude)
        if not res["identical"]:
            lines += compare_records.report_lines(res, f"{name}/") or [f"DIFF {name}: not identical"]
    return lines


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "diff"):
        p = sub.add_parser(name)
        if name == "run":
            p.add_argument("--tree", required=True)
            p.add_argument("--extra-pythonpath", action="append", default=[])
            p.add_argument("--trace", default=None, help="directory for executed-line records (check_lines.py)")
        else:
            p.add_argument("--baseline", required=True); p.add_argument("--current", required=True)
        p.add_argument("--work", required=True); p.add_argument("--python", default=sys.executable)
        p.add_argument("--tier", choices=["local", "ci", "all"], default="all")
        p.add_argument("--cases", default=None)
    p = sub.add_parser("compare"); p.add_argument("a"); p.add_argument("b"); p.add_argument("--exclude-figures", action="store_true")
    p = sub.add_parser("ci-inputs"); p.add_argument("canon")
    p = sub.add_parser("store"); p.add_argument("canon"); p.add_argument("--note", required=True)
    a = ap.parse_args(argv)
    names = a.cases.split(",") if getattr(a, "cases", None) else None
    if a.cmd == "run":
        trace = Path(a.trace).resolve() if a.trace else None
        if trace is not None:
            trace.mkdir(parents=True)
        _, res = run_tree(Path(a.tree), Path(a.work), a.python, a.tier, names, a.extra_pythonpath, trace=trace)
        bad = [n for n, p in res.items() if p]
        print(f"RUN {'OK' if not bad else 'FAILED'}: {len(res)} cases" + (f"; failed: {', '.join(bad)}" if bad else ""))
        return 1 if bad else 0
    if a.cmd == "diff":
        work = Path(a.work).resolve()
        work.mkdir(parents=True)
        fx = work / "_fixtures"
        fixtures.write_fixtures(fx)
        ca, ra = run_tree(Path(a.baseline), work / "baseline", a.python, a.tier, names, fx=fx)
        cb, rb = run_tree(Path(a.current), work / "current", a.python, a.tier, names, fx=fx)
        bad = sorted({n for n, p in {**ra}.items() if p} | {n for n, p in rb.items() if p})
        ok = [n for n in ra if n not in bad]
        lines = compare_canon(ca, cb, ok)
        if not ok or len(ok) != len(select(a.tier, names)):     # never a vacuous pass
            lines.append(f"COMPARED {len(ok)} of {len(select(a.tier, names))} selected cases")
        for line in lines:
            print(line)
        print(f"DIFF {'IDENTICAL' if not (bad or lines) else 'DIFFERENT'}: {len(ok)} cases compared"
              + (f"; failed to run: {', '.join(bad)}" if bad else ""))
        return 1 if (bad or lines) else 0
    if a.cmd == "compare":
        names_a = sorted(p.name for p in Path(a.a).iterdir() if p.is_dir() and p.name != "ci_inputs")
        names_b = sorted(p.name for p in Path(a.b).iterdir() if p.is_dir() and p.name != "ci_inputs")
        lines = [f"ONLY_IN_A {n}" for n in sorted(set(names_a) - set(names_b))]
        lines += [f"ONLY_IN_B {n}" for n in sorted(set(names_b) - set(names_a))]
        lines += compare_canon(Path(a.a), Path(a.b), sorted(set(names_a) & set(names_b)),
                               case_table.CI_STORED_EXCLUDE if a.exclude_figures else ())
        for line in lines:
            print(line)
        print(f"COMPARE {'IDENTICAL' if not lines else 'DIFFERENT'}: {len(set(names_a) & set(names_b))} cases")
        return 1 if lines else 0
    if a.cmd == "store":
        import json
        import platform
        canon = Path(a.canon)
        names = sorted(p.name for p in canon.iterdir() if p.is_dir())
        clash = [n for n in names if (DATA / n).exists()]
        if clash:
            raise SystemExit(f"stored goldens exist for: {', '.join(clash)} (remove them first, deliberately)")
        for n in names:
            shutil.copytree(canon / n, DATA / n)
        stored = sorted(p.name for p in DATA.iterdir() if p.is_dir() and p.name != "ci_inputs")
        manifest = {"cpu_model": cpu_model(), "deps_sha256": deps_sha256(),     # deps_sha256 is checked; the file hash
                    "uv_lock_sha256": hashlib.sha256((REPO / "uv.lock").read_bytes()).hexdigest(),   # is recorded
                    "python": platform.python_version(), "note": a.note, "cases": stored}
        (DATA / "MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
        print(f"STORED {len(names)} cases -> {DATA}; MANIFEST lists {len(stored)}")
        return 0
    if a.cmd == "ci-inputs":
        dest = GOLDEN / "data" / "ci_inputs"
        if dest.exists():
            raise SystemExit(f"{dest} exists; ci_inputs are written once")
        for src, rel in case_table.CI_INPUTS:
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(a.canon) / src, dest / rel)
        print(f"CI_INPUTS {len(case_table.CI_INPUTS)} files -> {dest}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
