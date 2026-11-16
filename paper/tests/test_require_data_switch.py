"""CURVYPROBES_REQUIRE_DATA=1 turns a data-gated skip into a failure (root conftest.py)."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TARGET = "paper/tests/test_generators.py"


def _run(tmp_path, require):
    env = dict(os.environ, EFFDIM_CACHE_DIR=str(tmp_path / "no-cache"))
    env.pop("CURVYPROBES_REQUIRE_DATA", None)
    if require:
        env["CURVYPROBES_REQUIRE_DATA"] = "1"
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", TARGET],
                          cwd=ROOT, env=env, capture_output=True, text=True)


def test_data_skip_is_a_skip_without_the_switch(tmp_path):
    r = _run(tmp_path, require=False)
    # both generator tests read the paper's records (the floor table's split-cosine row too), so both skip
    assert r.returncode == 0 and "2 skipped" in r.stdout, r.stdout


def test_data_skip_is_a_failure_with_the_switch(tmp_path):
    r = _run(tmp_path, require=True)
    assert r.returncode == 1 and "CURVYPROBES_REQUIRE_DATA=1" in r.stdout, r.stdout
