"""Stored goldens, local tier (spec 4.2 step 5): each case runs on this tree and must equal tests/golden/data exactly.

Marker golden_local. On a machine whose CPU model or uv.lock differs from data/MANIFEST.json the cases skip with the
reason; CURVYPROBES_REQUIRE_GOLDENS=1 (set by the gate) turns that skip into a failure.
"""
import os
import sys
from pathlib import Path

import pytest

GOLDEN = Path(__file__).resolve().parent
sys.path.insert(0, str(GOLDEN))
import harness  # noqa: E402

LOCAL = [c.name for c in harness.select("local")]


@pytest.mark.golden_local
@pytest.mark.parametrize("name", LOCAL)
def test_golden_local(name, tmp_path):
    reason = harness.platform_mismatch()
    if reason:
        if os.environ.get("CURVYPROBES_REQUIRE_GOLDENS") == "1":
            pytest.fail(f"CURVYPROBES_REQUIRE_GOLDENS=1: {reason}")
        pytest.skip(f"golden_local: {reason}")
    canon, res = harness.run_tree(harness.REPO, tmp_path / "work", sys.executable, "local", [name])
    assert res[name] == []
    assert harness.compare_canon(harness.DATA, canon, [name]) == []
