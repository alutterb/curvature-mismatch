"""Stored goldens, CI tier (spec 4.2 step 5): float64 numpy-only stages and report writers on fixed records, compared
exactly everywhere, CI included (single-threaded, OpenBLAS Haswell kernels, NumPy X86_V3 dispatch). Figures are
compared only on the machine the goldens were made on; elsewhere they are left to the differential job."""
import sys
from pathlib import Path

import pytest

GOLDEN = Path(__file__).resolve().parent
sys.path.insert(0, str(GOLDEN))
import cases as ct  # noqa: E402
import harness  # noqa: E402

CI = [c.name for c in harness.select("ci")]


@pytest.mark.parametrize("name", CI)
def test_golden_ci(name, tmp_path):
    canon, res = harness.run_tree(harness.REPO, tmp_path / "work", sys.executable, "ci", [name])
    assert res[name] == []
    exclude = ct.CI_STORED_EXCLUDE if harness.platform_mismatch() else ()
    assert harness.compare_canon(harness.DATA, canon, [name], exclude) == []


def test_stored_goldens_cover_exactly_the_case_table():
    stored = sorted(p.name for p in harness.DATA.iterdir() if p.is_dir() and p.name != "ci_inputs")
    assert stored == sorted(c.name for c in ct.CASES)
