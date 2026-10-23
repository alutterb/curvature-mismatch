"""Repository-wide pytest hook: CURVYPROBES_REQUIRE_DATA=1 turns every skip into a failure.

Data-gated tests skip when the record store is absent (CI). On the workstation the store is present, so a
skip there means a broken link or a wrong EFFDIM_CACHE_DIR, not missing data. The two CUDA-gated tests
(skip reason "checks the no-GPU refusal") stay skips.
"""
import os

import pytest

CUDA_GATED_REASON = "checks the no-GPU refusal"


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    rep = yield
    if (os.environ.get("CURVYPROBES_REQUIRE_DATA") == "1" and rep.skipped and not hasattr(rep, "wasxfail")
            and CUDA_GATED_REASON not in str(rep.longrepr)):
        rep.outcome = "failed"
        rep.longrepr = f"CURVYPROBES_REQUIRE_DATA=1 turns this skip into a failure: {rep.longrepr}"
    return rep
