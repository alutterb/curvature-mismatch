"""The golden case table (spec 4.2 step 2): the cases of every group module in GROUP_MODULES, in that order.

The model (Step, Case, S) and the shared argv pieces are in case_model.py; each cases_<group>.py defines CASES (and
cases_ci.py also CI_INPUTS, the local outputs copied once into data/ci_inputs).
"""
from __future__ import annotations

import importlib
from typing import Dict, Tuple

from case_model import CI_ENV, CI_STORED_EXCLUDE, Case, S, Step  # noqa: F401  (re-exported)

GROUP_MODULES: Tuple[str, ...] = ("cases_smoke", "cases_chain", "cases_errors", "cases_drivers",
                                  "cases_ci")

_MODULES = [importlib.import_module(m) for m in GROUP_MODULES]
CASES: Tuple[Case, ...] = tuple(c for m in _MODULES for c in m.CASES)
CI_INPUTS: Tuple[Tuple[str, str], ...] = tuple(x for m in _MODULES for x in getattr(m, "CI_INPUTS", ()))


def by_name() -> Dict[str, Case]:
    return {c.name: c for c in CASES}
