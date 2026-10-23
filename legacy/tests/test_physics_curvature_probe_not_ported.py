"""Unit tests for ``pu_manifold.physics_curvature_probe`` -- the Phase 9 statistics module: the legacy-only verdicts, output-root guard and pre-registration check (spec 5.9; to legacy/tests at step 15). Split from curvature-experiment/tests/test_physics_curvature_probe.py (P3 step 14)."""
import re
import subprocess
import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # legacy/: the frozen package
from _pu_manifold_ff3bd61 import physics_curvature_probe as pcp  # noqa: E402
from _pu_manifold_ff3bd61 import linear_probe  # noqa: E402


def test_per_d_verdict_strict_boundaries(monkeypatch):
    monkeypatch.setattr(pcp, "PER_D_VERDICT_VALUES", ("FIRED", "NOT_FIRED"))
    assert pcp.per_d_verdict(rho=0.0, p_fwer=0.001, fwer_alpha=0.05) == "NOT_FIRED"
    assert pcp.per_d_verdict(rho=-0.1, p_fwer=0.05, fwer_alpha=0.05) == "NOT_FIRED"
    assert pcp.per_d_verdict(rho=-0.1, p_fwer=0.049, fwer_alpha=0.05) == "FIRED"
    with pytest.raises(ValueError):
        pcp.per_d_verdict(rho=float("nan"), p_fwer=0.01, fwer_alpha=0.05)


def test_phase_verdict_empty_map(monkeypatch):
    monkeypatch.setattr(pcp, "VERDICT_VALUES", ("EVERY_D", "SUBSET_OF_D", "DOES_NOT_REPLICATE"))
    monkeypatch.setattr(pcp, "PER_D_VERDICT_VALUES", ("FIRED", "NOT_FIRED"))
    assert pcp.phase_verdict({}) == "DOES_NOT_REPLICATE"
    assert pcp.phase_verdict({16: "FIRED", 20: "FIRED"}) == "EVERY_D"
    assert pcp.phase_verdict({16: "FIRED", 20: "NOT_FIRED"}) == "SUBSET_OF_D"
    assert pcp.phase_verdict({16: "NOT_FIRED", 20: "NOT_FIRED"}) == "DOES_NOT_REPLICATE"


def test_output_root_containment():
    root = pcp.resolve_output_root()
    good = root / "some_test_file.jsonl"
    pcp._assert_inside_output_root(good)  # must not raise

    bad = root.parent / "escaped_outside_root.jsonl"
    with pytest.raises(ValueError):
        pcp._assert_inside_output_root(bad)


def _plausible_value(name: str):
    equality_map = {
        "SEED_HANDLING_RULE": pcp._REQUIRED_SEED_HANDLING_RULE,
        "CURVATURE_FIELD_FOR_VERDICT": pcp._REQUIRED_CURVATURE_FIELD_FOR_VERDICT,
        "ALPHA_SELECTION_RULE": pcp._REQUIRED_ALPHA_SELECTION_RULE,
        "OOF_IMPLEMENTATION_RULE": pcp._REQUIRED_OOF_IMPLEMENTATION_RULE,
        "NULL_CONSTRUCTION_RULE": pcp._REQUIRED_NULL_CONSTRUCTION_RULE,
        "CURVATURE_CONVENTION": "trace",
    }
    if name in equality_map:
        return equality_map[name]
    original = getattr(pcp, name)
    if isinstance(original, dict):
        return {"placeholder_key": 1}
    if isinstance(original, tuple):
        return (1,)
    if isinstance(original, str) and original:  # already filled (SWISS_ROLL_APPLICABILITY_RULE)
        return original
    return 1


def _unset_value(name: str):
    """The UNSET representation for ``name``'s own type -- used to force the constant UNDER
    TEST into an UNSET state even when its current module default is already filled (only
    ``SWISS_ROLL_APPLICABILITY_RULE`` is filled by default in this plan; every other required
    constant already defaults to an UNSET value, but explicitly re-asserting it here makes the
    test robust to either case rather than relying on the current default)."""
    original = getattr(pcp, name)
    if isinstance(original, dict):
        return {}
    if isinstance(original, tuple):
        return ()
    if isinstance(original, str):
        return ""
    return None


@pytest.mark.parametrize("name", pcp._REQUIRED_CONSTANTS)
def test_assert_preregistered_rejects_unset_constant(name):
    with pytest.MonkeyPatch.context() as mp:
        for other in pcp._REQUIRED_CONSTANTS:
            if other == name:
                continue
            mp.setattr(pcp, other, _plausible_value(other))
        mp.setattr(pcp, name, _unset_value(name))
        with pytest.raises(RuntimeError, match=re.escape(name)):
            pcp.assert_preregistered()
