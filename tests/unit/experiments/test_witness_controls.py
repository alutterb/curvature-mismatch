"""experiments/witness_controls.py and witness_nulls.py: the amended controls stage of the affine witness experiment
(spec docs/superpowers/specs/2026-10-20-affine-witness-design.md, Amendment 1, A3) on the synthetic cloud of
test_affine_witness.py: it runs and records the protocol, its outputs ignore confirmation label values, the pilot writes
only pilot.json, a v1 controls.json must be renamed first, freeze refuses the amended controls until A4, and only f_Q's
test-A flags stop."""

import json
import shutil
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pytest
from test_affine_witness import CFG, synthetic_inputs

from curvyprobes.experiments import affine_witness as aw
from curvyprobes.experiments import witness_controls as wc
from curvyprobes.experiments import witness_nulls as wn
from curvyprobes.experiments import witness_signflip as sf


SMALL = wn.Counts(n_null_a=20, n_null_b=4, n_null_b_pz=3, n_pos=10, n_power_b=3, R=79)
PREP = ("prepare.json", "split.npz", "instrument.npz", "decoder_state.pt")


@pytest.fixture(scope="module")
def prepared(tmp_path_factory) -> Tuple[Path, Dict[str, object]]:
    inp = synthetic_inputs()
    out = tmp_path_factory.mktemp("prep")
    aw.prepare(np.asarray(inp["X"]), inp["labels"], CFG, out, {"test": True})
    return out, inp


def fresh(prepared, tmp_path: Path, name: str) -> Path:
    src, _ = prepared
    dst = tmp_path / name
    dst.mkdir()
    for f in PREP:
        shutil.copy(src / f, dst / f)
    return dst


def shifted(prepared, out: Path, shift: float) -> Dict[str, np.ndarray]:
    """The real labels with every confirmation value moved by ``shift`` (unmasked)."""
    _, inp = prepared
    conf = np.load(out / "split.npz")["conf"]
    labels = {k: np.array(v, copy=True) for k, v in inp["labels"].items()}
    for v in labels.values():
        v[conf] += shift
    return labels


def masked(prepared, out: Path) -> Dict[str, np.ndarray]:
    return aw.masked_labels(shifted(prepared, out, 0.0), np.load(out / "split.npz")["conf"])


@pytest.fixture(scope="module")
def ran(prepared, tmp_path_factory) -> Tuple[Path, Dict[str, object]]:
    out = fresh(prepared, tmp_path_factory.mktemp("run"), "a")
    rec = wc.controls_stage(np.asarray(prepared[1]["X"]), masked(prepared, out), CFG, out, counts=SMALL)
    return out, rec


def test_amended_controls_run_and_record(ran):
    out, rec = ran
    assert 1 / (1 + SMALL.R) <= sf.LEVEL
    js = json.loads((out / "controls.json").read_text())
    assert js["protocol"] == "amendment1" and js["controls_ok"] is True
    for lab in ("mag_r", "photo_z"):
        assert all(v["ok"] for v in js["identities"][lab].values())
        assert "f_Q = f_Q^U + f_Q^V" in js["identities"][lab]
        assert js["control_a"][lab]["fQ"]["ok"]
        assert set(js["rehearsal"][lab]) == {"fQ", "fU", "fQU", "fQV", "fL", "faff"}
    z = np.load(out / "scores_pre.npz")
    for k in ("fQ_conf", "fQU_conf", "fQV_conf", "fL_conf", "faff_conf", "misfit_var", "beta_ls"):
        assert np.isfinite(z[f"mag_r.{k}"]).all(), k
    assert set(js["control_b"]["test_a"]["fQ"]) == {c[0] for c in wn.CONDITIONS.values()}
    assert set(js["control_b"]["test_b"]) == {wn.CONDITIONS[c][0] for c in wn.TEST_B_CONDITIONS}
    assert [lv["floor_target"] for lv in js["control_c"]["levels"]] == list(SMALL.pos_levels)
    assert [r["floor_target"] for r in js["control_c"]["test_b_power"]] == list(SMALL.power_b_levels)
    for name, v in js["control_b"]["test_b"].items():
        n = SMALL.n_null_b_pz if name.startswith("photo_z") else SMALL.n_null_b
        assert len(v["p_values"]) == n and all(1 / 80 <= p <= 1 for p in v["p_values"]), name
    assert js["test_b"] == ("removed" if js["control_b"]["flag_b"] else "primary")


def test_amended_controls_ignore_confirmation_values(prepared, ran, tmp_path, monkeypatch):
    out1, _ = ran
    out2 = fresh(prepared, tmp_path, "b")
    monkeypatch.setattr(wc.A1Config, "counts", lambda self: SMALL)
    aw.stage("controls", np.asarray(prepared[1]["X"]), shifted(prepared, out2, 5.0), CFG, out2, {"test": True})
    assert aw.file_digest(out1 / "scores_pre.npz") == aw.file_digest(out2 / "scores_pre.npz")
    assert aw.json_digest(out1 / "controls.json") == aw.json_digest(out2 / "controls.json")


def test_pilot_writes_only_pilot_json(prepared, tmp_path):
    out = fresh(prepared, tmp_path, "p")
    cn = wc.A1Config(pilot=2).counts()
    assert (cn.n_null_a, cn.n_null_b, cn.n_null_b_pz, cn.n_pos, cn.n_power_b, cn.R) == (2, 2, 2, 2, 2, 500)
    wc.controls_stage(np.asarray(prepared[1]["X"]), masked(prepared, out), CFG, out, wc.A1Config(pilot=2))
    p = json.loads((out / "pilot.json").read_text())
    assert not (out / "controls.json").exists() and not (out / "scores_pre.npz").exists()
    assert set(p["projected_h"]) == {"500", "300"} and p["projected_h"]["500"] >= p["projected_h"]["300"] > 0
    assert any(k.startswith("control_b.test_b.") for k in p["timing"])


def test_controls_refuses_unrenamed_v1(prepared, tmp_path):
    out = fresh(prepared, tmp_path, "v1")
    (out / "controls.json").write_text(json.dumps({"controls_ok": True}))
    with pytest.raises(SystemExit, match="v1"):
        wc.controls_stage(np.asarray(prepared[1]["X"]), masked(prepared, out), CFG, out, counts=SMALL)


def test_n_null_b_only_500_or_300():
    assert wc.A1Config(n_null_b=300).counts().n_null_b == 300
    with pytest.raises(SystemExit):
        wc.A1Config(n_null_b=100).counts()


def test_freeze_refuses_amended_controls(ran):
    out, _ = ran
    with pytest.raises(SystemExit, match="amendment1"):
        aw.freeze_stage(out, CFG)


def test_fq_flag_stops_and_fu_flag_reports(prepared, tmp_path, monkeypatch):
    def fake_b(flag_q: bool, flag_u: bool):
        return lambda *a, **k: {"flag_a_fQ": flag_q, "flag_a_fU": flag_u, "flag_b": False, "test_a": {}, "test_b": {}}

    X = np.asarray(prepared[1]["X"])
    out = fresh(prepared, tmp_path, "fu")
    monkeypatch.setattr(wn, "control_b", fake_b(False, True))
    assert wc.controls_stage(X, masked(prepared, out), CFG, out, counts=SMALL)["controls_ok"] is True
    out = fresh(prepared, tmp_path, "fq")
    monkeypatch.setattr(wn, "control_b", fake_b(True, False))
    with pytest.raises(SystemExit, match="f_Q"):
        wc.controls_stage(X, masked(prepared, out), CFG, out, counts=SMALL)
    assert json.loads((out / "controls.json").read_text())["controls_ok"] is False
