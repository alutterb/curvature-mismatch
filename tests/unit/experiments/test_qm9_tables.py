"""The QM9 comparison code (results/qm9-local-probes/compare.py, make_table.py, owner_test.py), run on ViT-B's
committed records copied under the QM9 stem: ViT-B against itself must reproduce ViT-B's own numbers, and every Q
statement must read as the pre-registration says ViT-B's values would."""

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "curvature-experiment" / "results"
QM9_DIR = RESULTS / "qm9-local-probes"


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


sys.path.insert(0, str(QM9_DIR))
compare = _module("compare", QM9_DIR / "compare.py")
make_table = _module("qm9_make_table", QM9_DIR / "make_table.py")
owner_test = _module("qm9_owner_test", QM9_DIR / "owner_test.py")


@pytest.fixture(scope="module")
def stand_in(tmp_path_factory):
    """ViT-B's label records under the QM9 stem."""
    out = tmp_path_factory.mktemp("records")
    for src, stage in ((RESULTS / "local-probes" / "records", "local_probes"), (RESULTS / "real-r1" / "records", "real_r1")):
        for ext in (".jsonl", ".npz"):
            shutil.copy(src / f"{stage}_vit_base_d16{ext}", out / f"{stage}_{compare.QM9_STEM}{ext}")
    return out


def test_vitb_summary_holds_the_committed_numbers():
    vitb = compare.load_vitb()
    assert list(vitb) == ["mag_r", "photo_z", "smooth_fraction", "stellar_mass"]
    curved = [s["curved_share"] for s in vitb.values()]
    assert max(curved) == pytest.approx(compare.CURVED_MAX, abs=5e-4)
    assert np.median([s["unread"] for s in vitb.values()]) == pytest.approx(compare.UNREAD_MEDIAN, abs=5e-5)
    assert max(s["ceiling_gain"] for s in vitb.values()) == pytest.approx(compare.CEILING_MAX, abs=5e-5)
    assert max(s["bend_gain"] for s in vitb.values()) == pytest.approx(compare.BEND_MAX, abs=5e-5)
    assert max(s["r1_capture"] for s in vitb.values()) == pytest.approx(compare.CAPTURE_MAX, abs=5e-3)
    r2 = [s["oof_r2"] for s in vitb.values()]
    # the pre-registration states these two to two decimals (ViT-B's 0.640 and 0.675)
    assert (min(r2), max(r2)) == (pytest.approx(compare.R2_MIN, abs=5e-3), pytest.approx(compare.R2_MAX, abs=6e-3))


def test_vitb_read_as_qm9_fails_the_comparisons_it_is_the_reference_of():
    marks = {m["id"]: m["result"] for m in compare.q_marks(compare.load_vitb())}
    # ViT-B is not above its own maxima; its unread curvature is above its own median for two labels of four; its ceiling
    # gains are below 0.03; its sheet refit's curved gain is about the ceiling's; it has no QM9 labels for Q8
    assert marks == {"Q1": "failed", "Q2": "failed", "Q3": "failed", "Q4": "held", "Q5": "failed", "Q6": "failed",
                     "Q7": "failed", "Q8": "failed"}  # fmt: skip


def test_q_statements_follow_their_thresholds():
    base = {k: 0.0 for k, _, _ in compare.SIDE_BY_SIDE}
    big = dict(base, curved_share=0.12, unread=0.02, ceiling_gain=0.01, ceiling_curved=0.01, sheet_curved=0.002,
               bend_gain=0.02, r1_capture=0.7)  # fmt: skip
    qm9 = {"gap": dict(big, oof_r2=0.9), "mu": dict(big, oof_r2=0.5), "alpha": dict(big, oof_r2=0.85), "cv": dict(base, oof_r2=0.9)}
    assert all(m["result"] == "held" for m in compare.q_marks(qm9))
    qm9["alpha"] = dict(base, oof_r2=0.85)  # two of four labels above: "most" fails
    marks = {m["id"]: m["result"] for m in compare.q_marks(qm9)}
    assert marks["Q1"] == marks["Q5"] == "failed" and marks["Q8"] == "held"
    qm9["gap"] = dict(big, oof_r2=0.9, ceiling_gain=0.031)
    assert {m["id"]: m["result"] for m in compare.q_marks(qm9)}["Q4"] == "failed"


def test_the_table_is_written_from_the_records(stand_in, tmp_path):
    text = make_table.build(stand_in)
    assert "## QM9 against ViT-B" in text and "| Q8 |" in text and "## The local probes" in text
    assert "real_r1_molformer_xl_d16.jsonl" in text and "### mag_r" in text
    row = next(line for line in text.splitlines() if line.startswith("| curved share of held-out variance |"))
    assert row.count("|") == 7  # quantity, four labels, ViT-B's range


def test_the_owner_test_runs_on_the_qm9_stem(stand_in):
    out = owner_test.main(stand_in, n_permutations=19)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert out.name == "local_probes_owner_test_molformer_xl_d16.jsonl"
    assert [m["id"] for m in rows if m.get("stage") == "owner_test"][:4] == ["H1:mag_r", "H2:mag_r", "H3:mag_r", "H4:mag_r"]
