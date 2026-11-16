"""additive_gen.py prints the additive test's numbers from the committed summaries: the values the draft's Appendix C
paragraph cites, and a changed summary changes them (nothing is typed by hand)."""
import importlib.util
import json
import shutil
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("additive_gen", PAPER / "generate" / "additive_gen.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)

PRINTED = {  # as the cp-curv-additive report (sections 1, 5, 8) and the draft's "Adding in place of replacing" print them
    "alpha100_per_anchor_gain": "+0.009 to +0.023",
    "alpha100_share_of_tuning_gain": "4 to 13%",
    "alpha100_twin_per_anchor_gain": "+0.005 to +0.024",
    "vitb_alpha100_per_anchor_real_minus_twin": "+0.003 to +0.008",
    "alphastar_shared_gain": "at most +0.0003",
    "vitb_alphastar_shared_floor_share": "at most 0.84% of the floor",
    "alphastar_twin_shared_gain": "at most +0.00003",
    "alphastar_per_anchor_gain": "+0.0002 to +0.0025",
    "alphastar_per_anchor_gamma_negative": "26 to 52%",
    "alphastar_lin_S_over_curv": "2 to 16 times",
    "alpha100_shared_labels_above_twin": "0 of 20 cells above the twin, 7 below",
}


def test_the_committed_summaries_give_the_printed_numbers():
    nums = gen.numbers(gen.load())
    assert {k: v[0] for k, v in nums.items()} == PRINTED


def test_a_changed_summary_changes_the_number(tmp_path):
    for p in gen.SUMMARIES.glob("*_nested.json"):
        shutil.copy(p, tmp_path / p.name)
    path = tmp_path / "vit_base_nested.json"
    s = json.loads(path.read_text())
    s["mag_r"]["alpha100"]["models"]["curv"]["per_anchor"]["gain_mean"] = 0.05
    path.write_text(json.dumps(s))
    assert gen.numbers(gen.load(tmp_path))["alpha100_per_anchor_gain"][0] == "+0.009 to +0.050"
