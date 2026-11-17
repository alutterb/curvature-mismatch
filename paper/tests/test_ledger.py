"""paper/LEDGER.md ties every number in main.tex and in Figure 1's text to a command; these tests hold it to the paper
and the records (paper/ledger/check.py). The slow groups are checked from their committed outputs; run
`python paper/ledger/check.py --slow` to recompute them."""
import copy
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ledger"))
import check  # noqa: E402
import scan  # noqa: E402


@pytest.fixture(scope="module")
def ledger():
    return check.load()


def _row(items, printed):
    return next(it for it in items if it["printed"] == printed)


def test_every_number_in_the_paper_has_a_row_or_an_exclusion(ledger):
    assert check.coverage(*ledger) == []


def test_every_row_matches_the_paper_text(ledger):
    assert check.text(ledger[0]) == []


def test_table_rows_match_the_blocks_in_main_tex(ledger):
    assert check.tables(ledger[0]) == []


def test_every_value_is_what_its_command_prints_now(ledger):
    assert list(check.drift(ledger[0])) == []


def test_flagged_rows_are_listed_and_the_size_line_is_current(ledger):
    assert check.listing(ledger[0]) == []


def test_a_flagged_row_missing_from_disagreements_is_reported(ledger, tmp_path):
    text = check.LEDGER.read_text()
    row = next(it for it in ledger[0] if it["kind"] == "flagged")
    (tmp_path / "LEDGER.md").write_text(text.replace(f"| {row['id']} | `", "| x | `", 1))
    assert f"{row['id']}: flagged but not under Disagreements" in check.listing(ledger[0], tmp_path / "LEDGER.md")


def test_a_figure_legend_number_without_a_row_is_reported(ledger):
    items, excl = ledger
    row = _row(items, "own, frame rotated: 3–9%")
    problems = check.coverage([it for it in items if it is not row], excl)
    assert problems == [f"{scan.FIGURE}:{row['lines'][0]} '3'", f"{scan.FIGURE}:{row['lines'][0]} '9'"]


def test_ids_are_unique(ledger):
    ids = [it["id"] for it in ledger[0]]
    assert len(ids) == len(set(ids))


def test_a_number_without_a_row_is_reported(ledger):
    items, excl = ledger
    row = _row(items, "0.0059 to 0.0095 on ViT-B")
    problems = check.coverage([it for it in items if it is not row], excl)
    assert problems == [f"main.tex:{row['lines'][0]} '0.0059'", f"main.tex:{row['lines'][0]} '0.0095'"]


def test_a_number_added_to_the_paper_is_reported(ledger, tmp_path, monkeypatch):
    shutil.copy(scan.LATEX / "main.tex", tmp_path / "main.tex")
    shutil.copytree(scan.LATEX / "figures", tmp_path / "figures")
    text = (tmp_path / "main.tex").read_text().replace("Held-out local", "In 17 runs held-out local", 1)
    (tmp_path / "main.tex").write_text(text)
    monkeypatch.setattr(scan, "LATEX", tmp_path)
    scan.text_lines.cache_clear()
    try:
        assert [p for p in check.coverage(*ledger) if "'17'" in p]
    finally:
        scan.text_lines.cache_clear()


def test_a_value_that_no_longer_rounds_to_the_text_is_reported(ledger):
    row = copy.deepcopy(_row(ledger[0], "79--99\\%"))
    row["value"] = "0.781016 to 0.994141"
    assert check.text([row]) == [f"{row['id']} ({row['where']}): printed 79 but the value gives 78.1016"]


def test_a_value_its_command_no_longer_prints_is_reported(ledger):
    row = copy.deepcopy(_row(ledger[0], "79--99\\%"))
    row["value"] = "0.781016 to 0.994141"
    assert [p.split(":")[0] for p in check.drift([row])] == [row["id"]]


def test_a_table_digest_that_differs_from_main_tex_is_reported(ledger):
    row = copy.deepcopy(next(it for it in ledger[0] if it["kind"] == "table"))
    row["value"] = "sha256 0000000000000000 of the regenerated block"
    assert len(check.tables([row])) == 1


@pytest.mark.parametrize("printed, value, ok", [
    (r"79--99\%", "0.791016 to 0.994141", True),
    (r"79--98\%", "0.791016 to 0.994141", False),
    (r"$-0.17$ to $-0.28$", "-0.277938 to -0.168839", True),
    ("0.51", "0.514958", True),
    ("0.52", "0.514958", False),
    ("0.96", "0.962621 to 0.964877", True),
    (r"$-0.000$ to $+0.001$", "-0.000014 to 0.000593", True),
    ("is higher by 0.19, 0.11 and 0.18", "0.186203, 0.105921, 0.177676", True),
    ("is higher by 0.18, 0.11 and 0.19", "0.186203, 0.105921, 0.177676", False),  # labels swapped
    (r"$+0.066$ at $\alpha=100$ (interval $-0.001$ to $+0.122$)", "+0.065600 [-0.001400, +0.121600]", True),
    (r"$+0.122$ at $\alpha=100$ (interval $-0.001$ to $+0.066$)", "+0.065600 [-0.001400, +0.121600]", False),
])
def test_rounding_rule(printed, value, ok):
    assert (check.rounding(printed, value) == []) is ok


@pytest.mark.parametrize("printed, value, ok", [
    ("five pretrained encoders", "5: vit_base, dinov3_vitb16, clip_base, convnext_base, vit_large", True),
    ("three pretrained encoders", "5: vit_base, dinov3_vitb16, clip_base, convnext_base, vit_large", False),
    ("(seed 0)", "decoder fit seed [0]", True),
    ("(seed 1)", "decoder fit seed [0]; decoder_d16_seed1.pt", False),  # a digit inside a name is not a value
])
def test_setting_rule(printed, value, ok):
    assert (check.setting(printed, value) == []) is ok
