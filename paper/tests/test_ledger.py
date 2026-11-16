"""paper/LEDGER.md ties every number in main.tex and response.tex to a command; these tests hold it to the paper and
the records (paper/ledger/check.py). The slow groups are checked from their committed outputs; run
`python paper/ledger/check.py --slow` to recompute them."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ledger"))
import check  # noqa: E402


@pytest.fixture(scope="module")
def ledger():
    return check.load()


def test_every_number_in_the_paper_has_a_row_or_an_exclusion(ledger):
    assert check.coverage(*ledger) == []


def test_every_row_matches_the_paper_text(ledger):
    assert check.text(ledger[0]) == []


def test_table_rows_match_the_blocks_in_main_tex(ledger):
    assert check.tables(ledger[0]) == []


def test_every_value_is_what_its_command_prints_now(ledger):
    assert list(check.drift(ledger[0])) == []


def test_ids_are_unique(ledger):
    ids = [it["id"] for it in ledger[0]]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("printed, value, ok", [
    (r"79--99\%", "0.791016 to 0.994141", True),
    (r"79--98\%", "0.791016 to 0.994141", False),
    (r"$-0.17$ to $-0.28$", "-0.277938 to -0.168839", True),
    ("0.51", "0.514958", True),
    ("0.52", "0.514958", False),
    ("0.96", "0.962621 to 0.964877", True),
    (r"$-0.000$ to $+0.001$", "-0.000014 to 0.000593", True),
])
def test_rounding_rule(printed, value, ok):
    assert (check.rounding(printed, value) == []) is ok
