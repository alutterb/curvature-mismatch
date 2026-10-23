"""tools/jsontext.py: JSON with raw number tokens and key order."""
import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import jsontext as jt  # noqa: E402

ROW = {"a": 5, "b": 5.0, "c": 0.1, "d": float("nan"), "e": None, "f": [1, 2.5e-07, {"g": "path/x"}], "h": {}, "i": [],
       "j": "café", "k": float("inf"), "l": True}


@pytest.mark.parametrize("indent", [None, 1, 2, 4])
def test_dumps_reproduces_json_dumps(indent):
    text = json.dumps(ROW, indent=indent)
    assert jt.dumps(jt.parse(text), indent) == text


def test_numbers_keep_their_token():
    v = dict(jt.parse('{"a": 5, "b": 5.0, "c": 0.10000000000000001, "d": NaN}'))
    assert [n.text for n in v.values()] == ["5", "5.0", "0.10000000000000001", "NaN"]
    assert jt.Num("5") != jt.Num("5.0") and jt.Num("NaN") == jt.Num("NaN")


def test_key_order_is_kept():
    assert [k for k, _ in jt.parse('{"z": 1, "a": 2}')] == ["z", "a"]


def test_document_layout_finds_indent_and_trailing_newline():
    for indent in (None, 1, 2, 4):
        for trailing in ("\n", ""):
            text = json.dumps(ROW, indent=indent) + trailing
            value, got_indent, got_trailing = jt.document_layout(text)
            assert (got_indent, got_trailing) == (indent, trailing)
            assert jt.dumps(value, indent) + trailing == text


def test_document_layout_refuses_other_writers():
    with pytest.raises(ValueError, match="not reproducible"):
        jt.document_layout(json.dumps(ROW, separators=(",", ":")) + "\n")
    with pytest.raises(ValueError, match="not reproducible"):
        jt.document_layout(json.dumps(ROW, indent=3))


def test_rows_from_text_flags_lines_json_dumps_did_not_write():
    good = json.dumps(ROW)
    rows, bad = jt.rows_from_text(good + "\n" + json.dumps(ROW, separators=(",", ":")) + "\n", "x.jsonl", document=False)
    assert len(rows) == 2 and bad == ["x.jsonl: line 2 not reproducible as json.dumps"]
    assert math.isnan(float(dict(rows[0])["d"].text))
