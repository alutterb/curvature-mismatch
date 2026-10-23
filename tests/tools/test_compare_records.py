"""tools/compare_records.py, the golden comparator (spec 4.2 steps 3 and 9)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import compare_records as crd  # noqa: E402

ENV = {"experiment": "x", "row": "environment", "timestamp": "2026-10-06T00:00:00+00:00", "repo_head": "abc",
       "threads": 8, "record_path": "/tmp/run7/case/out.jsonl", "numpy": "2.5.1"}
RES = {"experiment": "x", "row": "result", "d": 16, "partial": 0.1, "p": float("nan"), "n_finite": 512}
TOKENS = [("/tmp/run7/case", "<CASE>"), ("/tmp/run7", "<WORK>")]


def _write_run(root: Path, lines, name="rec.jsonl"):
    root.mkdir(parents=True, exist_ok=True)
    (root / name).write_text("".join(line + "\n" for line in lines))
    return root


def _canon_and_compare(tmp_path, lines_a, lines_b, tokens_b=TOKENS):
    a = _write_run(tmp_path / "raw_a", lines_a)
    b = _write_run(tmp_path / "raw_b", lines_b)
    crd.canonicalise(a, tmp_path / "ca", TOKENS)
    crd.canonicalise(b, tmp_path / "cb", tokens_b)
    return crd.compare_dirs(tmp_path / "ca", tmp_path / "cb")


def _base():
    return [json.dumps(ENV), json.dumps(RES)]


def test_identical_runs_compare_identical(tmp_path):
    assert _canon_and_compare(tmp_path, _base(), _base())["identical"]


def test_volatile_values_and_temp_prefixes_do_not_count(tmp_path):
    other = dict(ENV, timestamp="2027-01-01T00:00:00+00:00", repo_head="def", record_path="/tmp/run9/case/out.jsonl")
    res = _canon_and_compare(tmp_path, _base(), [json.dumps(other), json.dumps(RES)],
                             tokens_b=[("/tmp/run9/case", "<CASE>"), ("/tmp/run9", "<WORK>")])
    assert res["identical"]
    text = (tmp_path / "cb" / "rec.jsonl").read_text()
    assert '"timestamp": "<VOLATILE>"' in text and '"record_path": "<CASE>/out.jsonl"' in text


def test_path_keys_are_compared_not_dropped(tmp_path):
    other = dict(ENV, record_path="/tmp/run7/case/other.jsonl")
    res = _canon_and_compare(tmp_path, _base(), [json.dumps(other), json.dumps(RES)])
    assert not res["identical"] and "rec.jsonl" in res["differ"]


@pytest.mark.parametrize("label,mutate", [
    ("int written as float", lambda s: s.replace('"n_finite": 512', '"n_finite": 512.0')),
    ("float32 digits", lambda s: s.replace('"partial": 0.1', '"partial": 0.10000000149011612')),
    ("default=str stringification", lambda s: s.replace('"partial": 0.1', '"partial": "0.1"')),
    ("NaN written as null", lambda s: s.replace("NaN", "null")),
    ("key order", lambda s: s.replace('"experiment": "x", "row": "result"', '"row": "result", "experiment": "x"')),
    ("dropped key", lambda s: s.replace(', "n_finite": 512', "")),
])
def test_each_kind_of_difference_is_detected(tmp_path, label, mutate):
    lines = _base()
    res = _canon_and_compare(tmp_path, lines, [lines[0], mutate(lines[1])])
    assert not res["identical"], label
    assert res["differ"]["rec.jsonl"][0].startswith("line 2:"), label


def test_an_extra_row_is_detected(tmp_path):
    res = _canon_and_compare(tmp_path, _base(), _base() + [json.dumps(RES)])
    assert not res["identical"] and res["differ"]["rec.jsonl"] == ["2 lines != 3 lines"]


def test_a_missing_or_extra_file_is_detected(tmp_path):
    a = _write_run(tmp_path / "a", _base())
    b = _write_run(_write_run(tmp_path / "b", _base()), _base(), name="more.jsonl")
    res = crd.compare_dirs(a, b)
    assert res["only_b"] == ["more.jsonl"] and not res["identical"]


def test_empty_directories_are_never_identical(tmp_path):
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    assert not crd.compare_dirs(tmp_path / "a", tmp_path / "b")["identical"]


def test_a_line_json_dumps_did_not_write_is_an_error(tmp_path):
    raw = _write_run(tmp_path / "raw", [json.dumps(ENV, separators=(",", ":"))])
    with pytest.raises(crd.CanonError, match="line 1"):
        crd.canonicalise(raw, tmp_path / "c", TOKENS)


def test_json_documents_keep_their_layout(tmp_path):
    raw = tmp_path / "raw"; raw.mkdir()
    (raw / "doc.json").write_text(json.dumps({"wall_s": 1.5, "k90": [45.0], "out": "/tmp/run7/case/x"}, indent=1) + "\n")
    crd.canonicalise(raw, tmp_path / "c", TOKENS)
    assert (tmp_path / "c" / "doc.json").read_text() == json.dumps(
        {"wall_s": "<VOLATILE>", "k90": [45.0], "out": "<CASE>/x"}, indent=1) + "\n"


def test_text_files_are_tokenised_and_binaries_copied(tmp_path):
    raw = tmp_path / "raw"; raw.mkdir()
    (raw / "REPORT.md").write_text("read /tmp/run7/case/rec.jsonl\n")
    (raw / "fig.png").write_bytes(b"\x89PNG/tmp/run7/case")
    crd.canonicalise(raw, tmp_path / "c", TOKENS)
    assert (tmp_path / "c" / "REPORT.md").read_text() == "read <CASE>/rec.jsonl\n"
    assert (tmp_path / "c" / "fig.png").read_bytes() == b"\x89PNG/tmp/run7/case"


def test_npz_compares_names_dtype_shape_and_values_with_nan(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(); b.mkdir()
    x = np.array([1.0, np.nan, 3.0])
    np.savez(a / "arr.npz", x=x, i=np.arange(3))
    np.savez(b / "arr.npz", x=x.copy(), i=np.arange(3))
    assert crd.compare_dirs(a, b)["identical"]
    np.savez(b / "arr.npz", x=x.astype(np.float32), i=np.arange(3))
    assert crd.compare_dirs(a, b)["differ"]["arr.npz"] == ["x: float64 (3,) != float32 (3,)"]
    np.savez(b / "arr.npz", x=np.array([1.0, np.nan, 3.5]), i=np.arange(3))
    assert crd.compare_dirs(a, b)["differ"]["arr.npz"] == ["x: values differ"]
    np.savez(b / "arr.npz", y=x, i=np.arange(3))
    assert crd.compare_dirs(a, b)["differ"]["arr.npz"][0].startswith("array names")


def test_npz_sees_the_sign_of_zero_but_not_of_nan(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(); b.mkdir()
    np.savez(a / "arr.npz", x=np.array([0.0, 1.0, np.nan]), c=np.array([0.0 + 0.0j]))
    np.savez(b / "arr.npz", x=np.array([0.0, 1.0, -np.nan]), c=np.array([0.0 + 0.0j]))
    assert crd.compare_dirs(a, b)["identical"]
    np.savez(b / "arr.npz", x=np.array([-0.0, 1.0, np.nan]), c=np.array([0.0 + 0.0j]))
    assert crd.compare_dirs(a, b)["differ"]["arr.npz"] == ["x: signs of zero differ"]
    np.savez(b / "arr.npz", x=np.array([0.0, 1.0, np.nan]), c=np.array([complex(0.0, -0.0)]))
    assert crd.compare_dirs(a, b)["differ"]["arr.npz"] == ["c: signs of zero differ"]


def test_cli_compare_exit_codes(tmp_path, capsys):
    a = _write_run(tmp_path / "a", _base())
    b = _write_run(tmp_path / "b", _base())
    assert crd.main(["--profile", "golden", str(a), str(b)]) == 0
    assert "IDENTICAL: 1 files" in capsys.readouterr().out
    (b / "rec.jsonl").write_text(_base()[0] + "\n")
    assert crd.main(["--profile", "golden", str(a), str(b)]) == 1


def test_cli_canon(tmp_path):
    raw = _write_run(tmp_path / "raw", _base())
    assert crd.main(["canon", str(raw), str(tmp_path / "c"), "--token", "/tmp/run7/case=<CASE>"]) == 0
    assert '"record_path": "<CASE>/out.jsonl"' in (tmp_path / "c" / "rec.jsonl").read_text()
