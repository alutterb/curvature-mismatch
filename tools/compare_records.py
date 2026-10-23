"""Golden comparator (spec 4.2 step 3): canonical form of a run's output directory, and exact comparison of two.

Canonical form, per file (relative path kept):
  .jsonl  each line parsed with raw number tokens and key order (tools/jsontext.py), values of volatile keys replaced
          by "<VOLATILE>", path prefixes in every string replaced by their token, then written back with json.dumps'
          own layout. A line json.dumps could not have written is an error: nothing is compared loosely.
  .json   the same for one document, keeping its indent (compact, 1, 2 or 4) and trailing newline.
  .txt .md .tex .log .yaml .csv   path prefixes replaced by their token.
  anything else (.npz, .png, .pdf, .parquet)   copied unchanged.
So 5 vs 5.0, float32 vs float64 digits, default=str vs default=float, NaN vs null, key order, a dropped key and an
extra row all show up as different canonical text. Path keys are never dropped; their values are tokenised.

Comparison of two canonical directories: the same relative file list; .npz by array names, dtype, shape and
np.array_equal(equal_nan=True) plus equal signs of zero; every other file byte for byte.

Usage:
  compare_records.py canon SRC DST --token PREFIX=TOKEN [--token ...] [--profile golden]
  compare_records.py --profile golden A B            (A, B canonical directories; exit 0 when identical)
"""
from __future__ import annotations

import argparse
import fnmatch
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from jsontext import Obj, document_layout, dumps, parse  # noqa: E402

VOLATILE = "<VOLATILE>"
PROFILES: Dict[str, Tuple[str, ...]] = {
    # key names (fnmatch) whose values change from run to run or name the library build, never the result
    "golden": ("timestamp", "timestamp_utc", "repo_head", "git_describe_head", "wall_s", "wallclock_s",
               "wallclock_fit_s", "wallclock_geometry_s", "wallclock_field_s", "wallclock_truth_s",
               "python", "numpy", "torch", "sklearn", "scipy", "transformers", "torch_version", "scipy_version",
               "scikit_learn_version", "python_version", "pyarrow_version", "pandas_version", "numpy_version",
               "datasets_version", "host", "host_label",
               # rr's guard row hashes the published split record, which itself carries timestamps
               "published_split_sha256"),
}
TEXT_SUFFIXES = (".txt", ".md", ".tex", ".log", ".yaml", ".csv")


class CanonError(ValueError):
    pass


def tokenise(s: str, tokens: Sequence[Tuple[str, str]]) -> str:
    for prefix, token in tokens:
        s = s.replace(prefix, token)
    return s


def _canon_node(node: Any, volatile: Sequence[str], tokens: Sequence[Tuple[str, str]]) -> Any:
    if isinstance(node, Obj):
        out = Obj()
        for k, v in node:
            if any(fnmatch.fnmatchcase(k, p) for p in volatile):
                out.append((tokenise(k, tokens), VOLATILE))
            else:
                out.append((tokenise(k, tokens), _canon_node(v, volatile, tokens)))
        return out
    if isinstance(node, list):
        return [_canon_node(v, volatile, tokens) for v in node]
    if isinstance(node, str):
        return tokenise(node, tokens)
    return node


def canon_text(text: str, suffix: str, volatile: Sequence[str], tokens: Sequence[Tuple[str, str]], name: str) -> str:
    if suffix == ".jsonl":
        out = []
        for i, line in enumerate(text.splitlines()):
            if not line.strip():
                out.append(line)
                continue
            row = parse(line)
            if dumps(row) != line:
                raise CanonError(f"{name}: line {i + 1} is not what json.dumps writes")
            out.append(dumps(_canon_node(row, volatile, tokens)))
        return "\n".join(out) + ("\n" if text.endswith("\n") else "")
    if suffix == ".json":
        try:
            value, indent, trailing = document_layout(text)
        except ValueError as e:
            raise CanonError(f"{name}: {e}") from None
        return dumps(_canon_node(value, volatile, tokens), indent) + trailing
    return tokenise(text, tokens)


def sort_tokens(tokens: Sequence[Tuple[str, str]]) -> List[Tuple[str, str]]:
    return sorted(((p, t) for p, t in tokens if p), key=lambda pt: len(pt[0]), reverse=True)


def canonicalise(src: Path, dst: Path, tokens: Sequence[Tuple[str, str]], profile: str = "golden",
                 exclude: Sequence[str] = ()) -> List[str]:
    """Write the canonical form of every file under src into dst; returns the relative paths written."""
    src, dst = Path(src), Path(dst)
    tokens = sort_tokens(tokens)
    volatile = PROFILES[profile]
    written = []
    for f in sorted(p for p in src.rglob("*") if p.is_file()):
        rel = f.relative_to(src).as_posix()
        if any(fnmatch.fnmatchcase(rel, pat) for pat in exclude):
            continue
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        if f.suffix in (".jsonl", ".json") or f.suffix in TEXT_SUFFIXES:
            out.write_text(canon_text(f.read_text(), f.suffix, volatile, tokens, rel))
        else:
            shutil.copyfile(f, out)
        written.append(rel)
    return written


def same_signs(x: np.ndarray, y: np.ndarray) -> bool:
    """For float and complex arrays that array_equal calls equal: the sign bits agree too (0.0 vs -0.0), except where
    both values are NaN (P2 final review M2). Other dtypes: True."""
    if x.dtype.kind not in "fc":
        return True
    parts = (x.real, y.real, x.imag, y.imag) if x.dtype.kind == "c" else (x, y)
    for a, b in zip(parts[::2], parts[1::2]):
        both_nan = np.isnan(a) & np.isnan(b)
        if not np.array_equal(np.signbit(a) & ~both_nan, np.signbit(b) & ~both_nan):
            return False
    return True


def compare_npz(a: Path, b: Path) -> List[str]:
    problems = []
    with np.load(a, allow_pickle=False) as A, np.load(b, allow_pickle=False) as B:
        if list(A.files) != list(B.files):
            return [f"array names {list(A.files)} != {list(B.files)}"]
        for k in A.files:
            x, y = A[k], B[k]
            if x.dtype != y.dtype or x.shape != y.shape:
                problems.append(f"{k}: {x.dtype} {x.shape} != {y.dtype} {y.shape}")
            elif not np.array_equal(x, y, equal_nan=x.dtype.kind in "fc"):
                problems.append(f"{k}: values differ")
            elif not same_signs(x, y):
                problems.append(f"{k}: signs of zero differ")
    return problems


def _first_line_diff(a: str, b: str) -> str:
    la, lb = a.splitlines(), b.splitlines()
    for i, (x, y) in enumerate(zip(la, lb)):
        if x != y:
            return f"line {i + 1}: {x[:300]!r} != {y[:300]!r}"
    return f"{len(la)} lines != {len(lb)} lines" if len(la) != len(lb) else "trailing newline differs"


def compare_dirs(a: Path, b: Path, exclude: Sequence[str] = ()) -> Dict[str, Any]:
    """{'identical': bool, 'only_a', 'only_b', 'differ': {rel: [problems]}, 'n_files'} for two canonical directories."""
    a, b = Path(a), Path(b)

    def files(d: Path) -> List[str]:
        return sorted(p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file()
                      and not any(fnmatch.fnmatchcase(p.relative_to(d).as_posix(), pat) for pat in exclude))
    fa, fb = files(a), files(b)
    only_a, only_b = sorted(set(fa) - set(fb)), sorted(set(fb) - set(fa))
    differ: Dict[str, List[str]] = {}
    for rel in sorted(set(fa) & set(fb)):
        pa, pb = a / rel, b / rel
        if rel.endswith(".npz"):
            probs = compare_npz(pa, pb)
        else:
            ba, bb = pa.read_bytes(), pb.read_bytes()
            probs = [] if ba == bb else [_first_line_diff(ba.decode(errors="replace"), bb.decode(errors="replace"))
                                         if pa.suffix in (".jsonl", ".json") + TEXT_SUFFIXES else "bytes differ"]
        if probs:
            differ[rel] = probs
    return {"identical": not (only_a or only_b or differ) and bool(fa), "only_a": only_a, "only_b": only_b,
            "differ": differ, "n_files": len(set(fa) | set(fb))}


def report_lines(res: Dict[str, Any], label: str = "") -> List[str]:
    out = [f"ONLY_IN_A {label}{p}" for p in res["only_a"]] + [f"ONLY_IN_B {label}{p}" for p in res["only_b"]]
    for rel, probs in res["differ"].items():
        out += [f"DIFF {label}{rel}: {p}" for p in probs]
    if res["n_files"] == 0:
        out.append(f"EMPTY {label}(no files)")
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "canon":
        ap = argparse.ArgumentParser(prog="compare_records.py canon")
        ap.add_argument("src"); ap.add_argument("dst")
        ap.add_argument("--token", action="append", default=[], metavar="PREFIX=TOKEN")
        ap.add_argument("--profile", default="golden", choices=sorted(PROFILES))
        a = ap.parse_args(argv[1:])
        n = canonicalise(Path(a.src), Path(a.dst), [tuple(t.split("=", 1)) for t in a.token], a.profile)
        print(f"canonical: {len(n)} files -> {a.dst}")
        return 0
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--profile", required=True, choices=sorted(PROFILES))
    ap.add_argument("a"); ap.add_argument("b")
    a = ap.parse_args(argv)
    res = compare_dirs(Path(a.a), Path(a.b))
    for line in report_lines(res):
        print(line)
    print(f"{'IDENTICAL' if res['identical'] else 'DIFFERENT'}: {res['n_files']} files")
    return 0 if res["identical"] else 1


if __name__ == "__main__":
    sys.exit(main())
