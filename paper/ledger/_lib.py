"""Helpers shared by the ledger's value groups: paths, record readers and the value format the ledger records."""
import importlib.util
import json
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
REPO = PAPER.parent
CE = REPO / "curvature-experiment" / "results"
sys.path[:0] = [p for p in (str(PAPER / "generate"), str(PAPER)) if p not in sys.path]

import alpha_star_table_gen  # noqa: E402, F401
import common  # noqa: E402, F401
import paper_numbers  # noqa: E402, F401
from common import ALPHA_STAR, ENCODERS, LABELS, RECORDS  # noqa: E402, F401
from common import rows as jsonl  # noqa: E402


ENCS = tuple(stem for _, stem in ENCODERS)


def load_json(path):
    return json.loads(Path(path).read_text())


def of_kind(path, kind):
    """The rows of a record whose `row` is kind."""
    return [r for r in jsonl(path) if r.get("row") == kind]


def env(path):
    """The environment row of a record."""
    return of_kind(path, "environment")[0]


def num(v):
    """Six decimals, so that rounding it to the paper's precision is exact."""
    return f"{float(v):.6f}"


def rng(values):
    values = [v for v in values if v == v]  # without NaNs
    return f"{num(min(values))} to {num(max(values))}"


def load_module(path, name):
    """Import a stage script (make_table.py, compare.py, ...) by path, with its directory put on sys.path first."""
    if str(Path(path).parent) not in sys.path:
        sys.path.insert(0, str(Path(path).parent))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

