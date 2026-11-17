"""Helpers shared by the ledger's value groups: paths, record readers and the value format the ledger records."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
REPO = PAPER.parent
CE = REPO / "curvature-experiment" / "results"
for p in (PAPER / "generate", PAPER):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from common import ALPHA_STAR, ENCODERS, LABELS, RECORDS  # noqa: E402,F401  (re-exported to the groups)
from common import rows as jsonl  # noqa: E402,F401

ENCS = tuple(stem for _, stem in ENCODERS)


def num(v):
    """A value as the ledger records it: six decimals, so that rounding it to the paper's precision is exact."""
    return f"{float(v):.6f}"


def rng(values):
    vals = [float(v) for v in values if v == v]
    return f"{num(min(vals))} to {num(max(vals))}"


def load_json(path):
    return json.loads(Path(path).read_text())


def load_module(path, name):
    """Import a stage script (make_table.py, compare.py, ...) by path."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    if str(Path(path).parent) not in sys.path:
        sys.path.insert(0, str(Path(path).parent))
    spec.loader.exec_module(mod)
    return mod
