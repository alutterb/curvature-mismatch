"""Print the value behind every row of paper/LEDGER.md, from the committed records.

    uv run python paper/ledger/values.py              # every fast group
    uv run python paper/ledger/values.py intervention # one group

Each line is `<id><TAB><value>`; the ledger's value column holds the same string. Every group reads committed files
only and runs on a CPU; the fast groups take seconds, the slow ones (keys of FAST_STAND_IN, whose value
is the fast group that reads the same ids from the committed outputs) minutes.
"""
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


GROUPS = ("settings", "section2", "intervention", "figure1", "misalign", "noise_floor", "review", "bend", "qm9",
          "linear_floor", "limitations", "tables", "linear_floor_test")
FAST_STAND_IN = {"linear_floor_test": "linear_floor"}  # the stand-in's module also holds the slow computation


def values(group):
    if group in FAST_STAND_IN:
        return importlib.import_module("g_linear_floor").slow_values()
    return importlib.import_module(f"g_{group}").values()


def main(argv=None):
    names = (sys.argv[1:] if argv is None else argv) or [g for g in GROUPS if g not in FAST_STAND_IN]
    if unknown := [name for name in names if name not in GROUPS]:
        raise SystemExit(f"unknown group {unknown[0]!r}; groups: {', '.join(GROUPS)}")
    for name in names:
        for key, value in values(name):
            print(f"{key}\t{value}")


if __name__ == "__main__":
    main()
