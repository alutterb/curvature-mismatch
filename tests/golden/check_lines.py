"""Coverage check of the golden run (spec 4.2 done criteria): the executed lines recorded by
`harness.py run --trace DIR` must include every executable line of
  09_physics_probe_facing_split_run.py 335-361, 09_physics_normal_scaling_run.py 156-205,
  11_review_robustness_run.py 406-449, and the whole of 09_physics_normal_scaling_thin_run.py.
"Executable" means a line that carries bytecode (co_lines of the module and every nested code object).

Usage: python check_lines.py --trace DIR --tree T      (prints LINES_OK, or every missing line; exit 1 if any)
"""
import argparse
import json
import sys
from pathlib import Path

RANGES = {"09_physics_probe_facing_split_run.py": (335, 361), "09_physics_normal_scaling_run.py": (156, 205),
          "11_review_robustness_run.py": (406, 449), "09_physics_normal_scaling_thin_run.py": None}


def executable_lines(path: Path) -> set:
    lines, stack = set(), [compile(path.read_text(), str(path), "exec")]
    while stack:
        code = stack.pop()
        lines.update(ln for _, _, ln in code.co_lines() if ln is not None and ln > 0)   # 0: the module's own RESUME
        stack.extend(c for c in code.co_consts if hasattr(c, "co_lines"))
    return lines


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True); ap.add_argument("--tree", required=True)
    a = ap.parse_args()
    runners = Path(a.tree).resolve() / "curvature-experiment" / "runners"
    hit: dict = {}
    for f in sorted(Path(a.trace).glob("lines-*.json")):
        for path, lines in json.loads(f.read_text()).items():
            hit.setdefault(Path(path).resolve(), set()).update(lines)
    bad = 0
    for name, rng in RANGES.items():
        path = runners / name
        want = executable_lines(path)
        if rng is not None:
            want = {ln for ln in want if rng[0] <= ln <= rng[1]}
        missing = sorted(want - hit.get(path.resolve(), set()))
        print(f"{name} {'all' if rng is None else f'{rng[0]}-{rng[1]}'}: {len(want) - len(missing)}/{len(want)} executed"
              + (f"; missing {missing}" if missing else ""))
        bad += bool(missing)
    print("LINES_OK" if not bad else "LINES_MISSING")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
