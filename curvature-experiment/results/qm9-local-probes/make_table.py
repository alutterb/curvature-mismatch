"""TABLE.md of stage R1 and the local probes on QM9 (MoLFormer-XL, d = 16), from records/: QM9 against ViT-B label by
label, the pre-registered statements Q1 to Q8, then every table of the two ViT-B stages, written by their own table
code on the QM9 records. No value typed by hand.

    python curvature-experiment/results/qm9-local-probes/make_table.py [records directory] [output file]
"""

import importlib.util
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare  # noqa: E402  (this directory's module, beside this script)


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


R1_TABLE = _module("r1_table", compare.RESULTS / "real-r1" / "make_table.py")
LP_TABLE = _module("lp_table", compare.RESULTS / "local-probes" / "make_table.py")
f, table, value = LP_TABLE.f, LP_TABLE.table, LP_TABLE.value


def side_by_side(qm9, vitb):
    """One row per quantity: the four QM9 labels, then ViT-B's range over its four labels."""
    names = list(qm9)
    rows = []
    for key, title, digits in compare.SIDE_BY_SIDE:
        v = [vitb[n][key] for n in vitb]
        rows.append([title, *(f(qm9[n][key], digits) for n in names), f"{f(min(v), digits)} to {f(max(v), digits)}"])
    return table(["quantity, tuned penalty", *names, "ViT-B, four labels"], rows)


def local_probes_section(records: Path):
    stem = f"local_probes_{compare.QM9_STEM}"
    rows = LP_TABLE.rows_of(records / f"{stem}.jsonl")
    if not rows:
        return []
    env, done = rows[0], next((r for r in rows if r["row"] == "done"), None)
    out = ["## The local probes", ""] + LP_TABLE.run_section(env, done)
    gate = next((r for r in rows if r["row"] == "gate"), None)
    if gate:
        out += ["### The gate, rerun in the label run", ""]
        out += LP_TABLE.marks_section([m for m in rows if m.get("stage") in ("gate", "data_side")]) + LP_TABLE.gate_section(gate)
    for row in (r for r in rows if r["row"] == "label"):
        name = row["label"]
        out += [f"### {name}", "", f"{row['n_finite']} finite rows; α\\* {row['alpha_star']:.4g}; out-of-fold R² at the tuned "
                f"penalty {f(row['oof_r2_tuned'], 4)} (alpha-select record {f(row['oof_r2_committed'], 4)}).", ""]  # fmt: skip
        for pen in ("tuned", "fixed"):
            for tgt in ("label", "linear_part"):
                out += [f"**{tgt.replace('_', ' ')}, {pen} penalty.**", ""] + LP_TABLE.arms_table(row["targets"][tgt][pen], -1)
        diff = row["label_minus_twin"]
        out += ["**Gain over level, label minus its eight twins pooled, tuned penalty.**", ""] + table(
            ["refit", "twins pooled", "label minus twins", "one draw against the others"],
            [[r, f(d["twin"], 4), LP_TABLE.ci(d, 4), f"{f(d['twin_range'][0], 4)} to {f(d['twin_range'][1], 4)}"] for r, d in diff.items()],
        )  # fmt: skip
        out += LP_TABLE.marks_section([m for m in rows if m.get("stage") == "labels" and m["id"].endswith(f":{name}")])
    owner = LP_TABLE.rows_of(records / f"local_probes_owner_test_{compare.QM9_STEM}.jsonl")
    if owner:
        out += ["### The owner's test", "", "Partial Spearman on ranks under the paper's controls; p by Freedman–Lane "
                f"({owner[0]['n_permutations']} permutations); the twins' range is the null.", ""]  # fmt: skip
        for row in (r for r in owner if r.get("row") == "label"):
            out += [f"**{row['label']}**", ""] + table(
                ["association", "anchors", "raw ρ", "partial ρ", "p", "interval", "twins' range"],
                [[k, str(a["n"]), f(a["raw"]), f(a["partial"]), f(a["p"], 4), f"[{f(a['interval'][0])}, {f(a['interval'][1])}]",
                  f"{f(a['twin_range'][0])} to {f(a['twin_range'][1])}"] for k, a in row["associations"].items()],
            )  # fmt: skip
        out += LP_TABLE.marks_section([m for m in owner if m.get("stage") == "owner_test"])
    return out


def build(records: Path) -> str:
    out = ["# Stage R1 and the local probes on QM9 (MoLFormer-XL, d = 16): table", "",
           "Written by `make_table.py` from `records/`. Terms and the statements' exact wording: `PREREGISTRATION.md` and the "
           "ViT-B stages' pre-registrations it points to. Intervals: 2.5 to 97.5 percentiles of the 32-block bootstrap over "
           "anchors. Gains, R² and curvature in variance units are in units of the held-out label variance.", ""]  # fmt: skip
    if (records / f"local_probes_{compare.QM9_STEM}.jsonl").exists():
        qm9, vitb = compare.load(records, compare.QM9_STEM), compare.load_vitb()
        out += ["## QM9 against ViT-B", ""] + side_by_side(qm9, vitb)
        out += ["### Pre-registered statements Q1 to Q8", ""] + LP_TABLE.marks_section(compare.q_marks(qm9))
    out += R1_TABLE.build(records).splitlines()[3:]  # stage R1's sections, one per record, headed by the record's name
    out += local_probes_section(records)
    return "\n".join(out).rstrip() + "\n"


def main(argv):
    records = Path(argv[1]) if len(argv) > 1 else HERE / "records"
    target = Path(argv[2]) if len(argv) > 2 else HERE / "TABLE.md"
    target.write_text(build(records))
    print(f"wrote {target}")


if __name__ == "__main__":
    main(sys.argv)
