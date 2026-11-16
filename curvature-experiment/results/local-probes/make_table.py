"""TABLE.md of the local-probe stage, from records/: the run, the gate, stage K's planted labels, every pre-registered
statement with its value and result, and for each label the new probes against the optimal one and against the
label's linear twins, and the owner's test. No value typed by hand.

    python curvature-experiment/results/local-probes/make_table.py [records directory] [output file]
"""

import json
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ARMS = ("optimal", "level", "bend", "sheet", "quad")
REFITS = ("bend", "sheet", "quad")
ARM_NAMES = {"optimal": "optimal", "level": "optimal + level", "bend": "bend refit", "sheet": "sheet refit", "quad": "ceiling"}


def f(x, digits=3):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{digits}f}"


def ci(s, digits=3):
    return f"{f(s['value'], digits)} [{f(s['lo'], digits)}, {f(s['hi'], digits)}]"


def value(v):
    flat = np.ravel(np.asarray(v, dtype=float))
    return ", ".join(f"{x:.3g}" if abs(x) < 0.01 else f(x) for x in flat)


def table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows] + [""]


def rows_of(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def marks_section(marks):
    return table(["id", "statement", "value", "result"], [[m["id"], m["statement"], value(m["value"]), m["result"]] for m in marks])


def run_section(env, done):
    prereg = env.get("preregistration_sha256")
    source = (
        f"stored geometry `{env['geometry_sha256'][:8]}…`" if "geometry_sha256" in env else f"decoder `{env['decoder_sha256'][:8]}…`"
    )
    return table(
        ["stage", "anchors", "code commit", "geometry", "spectra check: median, 95th pct", "pre-registration sha256", "wall"],
        [[env["stage"], f"{env['n_anchors']} ({env['positions']})", f"`{str(env['repo_head'])[:7]}`", source,
          f"{env['gate_median']:.2g}, {env['gate_p95']:.2g}", f"`{prereg[:8]}…{prereg[-8:]}`" if prereg else "none",
          f"{done['wall_s'] / 60:.1f} min" if done else "not finished"]],
    )  # fmt: skip


def arms_table(stats, view):
    """Local R^2, capture (view ``view``), unread share, gain parts and predicted gain of every arm, one target group."""
    rows = []
    for arm in ARMS:
        r = [ARM_NAMES[arm], ci(stats["local_r2"][arm]), ci(stats["capture"][arm][view]),
             f(stats["alignment"][arm][view]), f(stats["size"][arm][view]), ci(stats["unread_share"][arm])]  # fmt: skip
        if arm in REFITS:
            g = stats["gain"][arm]
            r += [ci(g["total"], 4), f(g["straight"]["value"], 4), f(g["curved"]["value"], 4), f(g["off_chart"]["value"], 4),
                  f(stats["predicted_gain"][arm]["value"], 4), f(stats["no_correction_share"][arm], 2)]  # fmt: skip
        else:
            r += [""] * 6
        rows.append(r)
    return table(
        ["arm", "local R²", "capture, all patterns", "alignment", "size", "unread share", "gain over level",
         "straight", "curved", "off-chart", "predicted gain", "no-correction share"], rows)  # fmt: skip


def gate_section(gate):
    out = ["Shares of each normal coordinate n_k·(x − x0) on the patch, medians over anchors and the band's patterns. "
           "In sample on all rows; held out: fitted on one half, scored on the other (stage R1's halves, both ways).", ""]  # fmt: skip
    out += table(
        ["band", "decoder height", "any chart quadratic", "slope on the decoder height", "held out: decoder height",
         "held out: chart quadratic, least squares", "held out: chart quadratic, ridge"],
        [[b, f(v["decoder_height"]), f(v["chart_quadratic"]), f(v["slope"]), f(v.get("decoder_height_heldout")),
          f(v.get("chart_quadratic_heldout")), f(v.get("chart_quadratic_ridge_heldout"))]
         for b, v in gate["normal_coordinate_shares"].items()],
    )  # fmt: skip
    all_view = -1  # the views end with all patterns (stage R1's order)
    for pen in ("tuned", "fixed"):
        for name, stats in gate["groups"][pen].items():
            out += [f"**Gate targets: {name.replace('_', ' ')}, {pen} penalty.**", ""] + arms_table(stats, all_view)
    return out


def main(records: Path, target: Path) -> None:
    lines = ["# Local probes on the real labels: every statistic of the run", "",
             f"Written by `make_table.py` from `{records.name}/`. Intervals: 2.5 to 97.5 percentiles of the 32-block "
             "bootstrap over anchors. Gains, R² and predicted gains are in units of the held-out label variance.", ""]  # fmt: skip
    for stem, title in (("local_probes_vit_base_d16", "The run"), ("local_probes_vit_base_d16_planted", "Stage K's planted labels (label-free)")):
        rows = rows_of(records / f"{stem}.jsonl")
        if not rows:
            continue
        env, done = rows[0], next((r for r in rows if r["row"] == "done"), None)
        lines += [f"## {title}", ""] + run_section(env, done)
        gate = next((r for r in rows if r["row"] == "gate"), None)
        if gate and stem == "local_probes_vit_base_d16":
            lines += ["### The gate", ""] + marks_section([m for m in rows if m.get("stage") in ("gate", "data_side")])
            lines += gate_section(gate)
        planted = next((r for r in rows if r["row"] == "planted"), None)
        if planted:
            for name, by_pen in planted["targets"].items():
                lines += [f"**{name}, tuned penalty.**", ""] + arms_table(by_pen["tuned"], -1)
        for row in (r for r in rows if r["row"] == "label"):
            name = row["label"]
            T = row["targets"]["label"]["tuned"]
            curved = T["label_curved_share"]["value"]
            lines += [f"### {name}", "",
                      f"{row['n_finite']} finite rows; out-of-fold R² at the tuned penalty {f(row['oof_r2_tuned'], 4)} (committed {f(row['oof_r2_committed'], 4)}). "
                      f"The label's curved part is {f(curved, 4)} of the held-out variance; level leaves "
                      f"{f(curved * T['unread_share']['level']['value'], 4)} of the held-out variance unread at the tuned penalty "
                      "(the curved part times level's unread share; biased low, README, \"Limitations\").", ""]  # fmt: skip
            for pen in ("tuned", "fixed"):
                for tgt in ("label", "linear_part"):
                    lines += [f"**{tgt.replace('_', ' ')}, {pen} penalty.**", ""] + arms_table(row["targets"][tgt][pen], -1)
            diff = row["label_minus_twin"]
            lines += ["**Gain over level, label minus its eight twins pooled, tuned penalty.**", ""] + table(
                ["refit", "twins pooled", "label minus twins", "one draw against the others"],
                [[r, f(d["twin"], 4), ci(d, 4), f"{f(d['twin_range'][0], 4)} to {f(d['twin_range'][1], 4)}"] for r, d in diff.items()],
            )
            wall = row.get("wall")
            if wall:
                bands = row["views"][: len(wall["reach"])]
                lines += [f"**The wall: the bend refit's reach by band, tuned penalty** (Spearman with the height share over "
                          f"the bands read: {f(wall['rho'])}).", ""] + table(
                    ["band", "height share", "sheet refit's added capture", "reach", "read"],
                    [[b, f(h), ci(a), ci(r), "yes" if k else "no"]
                     for b, h, a, r, k in zip(bands, wall["height_share"], wall["sheet_added_capture"], wall["reach"], wall["band_read"])],
                )  # fmt: skip
            lines += marks_section([m for m in rows if m.get("stage") == "labels" and m["id"].endswith(f":{name}")])
    owner = rows_of(records / "local_probes_owner_test_vit_base_d16.jsonl")
    if owner:
        lines += ["## The owner's test", "", "Partial Spearman on ranks under the paper's controls; p by Freedman–Lane "
                  f"({owner[0]['n_permutations']} permutations); the twins' range is the null.", ""]  # fmt: skip
        for row in (r for r in owner if r.get("row") == "label"):
            lines += [f"**{row['label']}**", ""] + table(
                ["association", "anchors", "raw ρ", "partial ρ", "p", "interval", "twins' range"],
                [[k, str(a["n"]), f(a["raw"]), f(a["partial"]), f(a["p"], 4), f"[{f(a['interval'][0])}, {f(a['interval'][1])}]",
                  f"{f(a['twin_range'][0])} to {f(a['twin_range'][1])}"] for k, a in row["associations"].items()],
            )  # fmt: skip
        lines += marks_section([m for m in owner if m.get("stage") == "owner_test"])
    target.write_text("\n".join(lines).rstrip() + "\n")


if __name__ == "__main__":
    records = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "records"
    main(records, Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "TABLE.md")
