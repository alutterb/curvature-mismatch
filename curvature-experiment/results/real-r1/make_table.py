"""TABLE.md of stage R1 (real labels by band of decoder bending), from records/: the run, the gate, every
pre-registered statement with its value and result, and for each label the capture by view next to its linear twin's.
No value typed by hand.

    python curvature-experiment/results/real-r1/make_table.py [records directory] [output file]
"""

import json
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PENALTY_NAMES = {"fixed": "fixed penalty", "tuned": "tuned penalty", "ols": "near least squares"}


def f(x, digits=3):
    return f"{x:.{digits}f}"


def stat(s, i):
    """A value with its block-bootstrap interval, at view i."""
    return f"{f(s['value'][i])} [{f(s['lo'][i])}, {f(s['hi'][i])}]"


def scalar(s):
    return f"{f(s['value'])} [{f(s['lo'])}, {f(s['hi'])}]"


def value(v):
    flat = np.ravel(np.asarray(v, dtype=float))
    return ", ".join(f"{x:.3g}" if abs(x) < 0.01 else f(x) for x in flat)


def table(header, rows):
    return (
        ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows] + [""]
    )


def run_section(env, done):
    source = (
        f"stored geometry, sha256 `{env['geometry_sha256'][:8]}…{env['geometry_sha256'][-8:]}`"
        if "geometry_sha256" in env
        else f"decoder {env['decoder']}, sha256 `{env['decoder_sha256'][:8]}…{env['decoder_sha256'][-8:]}`"
    )
    prereg = env["preregistration_sha256"]
    return table(
        ["encoder", "anchors", "code commit", "geometry", "spectra check: median, 95th percentile", "pre-registration sha256", "threads", "wall"],
        [[f"`{env['encoder']}` (d = {env['d']})", f"{env['n_anchors']} ({env['positions']})", f"`{str(env['repo_head'])[:7]}`", source,
          f"{env['gate_median']:.2g}, {env['gate_p95']:.2g}", f"`{prereg[:8]}…{prereg[-8:]}`" if prereg else "none",
          str(env["threads"]), f"{done['wall_s'] / 60:.1f} min" if done else "not finished"]],
    )  # fmt: skip


def marks_section(marks):
    return table(
        ["id", "statement", "value", "result"],
        [[m["id"], m["statement"], value(m["value"]), f"**{m['result']}**"] for m in marks],
    )


def gate_section(gate):
    views = gate["views"]
    head = [v for v in ("all", "strong", "weak") if v in views]
    out = [
        f"{gate['n_directions']} linear functions of the embedding, {gate['n_draws']} noisy copies each, noise set so that "
        f"the out-of-fold R² at the tuned penalty ({gate['alpha_tuned']:.3g}) is {gate['noise_target_r2']:.4f}. Capture "
        "pooled over anchors, with its interval.",
        "",
    ]
    rows = []
    for pen, entry in gate["penalties"].items():
        for key, cell in entry.items():
            kind, _, group = key.rpartition("_")
            rows.append([PENALTY_NAMES[pen], kind.replace("_", "-"), group] + [stat(cell["capture"], views.index(v)) for v in head])
    out += table(["probe", "targets", "directions"] + head, rows)
    out += ["Pooled over the directions, by band of decoder strength (ranks of the patterns):", ""]
    bands = [v for v in views if v not in ("all", "strong", "weak")]
    rows = [
        [PENALTY_NAMES[pen], kind.replace("_", "-")] + [f(entry[f"{kind}_pooled"]["capture"]["value"][views.index(b)]) for b in bands]
        for pen, entry in gate["penalties"].items()
        for kind in ("noise_free", "noisy")
    ]
    return out + table(["probe", "targets"] + bands, rows)


def energies(arrays, label, views, counts):
    """Curvature energy per pattern by view, over the anchors that entered: the label's (HH), the probe's (KK) and what
    the probe does not have (HH - 2N + KK, the cross-fit energy of label minus probe), each divided by the number of
    patterns in the view; for the label (target 0) and its twin pooled over draws (targets 2 on), at each penalty."""
    HH, N, KK = (np.nan_to_num(arrays[f"{label}_{k}"].astype(np.float64)) for k in ("HH", "N", "KK"))
    out = {}
    for who, targets in (("label", [0]), ("twin", list(range(2, HH.shape[1])))):
        hh = HH[:, targets].sum((0, 1)) / len(targets)
        for a in range(N.shape[0]):
            n, kk = N[a][:, targets].sum((0, 1)) / len(targets), KK[a][:, targets].sum((0, 1)) / len(targets)
            out[(who, a)] = {"label": hh / counts, "probe": kk / counts, "unread": (hh - 2 * n + kk) / counts}
    return out


def label_section(row, arrays, views, counts):
    name = row["label"]
    sd = row["twin_noise_sd_over_label_sd"]
    out = [
        f"### {name}",
        "",
        f"{row['n_finite']} finite rows; {row['n_anchors_entered']} anchors entered. Out-of-fold R²: {f(row['oof_r2_fixed'], 4)} at "
        f"the fixed penalty, {f(row['oof_r2_tuned'], 4)} at the tuned penalty (committed {f(row['oof_r2_committed'], 4)}; fold "
        f"penalties {', '.join(f'{a:.3g}' for a in row['fold_alphas'])}). Largest difference from the paper's code path: "
        f"{max(row['probe_gap_vs_paper_path']):.1e} label sd. The linear part's in-sample R² is {f(row['linear_part_r2'], 4)}; the "
        f"twins' noise sd is {f(min(sd))} to {f(max(sd))} of the label's sd, and their out-of-fold R² at the tuned penalty is "
        f"{f(min(row['twin_oof_r2_tuned']), 4)} to {f(max(row['twin_oof_r2_tuned']), 4)}.",
        "",
    ]
    energy = energies(arrays, name, views, counts) if arrays is not None else None
    for a, (pen, entry) in enumerate(row["penalties"].items()):
        null = np.array(entry["twin_draw_minus_others"])
        rows = [
            [v, stat(entry["label"]["capture"], i), stat(entry["twin"]["capture"], i), stat(entry["label_minus_twin"], i),
             f"{null[:, i].min():+.3f} to {null[:, i].max():+.3f}", f(entry["linear_part"]["capture"]["value"][i]),
             f"{f(entry['label']['alignment'][i])} / {f(entry['label']['size'][i])}",
             f"{f(entry['twin']['alignment'][i])} / {f(entry['twin']['size'][i])}",
             f"{f(entry['label']['denominator_lo'][i], 2)} / {f(entry['twin']['denominator_lo'][i], 2)}"]
            for i, v in enumerate(views)
        ]  # fmt: skip
        out += [f"**{PENALTY_NAMES[pen].capitalize()}.** Capture by view:", ""]
        out += table(
            ["patterns", "label", "twin, draws pooled", "label − twin", "one twin draw − the others, range", "noise-free linear part",
             "label: alignment / size", "twin: alignment / size", "denominator, lower bound / value: label / twin"],
            rows,
        )  # fmt: skip
        draw_t = null[:, views.index("strong")] - null[:, views.index("weak")]
        out += [
            f"Strong band minus weak band: label {scalar(entry['label_strong_minus_weak'])}, twin "
            f"{scalar(entry['twin_strong_minus_weak'])}, label − twin (the contrast T) {scalar(entry['contrast_of_difference'])}; "
            f"T for one twin draw against the others, range {draw_t.min():+.3f} to {draw_t.max():+.3f}.",
            "",
        ]
        if energy is not None:
            e_label, e_twin = energy[("label", a)], energy[("twin", a)]
            unit = e_label["label"][-1]  # the label's energy per pattern over all patterns
            rows = [
                [v, f(e_label["label"][i] / unit, 2), f(e_label["probe"][i] / unit, 2), f(e_label["unread"][i] / unit, 2),
                 f(e_twin["label"][i] / unit, 2), f(e_twin["unread"][i] / unit, 2)]
                for i, v in enumerate(views)
            ]  # fmt: skip
            out += [
                "Curvature energy per pattern, in units of the label's energy per pattern over all patterns. "
                "\"Not in the probe\" is the cross-fit energy of label minus probe, HH − 2N + KK:",
                "",
            ]
            out += table(["patterns", "label", "its probe", "not in the probe", "twin", "twin, not in its probe"], rows)
    return out


def build(records):
    paths = sorted(records.glob("real_r1_*.jsonl"))
    if not paths:
        raise SystemExit(f"no real_r1_*.jsonl under {records}")
    out = ["# Stage R1, real labels by band of decoder bending: table", "", "Written by `make_table.py` from `records/`. Terms and "
           "the statements' exact wording: `PREREGISTRATION.md`. Intervals are 2.5 to 97.5 percentiles of the block bootstrap over anchors.", ""]  # fmt: skip
    for path in paths:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        env = next(r for r in rows if r.get("row") == "environment")
        done = next((r for r in rows if r.get("row") == "done"), None)
        gate = next((r for r in rows if r.get("row") == "gate"), None)
        labels = [r for r in rows if r.get("row") == "label"]
        marks = [r for r in rows if r.get("row") == "mark"]
        npz = path.with_suffix(".npz")
        arrays = np.load(npz) if npz.exists() else None
        views = env["views"]
        c = env["constants"]
        ranges = [*c["bands"], c["strong"], c["weak"]]
        counts = np.array([hi - lo for lo, hi in ranges] + [max(hi for _, hi in ranges)], dtype=float)
        out += [f"## `{path.name}`", ""] + run_section(env, done)
        out += ["### Pre-registered statements", ""] + marks_section(marks)
        if gate is not None:
            out += ["### The gate", ""] + gate_section(gate)
        for row in labels:
            out += label_section(row, arrays, views, counts)
    return "\n".join(out).rstrip() + "\n"


def main(argv):
    records = Path(argv[1]) if len(argv) > 1 else HERE / "records"
    target = Path(argv[2]) if len(argv) > 2 else HERE / "TABLE.md"
    target.write_text(build(records))
    print(f"wrote {target}")


if __name__ == "__main__":
    main(sys.argv)
