"""TABLE.md of the geometry controls, from records/: per probe a summary over the 20 encoder-label cells, the three
readings of README.md evaluated per label, and every cell. No value typed by hand.

    python curvature-experiment/results/geom-control/make_table.py
"""

import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ENCODERS = [("ViT-B", "vit_base"), ("DINOv3", "dinov3_vitb16"), ("CLIP-B", "clip_base"),
            ("ConvNeXt-B", "convnext_base"), ("ViT-L", "vit_large")]  # fmt: skip
PROBES = [("alpha = 100", "alpha100"), ("alpha*", "alphastar")]
LABELS = ["mag_r", "photo_z", "smooth_fraction", "stellar_mass"]
PAIRED = ["shuffle", "rot_normal", "rot_tangent", "oof:S_model"]


def stem(probe, enc):
    return HERE / "records" / f"09_physics_normal_scaling_controls_{probe}_{enc}_d16"


def load(probe):
    """{(encoder, label): control row} and {encoder: per-anchor arrays} for one probe."""
    rows, arrays = {}, {}
    for name, enc in ENCODERS:
        arrays[name] = np.load(f"{stem(probe, enc)}.npz")
        for r in (json.loads(line) for line in open(f"{stem(probe, enc)}.jsonl")):
            if r["row"] == "control":
                rows[(name, r["label"])] = r
    return rows, arrays


def rng(xs, fmt="%.2f"):
    return f"{fmt % min(xs)} to {fmt % max(xs)}"


def geometry_specific(s):
    """Reading 1 for one cell: the real geometry's gain beats the row's at a majority of thinned anchors, p < 0.05."""
    return s["thin_real_beats"] > 0.5 and s["thin_p_real_beats"] < 0.05


def summary(rows, variants):
    out = ["| row | help | hurt | median dR2(+1) | median dR2(-1) | median t* | thinned help | thinned sign test p (max) | S_model beats row (thinned) | cells with p < 0.05 |",
           "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for v in variants:
        ss = [r["variants"][v] for r in rows.values()]
        beats = [s for s in ss if "thin_real_beats" in s]
        out.append(
            f"| `{v}` | {rng([s['help'] for s in ss])} | {rng([s['hurt'] for s in ss])} | "
            f"{rng([s['dR2_pos_p50'] for s in ss], '%+.3f')} | {rng([s['dR2_neg_p50'] for s in ss], '%+.3f')} | "
            f"{rng([s['t_star_p50'] for s in ss])} | {rng([s['thin_help'] for s in ss])} | "
            f"{max(s['thin_p_help'] for s in ss):.1e} | "
            + (f"{rng([s['thin_real_beats'] for s in beats])} | {sum(geometry_specific(s) for s in beats)} of {len(beats)} |"
               if beats else "-- | -- |")  # fmt: skip
        )
    return out


def readings(rows):
    out = ["| label | 1: S_model beats shuffle | 1: beats rot_tangent | 1: beats rot_normal | 2: placebo help within 0.05 | 2 label-free: placebo S_model help minus placebo shuffle help | 3: out-of-fold help within 0.05 |",
           "|---|---|---|---|---|---|---|"]  # fmt: skip
    for lab in LABELS:
        cells = [rows[(name, lab)]["variants"] for name, _ in ENCODERS]
        n1 = {v: sum(geometry_specific(c[v]) for c in cells) for v in ("shuffle", "rot_tangent", "rot_normal")}
        n2 = sum(abs(c["placebo:S_model"]["help"] - c["S_model"]["help"]) <= 0.05 for c in cells)
        gap = [c["placebo:S_model"]["help"] - c["placebo:shuffle"]["help"] for c in cells]
        n3 = sum(abs(c["oof:S_model"]["help"] - c["S_model"]["help"]) <= 0.05 for c in cells)
        out.append(f"| {lab} | {n1['shuffle']} of 5 | {n1['rot_tangent']} of 5 | {n1['rot_normal']} of 5 | {n2} of 5 | "
                   f"{rng(gap, '%+.2f')} | {n3} of 5 |")  # fmt: skip
    return out


def shares(rows, arrays):
    """Per cell, medians over anchors. Cross terms <e0, q_c> relative to the real row's: the label-free part (the
    placebo's <X w_S, q_c>), the shuffled and the tangent-rotated form. Then the cosine on the neighbours between the
    fitted normal readout X w_S and each quadratic: decoder fidelity, with no label in it beyond w."""
    out = ["| encoder | label | label-free <X w_S, q> / real <e0, q> | shuffle / real | rot_tangent / real | cos(X w_S, q) real | shuffle | rot_tangent | rot_normal |",
           "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for (name, lab) in rows:
        z = arrays[name]
        med = lambda v: np.nanmedian(z[f"{lab}:ctl:{v}:eq"])  # noqa: E731
        cos = lambda v: np.nanmedian(z[f"{lab}:ctl:placebo:{v}:eq"] / np.sqrt(z[f"{lab}:ctl:placebo:{v}:qq"] * z[f"{lab}:ctl:S:qq"]))  # noqa: E731
        out.append(f"| {name} | {lab} | {med('placebo:S_model') / med('S_model'):.2f} | {med('shuffle') / med('S_model'):.2f} | "
                   f"{med('rot_tangent') / med('S_model'):.2f} | {cos('S_model'):.2f} | {cos('shuffle'):.2f} | "
                   f"{cos('rot_tangent'):.2f} | {cos('rot_normal'):.2f} |")  # fmt: skip
    return out


def cells(rows, variants):
    out = ["| encoder | label | row | help | hurt | dR2(+1) | dR2(-1) | t* | thin n | thin help | p | thin hurt | p | S_model beats | p |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for (name, lab), r in rows.items():
        for v in variants:
            s = r["variants"][v]
            beats = f"{s['thin_real_beats']:.2f} | {s['thin_p_real_beats']:.1e}" if "thin_real_beats" in s else "-- | --"
            out.append(
                f"| {name} | {lab} | `{v}` | {s['help']:.2f} | {s['hurt']:.2f} | {s['dR2_pos_p50']:+.4f} | "
                f"{s['dR2_neg_p50']:+.4f} | {s['t_star_p50']:.2f} | {s['thin_n']} | {s['thin_help']:.2f} | "
                f"{s['thin_p_help']:.1e} | {s['thin_hurt']:.2f} | {s['thin_p_hurt']:.1e} | {beats} |"
            )
    return out


def main():
    lines = ["# Geometry controls for the normal-scaling intervention: tables",
             "", "Written by `make_table.py` from `records/`; see `README.md` for the rows and the readings.", ""]  # fmt: skip
    detail = []
    for title, probe in PROBES:
        rows, arrays = load(probe)
        variants = list(next(iter(rows.values()))["variants"])
        lines += [f"## {title}: ranges over the 20 encoder-label cells", ""] + summary(rows, variants) + [""]
        lines += [f"## {title}: readings, encoders of five that meet each rule", ""] + readings(rows) + [""]
        lines += [f"## {title}: cross terms relative to the real row, and decoder fidelity", ""] + shares(rows, arrays) + [""]
        detail += [f"## {title}: every cell", ""] + cells(rows, variants) + [""]
    (HERE / "TABLE.md").write_text("\n".join(lines + detail))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
