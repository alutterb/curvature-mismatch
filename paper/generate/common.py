"""Shared record loading and LaTeX cells for the appendix generators. No values typed by hand.

Every table puts the pre-registered probe (alpha = 100, paper/records/) next to the tuned probe (alpha*,
probes/alpha_star.py, curvature-experiment/results/alpha-star/records/). A cell whose record does not exist
yet prints PEND.
"""
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from records import ALPHA_STAR, PAPER, RECORDS  # noqa: E402,F401

LABELS = ["mag_r", "photo_z", "smooth_fraction", "stellar_mass"]
LAB_TEX = {lab: lab.replace("_", r"\_") for lab in LABELS}
LAB_WORD = {"mag_r": "magnitude", "photo_z": "redshift", "smooth_fraction": "smooth fraction", "stellar_mass": "stellar mass"}
ENCODERS = [("ViT-B", "vit_base"), ("DINOv3", "dinov3_vitb16"), ("CLIP-B", "clip_base"),
            ("ConvNeXt-B", "convnext_base"), ("ViT-L", "vit_large")]
PEND = "--"
A100, ASTAR = "100", r"$\alpha^{*}$"
PAIR_NOTE = r"Each column pair gives the probe at the pre-registered $\alpha=100$, then at the tuned $\alpha^{*}$."
WORDS = {0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}


def word(n):
    if n not in WORDS:
        raise ValueError(f"appendix_gen: the prose cannot spell the count {n!r} (WORDS covers {sorted(WORDS)})")
    return WORDS[n]


def claim(ok, what):
    if not ok:
        raise RuntimeError(f"appendix_gen: the records no longer support the prose claim: {what}")


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()] if os.path.exists(path) else []


def cell(v):
    """A partial as LaTeX; ^{*} marks p > 0.05 (not significant); PEND when missing or NaN."""
    if v is None or v.get("partial") is None or v["partial"] != v["partial"]:
        return PEND
    return f"${v['partial']:+.2f}" + ("^{*}" if v["p"] > 0.05 else "") + "$"


def sig(v):
    return not math.isnan(v["p"]) and v["p"] <= 0.05


def split_path(stem, star=False):
    if star:
        return ALPHA_STAR / f"09_physics_probe_facing_split_alpha_star_{stem}.jsonl"
    return RECORDS / ("09_physics_probe_facing_split.jsonl" if stem == "vit_base" else f"09_physics_probe_facing_split_{stem}.jsonl")


def xfit_star_path(stem):
    """The cross-fitted alpha* record; ViT-B's file carries no encoder suffix."""
    return ALPHA_STAR / ("09_physics_probe_facing_split_alpha_star_xfit.jsonl" if stem == "vit_base"
                         else f"09_physics_probe_facing_split_alpha_star_xfit_{stem}.jsonl")


def by_d_label(path, kind="result"):
    return {(r["d"], r["label"]): r for r in rows(path) if r.get("row") == kind}


def part(r, col, ctrl="multiscale"):
    return r["columns"][col][ctrl] if r is not None else None


def pair_header(groups, sub_width=2):
    """Two header lines: each group name over sub_width columns, then 100 / alpha* under every group."""
    top = " & ".join(rf"\multicolumn{{{sub_width}}}{{c}}{{{g}}}" for g in groups)
    return top, " & ".join([A100, ASTAR] * len(groups))


def cmid(first, groups, width=2):
    """\\cmidrule under each group, the first group starting at column `first` (1-based)."""
    return "".join(rf"\cmidrule(lr){{{first + i * width}-{first + i * width + width - 1}}}" for i in range(groups))


def splice(s, B, E, body, anchor=None):
    """Replace the text between markers B and E; when they are missing, insert them before `anchor` (or refuse)."""
    if B not in s:
        if anchor is None:
            raise RuntimeError(f"appendix_gen: marker {B!r} is missing from main.tex")
        s = s.replace(anchor, f"{B}\n{E}\n{anchor}")
    i, j = s.index(B) + len(B), s.index(E)
    return s[:i] + "\n" + body + s[j:]
