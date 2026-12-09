"""Shared record loading and LaTeX cells for the generators. No values typed by hand.

Every table puts the pre-registered probe (alpha = 100, paper/records/) next to the tuned probe (alpha*,
probes/alpha_star.py, curvature-experiment/results/alpha-star/records/).
"""
import json
import math
import sys
from pathlib import Path


if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from records import ALPHA_STAR, PAPER, RECORDS  # noqa: E402, F401


LABELS = ["mag_r", "photo_z", "smooth_fraction", "stellar_mass"]
LAB_TEX = {lab: lab.replace("_", r"\_") for lab in LABELS}
ENCODERS = [("ViT-B", "vit_base"), ("DINOv3", "dinov3_vitb16"), ("CLIP-B", "clip_base"), ("ConvNeXt-B", "convnext_base"),
            ("ViT-L", "vit_large")]

A100 = "100"
ASTAR = r"$\alpha^{*}$"
PEND = "--"
PAIR_NOTE = r"Each column pair gives the probe at the pre-registered $\alpha=100$, then at the tuned $\alpha^{*}$."

WORDS = {0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}


def word(n):
    if n not in WORDS:
        raise ValueError(f"no word for the count {n}; words cover {min(WORDS)} to {max(WORDS)}")
    return WORDS[n]


def claim(ok, what):
    if not ok:
        raise RuntimeError(f"appendix_gen: the records no longer support the prose claim: {what}")


def rows(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sig(v):
    """Permutation p at or below the significance level (multi-scale control)."""
    return not math.isnan(v["p"]) and v["p"] <= 0.05


def split_path(stem, star=False):
    if star:
        return ALPHA_STAR / f"09_physics_probe_facing_split_alpha_star_{stem}.jsonl"
    if stem == "vit_base":
        return RECORDS / "09_physics_probe_facing_split.jsonl"
    return RECORDS / f"09_physics_probe_facing_split_{stem}.jsonl"


def xfit_star_path(stem):
    if stem == "vit_base":
        return ALPHA_STAR / "09_physics_probe_facing_split_alpha_star_xfit.jsonl"
    return ALPHA_STAR / f"09_physics_probe_facing_split_alpha_star_xfit_{stem}.jsonl"


def by_d_label(path, kind="result"):
    return {(r["d"], r["label"]): r for r in rows(path) if r.get("row") == kind}


def part(row, col):
    return None if row is None else row["columns"][col]["multiscale"]


def pair_header(groups):
    top = " & ".join(r"\multicolumn{2}{c}{" + g + "}" for g in groups)
    sub = " & ".join(f"{A100} & {ASTAR}" for _ in groups)
    return top, sub


def cmid(first, groups):
    return "".join(rf"\cmidrule(lr){{{first + 2 * i}-{first + 2 * i + 1}}}" for i in range(groups))


def splice(text, begin, end, body):
    for marker in (begin, end):
        if marker not in text:
            raise RuntimeError(f"marker {marker!r} not in main.tex")
    i = text.index(begin) + len(begin)
    j = text.index(end)
    return text[:i] + "\n" + body + text[j:]
