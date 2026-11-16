"""The additive test's numbers (Appendix C, "Adding in place of replacing"), from its committed summaries. No value
typed by hand.

The test kept the whole out-of-fold probe and added the decoder's curvature term gamma q, fitting gamma and the local
intercept on four folds and scoring the fifth (curvature-experiment/results/curv-additive/). Each number is a range
over the 20 encoder-label cells (five encoders, four labels) or over ViT-B's four labels, read from
`summaries/<encoder>_nested.json` (models.curv.<per_anchor|shared> of the label, of its twin null_<label>, and of the
rescaled normal readout lin_S). Markdown on stdout, one line per number, with the formatted value the text prints.

    python paper/generate/additive_gen.py [--summaries DIR]
"""
import argparse
import json
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
SUMMARIES = PAPER.parent / "curvature-experiment" / "results" / "curv-additive" / "summaries"
ENCODERS = ["vit_base", "dinov3_vitb16", "clip_base", "convnext_base", "vit_large"]
LABELS = ["mag_r", "photo_z", "smooth_fraction", "stellar_mass"]


def load(summaries=SUMMARIES):
    return {e: json.loads((Path(summaries) / f"{e}_nested.json").read_text()) for e in ENCODERS}


def _curv(s, enc, label, setting, kind):
    return s[enc][label][setting]["models"]["curv"][kind]


def _span(values, digits, percent=False):
    lo, hi = min(values), max(values)
    if percent:
        return f"{100 * lo:.0f} to {100 * hi:.0f}%"
    return f"{lo:+.{digits}f} to {hi:+.{digits}f}"


def numbers(s):
    """{name: (formatted value, raw values)} for every number of the paragraph."""
    cells = [(e, lab) for e in ENCODERS for lab in LABELS]
    vit = [("vit_base", lab) for lab in LABELS]
    pa100 = [_curv(s, e, lab, "alpha100", "per_anchor") for e, lab in cells]
    sh100 = [_curv(s, e, lab, "alpha100", "shared") for e, lab in cells]
    pa_star = [_curv(s, e, lab, "alphastar", "per_anchor") for e, lab in cells]
    sh_star = [_curv(s, e, lab, "alphastar", "shared") for e, lab in cells]
    twin = lambda setting, kind: [_curv(s, e, f"null_{lab}", setting, kind)["gain_mean"] for e, lab in cells]  # noqa: E731
    lin_s = [s[e][lab]["alphastar"]["models"]["lin_S"]["per_anchor"]["gain_mean"] for e, lab in cells]
    out = {
        "alpha100_per_anchor_gain": [c["gain_mean"] for c in pa100],
        "alpha100_share_of_tuning_gain": [c["share_of_tuning_gain"]["mean"] for c in pa100],
        "alpha100_twin_per_anchor_gain": twin("alpha100", "per_anchor"),
        "vitb_alpha100_per_anchor_real_minus_twin": [_curv(s, e, lab, "alpha100", "per_anchor")["minus_twin"]["mean"] for e, lab in vit],
        "alphastar_shared_gain": [c["gain_mean"] for c in sh_star],
        "vitb_alphastar_shared_floor_share": [_curv(s, e, lab, "alphastar", "shared")["floor_share"] for e, lab in vit],
        "alphastar_twin_shared_gain": twin("alphastar", "shared"),
        "alphastar_per_anchor_gain": [c["gain_mean"] for c in pa_star],
        "alphastar_per_anchor_gamma_negative": [1.0 - c["gamma_pos"] for c in pa_star],
        "alphastar_lin_S_over_curv": [a / c["gain_mean"] for a, c in zip(lin_s, pa_star)],
    }
    fmt = {
        "alpha100_per_anchor_gain": _span(out["alpha100_per_anchor_gain"], 3),
        "alpha100_share_of_tuning_gain": _span(out["alpha100_share_of_tuning_gain"], 0, percent=True),
        "alpha100_twin_per_anchor_gain": _span(out["alpha100_twin_per_anchor_gain"], 3),
        "vitb_alpha100_per_anchor_real_minus_twin": _span(out["vitb_alpha100_per_anchor_real_minus_twin"], 3),
        "alphastar_shared_gain": f"at most {max(out['alphastar_shared_gain']):+.4f}",
        "vitb_alphastar_shared_floor_share": f"at most {100 * max(out['vitb_alphastar_shared_floor_share']):.2f}% of the floor",
        "alphastar_twin_shared_gain": f"at most {max(out['alphastar_twin_shared_gain']):+.5f}",
        "alphastar_per_anchor_gain": _span(out["alphastar_per_anchor_gain"], 4),
        "alphastar_per_anchor_gamma_negative": _span(out["alphastar_per_anchor_gamma_negative"], 0, percent=True),
        "alphastar_lin_S_over_curv": f"{min(out['alphastar_lin_S_over_curv']):.0f} to {max(out['alphastar_lin_S_over_curv']):.0f} times",
    }
    above = sum(c["minus_twin"]["ci"][0] > 0 for c in sh100)
    below = sum(c["minus_twin"]["ci"][1] < 0 for c in sh100)
    fmt["alpha100_shared_labels_above_twin"] = f"{above} of 20 cells above the twin, {below} below"
    out["alpha100_shared_labels_above_twin"] = [above, below]
    return {k: (fmt[k], out[k]) for k in fmt}


def markdown(nums):
    return [f"- {k}: {v[0]}" for k, v in nums.items()]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--summaries", default=str(SUMMARIES))
    args = p.parse_args(argv)
    print("\n".join(markdown(numbers(load(args.summaries)))))


if __name__ == "__main__":
    sys.exit(main())
