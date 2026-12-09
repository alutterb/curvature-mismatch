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


sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


SUMMARIES = common.PAPER.parent / "curvature-experiment" / "results" / "curv-additive" / "summaries"
ENCODERS = [stem for _, stem in common.ENCODERS]
LABELS = common.LABELS


def load(summaries=SUMMARIES):
    return {e: json.loads((Path(summaries) / f"{e}_nested.json").read_text()) for e in ENCODERS}


def span(xs, k):
    return f"{min(xs):+.{k}f} to {max(xs):+.{k}f}"


def pct_span(xs):
    return f"{100 * min(xs):.0f} to {100 * max(xs):.0f}%"


def numbers(s):
    def curv(e, lab, setting, kind):
        return s[e][lab][setting]["models"]["curv"][kind]

    cells = [(e, lab) for e in ENCODERS for lab in LABELS]
    vit = [("vit_base", lab) for lab in LABELS]
    nums = {}

    gain = [curv(e, lab, "alpha100", "per_anchor")["gain_mean"] for e, lab in cells]
    nums["alpha100_per_anchor_gain"] = (span(gain, 3), gain)
    share = [curv(e, lab, "alpha100", "per_anchor")["share_of_tuning_gain"]["mean"] for e, lab in cells]
    nums["alpha100_share_of_tuning_gain"] = (pct_span(share), share)
    twin = [curv(e, f"null_{lab}", "alpha100", "per_anchor")["gain_mean"] for e, lab in cells]
    nums["alpha100_twin_per_anchor_gain"] = (span(twin, 3), twin)
    minus_twin = [curv(e, lab, "alpha100", "per_anchor")["minus_twin"]["mean"] for e, lab in vit]
    nums["vitb_alpha100_per_anchor_real_minus_twin"] = (span(minus_twin, 3), minus_twin)

    shared = [curv(e, lab, "alphastar", "shared")["gain_mean"] for e, lab in cells]
    nums["alphastar_shared_gain"] = (f"at most {max(shared):+.4f}", shared)
    floor_share = [curv(e, lab, "alphastar", "shared")["floor_share"] for e, lab in vit]
    nums["vitb_alphastar_shared_floor_share"] = (f"at most {100 * max(floor_share):.2f}% of the floor", floor_share)
    twin_shared = [curv(e, f"null_{lab}", "alphastar", "shared")["gain_mean"] for e, lab in cells]
    nums["alphastar_twin_shared_gain"] = (f"at most {max(twin_shared):+.5f}", twin_shared)
    star_gain = [curv(e, lab, "alphastar", "per_anchor")["gain_mean"] for e, lab in cells]
    nums["alphastar_per_anchor_gain"] = (span(star_gain, 4), star_gain)
    gamma_negative = [1.0 - curv(e, lab, "alphastar", "per_anchor")["gamma_pos"] for e, lab in cells]
    nums["alphastar_per_anchor_gamma_negative"] = (pct_span(gamma_negative), gamma_negative)
    lin_s = [s[e][lab]["alphastar"]["models"]["lin_S"]["per_anchor"]["gain_mean"] for e, lab in cells]
    ratio = [a / b for a, b in zip(lin_s, star_gain)]
    nums["alphastar_lin_S_over_curv"] = (f"{min(ratio):.0f} to {max(ratio):.0f} times", ratio)

    ci = [curv(e, lab, "alpha100", "shared")["minus_twin"]["ci"] for e, lab in cells]
    above = sum(c[0] > 0 for c in ci)
    below = sum(c[1] < 0 for c in ci)
    nums["alpha100_shared_labels_above_twin"] = (f"{above} of 20 cells above the twin, {below} below", [above, below])
    return nums


def markdown(nums):
    return [f"- {k}: {v[0]}" for k, v in nums.items()]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--summaries", default=str(SUMMARIES))
    args = parser.parse_args(argv)
    print("\n".join(markdown(numbers(load(args.summaries)))))


if __name__ == "__main__":
    sys.exit(main())
