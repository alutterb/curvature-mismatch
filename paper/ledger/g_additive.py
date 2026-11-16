"""Section 5: the additive test, the decoder's quadratic added back to the whole probe with a per-neighbourhood
coefficient fitted on other folds, five encoders x four labels.

From the committed summaries curvature-experiment/results/curv-additive/summaries/<enc>_{nested,oof}.json through
paper/generate/additive_gen.py's `numbers` (raw values). The summaries were made on a remote server from per-anchor
Gram arrays that are not published.
"""
from _lib import num, rng
from additive_gen import load, numbers


def values():
    n = numbers(load())
    return [("add.gain.100", rng(n["alpha100_per_anchor_gain"][1])),
            ("add.gain.star", rng(n["alphastar_per_anchor_gain"][1])),
            ("add.gain.star.max", num(max(n["alphastar_per_anchor_gain"][1]))),
            ("add.cells", str(len(n["alpha100_per_anchor_gain"][1])))]
