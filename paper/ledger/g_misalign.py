"""Section 5's misalignment shares and Appendix C (Table tab:misalign-r2): removal wins and their gain in local R^2 in
the most and least aligned fifths, ViT-B at d = 16, tuned probe. Post hoc.

From curvature-experiment/results/review-checks/records/review_checks_vit_base_d16.npz, with the review checks' own
loader and statistics (`review_checks_summary.{load, derived, Boot}`). Per anchor, on half B held out: removal wins when
D = 2<r0, q_c> - |q_c|^2 < 0, and its gain is R^2(t=0) - R^2(t=1) = -D / SST. The fifths are those of the owner test
(`review_checks_summary.contrast`): the half-A cosine of R and K_S cut at its 20th and 80th percentiles among anchors
where it and D are finite. Medians are full-sample (`Boot` row 0). The same computation is
`review_checks_r2.py` in the research repository's pull request 50, which writes the table; it is not in this
repository, so this group recomputes the cells.

"""
import numpy as np
from _lib import CE, LABELS, num

from curvyprobes.experiments import review_checks_summary as rcs


RC = CE / "review-checks" / "records"
PTS = 100.0  # the table gives R^2 in points
FEW = 3  # the text gives a median from fewer wins than this apart ("6.9 for redshift, from two anchors")


def pts(v):
    """R^2 in points."""
    return f"{PTS * float(v):.6f}"


def text(c):
    if not c["wins"]:
        return f"{c['wins']} of {c['n']}, no win"
    return f"{c['wins']} of {c['n']}, {pts(c['median'])}" + (f" ({pts(c['max'])})" if c["wins"] > 1 else "")


def values():
    s, _ = rcs.load(RC)
    d = rcs.derived(s)
    p = rcs.PENALTIES.index("tuned")
    mis, ali = {}, {}  # label -> the misaligned / aligned fifth: anchors, removal wins, median and largest gain
    for li, lab in enumerate(LABELS):
        sel = d["align"][li, p, rcs.LABEL, rcs.A]
        D = d["D_oof"][li, p, rcs.LABEL, rcs.B]
        sst = d["sst"][li, p, rcs.LABEL, rcs.B]
        m = np.isfinite(sel) & np.isfinite(D)
        q20, q80 = np.quantile(sel[m], [0.2, 0.8])
        gain = np.divide(-D, sst, out=np.full_like(D, np.nan), where=sst > 0)
        boot = rcs.Boot(np.zeros((0, sel.size)))  # full sample only
        for fifth, f in ((mis, m & (sel <= q20)), (ali, m & (sel >= q80))):
            win = f & (D < 0)
            k = win.sum()
            fifth[lab] = {"n": f.sum(), "wins": k, "median": float(boot.median(gain, win)[0]) if k else None,
                          "max": float(gain[win].max()) if k else None}
    many = [mis[lab]["median"] for lab in LABELS if mis[lab]["wins"] >= FEW]
    return [(f"mis.row.{lab}", f"{text(ali[lab])}; {text(mis[lab])}") for lab in LABELS] + [
        ("mis.share.misaligned", num(np.mean([mis[lab]["wins"] / mis[lab]["n"] for lab in LABELS]))),
        ("mis.share.aligned", num(np.mean([ali[lab]["wins"] / ali[lab]["n"] for lab in LABELS]))),
        ("mis.more_often", "; ".join(f"{lab} {mis[lab]['wins']} vs {ali[lab]['wins']}" for lab in LABELS)
         + " (misaligned vs aligned wins)"),
        ("mis.more_often.count", f"{sum(mis[lab]['wins'] > ali[lab]['wins'] for lab in LABELS)} of {len(LABELS)}"),
        ("mis.gain.misaligned", f"{pts(min(many))} to {pts(max(many))}"),
        ("mis.gain.few_wins", "; ".join(f"{lab} {pts(mis[lab]['median'])} from {mis[lab]['wins']} anchors"
                                        for lab in LABELS if mis[lab]["wins"] < FEW)),
        ("mis.fifths", "fifths at the 20th and 80th percentiles of the half-A cosine (review_checks_summary.contrast); "
         + ", ".join(f"{lab} {mis[lab]['n']}" for lab in LABELS) + " anchors per fifth"),
    ]
