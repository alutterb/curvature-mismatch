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


def _pts(v):
    return f"{PTS * float(v):.6f}"


def cells():
    s, _ = rcs.load(RC)
    d = rcs.derived(s)
    p = rcs.PENALTIES.index("tuned")
    out = {}
    for li, lab in enumerate(LABELS):
        sel, D, sst = (d[k][li, p, rcs.LABEL, h] for k, h in (("align", rcs.A), ("D_oof", rcs.B), ("sst", rcs.B)))
        m = np.isfinite(sel) & np.isfinite(D)
        q20, q80 = np.quantile(sel[m], [0.2, 0.8])
        boot = rcs.Boot(np.zeros((0, sel.size)))  # full sample only
        with np.errstate(invalid="ignore", divide="ignore"):
            gain = np.where(sst > 0, -D / np.where(sst > 0, sst, 1.0), np.nan)
        for name, f in (("misaligned", m & (sel <= q20)), ("aligned", m & (sel >= q80))):
            win = f & (D < 0)
            k = int(win.sum())
            out[lab, name] = {"n": int(f.sum()), "wins": k,
                              "median": float(boot.median(gain, win)[0]) if k else None,
                              "max": float(gain[win].max()) if k else None}
    return out


def _cell(c):
    if not c["wins"]:
        return f"{c['wins']} of {c['n']}, no win"
    s = f"{c['wins']} of {c['n']}, {_pts(c['median'])}"
    return s + (f" ({_pts(c['max'])})" if c["wins"] > 1 else "")


def values():
    c = cells()
    share = {name: np.mean([c[lab, name]["wins"] / c[lab, name]["n"] for lab in LABELS])
             for name in ("misaligned", "aligned")}
    more = [lab for lab in LABELS if c[lab, "misaligned"]["wins"] > c[lab, "aligned"]["wins"]]
    others = [lab for lab in LABELS if c[lab, "misaligned"]["wins"] >= FEW]
    small = [lab for lab in LABELS if c[lab, "misaligned"]["wins"] < FEW]
    out = [(f"mis.row.{lab}", f"{_cell(c[lab, 'aligned'])}; {_cell(c[lab, 'misaligned'])}") for lab in LABELS]
    out += [("mis.share.misaligned", num(share["misaligned"])),
            ("mis.share.aligned", num(share["aligned"])),
            ("mis.more_often", "; ".join(f"{lab} {c[lab, 'misaligned']['wins']} vs {c[lab, 'aligned']['wins']}"
                                         for lab in LABELS) + " (misaligned vs aligned wins)"),
            ("mis.more_often.count", f"{len(more)} of {len(LABELS)}"),
            ("mis.gain.misaligned", f"{_pts(min(c[lab, 'misaligned']['median'] for lab in others))} to "
                                    f"{_pts(max(c[lab, 'misaligned']['median'] for lab in others))}"),
            ("mis.gain.few_wins", "; ".join(f"{lab} {_pts(c[lab, 'misaligned']['median'])} from "
                                            f"{c[lab, 'misaligned']['wins']} anchors" for lab in small)),
            ("mis.fifths", "fifths at the 20th and 80th percentiles of the half-A cosine (review_checks_summary.contrast); "
                           + ", ".join(f"{lab} {c[lab, 'misaligned']['n']}" for lab in LABELS) + " anchors per fifth")]
    return out
