"""Section 3, Section 5, Appendix B and the Limitations: the label-Hessian noise floor.

From curvature-experiment/results/hess-denoise/records/09_physics_probe_facing_split_denoise_{alpha100,alphastar}_<enc>
.jsonl, `denoise` rows (5 encoders x 4 labels x 2 penalties = 40 cells; d = 16). Fields as tabulated by
`python -m curvyprobes hess-denoise-report` (TABLE.md sections 1 to 6). Counts are of encoders whose partial is
negative with its 32-block interval excluding zero.

"""
import numpy as np
import scipy.stats
from _lib import CE, ENCS, LABELS, num, of_kind, rng


HD = CE / "hess-denoise" / "records"
PENALTIES = (("100", "alpha100"), ("star", "alphastar"))
SSE = ("label_resid", "probe_offquad", "cross", "const", "lin", "quad")
COUNTS = {  # name -> the partial dict of a row
    "hc2": lambda r: r["floor"]["partials"]["hess_sq_hc2"],
    "xfit": lambda r: r["xfit"]["partials"]["xfit_hess_sq"],
    "xfit_mismatch": lambda r: r["xfit"]["partials"]["xfit_mismatch_sq"],
    "plain": lambda r: r["plain_partials"]["hess_mismatch_dec"],
}


def neg(p):
    """Negative with its interval excluding zero."""
    return p["partial"] < 0 and p["boot"]["hi"] < 0


def count(rows, label, get):
    rows = [r for (_, lab), r in rows.items() if lab == label]
    return f"{sum(neg(get(r)) for r in rows)} of {len(rows)}"


def values():
    c = {k: {(enc, r["label"]): r
             for enc in ENCS for r in of_kind(HD / f"09_physics_probe_facing_split_denoise_{pen}_{enc}.jsonl", "denoise")}
         for k, pen in PENALTIES}
    allc = list(c["100"].values()) + list(c["star"].values())
    a100 = list(c["100"].values())
    dm = [r["plain_partials"]["hess_mismatch_dec"]["partial"] for r in allc]
    hl = [r["plain_partials"]["hess_label"]["partial"] for r in allc]
    share = [r["xfit"]["noise_share_p50"] for r in a100]
    out = [
        ("nf.cells", f"{len(allc)} cells ({len(a100)} per penalty)"),
        ("nf.delta_vs_H.diff", num(np.median(np.abs(np.subtract(dm, hl))))),
        ("nf.delta_vs_H.pearson", num(scipy.stats.pearsonr(dm, hl)[0])),
        ("nf.floor_share", rng(share)),
        ("nf.floor_share.median", num(np.median(share))),
        ("nf.hc2_ratio", rng(r["floor"]["vs_crossfit"]["hc2_over_xfit_medians"] for r in allc)),
        ("nf.sigma_neg", f"{sum(neg(r['floor']['partials']['sigma_q2']) for r in allc)} of {len(allc)}"),
    ]
    for k, _ in PENALTIES:
        rows = list(c[k].values())
        out.append((f"nf.bound.{k}", rng(r["floor"]["sigma_bound_holds_share"] for r in rows)))
        out += [(f"nf.sse.{f}.{k}", rng(r["floor"][f"sse_{f}_p50"] for r in rows)) for f in SSE]
        out.append((f"nf.capture.{k}", num(np.median([r["floor"]["capture_p50"] for r in rows]))))
        out += [(f"nf.count.{name}.{lab}.{k}", count(c[k], lab, get))
                for lab in ("mag_r", "photo_z") for name, get in COUNTS.items()]
    out += [(f"nf.count.{key}.mag_r", f"{count(c['100'], 'mag_r', COUNTS[key])} at alpha = 100, "
                                      f"{count(c['star'], 'mag_r', COUNTS[key])} at alpha*")
            for key in ("hc2", "xfit_mismatch")]
    more_negative = sum(r["half"]["partials"]["half_hess_mean"]["partial"] < r["plain_partials"]["hess_label"]["partial"]
                        for r in allc)
    plain = {lab: [r["plain_partials"]["hess_mismatch_dec"]["partial"] < 0 for r in allc if r["label"] == lab]
             for lab in LABELS}
    return out + [
        ("nf.count.xfit_mismatch.photo_z.100.k", count(c["100"], "photo_z", COUNTS["xfit_mismatch"]).split()[0]),
        ("nf.half_more_negative", f"{more_negative} of {len(allc)}"),
        ("nf.plain_negative", "; ".join(f"{lab} {sum(flags)} of {len(flags)}" for lab, flags in plain.items())),
    ]
