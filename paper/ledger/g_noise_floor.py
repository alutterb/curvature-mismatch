"""Section 3, Section 5 (results on galaxies), Appendix B and the response page: the label-Hessian noise floor.

From curvature-experiment/results/hess-denoise/records/09_physics_probe_facing_split_denoise_{alpha100,alphastar}_<enc>
.jsonl, `denoise` rows (5 encoders x 4 labels x 2 penalties = 40 cells; d = 16). Fields as tabulated by
`python -m curvyprobes hess-denoise-report` (TABLE.md sections 1 to 6). Counts are of encoders whose partial is
negative with its 32-block interval excluding zero.
"""
import numpy as np
from _lib import CE, ENCS, LABELS, jsonl, num, rng
from scipy.stats import pearsonr

HD = CE / "hess-denoise" / "records"
PENS = (("100", "alpha100"), ("star", "alphastar"))


def cells(pen):
    out = {}
    for enc in ENCS:
        for r in jsonl(HD / f"09_physics_probe_facing_split_denoise_{pen}_{enc}.jsonl"):
            if r.get("row") == "denoise":
                out[(enc, r["label"])] = r
    return out


def _neg(p):
    return p["partial"] < 0 and p["boot"]["hi"] < 0


def _count(cs, label, get):
    hits = [_neg(get(r)) for (enc, lab), r in cs.items() if lab == label]
    return f"{sum(hits)} of {len(hits)}"


def values():
    c = {k: cells(f) for k, f in PENS}
    allc = [r for k in c for r in c[k].values()]
    a100 = list(c["100"].values())
    out = [("nf.cells", f"{len(allc)} cells ({len(a100)} per penalty)")]
    dm = [r["plain_partials"]["hess_mismatch_dec"]["partial"] for r in allc]
    hl = [r["plain_partials"]["hess_label"]["partial"] for r in allc]
    out += [("nf.delta_vs_H.diff", num(np.median(np.abs(np.subtract(dm, hl))))),
            ("nf.delta_vs_H.pearson", num(pearsonr(dm, hl)[0]))]
    share = [r["xfit"]["noise_share_p50"] for r in a100]
    out += [("nf.floor_share", rng(share)), ("nf.floor_share.median", num(np.median(share)))]
    out.append(("nf.hc2_ratio", rng(r["floor"]["vs_crossfit"]["hc2_over_xfit_medians"] for r in allc)))
    sig = [r["floor"]["partials"]["sigma_q2"] for r in allc]
    out.append(("nf.sigma_neg", f"{sum(map(_neg, sig))} of {len(sig)}"))
    for k, _ in PENS:
        rs = list(c[k].values())
        out += [(f"nf.bound.{k}", rng(r["floor"]["sigma_bound_holds_share"] for r in rs))]
        for f in ("label_resid", "probe_offquad", "cross", "const", "lin", "quad"):
            out.append((f"nf.sse.{f}.{k}", rng(r["floor"][f"sse_{f}_p50"] for r in rs)))
        out.append((f"nf.capture.{k}", num(np.median([r["floor"]["capture_p50"] for r in rs]))))
        for lab in ("mag_r", "photo_z"):
            out += [(f"nf.count.hc2.{lab}.{k}", str(_count(c[k], lab, lambda r: r["floor"]["partials"]["hess_sq_hc2"]))),
                    (f"nf.count.xfit.{lab}.{k}", str(_count(c[k], lab, lambda r: r["xfit"]["partials"]["xfit_hess_sq"]))),
                    (f"nf.count.xfit_mismatch.{lab}.{k}",
                     str(_count(c[k], lab, lambda r: r["xfit"]["partials"]["xfit_mismatch_sq"]))),
                    (f"nf.count.plain.{lab}.{k}",
                     str(_count(c[k], lab, lambda r: r["plain_partials"]["hess_mismatch_dec"])))]
    for key, get in (("hc2", lambda r: r["floor"]["partials"]["hess_sq_hc2"]),
                     ("xfit_mismatch", lambda r: r["xfit"]["partials"]["xfit_mismatch_sq"])):
        out.append((f"nf.count.{key}.mag_r", f"{_count(c['100'], 'mag_r', get)} at alpha = 100, "
                                            f"{_count(c['star'], 'mag_r', get)} at alpha*"))
    out.append(("nf.count.xfit_mismatch.photo_z.100.k",
                _count(c["100"], "photo_z", lambda r: r["xfit"]["partials"]["xfit_mismatch_sq"]).split()[0]))
    half = sum(r["half"]["partials"]["half_hess_mean"]["partial"] < r["plain_partials"]["hess_label"]["partial"]
               for r in allc)
    out.append(("nf.half_more_negative", f"{half} of {len(allc)}"))
    plain = {lab: [r["plain_partials"]["hess_mismatch_dec"]["partial"] < 0 for k in c
                   for (_, lab_), r in c[k].items() if lab_ == lab] for lab in LABELS}
    out.append(("nf.plain_negative", "; ".join(f"{lab} {sum(v)} of {len(v)}" for lab, v in plain.items())))
    return out
