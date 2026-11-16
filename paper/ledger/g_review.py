"""Section 5, Section 6 and Appendix B, from the review checks on ViT-B at d = 16.

`review_checks_summary.build` recomputes curvature-experiment/results/review-checks/summary.json from the committed
records (as `python -m curvyprobes review-checks-summary`, 2,000 block-bootstrap resamples, values to 4 decimals):
the held-out misalignment test (owner_test), the shrinkage of w_N and w_T (part4, decoder frame) and the capture by
neighbourhood type (physics). `neighbourhood_thirds.py` gives where the probe fits worst, at full precision.
"""
from _lib import CE, LABELS, load_module, num, rng
import inspect
import re

from curvyprobes.experiments.review_checks_summary import NEIGHBOURHOOD as MEANS
from curvyprobes.experiments.review_checks_summary import PENALTIES as PENS
from curvyprobes.experiments.review_checks_summary import build
from curvyprobes.experiments.review_checks_summary import summary as summary_fn

RC = CE / "review-checks"


def _ci(s, signed=True):
    f = (lambda v: f"{float(v):+.6f}") if signed else num
    return f"{f(s['value'])} [{f(s['lo'])}, {f(s['hi'])}]"


def _pcs():
    src = (CE / "hess-denoise" / "localchart" / "vitb_localchart.py").read_text()
    return f"{re.search(r'^d = (\d+);', src, re.M).group(1)} leading principal components of each neighbour cloud"


def values():
    d = build(RC / "records")
    ot, out = d["owner_test"], []
    for pen, key in (("fixed", "100"), ("tuned", "star")):
        out += [(f"rv.misaligned.pooled.{key}", _ci(ot["align"][pen]["pooled"]["boot"])),
                (f"rv.misaligned.mag_r.{key}", _ci(ot["align"][pen]["mag_r"]["boot"])),
                (f"rv.misaligned.random.{key}", _ci(ot["align_random"][pen]["pooled"]["boot"]))]
        fp = ot["full_patch"][pen]
        out.append((f"rv.heldout_vs_insample.{key}",
                    num(max(abs(fp[lab]["held_out"] - fp[lab]["in_sample"]) for lab in LABELS))))
    out += [("rv.misaligned.mag_r", ", ".join(f"{ot['align'][p]['mag_r']['boot']['value']:+.6f}" for p in ("fixed", "tuned"))),
            ("rv.misaligned.random", ", ".join(f"{ot['align_random'][p]['pooled']['boot']['value']:+.6f}"
                                                for p in ("fixed", "tuned"))),
            ("rv.quintile", "; ".join(f"{lab} {ot['align']['tuned'][lab]['n_quintile']} of {ot['align']['tuned'][lab]['n']} "
                                      "anchors per quintile" for lab in LABELS))]
    excl = [lab for lab in LABELS if ot["align"]["tuned"][lab]["boot"]["lo"] > 0 or ot["align"]["tuned"][lab]["boot"]["hi"] < 0]
    out.append(("rv.misaligned.excludes_zero.star", ", ".join(excl) or "none"))
    dec = [d["part4"][lab]["frames"]["decoder"] for lab in LABELS]
    out += [("rv.shrink.normal", rng(f["nor_ratio_p50"] for f in dec)),
            ("rv.shrink.tangent", rng(f["tan_ratio_p50"] for f in dec))]
    ph = d["physics"]
    cap = lambda var, pen, lab: ph[var][pen][lab]["capture"]["top_minus_bottom"]  # noqa: E731
    n_cmp = len(LABELS) * len(MEANS) * len(PENS)
    lo, hi = (float(q) for q in re.search(r"percentile\(v\[1:\], \[([0-9., ]+)\]", inspect.getsource(summary_fn)).group(1).split(","))
    width = hi - lo
    out += [("rv.type.faint.mag_r.100", f"{cap('mag_r', 'fixed', 'mag_r')['value']:+.6f}"),
            ("rv.type.smooth.100", rng(cap("smooth_fraction", "fixed", lab)["value"]
                                       for lab in ("mag_r", "smooth_fraction", "stellar_mass"))),
            ("rv.type.highz.photo_z", ", ".join(f"{cap('photo_z', p, 'photo_z')['value']:+.6f}" for p in ("fixed", "tuned"))),
            ("rv.type.comparisons", f"{n_cmp} per quantity ({len(LABELS)} labels x {len(MEANS)} neighbourhood means x "
                                    f"{len(PENS)} "
                                    f"penalties); intervals excluding zero {ph['intervals_excluding_zero_of_24']}"),
            ("rv.type.chance", f"{n_cmp * (1 - width / 100):g} of {n_cmp} intervals expected to exclude zero by chance "
                               f"({width:g}% intervals)"),
            ("rv.type.up_to", num(max(abs(cap(v, p, lab)["value"]) for v in ("mag_r", "photo_z", "smooth_fraction")
                                      for p in ("fixed", "tuned") for lab in LABELS)))]
    nt = load_module(RC / "neighbourhood_thirds.py", "neighbourhood_thirds").compute(digits=6)
    out.append(("rv.thirds.cuts", "; ".join(f"{v} {num(a)}, {num(b)}" for v, (a, b) in nt["cuts"].items())))
    c = nt["contrasts"]
    for pen in ("alpha=100", "alpha*"):
        k = "100" if pen == "alpha=100" else "star"
        out.append((f"rv.thirds.faint_r2.{k}", "; ".join(f"{lab} {_ci(c[('mag_r', lab)][pen])}" for lab in LABELS)))
    for pen, k in (("alpha=100", "100"), ("alpha*", "star")):
        out.append((f"rv.thirds.faint_drop.{k}", ", ".join(num(-c[("mag_r", lab)][pen]["value"]) for lab in LABELS[:3])))
    out += [("rv.thirds.faint_drop.max", num(max(-c[("mag_r", lab)][p]["value"] for lab in LABELS[:3]
                                                   for p in ("alpha=100", "alpha*")))),
            ("rv.thirds.stellar", ", ".join(f"{c[('mag_r', 'stellar_mass')][p]['value']:+.6f}" for p in ("alpha=100", "alpha*"))),
            ("rv.thirds.share3", ", ".join(num(c[("mag_r", lab)]["residual share"]["value"]) for lab in LABELS[:3])),
            ("rv.thirds.share3.range", rng(c[("mag_r", lab)]["residual share"]["value"] for lab in LABELS[:3])),
            ("rv.thirds.faint_lower.100", f"{sum(c[('mag_r', lab)]['alpha=100']['value'] < 0 for lab in LABELS)} of "
                                          f"{len(LABELS)}"),
            # the rise in the share of local variance the label's own quadratic leaves unexplained, over the drop in
            # local R^2: above 1/2 means the noise accounts for most of the drop
            ("rv.thirds.noise_over_drop", "; ".join(
                f"{pen} " + ", ".join(num(c[("mag_r", lab)]["residual share"]["value"] / -c[("mag_r", lab)][pen]["value"])
                                      for lab in LABELS[:3]) for pen in ("alpha=100", "alpha*"))),
            ("rv.thirds.strength.mag_photo", ", ".join(f"{nt['strength'][v][0]:+.6f}" for v in ("mag_r", "photo_z"))),
            ("rv.thirds.strength.smooth", "{:+.6f} [{:+.6f}, {:+.6f}]".format(*nt["strength"]["smooth_fraction"])),
            ("rv.thirds.method", "terciles: np.quantile at 1/3 and 2/3 of the neighbourhood mean (neighbourhood_thirds.thirds)"),
            ("rv.pcs", _pcs())]
    out.append(("rv.thirds.faint_share", "; ".join(f"{lab} {_ci(c[('mag_r', lab)]['residual share'])}"
                                                   for lab in LABELS[:3])))
    out.append(("rv.thirds.strength", "; ".join(f"{v} {r:+.6f} [{lo:+.6f}, {hi:+.6f}]"
                                                for v, (r, lo, hi) in nt["strength"].items())))
    return out
