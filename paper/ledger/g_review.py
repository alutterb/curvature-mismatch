"""Section 5, Section 6 and Appendix B, from the review checks on ViT-B at d = 16.

`review_checks_summary.build` recomputes curvature-experiment/results/review-checks/summary.json from the committed
records (as `python -m curvyprobes review-checks-summary`, 2,000 block-bootstrap resamples, values to 4 decimals):
the held-out misalignment test (owner_test), the shrinkage of w_N and w_T (part4, decoder frame) and the capture by
neighbourhood type (physics). `neighbourhood_thirds.py` gives where the probe fits worst, at full precision.

"""
import inspect
import re

from _lib import CE, LABELS, load_module, num, rng

from curvyprobes.experiments.review_checks_summary import NEIGHBOURHOOD, PENALTIES, build, summary


RC = CE / "review-checks"
PENS = (("alpha=100", "100"), ("alpha*", "star"))  # the penalties of neighbourhood_thirds


def ci(s):
    """A bootstrap summary's value with its interval."""
    return f"{float(s['value']):+.6f} [{float(s['lo']):+.6f}, {float(s['hi']):+.6f}]"


def values():
    d = build(RC / "records")
    ot, out = d["owner_test"], []
    for pen, key in (("fixed", "100"), ("tuned", "star")):
        fp = ot["full_patch"][pen]
        out += [
            (f"rv.misaligned.pooled.{key}", ci(ot["align"][pen]["pooled"]["boot"])),
            (f"rv.misaligned.mag_r.{key}", ci(ot["align"][pen]["mag_r"]["boot"])),
            (f"rv.misaligned.random.{key}", ci(ot["align_random"][pen]["pooled"]["boot"])),
            (f"rv.heldout_vs_insample.{key}", num(max(abs(fp[lab]["held_out"] - fp[lab]["in_sample"]) for lab in LABELS))),
        ]
    tuned = ot["align"]["tuned"]
    excluding = [lab for lab in LABELS if tuned[lab]["boot"]["lo"] > 0 or tuned[lab]["boot"]["hi"] < 0]
    dec = {lab: d["part4"][lab]["frames"]["decoder"] for lab in LABELS}
    out += [
        ("rv.misaligned.mag_r", ", ".join(f"{ot['align'][p]['mag_r']['boot']['value']:+.6f}" for p in ("fixed", "tuned"))),
        ("rv.misaligned.random",
         ", ".join(f"{ot['align_random'][p]['pooled']['boot']['value']:+.6f}" for p in ("fixed", "tuned"))),
        ("rv.quintile", "; ".join(f"{lab} {tuned[lab]['n_quintile']} of {tuned[lab]['n']} anchors per quintile"
                                  for lab in LABELS)),
        ("rv.misaligned.excludes_zero.star", ", ".join(excluding) or "none"),
        ("rv.shrink.normal", rng(dec[lab]["nor_ratio_p50"] for lab in LABELS)),
        ("rv.shrink.tangent", rng(dec[lab]["tan_ratio_p50"] for lab in LABELS)),
    ]
    ph = d["physics"]
    cap = lambda var, pen, lab: ph[var][pen][lab]["capture"]["top_minus_bottom"]
    n_cmp = len(LABELS) * len(NEIGHBOURHOOD) * len(PENALTIES)
    lo, hi = (float(x) for x in re.search(r"percentile\(v\[1:\], \[([0-9., ]+)\]",
                                           inspect.getsource(summary)).group(1).split(","))
    width = hi - lo
    up_to = max(abs(cap(v, p, lab)["value"]) for v in ("mag_r", "photo_z", "smooth_fraction")
                for p in ("fixed", "tuned") for lab in LABELS)
    out += [
        ("rv.type.faint.mag_r.100", f"{cap('mag_r', 'fixed', 'mag_r')['value']:+.6f}"),
        ("rv.type.smooth.100", rng(cap("smooth_fraction", "fixed", lab)["value"]
                                   for lab in ("mag_r", "smooth_fraction", "stellar_mass"))),
        ("rv.type.highz.photo_z", ", ".join(f"{cap('photo_z', p, 'photo_z')['value']:+.6f}" for p in ("fixed", "tuned"))),
        ("rv.type.comparisons", f"{n_cmp} per quantity ({len(LABELS)} labels x {len(NEIGHBOURHOOD)} neighbourhood means "
                                f"x {len(PENALTIES)} penalties); intervals excluding zero "
                                f"{ph['intervals_excluding_zero_of_24']}"),
        ("rv.type.chance", f"{n_cmp * (1 - width / 100):g} of {n_cmp} intervals expected to exclude zero by chance "
                           f"({width:g}% intervals)"),
        ("rv.type.up_to", num(up_to)),
    ]
    nt = load_module(RC / "neighbourhood_thirds.py", "neighbourhood_thirds").compute(digits=6)
    faint, three = {lab: nt["contrasts"]["mag_r", lab] for lab in LABELS}, LABELS[:3]
    out.append(("rv.thirds.cuts", "; ".join(f"{v} {num(a)}, {num(b)}" for v, (a, b) in nt["cuts"].items())))
    out += [(f"rv.thirds.faint_r2.{k}", "; ".join(f"{lab} {ci(faint[lab][pen])}" for lab in LABELS)) for pen, k in PENS]
    out += [(f"rv.thirds.faint_drop.{k}", ", ".join(num(-faint[lab][pen]["value"]) for lab in three))
            for pen, k in PENS]
    share = {lab: faint[lab]["residual share"]["value"] for lab in three}
    noise_over_drop = "; ".join(f"{pen} " + ", ".join(num(share[lab] / -faint[lab][pen]["value"]) for lab in three)
                                for pen, _ in PENS)
    pcs = re.search(r"^d = (\d+);", (CE / "hess-denoise" / "localchart" / "vitb_localchart.py").read_text(),
                    re.MULTILINE).group(1)
    return out + [
        ("rv.thirds.faint_drop.max", num(max(-faint[lab][pen]["value"] for pen, _ in PENS for lab in three))),
        ("rv.thirds.stellar", ", ".join(f"{faint['stellar_mass'][pen]['value']:+.6f}" for pen, _ in PENS)),
        ("rv.thirds.share3", ", ".join(num(share[lab]) for lab in three)),
        ("rv.thirds.share3.range", rng(share.values())),
        ("rv.thirds.faint_lower.100", f"{sum(faint[lab]['alpha=100']['value'] < 0 for lab in LABELS)} of {len(LABELS)}"),
        # the rise in the share of local variance the label's own quadratic leaves unexplained, over the drop in local
        # R^2: above 1/2 means the noise accounts for most of the drop
        ("rv.thirds.noise_over_drop", noise_over_drop),
        ("rv.thirds.strength.mag_photo", ", ".join(f"{nt['strength'][v][0]:+.6f}" for v in ("mag_r", "photo_z"))),
        ("rv.thirds.strength.smooth", "{:+.6f} [{:+.6f}, {:+.6f}]".format(*nt["strength"]["smooth_fraction"])),
        ("rv.thirds.method", "terciles: np.quantile at 1/3 and 2/3 of the neighbourhood mean (neighbourhood_thirds.thirds)"),
        ("rv.pcs", f"{pcs} leading principal components of each neighbour cloud"),
        ("rv.thirds.faint_share", "; ".join(f"{lab} {ci(faint[lab]['residual share'])}" for lab in three)),
        ("rv.thirds.strength", "; ".join(f"{v} {r:+.6f} [{r_lo:+.6f}, {r_hi:+.6f}]" for v, (r, r_lo, r_hi) in nt["strength"].items())),
    ]
