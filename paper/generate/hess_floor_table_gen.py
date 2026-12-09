"""Appendix B table tab:floor: the label-Hessian noise floor, from the hess-denoise records.

Reads the ten 09_physics_probe_facing_split_denoise_{alpha100,alphastar}_<encoder>.jsonl records
(curvature-experiment/results/hess-denoise/records/, or HESS_DENOISE_DIR), the same files behind
curvature-experiment/results/hess-denoise/TABLE.md, and splices one table into main.tex between
% BEGIN HESSFLOOR AUTOGEN and % END HESSFLOOR AUTOGEN. No values typed by hand. Columns: rank-partial Spearman with
local R^2 (multi-scale density control, alpha = 100 and alpha*) of the HC2 floor-corrected ||H||^2 and the cross-fit
product <H_A, H_B>; marks as in tab:xenc; the label Hessian's split-half cosine (a property of the label, the same for
both probes).
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import ENCODERS, LAB_TEX, LABELS, PAPER, by_d_label, claim, cmid, pair_header, rows, splice, split_path  # noqa: E402


DENOISE = Path(os.environ.get("HESS_DENOISE_DIR")
               or PAPER.parent / "curvature-experiment" / "results" / "hess-denoise" / "records").resolve()
PROBES = ("alpha100", "alphastar")
QUANTITIES = [  # (title, row -> partial dict)
    (r"$\norm{H}^2{-}\mathrm{floor}$", lambda r: r["floor"]["partials"]["hess_sq_hc2"]),
    (r"$\langle H_A,H_B\rangle$", lambda r: r["xfit"]["partials"]["xfit_hess_sq"]),
]
CAPTION = (r"\caption{Association with local $R^2$ once the noise floor is removed, $d=16$, 512 anchors, multi-scale "
           r"density control: rank-partial Spearman of the label-Hessian norm less its HC2 floor, "
           r"$\norm{H}_g^2-\widehat{\mathrm{floor}}$, and of the cross-fit product $\langle H_A,H_B\rangle_g$ of the "
           r"two half-patch fits. Split cos is the median cosine between $H_A$ and $H_B$; it does not depend on the "
           r"probe. Column pairs, marks, counts and the bar as in Table~\ref{tab:xenc}.}")


def cell(v):
    if v.get("undefined") or v["partial"] is None:
        return "--"
    marks = ("*" if v["p"] is None or v["p"] > 0.05 else "") + (r"\dagger" if v["boot"].get("excludes_zero") else "")
    sup = f"^{{{marks}}}" if marks else ""
    return f"${v['partial']:+.2f}{sup}$"


def count(vs):
    neg = sum(v["partial"] < 0 and v["boot"].get("hi", 0) < 0 for v in vs)
    pos = sum(v["partial"] > 0 and v["boot"].get("lo", 0) > 0 for v in vs)
    return f"{neg}/{pos}"


def load():
    denoise = {}  # (stem, probe, label) -> denoise row
    for _, stem in ENCODERS:
        for probe in PROBES:
            for r in rows(DENOISE / f"09_physics_probe_facing_split_denoise_{probe}_{stem}.jsonl"):
                if r.get("row") == "denoise":
                    denoise[stem, probe, r["label"]] = r
    split_cos = {}  # (stem, label) -> median split-half cosine of the label Hessian
    for enc, stem in ENCODERS:
        src = common.RECORDS / "09_physics_probe_facing_split_xfit.jsonl" if stem == "vit_base" else split_path(stem)
        star = by_d_label(common.xfit_star_path(stem), "xfit")
        for (d, lab), r in by_d_label(src, "xfit").items():
            if d != 16:
                continue
            cos = r["hessian_split_half_cos_p25_p50_p75"][1]
            if (16, lab) in star:
                cos_star = star[16, lab]["hessian_split_half_cos_p25_p50_p75"][1]
                claim(abs(cos - cos_star) < 5e-3, f"the split cosine does not depend on the probe ({enc} {lab})")
            split_cos[stem, lab] = cos
    return denoise, split_cos


def table(denoise, split_cos):
    stems = [stem for _, stem in ENCODERS]
    names = [name for name, _ in ENCODERS]
    claim(all((s, p, lab) in denoise for s in stems for p in PROBES for lab in LABELS),
          "every encoder, probe and label has a denoise row")
    claim(all((s, lab) in split_cos for s in stems for lab in LABELS), "every encoder and label has a split cosine")
    lines = [
        r"\begin{table}[h]",
        r"\centering\scriptsize\setlength{\tabcolsep}{1.3pt}",
        r"\begin{tabular}{ll*{10}{c}@{\hspace{5pt}}cc}",
        r"\toprule",
        " & & " + pair_header(names + [r"$^{\dagger}$ count"])[0] + r" \\",
        cmid(3, 6),
        "label & quantity & " + pair_header(names + [""])[1] + r" \\",
        r"\midrule",
    ]
    for lab in LABELS:
        for i, (title, get) in enumerate(QUANTITIES):
            cells = [cell(get(denoise[s, p, lab])) for s in stems for p in PROBES]
            counts = [count([get(denoise[s, p, lab]) for s in stems]) for p in PROBES]
            first = LAB_TEX[lab] if i == 0 else ""
            lines.append(f"{first} & {title} & " + " & ".join(cells + counts) + r" \\")
        cos_cells = [r"\multicolumn{2}{c}{" + f"${split_cos[s, lab]:+.2f}$" + "}" for s in stems]
        lines.append(" & split cos & " + " & ".join(cos_cells) + r" & & \\")
        lines.append(r"\addlinespace[2pt]")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", CAPTION, r"\label{tab:floor}", r"\end{table}"]
    return lines


def main():
    denoise, split_cos = load()
    lines = table(denoise, split_cos)
    tex = PAPER / "latex" / "main.tex"
    text = splice(tex.read_text(), "% BEGIN HESSFLOOR AUTOGEN", "% END HESSFLOOR AUTOGEN", "\n".join(lines) + "\n")
    tex.write_text(text)
    print(f"hess floor table spliced: {len(lines)} lines from {len(denoise)} cells")


if __name__ == "__main__":
    main()
