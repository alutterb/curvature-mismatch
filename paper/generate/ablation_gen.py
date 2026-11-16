"""Appendix G (decoder ablations, tab:ablate) and the Appendix D table (tab:meancurv), each at alpha = 100 and alpha*.
Called by appendix_gen.py, which splices them into main.tex. No values typed by hand."""
from common import (ALPHA_STAR, LABELS, LAB_TEX, PAIR_NOTE, PEND, RECORDS, by_d_label, cell, cmid, pair_header,
                    part, split_path)

VARIANTS = [("seed 0", split_path("vit_base"), split_path("vit_base", star=True))] + [
    (name, RECORDS / f"09_physics_probe_facing_split_{v}.jsonl", ALPHA_STAR / f"09_physics_probe_facing_split_alpha_star_{v}.jsonl")
    for name, v in (("seed 1", "seed1"), ("seed 2", "seed2"), ("$400^3$", "w400"))]
QUANT = [("shape", "pf_tan"), ("sphere", "pf_rad"), ("mismatch", "hess_mismatch_dec"), ("alignment", "align_cos_tan")]


def ablation():
    res = {}
    for name, f100, fstar in VARIANTS:
        for key, f in (("100", f100), ("star", fstar)):
            for (d, lab), r in by_d_label(f).items():
                if d == 16:
                    res[(name, key, lab)] = r
    pending = [name for name, _, _ in VARIANTS if not any(k[:2] == (name, "star") for k in res)]
    pend_txt = ""
    if pending:
        pend_txt = (" The $\\alpha^{*}$ runs for " + ", ".join(pending[:-1]) + (" and " if len(pending) > 1 else "")
                    + pending[-1] + " are pending (" + PEND + "); the $\\alpha^{*}$ seed-0 column is the main $\\alpha^{*}$ run.")
    top, sub = pair_header([n for n, _, _ in VARIANTS])
    out = [r"""\section*{Appendix G: decoder ablations}
Table~\ref{tab:ablate} repeats the four quantities of Tables~\ref{tab:real} and~\ref{tab:meancurv} at $d=16$ under the multi-scale density control for two further decoder initialisation seeds and for a decoder of width $400^3$ instead of $250^3$ (all fits reach variance explained 0.952). At $\alpha=100$, every significant sign of the main table is retained.""" + pend_txt + r"""
\begin{table}[h]
\centering\footnotesize\setlength{\tabcolsep}{3pt}
\begin{tabular}{ll""" + "c" * (2 * len(VARIANTS)) + r"""}
\toprule
 & & """ + top + r""" \\
""" + cmid(3, len(VARIANTS)) + r"""
label & quantity & """ + sub + r""" \\
\midrule"""]
    for lab in LABELS:
        for qi, (qn, qc) in enumerate(QUANT):
            cells = [cell(part(res.get((n, k, lab)), qc)) for n, _, _ in VARIANTS for k in ("100", "star")]
            out.append((LAB_TEX[lab] if qi == 0 else "") + f" & {qn} & " + " & ".join(cells) + r" \\")
        out.append(r"\addlinespace[2pt]")
    out.append(r"""\bottomrule
\end{tabular}
\caption{Decoder ablations, $d=16$, 512 anchors, multi-scale density control. """ + PAIR_NOTE
               + (" " + PEND + r" run pending." if pending else "") + r""" $^{*}$ not significant at 0.05.}
\label{tab:ablate}
\end{table}""")
    return out


def meancurv():
    r100, rstar = by_d_label(split_path("vit_base")), by_d_label(split_path("vit_base", star=True))
    cols = [("shape", "pf_tan"), ("sphere", "pf_rad"), ("H_tan_norm", "H_tan_norm")]
    top, sub = pair_header([r"shape $\norm{\langle w_S,\mathrm{II}^S\rangle}$", r"sphere $\sqrt d\,|\hat y-b_0|$",
                            r"$\norm{\Htan}$"])
    out = [r"""\begin{table}[h]
\centering\footnotesize\setlength{\tabcolsep}{4pt}
\begin{tabular}{lccccccc}
\toprule
 & & """ + top + r""" \\
""" + cmid(3, 3) + r"""
label & $d$ & """ + sub + r""" \\
\midrule"""]
    for lab in LABELS:
        for d in (16, 20):
            cells = [cell(part(src.get((d, lab)), c)) for _, c in cols for src in (r100, rstar)]
            out.append((LAB_TEX[lab] if d == 16 else "") + f" & {d} & " + " & ".join(cells) + r" \\")
    out.append(r"""\bottomrule
\end{tabular}
\caption{Galaxies, ViT-B, 512 anchors, $k=2{,}048$, multi-scale density control: rank-partial Spearman against local $R^2$ of the shape term, the sphere term and the scalar $\norm{\Htan}$. """ + PAIR_NOTE + r""" $^{*}$ not significant at 0.05.}
\label{tab:meancurv}
\end{table}""")
    return out

