"""Generate the appendix LaTeX from the records and splice it into main.tex between markers. No values typed by hand.

Appendices A and B are built here, C in counterfactual_gen.py, the Appendix D table and Appendix G in ablation_gen.py.
Every table shows the probe at alpha = 100 and at the tuned alpha* (probes/alpha_star.py) side by side.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import alpha_star_table_gen as astar  # noqa: E402
from ablation_gen import ablation, meancurv  # noqa: E402
from common import (ALPHA_STAR, ENCODERS, LAB_TEX, LAB_WORD, LABELS, PAIR_NOTE, PAPER, PEND, RECORDS, A100, ASTAR,  # noqa: E402
                    by_d_label, cell, claim, cmid, pair_header, part, rows, sig, split_path, splice, word, xfit_star_path)
from counterfactual_gen import appendix_c  # noqa: E402
from table_main_gen import main_rows  # noqa: E402

DEC, ALIGN = astar.DEC, astar.ALIGN
XF = [(DEC, "fitA_scoreB"), (DEC, "fitB_scoreA"), (ALIGN, "fitA_scoreB"), (ALIGN, "fitB_scoreA")]
XF_HEAD = (r" & & \multicolumn{4}{c}{mismatch, cross-fit} & \multicolumn{4}{c}{alignment, cross-fit} & \multicolumn{2}{c}{Hess.\ split cos}",
           r" & & \multicolumn{2}{c}{A$\to$B} & \multicolumn{2}{c}{B$\to$A} & \multicolumn{2}{c}{A$\to$B} & \multicolumn{2}{c}{B$\to$A} & \multicolumn{2}{c}{p50}")
XF_NOTE = (r"A$\to$B: label Hessian fitted on half A of each neighbourhood, local $R^2$ scored on half B. ")


def _xf_cells(x):
    if x is None:
        return [PEND] * 5
    return [cell(x["columns"][c].get(k)) for c, k in XF] + [f"${x['hessian_split_half_cos_p25_p50_p75'][1]:+.2f}$"]


def _pairs(a, b):
    return [v for pair in zip(a, b) for v in pair]


def _pend_note(missing):
    return (r" The cross-fitted $\alpha^{*}$ runs are pending (" + PEND + ").") if missing else ""


def appendix_a():
    xf100 = by_d_label(RECORDS / "09_physics_probe_facing_split_xfit.jsonl", "xfit")
    xfs = by_d_label(xfit_star_path("vit_base"), "xfit")
    al = by_d_label(RECORDS / "09_physics_probe_facing_split_alpha1.jsonl")
    main100, mainst = by_d_label(split_path("vit_base")), by_d_label(split_path("vit_base", star=True))
    if not (xf100 or al):
        return []
    out = [r"""\section*{Appendix A: sensitivity of the mismatch and sphere columns}
Cross-fitting: each 2{,}048-patch is split at random into halves; $\operatorname{Hess}_M y$ is fitted on one half and local $R^2$ scored on the other (both directions shown), so the Hessian estimate and the outcome share no rows. The split-half cosine between the two Hessian estimates is the reliability of the estimate. Weak ridge: the probe refit at $\alpha=1$ instead of 100 (global out-of-sample $R^2$ rises by 0.14 to 0.16), which substantially reduces the shrinkage of extreme predictions; the sphere term is recomputed from that probe and shown next to its value at $\alpha=100$ and at the tuned $\alpha^{*}$ (Appendix~B).""" + _pend_note(not xfs) + r"""
\begin{table}[h]
\centering\scriptsize\setlength{\tabcolsep}{2.4pt}
\begin{tabular}{ll""" + "c" * 13 + r"""}
\toprule
""" + XF_HEAD[0] + r""" & \multicolumn{3}{c}{sphere} \\
""" + cmid(3, 5) + r"""\cmidrule(lr){13-15}
""" + XF_HEAD[1] + r""" & & & \\
label & $d$ & """ + " & ".join([A100, ASTAR] * 5) + rf""" & {A100} & 1 & {ASTAR} \\
\midrule"""]
    for lab in LABELS:
        for d in (16, 20):
            sph = [cell(part(src.get((d, lab)), "pf_rad")) for src in (main100, al, mainst)]
            out.append(f"{LAB_TEX[lab] if d == 16 else ''} & {d} & "
                       + " & ".join(_pairs(_xf_cells(xf100.get((d, lab))), _xf_cells(xfs.get((d, lab))))) + " & " + " & ".join(sph) + r" \\")
    out.append(r"""\bottomrule
\end{tabular}
\caption{ViT-B: cross-fitted mismatch and alignment partials (multi-scale control), split-half reliability of the label Hessian, and the sphere-term partial at $\alpha=100$, under a weak-ridge probe ($\alpha=1$) and at $\alpha^{*}$. """ + XF_NOTE + PAIR_NOTE + (r" " + PEND + r" run pending." if not xfs else "") + r""" $^{*}$ Not significant at 0.05.}
\label{tab:sens}
\end{table}""")
    return out


def _boot_rows():
    out = {}
    for name, stem in ENCODERS:
        for r in rows(ALPHA_STAR / f"11_review_robustness_alpha_star_{stem}.jsonl"):
            if r.get("row") == "result":
                out[(name, r["label"], r["alpha_mode"])] = r
    return out


def appendix_b_boot(br):
    if not br:
        return []
    cs = astar.cells()
    bar = {"published": astar.claim_bar(cs, "dec_100"), "alpha_star": astar.claim_bar(cs, "dec_star")}
    n_boot = next((r["n_boot"] for r in rows(ALPHA_STAR / "11_review_robustness_alpha_star_vit_base.jsonl") if r.get("row") == "environment"), None)
    body = []
    for lab in LABELS:
        counted = {m: 0 for m in bar}
        for name, _ in ENCODERS:
            cells = []
            for mode in ("published", "alpha_star"):
                r = br.get((name, lab, mode))
                if r is None:
                    cells += [PEND, PEND]
                    continue
                v, b = r["partials"]["published_controls"][DEC], r["bootstrap"]["32"][DEC]
                hit = v["partial"] < 0 and b["excludes_zero"]
                counted[mode] += hit
                cells += [cell(v), f"$[{b['lo']:+.2f}, {b['hi']:+.2f}]" + (r"^{\dagger}" if hit else "") + "$"]
            body.append(f"{LAB_TEX[lab] if name == ENCODERS[0][0] else ''} & {name} & " + " & ".join(cells) + r" \\")
        verdict = []
        for mode in ("published", "alpha_star"):
            v = bar[mode][lab]
            claim(v["count"] == counted[mode], f"claim-bar count for {lab} ({mode}) matches the interval table")
            verdict.append(rf"\multicolumn{{2}}{{c}}{{{v['count']} of {v['of']}: " + {True: "holds", False: "does not hold", None: "pending"}[v["holds"]] + "}")
        body.append(r" & \emph{claim bar} & " + " & ".join(verdict) + r" \\")
        body.append(r"\addlinespace[2pt]")
    star, old = bar["alpha_star"], bar["published"]
    claim(all(v["holds"] is not None for v in star.values()), "the claim bar is decided for every label at alpha*")
    held = [LAB_WORD[lab] + f" ({word(star[lab]['count'])} of five)" for lab in LABELS if star[lab]["holds"]]
    failed = [LAB_WORD[lab] + f" ({word(star[lab]['count'])})" for lab in LABELS if not star[lab]["holds"]]
    claim([lab for lab in LABELS if star[lab]["holds"]] == ["mag_r", "photo_z"],
          "at alpha* the bar holds for magnitude and redshift only, as this paragraph and Section 4 of main.tex say")
    head = pair_header([r"$\alpha=100$", r"$\alpha^{*}$"])[0]
    return [r"""
\paragraph{Block bootstrap and the claim bar.}
Overlapping neighbourhoods make anchors dependent. Table~\ref{tab:boot} gives, for the mismatch partial at $d=16$, the 95\% percentile interval of a cluster bootstrap: the 512 anchors are cut into 32 blocks by average-linkage clustering on neighbourhood overlap, and blocks are resampled with replacement (""" + f"{n_boot:,}".replace(",", "{,}") + r""" resamples). Before any $\alpha^{*}$ mismatch was computed we fixed the bar for a claim: the mismatch association holds for a label if its partial is negative and its interval excludes zero in at least three of the five encoders. At $\alpha^{*}$ it holds for """ + " and ".join(held) + ", and not for " + " or ".join(failed) + r"""; at $\alpha=100$ the counts are """ + ", ".join(word(old[lab]["count"]) for lab in LABELS[:-1]) + " and " + word(old[LABELS[-1]]["count"]) + r""".

\begin{table}[h]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{llcccc}
\toprule
 & & """ + head + r""" \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
label & encoder & partial & 95\% interval & partial & 95\% interval \\
\midrule"""] + body + [r"""\bottomrule
\end{tabular}
\caption{Mismatch $\norm{\Delta}_g$ at $d=16$: rank-partial Spearman with local $R^2$ (multi-scale control) and its 32-block bootstrap 95\% interval, at $\alpha=100$ and at $\alpha^{*}$. $^{\dagger}$ Negative with the interval excluding zero; the claim bar counts these per label (holds at three of five). $^{*}$ Permutation $p > 0.05$.}
\label{tab:boot}
\end{table}"""]


def appendix_b():
    er, es, ex, exs, ve = {}, {}, {}, {}, {}
    for name, stem in ENCODERS:
        for (d, lab), r in by_d_label(split_path(stem)).items():
            if d == 16:
                er[(name, lab)] = r
        for (d, lab), r in by_d_label(split_path(stem, star=True)).items():
            if d == 16:
                es[(name, lab)] = r
        for dst, path in ((ex, split_path(stem)), (exs, xfit_star_path(stem))):
            for (d, lab), r in by_d_label(path, "xfit").items():
                if d == 16:
                    dst[(name, lab)] = r
        for r in rows(split_path(stem)):
            if r.get("row") == "fit" and r.get("d") == 16:
                ve[name] = r["var_explained"]
    have = [n for n, _ in ENCODERS if any((n, lab) in er for lab in LABELS)]
    if len(have) <= 1:
        return []
    real = main_rows(rows(split_path("vit_base")), cols=[DEC, ALIGN], star=rows(split_path("vit_base", star=True)))
    p = lambda src, n, lab, c: part(src[(n, lab)], c)  # noqa: E731
    zm = ("mag_r", "photo_z")
    mm = [p(er, n, lab, DEC)["partial"] for lab in zm for n in have if (n, lab) in er]
    mms = [p(es, n, lab, DEC)["partial"] for lab in zm for n in have if (n, lab) in es]
    mmx = [ex[(n, lab)]["columns"][DEC][k]["partial"] for lab in zm for n in have if (n, lab) in ex for k in ("fitA_scoreB", "fitB_scoreA")]
    al_mag = [p(er, n, "mag_r", ALIGN)["partial"] for n in have if (n, "mag_r") in er]
    al_mag_s = [p(es, n, "mag_r", ALIGN)["partial"] for n in have if (n, "mag_r") in es]
    n_al_z = sum(sig(v) and v["partial"] > 0 for v in (p(er, n, "photo_z", ALIGN) for n in have if (n, "photo_z") in er))
    n_al_z_s = sum(sig(v) and v["partial"] > 0 for v in (p(es, n, "photo_z", ALIGN) for n in have if (n, "photo_z") in es))
    n_mm_sm = sum(sig(p(er, n, "stellar_mass", DEC)) for n in have if (n, "stellar_mass") in er)
    n_mm_sm_s = sum(sig(p(es, n, "stellar_mass", DEC)) for n in have if (n, "stellar_mass") in es)
    n_al_sm_s = sum(sig(p(es, n, "stellar_mass", ALIGN)) for n in have if (n, "stellar_mass") in es)
    vel = [f"{ve[n]:.3f}" for n in have if n in ve]
    claim(len(mm) == 2 * len(have) and max(mm) < 0, "mismatch negative for magnitude and redshift across all encoders")
    claim(len(mms) == 2 * len(have) and max(mms) < 0, "mismatch negative for magnitude and redshift across all encoders at alpha*")
    claim(len(mmx) > 0 and max(mmx) < 0, "cross-fitted mismatch negative for magnitude and redshift")
    claim(len(al_mag) == len(have) and min(al_mag) > 0
          and all(sig(p(er, n, "mag_r", ALIGN)) for n in have), "alignment positive and significant for magnitude across all encoders")
    claim(len(al_mag_s) == len(have) and min(al_mag_s) > 0
          and all(sig(p(es, n, "mag_r", ALIGN)) for n in have), "alignment positive and significant for magnitude across all encoders at alpha*")
    claim(not any(sig(p(er, n, "stellar_mass", ALIGN)) for n in have if (n, "stellar_mass") in er),
          "stellar-mass alignment nonsignificant across encoders")
    claim(n_mm_sm == 1, f"stellar-mass mismatch significant in only one main comparison (found {n_mm_sm})")
    claim(vel and [n for n in have if n in ve] == ["DINOv3", "CLIP-B", "ConvNeXt-B", "ViT-L"], "variance explained listed for the four further encoders, in the prose's order")
    top, sub = pair_header(["$d{=}16$", "$d{=}20$"] * 2)
    out = [r"""
\section*{Appendix B: Main and cross-encoder results}

\paragraph{Main results.}
Table~\ref{tab:real} reports the associations
between geometric mismatch, alignment and local
readout accuracy for ViT-B at $d=16$ and $d=20$.
Results use 512 anchors, $k=2{,}048$ neighbours
and the multi-scale density control.
Each table reports the probe at the pre-registered
$\alpha=100$ and at the tuned $\alpha^{*}$, chosen
per encoder and label by nested five-fold
cross-validation (one-standard-error rule) before
any geometry was computed at it; the chosen
values are in Table~\ref{tab:xenc}.

\begin{table}[h]
\centering
\footnotesize
\setlength{\tabcolsep}{3.4pt}
\begin{tabular}{lcccccccc}
\toprule
 & \multicolumn{4}{c}{mismatch $\norm{\Delta}_g$}
 & \multicolumn{4}{c}{alignment $\cos_g(\operatorname{Hess}_M y, K_S)$} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}
 & """ + top + r""" \\
label & """ + sub + r""" \\
\midrule"""] + real + [r"""\bottomrule
\end{tabular}
\caption{ViT-B: rank-partial Spearman correlations
with local $R^2$ under the multi-scale density
control. """ + PAIR_NOTE + r""" $^{*}$ Not significant at 0.05.
Shape, sphere and mean-curvature results
are reported in Appendix~D.}
\label{tab:real}
\end{table}

\paragraph{Across encoders.}
We repeat the geometric diagnostic at $d=16$
on the same 86{,}471 galaxies using four further
encoders from the Platonic Universe release:
DINOv3 ViT-B/16, CLIP ViT-B, ConvNeXt-B and
ViT-L (widths 768, 512, 1{,}024 and 1{,}024;
all unit-normalized).
A decoder of the same architecture and training
protocol is fitted per encoder (seed 0;
variance explained """ + ", ".join(vel[:-1]) + " and\n" + vel[-1] + r""", respectively). All analyses use
512 anchors, $k=2{,}048$ and the multi-scale
density control.

For magnitude and redshift, mismatch is
negatively associated with local $R^2$
across all """ + word(len(have)) + f""" encoders (${max(mm):+.2f}$ to ${min(mm):+.2f}$ at $\\alpha=100$,
${max(mms):+.2f}$ to ${min(mms):+.2f}$ at $\\alpha^{{*}}$;
cross-fitted at $\\alpha=100$, ${max(mmx):+.2f}$ to ${min(mmx):+.2f}$).
Alignment is positive and significant for
magnitude across all {word(len(have))} (${min(al_mag):+.2f}$ to ${max(al_mag):+.2f}$; ${min(al_mag_s):+.2f}$ to ${max(al_mag_s):+.2f}$ at $\\alpha^{{*}}$)
and for redshift across {word(n_al_z)} ({word(n_al_z_s)} at $\\alpha^{{*}}$).""" + r"""
Shape-term associations vary by encoder and
target, while smooth fraction shows less
consistent mismatch and alignment signals.
For stellar mass at $\alpha=100$, alignment is nonsignificant
across encoders and mismatch significant in
only """ + word(n_mm_sm) + r""" main comparison; at $\alpha^{*}$, alignment is significant in """ + word(n_al_sm_s) + r""" encoders and mismatch in """ + word(n_mm_sm_s) + r""", but no stellar-mass mismatch interval excludes zero (Table~\ref{tab:boot}). Thus, the
cross-anchor mismatch association varies by
target, even where the shape term improves
the local surrogate.

Table~\ref{tab:xenc} reports the full
cross-encoder results, including the probe's $\alpha$ and global
out-of-sample probe $R^2$ in the first rows
for each label. Table~\ref{tab:xencx}
reports cross-fitted mismatch and alignment
associations and split-half reliability of
the estimated label Hessian.
"""]
    br = _boot_rows()
    claim(br and not any(br[(n, "stellar_mass", "alpha_star")]["bootstrap"]["32"][DEC]["excludes_zero"] for n, _ in ENCODERS),
          "no stellar-mass mismatch interval excludes zero at alpha*")
    out += appendix_b_boot(br)
    top, sub = pair_header(have)
    out.append(r"""
\begin{table}[h]
\centering
\footnotesize
\setlength{\tabcolsep}{2pt}
\begin{tabular}{ll""" + "c" * (2 * len(have)) + r"""}
\toprule
 & & """ + top + r""" \\
""" + cmid(3, len(have)) + r"""
label & quantity & """ + sub + r""" \\
\midrule""")
    quant = [("shape", "pf_tan"), ("sphere", "pf_rad"), ("mismatch", DEC), ("alignment", ALIGN)]
    for lab in LABELS:
        alphas = _pairs(["100" if (n, lab) in er else PEND for n in have], [f"{es[(n, lab)]['alpha']:.2g}" if (n, lab) in es else PEND for n in have])
        out.append(LAB_TEX[lab] + r" & $\alpha$ & " + " & ".join(alphas) + r" \\")
        r2 = _pairs(*[[f"{src[(n, lab)]['global_oof_r2']:.2f}" if (n, lab) in src else PEND for n in have] for src in (er, es)])
        out.append(r" & global $R^2$ & " + " & ".join(r2) + r" \\")
        for qn, qc in quant:
            cells = _pairs(*[[cell(p(src, n, lab, qc)) if (n, lab) in src else PEND for n in have] for src in (er, es)])
            out.append(f" & {qn} & " + " & ".join(cells) + r" \\")
        out.append(r"\addlinespace[2pt]")
    out.append(r"""\bottomrule
\end{tabular}
\caption{Cross-encoder results at $d=16$:
the probe's ridge $\alpha$, global probe $R^2$ and rank-partial Spearman
correlations with local $R^2$ under the
multi-scale density control. """ + PAIR_NOTE + r"""
$^{*}$ Not significant at 0.05.}
\label{tab:xenc}
\end{table}

\begin{table}[h]
\centering
\scriptsize
\setlength{\tabcolsep}{2.6pt}
\begin{tabular}{ll""" + "c" * 10 + r"""}
\toprule
""" + XF_HEAD[0] + r""" \\
""" + cmid(3, 5) + r"""
""" + XF_HEAD[1] + r""" \\
encoder & label & """ + " & ".join([A100, ASTAR] * 5) + r""" \\
\midrule""")
    for n in have:
        for lab in LABELS:
            if (n, lab) not in ex:
                continue
            out.append(f"{n if lab == LABELS[0] else ''} & {LAB_TEX[lab]} & " + " & ".join(_pairs(_xf_cells(ex[(n, lab)]), _xf_cells(exs.get((n, lab))))) + r" \\")
        out.append(r"\addlinespace[2pt]")
    out.append(r"""\bottomrule
\end{tabular}
\caption{Cross-fitted mismatch and alignment
partials under the multi-scale density
control, with median split-half tensor
cosine for the estimated label Hessian. """ + XF_NOTE + PAIR_NOTE + (r" " + PEND + r" run pending." if not exs else "") + r"""
$^{*}$ Not significant at 0.05.}
\label{tab:xencx}
\end{table}""")
    return out


def _d16(path):
    return {lab: r for (d, lab), r in by_d_label(path).items() if d == 16}


def camera_ready_assoc():
    """The camera-ready's Appendix A block (between the APPENDIX AUTOGEN markers): the "Penalties and encoders"
    paragraph and Table tab:xenc, mismatch, alignment and sphere partials for five encoders at alpha = 100 and alpha*,
    the mismatch marked with its 32-block bootstrap interval and counted per label against the claim bar."""
    er = {(n, lab): r for n, stem in ENCODERS for lab, r in _d16(split_path(stem)).items()}
    es = {(n, lab): r for n, stem in ENCODERS for lab, r in _d16(split_path(stem, star=True)).items()}
    br = _boot_rows()
    names = [n for n, _ in ENCODERS]
    claim(all((n, lab) in er and (n, lab) in es for n in names for lab in LABELS), "every encoder and label has both probes")
    stars = sorted({f"{es[(n, lab)]['alpha']:.2g}" for n in names for lab in LABELS}, key=float)
    claim(stars == ["0.1", "0.32"], f"alpha* is 0.1 or 0.32 in every cell (found {stars})")
    claim(all(part(src[(n, lab)], DEC)["partial"] < 0 for src in (er, es) for n in names for lab in ("mag_r", "photo_z")),
          "the mismatch is negative for magnitude and redshift in all five encoders at both penalties")

    def dagger(n, lab, mode, v):
        r = br.get((n, lab, mode))
        claim(r is not None, f"bootstrap row for {n} {lab} {mode}")
        b, pv = r["bootstrap"]["32"][DEC], r["partials"]["published_controls"][DEC]
        claim(abs(pv["partial"] - v["partial"]) < 5e-3, f"bootstrap row partial equals the split record's ({n} {lab} {mode})")
        return bool(b["excludes_zero"])

    def mark(v, dag=False):
        marks = ("*" if v["p"] > 0.05 else "") + (r"\dagger" if dag else "")
        return f"${v['partial']:+.2f}" + (f"^{{{marks}}}" if marks else "") + "$"

    out = [r"""\paragraph{Penalties and encoders.}
Tables~\ref{tab:xenc} and~\ref{tab:floor} give the probe at the pre-registered
$\alpha=100$ and at the tuned $\alpha^{*}$, chosen
per encoder and label by nested five-fold
cross-validation (one-standard-error rule) before
any geometry was computed at it; $\alpha^{*}$ is """ + " or ".join(stars) + r""" in every cell.
Table~\ref{tab:xenc} holds the ViT-B analysis at $d=16$
and repeats it with four further encoders from the Platonic Universe release:
DINOv3 ViT-B/16, CLIP ViT-B, ConvNeXt-B and
ViT-L (widths 768, 512, 1{,}024 and 1{,}024;
all unit-normalized), each with a decoder of the same architecture and training
protocol (seed 0).
For magnitude and redshift the mismatch is
negatively associated with local $R^2$
in all """ + word(len(names)) + r""" encoders at both penalties; most of this association is the label-Hessian noise floor (Appendix~B).

\begin{table}[h]
\centering
\scriptsize
\setlength{\tabcolsep}{1.3pt}
\begin{tabular}{ll*{""" + str(2 * len(names)) + r"""}{c}@{\hspace{5pt}}cc}
\toprule
 & & """ + pair_header(names + [r"$^{\dagger}$ count"])[0] + r""" \\
""" + cmid(3, len(names) + 1) + r"""
label & quantity & """ + pair_header(names + [""])[1] + r""" \\
\midrule"""]
    for lab in LABELS:
        mm, cnt = [], []
        for mode, src in (("published", er), ("alpha_star", es)):
            neg = pos = 0
            for n in names:
                v = part(src[(n, lab)], DEC)
                dag = dagger(n, lab, mode, v)
                neg += dag and v["partial"] < 0
                pos += dag and v["partial"] > 0
            cnt.append(f"{neg}/{pos}")
        for n in names:
            for mode, src in (("published", er), ("alpha_star", es)):
                v = part(src[(n, lab)], DEC)
                mm.append(mark(v, dagger(n, lab, mode, v)))
        out.append(f"{LAB_TEX[lab]} & mismatch & " + " & ".join(mm + cnt) + r" \\")
        for qn, qc in (("alignment", ALIGN), ("sphere", "pf_rad")):
            cells = [mark(part(src[(n, lab)], qc)) for n in names for src in (er, es)]
            out.append(f" & {qn} & " + " & ".join(cells) + r" & & \\")
        out.append(r"\addlinespace[2pt]")
    out[-1] = r"\bottomrule"
    out.append(r"""\end{tabular}
\caption{Across encoders, $d=16$, 512 anchors: rank-partial Spearman correlation with local $R^2$, under the
multi-scale density control, of the mismatch $\norm{\Delta}_g$, the alignment $\langle H,K_S\rangle_g/(\norm{H}_g\norm{K_S}_g)$ and the size $\norm{K_{\mathrm{sph}}}_g=\sqrt d\,|\hat y-b_0|$ of the sphere term. """ + PAIR_NOTE + r"""
$^{*}$ Not significant at 0.05. $^{\dagger}$ For the mismatch, the 95\% percentile interval of a cluster bootstrap excludes zero (the anchors cut into 32 blocks by average-linkage clustering on neighbourhood overlap, 2{,}000 resamples). The last pair counts the encoders whose mismatch partial is negative ($-$), and positive ($+$), with $^{\dagger}$. Before any $\alpha^{*}$ mismatch was computed we fixed the bar for a claim at three negatives of five.}
\label{tab:xenc}
\end{table}""")
    return out


def main():
    """Splice the camera-ready's Appendix A block into main.tex. The earlier appendices (appendix_a, appendix_b,
    appendix_c, meancurv, ablation) are kept for their guard tests; the camera-ready condensed them away."""
    path = PAPER / "latex" / "main.tex"
    s = path.read_text()
    out = camera_ready_assoc()
    s = splice(s, "% BEGIN APPENDIX AUTOGEN", "% END APPENDIX AUTOGEN", "\n".join(out) + "\n")
    path.write_text(s)
    print("appendix spliced:", len(out), "lines")


if __name__ == "__main__":
    main()
