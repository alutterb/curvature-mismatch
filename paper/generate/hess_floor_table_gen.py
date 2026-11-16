"""Appendix H table: the label-Hessian noise floor and the floor-corrected columns, from the hess-denoise records.

Reads the ten `09_physics_probe_facing_split_denoise_{alpha100,alphastar}_<encoder>.jsonl` records
(curvature-experiment/results/hess-denoise/records/, or HESS_DENOISE_DIR), the same files behind
curvature-experiment/results/hess-denoise/TABLE.md, and splices one table into main.tex between
`% BEGIN HESSFLOOR AUTOGEN` and `% END HESSFLOOR AUTOGEN`. No values typed by hand.

Columns (rank-partial Spearman with local R^2, multi-scale density control, at alpha = 100 and alpha*):
plain mismatch ||H - K||, the HC2 floor-corrected ||H||^2, the cross-fit product <H_A, H_B>,
the floor-free gain Gamma = 2<H,K> - ||K||^2 and the capture Gamma/||H||^2_HC2. Marks follow the paper: * not
significant at 0.05 (permutation), dagger = 32-block bootstrap interval excludes zero (either side).
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ENCODERS, LAB_TEX, LABELS, PAIR_NOTE, PAPER, RECORDS, A100, ASTAR, by_d_label, claim, cmid,  # noqa: E402
                    pair_header, split_path, splice, xfit_star_path)

DENOISE = Path(os.environ.get("HESS_DENOISE_DIR")
               or PAPER.parent / "curvature-experiment" / "results" / "hess-denoise" / "records").resolve()
PROBES = (("alpha100", A100), ("alphastar", ASTAR))
# (title, accessor) in table order; each accessor returns the partial dict of a denoise row
COLS = (
    (r"plain $\norm{\Delta}$", lambda r: r["plain_partials"]["hess_mismatch_dec"]),
    (r"$\norm{H}^2{-}\mathrm{floor}$", lambda r: r["floor"]["partials"]["hess_sq_hc2"]),
    (r"$\langle H_A,H_B\rangle$", lambda r: r["xfit"]["partials"]["xfit_hess_sq"]),
    (r"gain $\Gamma$", lambda r: r["floor"]["partials"]["gamma_full"]),
    (r"capture", lambda r: r["floor"]["partials"]["capture"]),
)


def label_rows(path):
    """All four labels' denoise rows of one record file."""
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return {r["label"]: r for r in rows if r.get("row") == "denoise"}


def load_all():
    out = {}
    for enc, key in ENCODERS:
        for probe, _ in PROBES:
            path = DENOISE / f"09_physics_probe_facing_split_denoise_{probe}_{key}.jsonl"
            if path.exists():
                for lab, r in label_rows(path).items():
                    out[(enc, probe, lab)] = r
    return out


def cell(p):
    if p is None or p.get("undefined"):
        return "--"
    v = p["partial"]
    marks = ""
    if p["p"] is None or p["p"] > 0.05:
        marks += "*"
    if p["boot"].get("excludes_zero"):
        marks += r"\dagger"
    return f"${v:+.2f}" + (f"^{{{marks}}}" if marks else "") + "$"


def counts(cells):
    """'a / b': encoders whose partial is negative, and positive, with the interval excluding zero."""
    neg = sum(1 for p in cells if p is not None and p["partial"] < 0 and p["boot"].get("hi", 0) < 0)
    pos = sum(1 for p in cells if p is not None and p["partial"] > 0 and p["boot"].get("lo", 0) > 0)
    return f"{neg} / {pos}"


def table(data):
    n = len(COLS)
    head1 = " & & " + " & ".join(r"\multicolumn{2}{c}{" + t + "}" for t, _ in COLS) + r" \\"
    head2 = "label & encoder & " + " & ".join(f"{A100} & {ASTAR}" for _ in COLS) + r" \\"
    out = [r"\begin{table}[h]", r"\centering\scriptsize\setlength{\tabcolsep}{1.3pt}",
           r"\begin{tabular}{ll" + "c" * (2 * n) + "}", r"\toprule", head1, cmid(3, n, 2), head2, r"\midrule"]
    for lab in LABELS:
        for i, (enc, _) in enumerate(ENCODERS):
            cells = []
            for _, get in COLS:
                for probe, _ in PROBES:
                    r = data.get((enc, probe, lab))
                    cells.append(cell(get(r)) if r is not None else "--")
            out.append((LAB_TEX[lab] if i == 0 else "") + f" & {enc} & " + " & ".join(cells) + r" \\")
        cnt = []
        for _, get in COLS:
            for probe, _ in PROBES:
                cnt.append(counts([get(data[(enc, probe, lab)]) for enc, _ in ENCODERS if (enc, probe, lab) in data]))
        out.append(r" & \emph{$-$ / $+$ with $\dagger$} & " + " & ".join(cnt) + r" \\")
        out.append(r"\addlinespace[2pt]")
    out += [r"\bottomrule", r"\end{tabular}",
            r"\caption{Additional analyses, $d=16$, 512 anchors, multi-scale density control: rank-partial Spearman with "
            r"local $R^2$ of the pre-registered mismatch $\norm{\Delta}$ (plain norm), with $H=\operatorname{Hess}_M y$, the HC2 floor-corrected squared norm $\norm{H}^2-\widehat{\mathrm{floor}}$, the "
            r"cross-fit product $\langle H_A,H_B\rangle_g$ of the two half-patch fits, the floor-free gain "
            r"$\Gamma=2\langle H,K\rangle_g-\norm{K}_g^2$ and the capture $\Gamma/(\norm{H}^2-\widehat{\mathrm{floor}})$ "
            r"(Appendix~H). The count row gives the encoders (of five) whose partial is negative ($-$), and positive ($+$), "
            r"with the 32-block bootstrap interval (2{,}000 resamples) excluding zero; the paper's claim bar is three "
            r"negatives. " + PAIR_NOTE + r" $^{*}$ Not significant at 0.05. $^{\dagger}$ Interval excludes zero.}",
            r"\label{tab:floor}", r"\end{table}"]
    return out


def check_lines(data):
    """Counts used by the main text, one line per (column, probe, label)."""
    for t, get in COLS:
        for probe, name in PROBES:
            for lab in LABELS:
                cells = [get(data[(enc, probe, lab)]) for enc, _ in ENCODERS if (enc, probe, lab) in data]
                print(f"{t:34s} {name:12s} {lab:16s} neg/pos with dagger: {counts(cells)}  "
                      f"partials: " + " ".join(f"{p['partial']:+.2f}" for p in cells))


# The camera-ready table: the two floor-free columns, rows per label, encoders as column pairs, and the label
# Hessian's split-half cosine (a property of the label, the same for both probes).
CR_ROWS = COLS[1:3]


def split_cos():
    """{(encoder, label): median split-half cosine of the label Hessian} from the d = 16 cross-fit rows at alpha = 100,
    checked against the alpha* cross-fit rows where they exist."""
    out = {}
    for enc, stem in ENCODERS:
        src = RECORDS / "09_physics_probe_facing_split_xfit.jsonl" if stem == "vit_base" else split_path(stem)
        a100 = {lab: r for (d, lab), r in by_d_label(src, "xfit").items() if d == 16}
        star = {lab: r for (d, lab), r in by_d_label(xfit_star_path(stem), "xfit").items() if d == 16}
        for lab, r in a100.items():
            v = r["hessian_split_half_cos_p25_p50_p75"][1]
            if lab in star:
                claim(abs(star[lab]["hessian_split_half_cos_p25_p50_p75"][1] - v) < 5e-3,
                      f"the split cosine does not depend on the probe ({enc} {lab})")
            out[(enc, lab)] = v
    return out


def camera_ready_table(data, cos):
    names = [enc for enc, _ in ENCODERS]
    claim(all((enc, probe, lab) in data for enc in names for probe, _ in PROBES for lab in LABELS),
          "every encoder, probe and label has a denoise row")
    claim(all((enc, lab) in cos for enc in names for lab in LABELS), "every encoder and label has a split cosine")
    out = [r"\begin{table}[h]", r"\centering\scriptsize\setlength{\tabcolsep}{1.3pt}",
           r"\begin{tabular}{ll*{" + str(2 * len(names)) + r"}{c}@{\hspace{5pt}}cc}", r"\toprule",
           " & & " + pair_header(names + [r"$^{\dagger}$ count"])[0] + r" \\", cmid(3, len(names) + 1),
           "label & quantity & " + pair_header(names + [""])[1] + r" \\", r"\midrule"]
    for lab in LABELS:
        for i, (title, get) in enumerate(CR_ROWS):
            cells = [cell(get(data[(enc, probe, lab)])) for enc in names for probe, _ in PROBES]
            cnt = [counts([get(data[(enc, probe, lab)]) for enc in names]).replace(" ", "") for probe, _ in PROBES]
            out.append((LAB_TEX[lab] if i == 0 else "") + f" & {title} & " + " & ".join(cells + cnt) + r" \\")
        out.append(r" & split cos & " + " & ".join(r"\multicolumn{2}{c}{" + f"${cos[(enc, lab)]:+.2f}$" + "}"
                                                     for enc in names) + r" & & \\")
        out.append(r"\addlinespace[2pt]")
    out[-1] = r"\bottomrule"
    out += [r"\end{tabular}",
            r"\caption{Association with local $R^2$ once the noise floor is removed, $d=16$, 512 anchors, multi-scale "
            r"density control: rank-partial Spearman of the label-Hessian norm less its HC2 floor, "
            r"$\norm{H}_g^2-\widehat{\mathrm{floor}}$, and of the cross-fit product $\langle H_A,H_B\rangle_g$ of the two "
            r"half-patch fits. Split cos is the median cosine between $H_A$ and $H_B$; it does not depend on the probe. "
            r"Column pairs, marks, counts and the bar as in Table~\ref{tab:xenc}.}",
            r"\label{tab:floor}", r"\end{table}"]
    return out


def main():
    """`--check` prints the counts the main text cites; otherwise splice the camera-ready table into main.tex. The
    earlier five-column layout (`table`) is kept for reference."""
    data = load_all()
    if "--check" in sys.argv:
        check_lines(data)
        return
    path = PAPER / "latex" / "main.tex"
    s = path.read_text()
    out = camera_ready_table(data, split_cos())
    s = splice(s, "% BEGIN HESSFLOOR AUTOGEN", "% END HESSFLOOR AUTOGEN", "\n".join(out) + "\n", "\\end{document}")
    path.write_text(s)
    print("hess floor table spliced:", len(out), "lines from", len(data), "cells")


if __name__ == "__main__":
    main()
