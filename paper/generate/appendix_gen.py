"""The camera-ready's Appendix A block, from the records, spliced into main.tex
between % BEGIN APPENDIX AUTOGEN and % END APPENDIX AUTOGEN. No values typed by hand.
The block is the "Penalties and encoders" paragraph and Table tab:xenc: the mismatch, alignment and sphere partials of
five encoders at alpha = 100 and alpha*, the mismatch marked with its 32-block bootstrap interval and counted per
label against the claim bar.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from common import ENCODERS, LAB_TEX, LABELS, by_d_label, claim, cmid, pair_header, part, rows, splice, split_path, word  # noqa: E402


DEC, ALIGN, SPHERE = "hess_mismatch_dec", "align_cos_tan", "pf_rad"
MODES = ("published", "alpha_star")  # alpha = 100, alpha*
TAIL = (r"""\end{tabular}
\caption{Across encoders, $d=16$, 512 anchors: rank-partial Spearman correlation with local $R^2$, under the
multi-scale density control, of the mismatch $\norm{\Delta}_g$, the alignment $\langle H,K_S\rangle_g/(\norm{H}_g\norm{K_S}_g)$ and the size $\norm{K_{\mathrm{sph}}}_g=\sqrt d\,|\hat y-b_0|$ of the sphere term. """
        + common.PAIR_NOTE + r"""
$^{*}$ Not significant at 0.05. $^{\dagger}$ For the mismatch, the 95\% percentile interval of a cluster bootstrap excludes zero (the anchors cut into 32 blocks by average-linkage clustering on neighbourhood overlap, 2{,}000 resamples). The last pair counts the encoders whose mismatch partial is negative ($-$), and positive ($+$), with $^{\dagger}$. Before any $\alpha^{*}$ mismatch was computed we fixed the bar for a claim at three negatives of five.}
\label{tab:xenc}
\end{table}""")


def cell(v, dagger=False):
    marks = ("*" if v["p"] > 0.05 else "") + (r"\dagger" if dagger else "")
    sup = f"^{{{marks}}}" if marks else ""
    return f"${v['partial']:+.2f}{sup}$"


def count(partials):
    """Daggered mismatch partials: negative / positive."""
    neg = sum(p < 0 for p in partials)
    pos = sum(p > 0 for p in partials)
    return f"{neg}/{pos}"


def load():
    split = {}  # (encoder, label, mode) -> d = 16 result row
    boot = {}  # (encoder, label, mode) -> bootstrap result row
    for name, stem in ENCODERS:
        for mode, star in zip(MODES, (False, True)):
            for (d, lab), r in by_d_label(split_path(stem, star)).items():
                if d == 16:
                    split[name, lab, mode] = r
        for r in rows(common.ALPHA_STAR / f"11_review_robustness_alpha_star_{stem}.jsonl"):
            if r.get("row") == "result":
                boot[name, r["label"], r["alpha_mode"]] = r
    return split, boot


def block():
    split, boot = load()
    names = [name for name, _ in ENCODERS]
    keys = [(n, lab, mode) for n in names for lab in LABELS for mode in MODES]
    claim(all(k in split for k in keys), "every encoder and label has both probes")
    stars = sorted({f"{split[n, lab, 'alpha_star']['alpha']:.2g}" for n in names for lab in LABELS}, key=float)
    claim(stars == ["0.1", "0.32"], f"alpha* is 0.1 or 0.32 in every cell (found {stars})")
    claim(all(part(split[n, lab, mode], DEC)["partial"] < 0
              for n in names for lab in ("mag_r", "photo_z") for mode in MODES),
          "the mismatch is negative for magnitude and redshift in all five encoders at both penalties")

    dagger = {}
    for n, lab, mode in keys:
        b = boot.get((n, lab, mode))
        claim(b is not None, f"bootstrap row for {n} {lab} {mode}")
        b_partial = b["partials"]["published_controls"][DEC]["partial"]
        split_partial = part(split[n, lab, mode], DEC)["partial"]
        claim(abs(b_partial - split_partial) < 5e-3, f"bootstrap row partial equals the split record's ({n} {lab} {mode})")
        dagger[n, lab, mode] = bool(b["bootstrap"]["32"][DEC]["excludes_zero"])

    head = rf"""\paragraph{{Penalties and encoders.}}
Tables~\ref{{tab:xenc}} and~\ref{{tab:floor}} give the probe at the pre-registered
$\alpha=100$ and at the tuned $\alpha^{{*}}$, chosen
per encoder and label by nested five-fold
cross-validation (one-standard-error rule) before
any geometry was computed at it; $\alpha^{{*}}$ is {" or ".join(stars)} in every cell.
Table~\ref{{tab:xenc}} holds the ViT-B analysis at $d=16$
and repeats it with four further encoders from the Platonic Universe release:
DINOv3 ViT-B/16, CLIP ViT-B, ConvNeXt-B and
ViT-L (widths 768, 512, 1{{,}}024 and 1{{,}}024;
all unit-normalized), each with a decoder of the same architecture and training
protocol (seed 0).
For magnitude and redshift the mismatch is
negatively associated with local $R^2$
in all {word(len(names))} encoders at both penalties; most of this association is the label-Hessian noise floor (Appendix~B).

\begin{{table}}[h]
\centering
\scriptsize
\setlength{{\tabcolsep}}{{1.3pt}}
\begin{{tabular}}{{ll*{{{2 * len(names)}}}{{c}}@{{\hspace{{5pt}}}}cc}}
\toprule
 & & {pair_header(names + [r"$^{\dagger}$ count"])[0]} \\
{cmid(3, len(names) + 1)}
label & quantity & {pair_header(names + [""])[1]} \\
\midrule"""

    chunks = [head]
    for lab in LABELS:
        cols = [(n, lab, mode) for n in names for mode in MODES]
        mismatch = [cell(part(split[k], DEC), dagger[k]) for k in cols]
        alignment = [cell(part(split[k], ALIGN)) for k in cols]
        sphere = [cell(part(split[k], SPHERE)) for k in cols]
        counts = [count([part(split[n, lab, mode], DEC)["partial"] for n in names if dagger[n, lab, mode]])
                  for mode in MODES]
        chunks.append(f"{LAB_TEX[lab]} & mismatch & " + " & ".join(mismatch + counts) + r" \\")
        chunks.append(" & alignment & " + " & ".join(alignment) + r" & & \\")
        chunks.append(" & sphere & " + " & ".join(sphere) + r" & & \\")
        chunks.append(r"\addlinespace[2pt]")
    chunks[-1] = r"\bottomrule"
    chunks.append(TAIL)
    return chunks


def main():
    tex = common.PAPER / "latex" / "main.tex"
    chunks = block()
    text = splice(tex.read_text(), "% BEGIN APPENDIX AUTOGEN", "% END APPENDIX AUTOGEN", "\n".join(chunks) + "\n")
    tex.write_text(text)
    print(f"appendix spliced: {len(chunks)} lines")


if __name__ == "__main__":
    main()
