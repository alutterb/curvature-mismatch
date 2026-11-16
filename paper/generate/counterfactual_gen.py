"""Appendix C: the counterfactual normal scaling (tab:cf, decoder shape term; tab:cfr, random orientation) and the
thinned-anchor sign tests, each at alpha = 100 and alpha*, from the per-anchor arrays. Called by appendix_gen.py.
No values typed by hand."""
import os

import numpy as np
from scipy.stats import binomtest

from common import ALPHA_STAR, LABELS, LAB_TEX, PAIR_NOTE, RECORDS, claim, cmid, pair_header

RUNS = [("ViT-B", 16, "vit_base_d16"), ("ViT-B", 20, "vit_base_d20"), ("DINOv3", 16, "dinov3_vitb16_d16"),
        ("CLIP-B", 16, "clip_base_d16"), ("ConvNeXt-B", 16, "convnext_base_d16"), ("ViT-L", 16, "vit_large_d16")]
KEYS = ("100", "star")


def npz_path(stem, key):
    return (RECORDS / f"09_physics_normal_scaling_{stem}.npz" if key == "100"
            else ALPHA_STAR / f"09_physics_normal_scaling_alpha_star_{stem}.npz")


def _indep(ov, thr):
    """Min-degree greedy independent set on the graph 'pairwise neighbourhood overlap > thr'."""
    A = ov > thr
    np.fill_diagonal(A, False)
    alive, keep = np.ones(ov.shape[0], bool), np.zeros(ov.shape[0], bool)
    while alive.any():
        deg = (A & alive[None, :]).sum(1)
        deg[~alive] = 10**9
        i = int(np.argmin(deg))
        keep[i] = True
        alive[i] = False
        alive[A[i]] = False
    return keep


def _ptex(p):
    e = int(np.floor(np.log10(p)))
    c = int(np.ceil(p / 10 ** e - 1e-9))
    if c == 10:
        c, e = 1, e + 1
    return ("%d\\times 10^{%d}" % (c, e)) if c > 1 else "10^{%d}" % e


def _effects(z, lab, var):
    """help, hurt, median dR2(+1), median dR2(-1), median t* (None for the random variants)."""
    eq, qq, cv = z[f"{lab}:{var}:eq"], z[f"{lab}:{var}:qq"], z[f"{lab}:{var}:r2_curve"]
    m = np.isfinite(eq)
    dp, dm = cv[m, 4] - cv[m, 2], cv[m, 0] - cv[m, 2]
    ts = np.median(eq[m] / np.maximum(qq[m], 1e-300)) if var == "S_model" else None
    return np.mean(dp > 0), np.mean(dm < 0), np.median(dp), np.median(dm), ts


def _rng(xs, fmt="%d"):
    lo, hi = (round(100 * min(xs)), round(100 * max(xs))) if fmt == "%d" else (min(xs), max(xs))
    return (fmt % lo) + "--" + (fmt % hi)


def collect():
    """Per key: table cells per (run, label), the matched-norm random help/hurt, t* and the thinned sign tests."""
    st = {k: {"cells": {}, "rm_help": [], "rm_hurt": [], "help": [], "hurt": [], "rq_help": [], "rq_hurt": [], "t": [],
              "thin": {"n": [], "p_help": [], "p_hurt": [], "help": [], "hurt": []}} for k in KEYS}
    for enc, d, stem in RUNS:
        thin_f = RECORDS / f"09_physics_normal_scaling_{stem}_thin.npz"
        thin = np.load(thin_f) if os.path.exists(thin_f) else None
        for key in KEYS:
            if not os.path.exists(npz_path(stem, key)):
                continue
            z, s = np.load(npz_path(stem, key)), st[key]
            keep = None
            if thin is not None:
                claim(np.array_equal(thin["anchor_idx"], z["anchor_idx"]), f"{stem}: thinned overlap and {key} run share anchors")
                keep = _indep(thin["overlap"].astype(float), 0.05)
            for lab in LABELS:
                h, u, dp, dm, ts = _effects(z, lab, "S_model")
                rh, ru, rdp, rdm, _ = _effects(z, lab, "random_qmatched")
                s["cells"][(enc, d, lab)] = (h, u, dp, dm, ts, rh, ru, rdp, rdm)
                s["help"].append(h), s["hurt"].append(u), s["t"].append(ts), s["rq_help"].append(rh), s["rq_hurt"].append(ru)
                mh, mu, _, _, _ = _effects(z, lab, "random_matched")
                s["rm_help"].append(mh), s["rm_hurt"].append(mu)
                if keep is not None:
                    cv = z[f"{lab}:S_model:r2_curve"]
                    m = keep & np.isfinite(cv[:, 0])
                    n = int(m.sum())
                    kh, ku = int((cv[m, 4] > cv[m, 2]).sum()), int((cv[m, 0] < cv[m, 2]).sum())
                    t = s["thin"]
                    t["n"].append(n), t["help"].append(kh / n), t["hurt"].append(ku / n)
                    t["p_help"].append(binomtest(kh, n, 0.5, alternative="greater").pvalue)
                    t["p_hurt"].append(binomtest(ku, n, 0.5, alternative="greater").pvalue)
    return st


def _thin_txt(t):
    return ("$t=1$ beats shape-flat at %s\\%% (one-sided sign test $p \\le %s$ in every cell) and $t=-1$ is worse at %s\\%% ($p \\le %s$)"
            % (_rng(t["help"]), _ptex(max(t["p_help"])), _rng(t["hurt"]), _ptex(max(t["p_hurt"]))))


def appendix_c():
    st = collect()
    a, b = st["100"], st["star"]
    if not a["cells"]:
        return []
    have_star = bool(b["cells"])
    for key in [k for k in KEYS if st[k]["cells"]]:
        s = st[key]
        claim(min(s["help"]) > 0.5, f"{key}: the shape term helps at a majority of anchors in every cell")
        claim(min(s["hurt"]) > 0.9, f"{key}: its sign reversal hurts at nearly every anchor in every cell")
        claim(max(s["rq_help"]) < 0.5 and min(s["rq_hurt"]) > 0.5, f"{key}: the random orientation is harmful under either sign")
    claim(min(a["t"]) > 1, "t* > 1 throughout at alpha = 100")
    pct = lambda xs: "$%d$--$%d\\%%$" % (round(100 * min(xs)), round(100 * max(xs)))  # noqa: E731
    rm = f"help {pct(a['rm_help'])} and hurt {pct(a['rm_hurt'])}"
    if have_star:
        rm += f" at $\\alpha=100$, {pct(b['rm_help'])} and {pct(b['rm_hurt'])} at $\\alpha^{{*}}$"
    thin_tex = ""
    if a["thin"]["n"]:
        ns = a["thin"]["n"] + b["thin"]["n"]
        thin_tex = (" The anchors' neighbourhoods overlap (each point lies in about twelve of them), so the fractions are not counts of independent trials; a maximal set of anchors whose pairwise overlap is at most 5\\%% of $k$ has %d--%d members per run, on which %s" % (min(ns), max(ns), _thin_txt(a["thin"]))
                    + (" at $\\alpha=100$, and %s at $\\alpha^{*}$." % _thin_txt(b["thin"]) if b["thin"]["n"] else "."))
    out = [r"""\section*{Appendix C: intervening on the readout's normal component}
The partials of Table~\ref{tab:real} compare anchors with one another and cannot say whether reversing the probe-facing shape term hurts relative to removing it, since no anchor is flat. Here we score a counterfactual local second-order surrogate of the readout at a fixed manifold. At each anchor the fitted ridge weight is split into tangent, radial and in-sphere normal parts $w = w_T + w_{\mathrm{rad}} + w_S$; we score the anchor's 2{,}048 neighbours by the data-side tangent-plus-sphere readout $(w_T + w_{\mathrm{rad}})\cdot x$ plus $t\,q$ with the local intercept refit, where $q = \tfrac12\langle w_S,\mathrm{II}^S\rangle(u,u)$ is the decoder's in-sphere second-order term in the anchor's chart coordinates: $t=1$ is the manifold's bending as seen in the readout's normal direction, $t=-1$ its sign reversal, $t=0$ shape-flat (the sphere term $-(w\!\cdot\!\hat x)g$ is kept in the base). Because the intercept is refit for every $t$, the local sum of squares is exactly $\mathrm{SSE}(t) = \norm{r_0 - t\,q_c}^2$ with $r_0$ the centred residual of the shape-flat predictor and $q_c = q - \bar q\mathbf 1$ the centred quadratic on the anchor's neighbours; hence $t^{*} = \langle r_0,q_c\rangle/\norm{q_c}^2$ and $t=1$ beats shape-flat iff $2\langle r_0,q_c\rangle > \norm{q_c}^2$. This is the finite-sample counterpart of the tensor-level condition $2\langle R,K_S\rangle_g > \norm{K_S}_g^2$ of Section~\ref{sec:theory}, not the same quantity: the tensor version needs the estimated label Hessian, the empirical one does not. Columns: fraction of anchors where $t=1$ beats shape-flat (help) and where $t=-1$ is worse than shape-flat (hurt), the median change in local $R^2$ at $t=\pm1$, the median $t^{*}$; Table~\ref{tab:cfr} gives the same for a random in-sphere normal direction $v$ whose quadratic is rescaled to the same centred amplitude on the actual neighbours, $\norm{q_{v,c}} = \norm{q_c}$ (matching $\norm{v}$ to $\norm{w_S}$ instead leaves the contracted tensor at a fraction of the fitted one, since $\mathrm{II}^S$ spans at most $d(d+1)/2$ of the $\sim 750$ normal directions; matching $\norm{\langle v,\mathrm{II}^S\rangle}_g$ gives the same picture, """ + rm + r""").""" + thin_tex]
    t_star = (f", while at $\\alpha^{{*}}$ the median $t^{{*}}$ is {_rng(b['t'], '%.2f')}" if have_star else "")

    def table(cols, idx, fmts, label, caption):
        top, sub = pair_header(cols)
        lines = [r"""\begin{table}[h]
\centering\footnotesize\setlength{\tabcolsep}{2.6pt}
\begin{tabular}{ll""" + "c" * (2 * len(cols)) + r"""}
\toprule
 & & """ + top + r""" \\
""" + cmid(3, len(cols)) + r"""
run & label & """ + sub + r""" \\
\midrule"""]
        for enc, d, _ in RUNS:
            if not any((enc, d, lab) in a["cells"] for lab in LABELS):
                continue
            for lab in LABELS:
                cells = []
                for i, f in zip(idx, fmts):
                    for s in (a, b):
                        v = s["cells"].get((enc, d, lab))
                        cells.append("--" if v is None else f(v[i]))
                lines.append((f"{enc}, $d={d}$" if lab == LABELS[0] else "") + f" & {LAB_TEX[lab]} & " + " & ".join(cells) + r" \\")
            lines.append(r"\addlinespace[2pt]")
        lines.append(r"""\bottomrule
\end{tabular}
\caption{""" + caption + " " + PAIR_NOTE + r"""}
\label{""" + label + r"""}
\end{table}""")
        return lines

    frac, dr2, tt = (lambda x: f"{x:.2f}"), (lambda x: f"${x:+.3f}$"), (lambda x: f"{x:.2f}")
    out += table(["help", "hurt", r"$\Delta R^2(+1)$", r"$\Delta R^2(-1)$", r"$t^{*}$"], range(5), [frac, frac, dr2, dr2, tt], "tab:cf",
                 r"Counterfactual scaling of the in-sphere shape term in a local second-order surrogate of the readout, 512 anchors per run. The manifold's bending as seen in the readout's normal direction helps at a large majority of anchors, its sign reversal hurts at nearly every anchor, a random orientation of the same centred quadratic amplitude (Table~\ref{tab:cfr}) shows no such asymmetry and is typically harmful under either sign; $t^{*}>1$ throughout at $\alpha=100$, consistent with the globally ridge-regularized probe under-using a locally beneficial term" + t_star + ".")
    out += table(["help", "hurt", r"$\Delta R^2(+1)$", r"$\Delta R^2(-1)$"], range(5, 9), [frac, frac, dr2, dr2], "tab:cfr",
                 r"The random-orientation control of Table~\ref{tab:cf}: a random in-sphere normal direction whose quadratic is rescaled to the same centred amplitude $\norm{q_{v,c}} = \norm{q_c}$, 512 anchors per run.")
    return out
