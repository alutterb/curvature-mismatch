"""Figure 1: the best scale t* of each of the four quadratics of the geometry controls, fitted w_S held fixed, all at
the own form's centred amplitude |q_c|; distribution over anchors.

    uv run python paper/latex/figures/make_fig_tstar_by_bending.py   # writes fig1_tstar_by_bending.{pdf,png}, 5 s

Keeping a quadratic beats removing it exactly when its t* > 1/2, so the legend's ranges are the shares of anchors right
of the dotted line; a quadratic that matches the probe's off-manifold readout peaks at t* = 1. Pooled over 5 encoders
at d = 16, 4 labels, 512 anchors (10,240 per curve). Records: geom-control `*.npz` keys `<label>:ctl:<form>:{eq,qq}`;
the `control` rows' `help` and `t_star_p50` (asserted equal). Tuned probe only: at alpha = 100 t* spreads so wide, a
third of the own form's anchors above 3, that the four curves cannot be read on one axis.
"""
import numpy as np

from fig_common import (ENCODERS, FORMS, LABELS, PROBES, BLUE, ORANGE, PURPLE, HEIGHT, WIDTH, ctl_tstar, geom,
                        pct_range, plt, save)

STY = {"S_model": dict(color=BLUE, ls="-", lw=1.3), "shuffle": dict(color=ORANGE, ls="--", lw=1.1),
       "rot_tangent": dict(color=PURPLE, ls="-.", lw=1.0), "rot_normal": dict(color="#404040", ls=":", lw=2.0)}
NAMES = {"S_model": "own bending", "shuffle": "distant anchor's", "rot_tangent": "own, frame rotated",
         "rot_normal": "random direction"}

ts, helps = {}, {}
for p in PROBES:
    ts[p] = {f: [] for f, _ in FORMS}
    helps[p] = {f: [] for f, _ in FORMS}
    for enc in ENCODERS:
        z, rows = geom(p, enc)
        for lab in LABELS:
            for f, _ in FORMS:
                t = ctl_tstar(z, lab, f)
                t = t[np.isfinite(t)]
                rec = rows[lab]["variants"][f]
                assert abs(np.mean(t > 0.5) - rec["help"]) < 1e-12 and abs(np.median(t) - rec["t_star_p50"]) < 1e-9
                ts[p][f].append(t)
                helps[p][f].append(np.mean(t > 0.5))
rng = {p: {f: pct_range(helps[p][f]) for f, _ in FORMS} for p in PROBES}
print(rng)
assert rng["alpha100"]["rot_tangent"] == (17, 34) and rng["alphastar"]["rot_tangent"] == (3, 9)
assert rng["alpha100"]["S_model"] == (79, 99) and rng["alphastar"]["S_model"] == (93, 99)  # paper 93-100 incl. d=20

lo, hi = -1.5, 3.5
bins = np.linspace(lo, hi, 51)
for p, name in (("alphastar", "fig1_tstar_by_bending"),):
    fig, ax = plt.subplots(figsize=(WIDTH, HEIGHT), layout="constrained")
    for f, _ in FORMS:
        t = np.concatenate(ts[p][f])
        print(f"{p} {f}: n={t.size}, outside [{lo}, {hi}]: {100 * np.mean((t < lo) | (t > hi)):.2f}% (piled into end bins),"
              f" pooled median {np.median(t):.2f}")
        a, b = pct_range(helps[p][f])
        ax.hist(np.clip(t, lo + 1e-9, hi - 1e-9), bins=bins, density=True, histtype="step", **STY[f],
                label=f"{NAMES[f]}: {a}–{b}%")
    ax.axvline(0.5, color="#444444", lw=0.6, ls=":")
    ax.axvline(1.0, color="#444444", lw=0.6)
    ax.set_xlim(lo, hi)
    ax.set_xticks([-1, 0, 0.5, 1, 2, 3], ["−1", "0", "$\\frac{1}{2}$", "1", "2", "3"])
    ax.set_xlabel("$t^{*}$: scale with the lowest squared error ($t=0$ removed, $t=1$ kept)")
    ax.set_ylabel("density of anchors")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.legend(loc="upper right", bbox_to_anchor=(1.02, 1.04), frameon=False, handlelength=1.8, fontsize=6.3,
              labelspacing=0.25, title=f"{PROBES[p]}; keeping $q$ reduces local error at", title_fontsize=6.3, alignment="left")
    save(fig, name)
    plt.close(fig)
