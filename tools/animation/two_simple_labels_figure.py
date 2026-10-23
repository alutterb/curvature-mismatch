# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.5.1", "plotly==7.1.0", "kaleido==1.4.0"]
# ///
"""Two kinds of simple label on a bent manifold: the mismatch least squares cannot remove.

On the ellipse arc M of probe_normal_split_animation.py, compare two labels that are simple in different senses:

- label A, linear in the embedding: y_A = beta_A.x + b_A. Its curvature along M is H_A = <beta_A_N, II>.
- label B, linear along M: y_B = 2 s / S - 1, s the arc length. Its curvature along M is H_B = d^2 y_B / ds^2 = 0.

An OLS probe yhat = w.x + b has curvature K = <w_N, II> along M. For label A the mismatch H - K = <(beta_A - w)_N, II>
is estimation error and shrinks to zero with more data. For label B the mismatch tends to -<beta_N, II>, beta the
population OLS weight, which is not zero: more data does not remove it. Fitting curvature instead of values does not
help either: over every w, a probe that fits label B's values bends, and a probe that does not bend (w = 0) fits no
values. The figure shows both, and the tests check them.

The math needs numpy only. The figure (HTML, PNG, PDF) needs plotly and kaleido:

    uv run tools/animation/two_simple_labels_figure.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_normal_split_animation as pns  # noqa: E402


HERE = Path(__file__).resolve().parent

BETA_A, B_A = np.array([0.6, -0.5]), 0.2
NOISE = 0.05                                    # label noise for the sample-size sweep
N_SWEEP = [12, 25, 50, 100, 200, 400, 800, 1600, 3200, 6400]
REPS = 60
LAMBDAS = np.logspace(-5, 3, 80)
SEED = 0

S_POP = np.linspace(0.0, pns.S_TOTAL, 20001)    # the "population": M sampled uniformly in arc length
TH_POP = pns.theta_of_s(S_POP)
X_POP = pns.embed(TH_POP)
II_POP = pns.second_fundamental_form(TH_POP)    # II(T, T) at each point, a vector in R^2


def label_a(s):
    return pns.embed(pns.theta_of_s(s)) @ BETA_A + B_A


def label_b(s):
    return 2.0 * np.asarray(s, dtype=float) / pns.S_TOTAL - 1.0


def hess_a(s):
    return pns.probe_hessian(BETA_A, pns.theta_of_s(s))


def hess_b(s):
    return np.zeros_like(np.asarray(s, dtype=float))


LABELS = {"A": (label_a, hess_a), "B": (label_b, hess_b)}


def probe_curvature(w, s):
    return pns.probe_hessian(w, pns.theta_of_s(s))


def mismatch_rms(w, which):
    """RMS over M (uniform in arc length) of H - K for the probe weight w."""
    _, hess = LABELS[which]
    return float(np.sqrt(np.mean((hess(S_POP) - II_POP @ w) ** 2)))


def value_rms(w, b, which):
    lab, _ = LABELS[which]
    return float(np.sqrt(np.mean((lab(S_POP) - X_POP @ w - b) ** 2)))


def population_ols(which):
    lab, _ = LABELS[which]
    return pns.ols_closed_form(X_POP, lab(S_POP))


def sample_size_sweep(which, rng):
    """Median and quartiles over REPS draws of the mismatch RMS of OLS fitted to N noisy samples."""
    lab, _ = LABELS[which]
    out = []
    for n in N_SWEEP:
        vals = []
        for _ in range(REPS):
            s = rng.uniform(0.0, pns.S_TOTAL, n)
            X = pns.embed(pns.theta_of_s(s))
            y = lab(s) + NOISE * rng.standard_normal(n)
            w, _ = pns.ols_closed_form(X, y)
            vals.append(mismatch_rms(w, which))
        out.append(np.percentile(vals, [25, 50, 75]))
    return np.array(out)


def frontier(which):
    """For each lambda, the w, b minimising mean (y - w.x - b)^2 + lambda mean (H - <w_N, II>)^2 over M.

    Returns the value RMS and the curvature-mismatch RMS of each solution: the best trade-off any linear readout has.
    """
    lab, hess = LABELS[which]
    y, H = lab(S_POP), hess(S_POP)
    Zv = np.column_stack([X_POP, np.ones(len(S_POP))])
    Zc = np.column_stack([II_POP, np.zeros(len(S_POP))])
    pts = []
    for lam in LAMBDAS:
        A = np.vstack([Zv, np.sqrt(lam) * Zc])
        t = np.concatenate([y, np.sqrt(lam) * H])
        p = np.linalg.lstsq(A, t, rcond=None)[0]
        pts.append((value_rms(p[:2], p[2], which), mismatch_rms(p[:2], which)))
    return np.array(pts)


def smallest_curvature_gain():
    """min over unit w of the RMS of <w_N, II> on M: zero only if some nonzero w is curvature-free on all of M."""
    return float(np.linalg.svd(II_POP / np.sqrt(len(S_POP)), compute_uv=False).min())


# ---------------------------------------------------------------------------------------------------------------------
# The figure. Everything below needs plotly.

BLUE, ORANGE, GREEN, RED, INK, GREY, PURPLE = (pns.BLUE, pns.ORANGE, pns.GREEN, pns.RESID, pns.INK, pns.GREY,
                                               pns.PURPLE)
TEAL = "#2a8c8c"   # label A
SIZE = (1500, 1000)


def build_figure():
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    rng = np.random.default_rng(SEED)
    wa, ba = population_ols("A")
    wb, bb = population_ols("B")
    s = np.linspace(0.0, pns.S_TOTAL, 500)
    th = pns.theta_of_s(s)
    curve = pns.embed(th)
    sweep = {k: sample_size_sweep(k, rng) for k in "AB"}
    front = {k: frontier(k) for k in "AB"}
    plateau = mismatch_rms(wb, "B")
    gain = smallest_curvature_gain()

    fig = make_subplots(rows=2, cols=3, horizontal_spacing=0.07, vertical_spacing=0.16,
                        subplot_titles=["(a) M and the OLS probe for label B",
                                        "(b) the labels and their OLS fits along M",
                                        "(c) curvature along M: H (label) and K = ⟨w_N, II⟩ (probe)",
                                        "(d) more data: mismatch RMS against sample size",
                                        "(e) any linear readout: fit to values against fit to curvature",
                                        ""])
    # (a)
    gx, gy = np.linspace(-2.4, 2.4, 60), np.linspace(-1.6, 1.6, 40)
    GX, GY = np.meshgrid(gx, gy)
    fig.add_trace(go.Contour(x=gx, y=gy, z=wb[0] * GX + wb[1] * GY + bb, showscale=False,
                             contours=dict(coloring="lines", start=-3, end=3, size=0.25),
                             colorscale=[[0, PURPLE], [1, PURPLE]], line=dict(width=1), opacity=0.45,
                             name="level lines of the probe for B", showlegend=True), row=1, col=1)
    fig.add_trace(go.Scatter(x=curve[:, 0], y=curve[:, 1], mode="lines", line=dict(color=BLUE, width=4),
                             name="M"), row=1, col=1)
    fig.add_trace(go.Scatter(x=[0, 0.8 * wb[0]], y=[0, 0.8 * wb[1]], mode="lines+markers",
                             line=dict(color=PURPLE, width=4), marker=dict(symbol=["circle", "arrow"], size=[1, 14],
                                                                           angleref="previous"),
                             name="w for label B"), row=1, col=1)
    # (b)
    for k, col, nm in (("A", TEAL, "A: linear in the embedding"), ("B", PURPLE, "B: linear along M")):
        lab, _ = LABELS[k]
        w, b = (wa, ba) if k == "A" else (wb, bb)
        fig.add_trace(go.Scatter(x=s, y=lab(s), mode="lines", line=dict(color=col, width=4), name=f"label {nm}"),
                      row=1, col=2)
        fig.add_trace(go.Scatter(x=s, y=curve @ w + b, mode="lines", line=dict(color=col, width=2, dash="dash"),
                                 name=f"OLS fit to {k}"), row=1, col=2)
    # (c)
    fig.add_trace(go.Scatter(x=s, y=hess_a(s), mode="lines", line=dict(color=TEAL, width=5),
                             name="A: H = K (they coincide)"), row=1, col=3)
    kb = probe_curvature(wb, s)
    fig.add_trace(go.Scatter(x=s, y=hess_b(s), mode="lines", line=dict(color=PURPLE, width=4), name="B: H = 0"),
                  row=1, col=3)
    fig.add_trace(go.Scatter(x=s, y=kb, mode="lines", line=dict(color=PURPLE, width=2, dash="dash"),
                             fill="tonexty", fillcolor="rgba(184,66,58,0.25)", name="B: K, mismatch shaded"),
                  row=1, col=3)
    # (d)
    for k, col in (("A", TEAL), ("B", PURPLE)):
        q = sweep[k]
        fig.add_trace(go.Scatter(x=N_SWEEP + N_SWEEP[::-1], y=list(q[:, 2]) + list(q[::-1, 0]), fill="toself",
                                 fillcolor=col, opacity=0.18, line=dict(width=0), showlegend=False,
                                 hoverinfo="skip"), row=2, col=1)
        fig.add_trace(go.Scatter(x=N_SWEEP, y=q[:, 1], mode="lines+markers", line=dict(color=col, width=3),
                                 name=f"{k}: median mismatch (quartile band)"), row=2, col=1)
    fig.add_trace(go.Scatter(x=[N_SWEEP[0], N_SWEEP[-1]], y=[plateau, plateau], mode="lines",
                             line=dict(color=INK, dash="dot"), name=f"B with infinite data: {plateau:.3f}"),
                  row=2, col=1)
    # (e)
    for k, col in (("A", TEAL), ("B", PURPLE)):
        f = front[k]
        fig.add_trace(go.Scatter(x=f[:, 0], y=f[:, 1], mode="lines+markers", line=dict(color=col, width=3),
                                 marker=dict(size=4), name=f"{k}: best trade-off over all w"), row=2, col=2)
    fig.add_trace(go.Scatter(x=[value_rms(wb, bb, "B")], y=[plateau], mode="markers",
                             marker=dict(color=PURPLE, size=13, symbol="star"), name="B: OLS (fits values only)"),
                  row=2, col=2)
    fig.add_trace(go.Scatter(x=[value_rms(np.zeros(2), float(np.mean(label_b(S_POP))), "B")], y=[0.0],
                             mode="markers", marker=dict(color=GREY, size=12, symbol="x"),
                             name="B: w = 0 (no bending, no fit)"), row=2, col=2)

    note = (f"<b>Reading.</b> Label A is linear in the embedding: H − K = ⟨(β − w)_N, II⟩ is estimation error, which "
            f"more data removes (d) and a linear readout can make zero (e). Label B is linear along M (H = 0)<br>but not "
            f"in the embedding: OLS gives a probe that bends with M, K = ⟨w_N, II⟩ ≠ 0, and with infinite data the "
            f"mismatch stays at {plateau:.3f} (d). No linear readout fits B's values and curvature together (e);<br>"
            f"one that does not bend has w = 0 and fits nothing. On this M no nonzero w is free of curvature (the "
            f"smallest RMS of ⟨w_N, II⟩ over unit w is {gain:.3f}): B's mismatch is the bending a flat readout<br>"
            f"forces onto a label that is simple along the manifold, not a least-squares artefact.")
    fig.add_annotation(text=note, xref="paper", yref="paper", x=0.0, y=-0.075, showarrow=False, align="left",
                       xanchor="left", yanchor="top", font=dict(size=12))
    fig.update_xaxes(visible=False, row=2, col=3)
    fig.update_yaxes(visible=False, row=2, col=3)
    fig.update_xaxes(title="x₁", range=[-2.4, 2.4], row=1, col=1)
    fig.update_yaxes(title="x₂", range=[-1.6, 1.6], scaleanchor="x", scaleratio=1, row=1, col=1)
    fig.update_xaxes(title="arc length s along M", row=1, col=2)
    fig.update_yaxes(title="label value", row=1, col=2)
    fig.update_xaxes(title="arc length s along M", row=1, col=3)
    fig.update_yaxes(title="second derivative along M", row=1, col=3)
    fig.update_xaxes(title="sample size N (label noise σ = 0.05)", type="log", row=2, col=1)
    fig.update_yaxes(title="RMS of H − K over M", type="log", tickvals=[1e-3, 1e-2, 1e-1, 1],
                     ticktext=["0.001", "0.01", "0.1", "1"], row=2, col=1)
    fig.update_xaxes(tickvals=[10, 100, 1000, 10000], ticktext=["10", "100", "1,000", "10,000"], row=2, col=1)
    fig.update_xaxes(title="RMS error on label values", row=2, col=2)
    fig.update_yaxes(title="RMS curvature mismatch H − K", row=2, col=2)
    fig.update_layout(template="simple_white", font=dict(family="Helvetica, Arial, sans-serif", color=INK),
                      title=dict(text="<b>Two kinds of simple label on a bent manifold</b>: linear in the "
                                      "embedding (A) versus linear along M (B)", x=0.01),
                      margin=dict(l=60, r=20, t=90, b=150), legend=dict(font=dict(size=11), x=0.71, y=0.43,
                                                                      xanchor="left", yanchor="top",
                                                                      traceorder="normal"),
                      width=SIZE[0], height=SIZE[1])
    return fig, dict(plateau=plateau, gain=gain, sweep=sweep, front=front, wa=wa, wb=wb)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=HERE)
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig, info = build_figure()
    stem = args.out_dir / "two_simple_labels_figure"
    fig.write_html(f"{stem}.html", include_plotlyjs=True, full_html=True, config=dict(displaylogo=False))
    fig.write_image(f"{stem}.png", width=SIZE[0], height=SIZE[1], scale=2)
    fig.write_image(f"{stem}.pdf", width=SIZE[0], height=SIZE[1])
    q = info["sweep"]
    print(f"wrote {stem}.html/.png/.pdf")
    print(f"population OLS: w_A = {info['wa'].round(4)}, w_B = {info['wb'].round(4)}")
    print(f"B mismatch with infinite data {info['plateau']:.4f}; smallest curvature gain {info['gain']:.4f}")
    print(f"median mismatch at N = {N_SWEEP[0]} and {N_SWEEP[-1]}: A {q['A'][0, 1]:.4f} -> {q['A'][-1, 1]:.4f}, "
          f"B {q['B'][0, 1]:.4f} -> {q['B'][-1, 1]:.4f}")
    fa, fb = info["front"]["A"], info["front"]["B"]
    print(f"frontier: A reaches value {fa[:, 0].min():.4f} with curvature {fa[np.argmin(fa[:, 0]), 1]:.4f}; "
          f"B's closest point to the origin is at distance {np.hypot(fb[:, 0], fb[:, 1]).min():.4f}")


if __name__ == "__main__":
    main()
