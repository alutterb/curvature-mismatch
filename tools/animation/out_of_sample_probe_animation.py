# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.5.1", "plotly==7.1.0", "kaleido==1.4.0"]
# ///
"""A frozen linear readout on out-of-sample data off the manifold: an interactive 3-D animation.

The probe yhat(x) = w.x + b is the ridge fit of manifold_probe_animation.py, trained once on M and then frozen. Near the
anchor a, new data lie on a second sheet M' off M:

    x'(u, v) = a + Delta + J s + 1/2 B(s, s) n,    s = (u - u_a, v - v_a),

with J = (d_u x, d_v x) and n the tangent frame and unit normal of M at a, Delta a displacement orthogonal to w (so the
displacement alone changes no prediction) and B a symmetric 2x2 bend. Each new point carries the label of its
coordinates, the same field y(u, v) as on M. Restricted to M' the probe reads

    yhat = yhat(a) + (J^T w).s + 1/2 (w.n) B(s, s),

so its probe-facing curvature at a is K' = (w.n) B = <w_N, II'>. That is the paper's local second-order surrogate
yhat_t = c + (tangent readout) + t q with q = 1/2 K'(s, s): scaling the bend by t is scaling q. Three bends:

    toward   B_T = H'/(w.n), so K' = H' = Hess_M' y at a (t = +1 keeps it, t = -1 reverses it, t = 0 is flat);
    random   B_R a random symmetric matrix rescaled to the same centred amplitude of q on the neighbours;
    own      B_M = the scalar second fundamental form of M at a, so K' = K_a: the paper's literal setting.

Errors are the paper's: the local sum of squares with the intercept refit for each t. The math (first half of this file)
needs numpy and the first animation's module only, so tests import it without plotly. Run it with uv:

    uv run tools/animation/out_of_sample_probe_animation.py               # HTML and MP4 next to this file
    uv run tools/animation/out_of_sample_probe_animation.py --skip-video  # HTML only
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parent))
import manifold_probe_animation as mpa  # noqa: E402


HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------------------------------------------------
# The out-of-sample sheet M' near an anchor, and what the frozen probe reads on it.

LOCAL_RADIUS = 0.45  # the neighbourhood: points with |s| <= LOCAL_RADIUS in the coordinates (u, v)
N_LOCAL = 200  # out-of-sample points per anchor
OFFSET = 0.4  # |Delta|, the distance of M' from M at the anchor


def tangent_frame(u, v):
    """J = (d_u x, d_v x) at x(u, v), shape (3, 2)."""
    fu, fv = mpa.surface_grad(u, v)
    return np.array([[1.0, 0.0], [0.0, 1.0], [fu, fv]])


def offset_direction(w, u, v):
    """The unit direction of Delta: the normal n at x(u, v) with its component along w removed, so w.Delta = 0."""
    n, wh = mpa.unit_normal(u, v), w / np.linalg.norm(w)
    d = n - (n @ wh) * wh
    return d / np.linalg.norm(d)


def sheet(w, anchor, B, s, offset=OFFSET):
    """Points x'(s) = a + Delta + J s + 1/2 B(s, s) n of M', for s of shape (..., 2). Returns (..., 3)."""
    u0, v0 = anchor
    quad = 0.5 * np.einsum("...i,ij,...j->...", s, B, s)
    return (mpa.embed(u0, v0) + offset * offset_direction(w, u0, v0) + s @ tangent_frame(u0, v0).T
            + quad[..., None] * mpa.unit_normal(u0, v0))


def sheet_label(anchor, s):
    """The label each point of M' carries: y at its coordinates (u, v) = a + s, the same field as on M."""
    return mpa.label(anchor[0] + s[..., 0], anchor[1] + s[..., 1])


def sheet_label_hessian(anchor):
    """H' = Hess_M' y at a. The metric of M' is J^T J + (Bs)(Bs)^T, flat to first order at a, so the Christoffel symbols
    vanish there and the intrinsic Hessian is the coordinate Hessian of y(u, v)."""
    return mpa.label_hess(*anchor)


def sheet_probe_hessian(w, anchor, B):
    """K' = Hess_M' yhat = <w_N, II'_a> = (w.n) B at a; II'_a = B n."""
    return (w @ mpa.unit_normal(*anchor)) * B


def toward_bend(w, anchor):
    """B_T: the bend whose probe-facing curvature equals the label's, K' = H'."""
    return sheet_label_hessian(anchor) / (w @ mpa.unit_normal(*anchor))


def own_bend(anchor):
    """B_M: M's own scalar second fundamental form at a, f_ij / sqrt(1 + |grad f|^2). Then K' = K_a."""
    g = mpa.surface_grad(*anchor)
    return mpa.HESS_F / np.sqrt(1.0 + g @ g)


def local_quadratic(w, anchor, B, s):
    """q_i = 1/2 K'(s_i, s_i): the probe's readout of the bend on the neighbours."""
    return 0.5 * np.einsum("ni,ij,nj->n", s, sheet_probe_hessian(w, anchor, B), s)


def random_bend(w, anchor, s, rng, like):
    """A random symmetric B (independent normal entries, off-diagonal variance 1/2), rescaled so its centred quadratic
    on the neighbours s has the same norm as that of the bend `like`: the paper's matched centred amplitude."""
    A = rng.normal(size=(2, 2))
    A = (A + A.T) / 2.0
    q, ref = local_quadratic(w, anchor, A, s), local_quadratic(w, anchor, like, s)
    return A * np.linalg.norm(ref - ref.mean()) / np.linalg.norm(q - q.mean())


def neighbours(rng, n=N_LOCAL, radius=LOCAL_RADIUS):
    """n points uniform on the disc |s| <= radius, shape (n, 2)."""
    r, th = radius * np.sqrt(rng.uniform(0.0, 1.0, n)), rng.uniform(0.0, 2.0 * np.pi, n)
    return np.column_stack([r * np.cos(th), r * np.sin(th)])


def local_fit(w, b, anchor, B, s):
    """The frozen probe on M' bent by B, scored as in the paper: the intercept is refit (c), the error is the local sum
    of squares SSE = |y - yhat - c|^2 and SST = |y - mean y|^2, so local R^2 = 1 - SSE/SST."""
    y = sheet_label(anchor, s)
    r = y - (sheet(w, anchor, B, s) @ w + b)
    c = r.mean()
    yc = y - y.mean()
    return dict(sse=float((r - c) @ (r - c)), sst=float(yc @ yc), c=float(c))


def anchor_counterfactual(w, b, anchor, rng):
    """At one anchor: SSE at t = +1, 0, -1 for the toward, random and own bends, sharing one flat sheet (t = 0)."""
    s = neighbours(rng)
    BT = toward_bend(w, anchor)
    bends = dict(toward=BT, random=random_bend(w, anchor, s, rng, BT), own=own_bend(anchor))
    flat = local_fit(w, b, anchor, np.zeros((2, 2)), s)["sse"]
    out = dict(flat=flat)
    for name, B in bends.items():
        out[name] = (local_fit(w, b, anchor, B, s)["sse"], local_fit(w, b, anchor, -B, s)["sse"])
    return out


N_ANCHORS = 512  # as in the paper
ANCHOR_BOX = 1.0  # anchors uniform on [-ANCHOR_BOX, ANCHOR_BOX]^2


def counterfactual_summary(w, b, n_anchors=N_ANCHORS, seed=1):
    """Over random anchors: for each bend, the fraction where t = +1 beats flat (help) and where t = -1 is worse than
    flat (hurt), as in the paper's tables, plus the per-anchor SSE at every setting."""
    rng = np.random.default_rng(seed)
    rows = [anchor_counterfactual(w, b, rng.uniform(-ANCHOR_BOX, ANCHOR_BOX, 2), rng) for _ in range(n_anchors)]
    flat = np.array([r["flat"] for r in rows])
    out = dict(flat=flat)
    for name in ("toward", "random", "own"):
        plus, minus = np.array([r[name] for r in rows]).T
        out[name] = dict(plus=plus, minus=minus, help=float(np.mean(plus < flat)), hurt=float(np.mean(minus > flat)),
                         minus_help=float(np.mean(minus < flat)))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# The figure. Everything below needs plotly.

PURPLE, GREY = "#7b4fa0", "#8a8a8a"  # new layers: the out-of-sample sheet M' and the random-bend control
SHEET_RINGS, SHEET_SPOKES = 8, 25
RESID_GAIN = 4  # residual spikes on M' are drawn this many times their length
DISPLAY_SEED = 7  # the neighbours and the random bend shown at the animation's anchor
CUT = 0.42  # half-length of the cut through a on M'
# the paper's ranges (ML4PS Table D: five encoders, four labels, 512 anchors each), drawn next to the bars
PAPER = dict(help=(0.79, 0.99), hurt=(0.97, 1.00), random_help=(0.22, 0.36), random_hurt=(0.64, 0.80))
TITLES = {1: "Stage 1 · the probe is trained once on M, then frozen",
          2: "Stage 2 · out-of-sample data on a sheet M′ off M, near the anchor a",
          3: "Stage 3 · bend M′ toward the label: probe-facing curvature K′ → H′ (t: 0 → +1)",
          4: "Stage 4 · reverse the bend (t: +1 → −1)",
          5: "Stage 5 · control: a random bend of the same strength, both signs",
          6: "Stage 6 · the same comparison at 512 random anchors"}
CAPTION = ("Simplified from the paper: there the data stay on the real manifold and t scales the probe's estimated shape "
           "term in a local surrogate. Here t bends a separate sheet M′, which gives the same surrogate<br>"
           "ŷ_t = c + tangent readout + t·½K′(s, s). The toward bend is built so that K′ = H′, so its gain is the "
           "surrogate's arithmetic, not evidence about an encoder. Error: local RMS of y − ŷ with the intercept c refit,<br>"
           "as in the paper. Heights along x₃ are schematic, as in the first animation; red residual spikes are drawn ×"
           f"{RESID_GAIN}.")


def build_figure(prob):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    w, b = prob["W"][-1], prob["B"][-1]
    anchor = mpa.ANCHOR
    a_pt = mpa.embed(*anchor)
    rng = np.random.default_rng(DISPLAY_SEED)
    s = neighbours(rng)
    BT = toward_bend(w, anchor)
    BR = random_bend(w, anchor, s, rng, BT)
    H1 = sheet_label_hessian(anchor)
    zero = np.zeros((2, 2))
    summ = counterfactual_summary(w, b)
    y_s = sheet_label(anchor, s)

    # M' on a polar grid over the neighbourhood disc
    rr, th = np.meshgrid(np.linspace(0, LOCAL_RADIUS, SHEET_RINGS), np.linspace(0, 2 * np.pi, SHEET_SPOKES))
    sg = np.stack([rr * np.cos(th), rr * np.sin(th)], axis=-1)
    y_grid = sheet_label(anchor, sg)

    # the whole of M, with its label and probe surfaces from the first animation
    g = np.linspace(-mpa.DOMAIN, mpa.DOMAIN, mpa.GRID)
    GU, GV = np.meshgrid(g, g)
    GF = mpa.surface_f(GU, GV)

    # a cut through a on M' along the label's most curved direction, unit speed at a in the metric J^T J
    J = tangent_frame(*anchor)
    evals, evecs = np.linalg.eigh(np.linalg.inv(np.linalg.cholesky(J.T @ J)) @ H1
                                  @ np.linalg.inv(np.linalg.cholesky(J.T @ J)).T)
    cut_dir = np.linalg.solve(np.linalg.cholesky(J.T @ J).T, evecs[:, np.argmax(np.abs(evals))])
    tau = np.linspace(-CUT, CUT, 41)
    s_cut = tau[:, None] * cut_dir
    mid = len(tau) // 2

    def detrend(c):  # value minus the tangent line at a: what is left is second order and up
        return c - c[mid] - tau * (c[mid + 1] - c[mid - 1]) / (tau[mid + 1] - tau[mid - 1])

    y_cut = detrend(sheet_label(anchor, s_cut))

    def fit_at(B):
        return local_fit(w, b, anchor, B, s)

    flat = fit_at(zero)
    ts = np.linspace(-1.25, 1.25, 101)

    def d_r2(B, t):  # change in local R^2 at t relative to flat, both from the scored SSE
        return (flat["sse"] - fit_at(t * B)["sse"]) / flat["sst"]

    curve_T = np.array([d_r2(BT, t) for t in ts])
    curve_R = np.array([d_r2(BR, t) for t in ts])
    probe_cuts = [detrend(sheet(w, anchor, B, s_cut) @ w) for B in (BT, -BT, BR, -BR)]

    sheets = [sheet(w, anchor, B, sg) for B in (BT, -BT, BR, -BR, zero)]
    zlo = min(GF.min(), min(c[..., 2].min() for c in sheets)) - 0.1
    zhi = max((GF + mpa.SCALE * mpa.label(GU, GV)).max(),
              max((c[..., 2] + mpa.SCALE * y_grid).max() for c in sheets)) + 0.1
    ranges = dict(x=(-mpa.DOMAIN, mpa.DOMAIN), y=(-mpa.DOMAIN, mpa.DOMAIN), z=(zlo, zhi))
    aspect = dict(x=1.0, y=1.0, z=0.75)

    def scene_point(p):
        return {k: (p[i] - sum(ranges[k]) / 2) / (ranges[k][1] - ranges[k][0]) * aspect[k] for i, k in enumerate("xyz")}

    fig = make_subplots(rows=3, cols=2, column_widths=[0.66, 0.34], row_heights=[0.34, 0.33, 0.33],
                        specs=[[{"type": "scene", "rowspan": 3}, {"type": "xy"}], [None, {"type": "xy"}],
                               [None, {"type": "xy"}]],
                        horizontal_spacing=0.07, vertical_spacing=0.12)
    f32 = mpa._f32
    traces = [
        mpa._surface(mpa.BLUE, "manifold M (training data)", 0.85).update(x=f32(GU), y=f32(GV), z=f32(GF)),  # 0
        go.Scatter3d(x=f32(prob["u"]), y=f32(prob["v"]), z=f32(mpa.surface_f(prob["u"], prob["v"])),
                     mode="markers", marker=dict(size=2.4, color="#1d3557"), name="training points x_i",
                     hoverinfo="skip"),                                                                    # 1
        mpa._surface(mpa.ORANGE, "label surface y on M", 0.45, False).update(
            x=f32(GU), y=f32(GV), z=f32(GF + mpa.SCALE * mpa.label(GU, GV))),                               # 2
        mpa._surface(mpa.GREEN, "probe surface ŷ on M", 0.45, False).update(
            x=f32(GU), y=f32(GV), z=f32(GF + mpa.SCALE * mpa.predict(w, b, GU, GV))),                       # 3
        go.Scatter3d(mode="markers", marker=dict(size=6, color=mpa.INK, symbol="diamond"), showlegend=False,
                     hoverinfo="skip"),                                                                    # 4
        mpa._surface(PURPLE, "out-of-sample sheet M′", 0.85),                                              # 5
        go.Scatter3d(mode="markers", marker=dict(size=2.6, color="#3d1f57"), name="out-of-sample points",
                     hoverinfo="skip"),                                                                    # 6
        mpa._surface(mpa.ORANGE, "label surface y on M′", 0.5),                                             # 7
        mpa._surface(mpa.GREEN, "frozen probe ŷ + c on M′", 0.5),                                           # 8
        go.Scatter3d(mode="lines", line=dict(color=mpa.RESID, width=4), name=f"residuals y − ŷ − c (×{RESID_GAIN})",
                     hoverinfo="skip"),                                                                    # 9
        go.Scatter3d(mode="lines", line=dict(color=mpa.INK, width=4, dash="dash"), name="offset Δ (w·Δ = 0)",
                     hoverinfo="skip"),                                                                    # 10
        go.Scatter3d(mode="lines", line=dict(color="#24103a", width=7), showlegend=False, hoverinfo="skip"),  # 11
    ]
    for tr in traces:
        fig.add_trace(tr, row=1, col=1)
    line = dict(mode="lines", hoverinfo="skip", showlegend=False)
    fig.add_trace(go.Scatter(line=dict(color=mpa.ORANGE, width=3), **line), row=1, col=2)              # 12
    fig.add_trace(go.Scatter(line=dict(color=mpa.GREEN, width=3), **line), row=1, col=2)               # 13
    fig.add_trace(go.Scatter(line=dict(color=PURPLE, width=3), **line), row=2, col=2)                  # 14
    fig.add_trace(go.Scatter(line=dict(color=GREY, width=3, dash="dash"), **line), row=2, col=2)       # 15
    fig.add_trace(go.Scatter(mode="markers", marker=dict(size=11, color=mpa.INK), hoverinfo="skip",
                             showlegend=False), row=2, col=2)                                             # 16
    bar_names = ["toward<br>+1 helps", "toward<br>−1 hurts", "random<br>+1 helps", "random<br>−1 hurts",
                 "M's own<br>+1 helps", "M's own<br>−1 hurts"]
    T, R, O = summ["toward"], summ["random"], summ["own"]
    bar_vals = np.array([T["help"], T["hurt"], R["help"], R["hurt"], O["help"], O["hurt"]])
    fig.add_trace(go.Bar(x=bar_names, marker=dict(color=[PURPLE, PURPLE, GREY, GREY, mpa.BLUE, mpa.BLUE]),
                         hoverinfo="skip", showlegend=False, textposition="inside",
                         insidetextanchor="middle", textfont=dict(color="white")),
                  row=3, col=2)                                                                           # 17
    paper_ranges = [PAPER["random_help"], PAPER["random_hurt"], PAPER["help"], PAPER["hurt"]]
    px = [bar_names[i] for i in (2, 3, 4, 5) for _ in range(3)]
    py = [v for lo, hi in paper_ranges for v in (lo, hi, None)]
    fig.add_trace(go.Scatter(mode="lines+markers", line=dict(color=mpa.INK, width=3),
                             marker=dict(symbol="line-ew", size=14, line=dict(width=3, color=mpa.INK)),
                             hoverinfo="skip", showlegend=False), row=3, col=2)                            # 18
    dynamic = list(range(4, 19))

    def camera(az, elev=0.5, dist=2.0, center=None):
        c = center or dict(x=0, y=0, z=0)
        return dict(eye=dict(x=c["x"] + dist * np.cos(az), y=c["y"] + dist * np.sin(az), z=c["z"] + dist * elev),
                    center=c, up=dict(x=0, y=0, z=1))

    nan_sheet = np.full(sg.shape[:2], np.nan, dtype=np.float32)
    empty = np.array([], dtype=np.float32)
    hidden_surface = dict(x=nan_sheet, y=nan_sheet, z=nan_sheet, opacity=0.0)
    no_line = dict(x=empty, y=empty, z=empty)

    def readout(name, t, B):
        f = fit_at(t * B)
        K = sheet_probe_hessian(w, anchor, t * B)
        return (f"{name}, t = {t:+.2f}<br>K′ = {mpa._matrix(K)}<br>H′ = {mpa._matrix(H1)}<br>"
                f"local RMS error {np.sqrt(f['sse'] / N_LOCAL):.4f}  (flat {np.sqrt(flat['sse'] / N_LOCAL):.4f})<br>"
                f"local R² − flat  {(flat['sse'] - f['sse']) / flat['sst']:+.4f}")

    panel_headers = [("", f"<span style='color:{mpa.ORANGE}'>label y</span> · "
                          f"<span style='color:{mpa.GREEN}'>frozen probe ŷ</span> on M′"),
                     ("2", f"<span style='color:{PURPLE}'>toward bend t·B_T</span> · "
                           f"<span style='color:{GREY}'>random bend t·B_R</span> (at a)")]

    def state(stage, cam, text, *, m_op=1.0, m_surf_op=0.45, anchor_on=False, sheet_op=0.0, B=None, t=0.0,
              label_op=0.0, probe_op=0.0, resid=0.0, cut=False, curve_T_upto=None, curve_R_upto=None,
              marker_B=None, bars=0.0, indicator=None):
        # M and its surfaces never move, so frames only set their opacity (their data is set once above)
        m = [dict(opacity=0.85 * m_op), dict(marker=dict(opacity=m_op)), dict(opacity=m_surf_op),
             dict(opacity=m_surf_op)]
        d = [dict(x=f32([a_pt[0]]), y=f32([a_pt[1]]), z=f32([a_pt[2] if anchor_on else np.nan]))]
        Bt = zero if B is None else t * B
        if sheet_op > 0:
            P, p = sheet(w, anchor, Bt, sg), sheet(w, anchor, Bt, s)
            c = fit_at(Bt)["c"]
            yhat, yhat_grid = p @ w + b + c, P @ w + b + c  # the frozen probe, intercept refit as in the paper
            xyz = dict(x=f32(P[..., 0]), y=f32(P[..., 1]))
            d.append(dict(z=f32(P[..., 2]), opacity=0.85 * sheet_op, **xyz))
            d.append(dict(x=f32(p[:, 0]), y=f32(p[:, 1]), z=f32(p[:, 2])))
            d.append(dict(z=f32(P[..., 2] + mpa.SCALE * y_grid), opacity=label_op, **xyz) if label_op > 0
                     else hidden_surface)
            d.append(dict(z=f32(P[..., 2] + mpa.SCALE * yhat_grid), opacity=probe_op, **xyz) if probe_op > 0
                     else hidden_surface)
            if resid > 0:
                nan = np.full(len(p), np.nan)
                d.append(dict(x=f32(np.column_stack([p[:, 0], p[:, 0], nan]).ravel()),
                              y=f32(np.column_stack([p[:, 1], p[:, 1], nan]).ravel()),
                              z=mpa._spike_z(p[:, 2], p[:, 2] + resid * RESID_GAIN * mpa.SCALE * (y_s - yhat))))
            else:
                d.append(no_line)
            ctr = sheet(w, anchor, Bt, np.zeros(2))
            d.append(dict(x=f32([a_pt[0], ctr[0]]), y=f32([a_pt[1], ctr[1]]), z=f32([a_pt[2], ctr[2]])))
            if cut:
                pc = sheet(w, anchor, Bt, s_cut)
                d.append(dict(x=f32(pc[:, 0]), y=f32(pc[:, 1]), z=f32(pc[:, 2] + 0.005)))
            else:
                d.append(no_line)
        else:
            d += [hidden_surface, no_line, hidden_surface, hidden_surface, no_line, no_line, no_line]
        if cut:
            d += [dict(x=f32(tau), y=f32(y_cut)),
                  dict(x=f32(tau), y=f32(detrend(sheet(w, anchor, Bt, s_cut) @ w)) if probe_op > 0 else empty)]
        else:
            d += [dict(x=empty, y=empty)] * 2
        for upto, curve in ((curve_T_upto, curve_T), (curve_R_upto, curve_R)):
            if upto is None:
                d.append(dict(x=empty, y=empty))
            else:
                keep = (ts >= upto[0] - 1e-9) & (ts <= upto[1] + 1e-9)
                d.append(dict(x=f32(ts[keep]), y=f32(curve[keep])))
        if marker_B is None:
            d.append(dict(x=empty, y=empty))
        else:
            d.append(dict(x=f32([t]), y=f32([d_r2(marker_B, t)]),
                          marker=dict(color=PURPLE if marker_B is BT else GREY)))
        shown = bar_vals * bars
        d.append(dict(y=f32(shown), text=[f"{v:.0%}" if bars >= 1 else "" for v in shown]))
        d.append(dict(x=px, y=py) if bars >= 1 else dict(x=[], y=[]))
        scene_ann = []
        if anchor_on:
            scene_ann.append(dict(x=a_pt[0], y=a_pt[1], z=a_pt[2], text="<b>a</b>", showarrow=True, arrowhead=0,
                                  ax=-30, ay=30, font=dict(size=16, color=mpa.INK)))
        if sheet_op > 0:
            corner = sheet(w, anchor, Bt, np.array([-LOCAL_RADIUS, 0.0]))
            scene_ann.append(dict(x=corner[0], y=corner[1], z=corner[2], text="<b>M′</b>", showarrow=False,
                                  xanchor="right", font=dict(size=18, color=PURPLE)))
        ann = [dict(x=0.0, y=1.075, xref="paper", yref="paper", xanchor="left", text=f"<b>{TITLES[stage]}</b>",
                    showarrow=False, font=dict(size=17, color=mpa.INK)),
               dict(x=0.0, y=1.03, xref="paper", yref="paper", xanchor="left", text=text, showarrow=False,
                    font=dict(size=13, color="#444"), align="left"),
               dict(x=0.0, y=-0.085, xref="paper", yref="paper", xanchor="left", yanchor="top", text=CAPTION,
                    showarrow=False, font=dict(size=11, color="#666"), align="left"),
               dict(x=0.01, y=0.03, xref="paper", yref="paper", xanchor="left", yanchor="bottom",
                    text=indicator or "", showarrow=False, font=dict(size=12, color=mpa.INK, family="monospace"),
                    align="left", bgcolor="rgba(255,255,255,0.8)" if indicator else None)]
        ann += [dict(x=0.5, y=1.0, xref=f"x{ref} domain", yref=f"y{ref} domain", yanchor="bottom", showarrow=False,
                     text=text, font=dict(size=11)) for ref, text in panel_headers]
        return m, d, dict(scene=dict(camera=cam, annotations=scene_ann), annotations=ann)

    frames, slider_labels = [], []

    def add(stage, cam, text, **kw):
        m, data, layout = state(stage, cam, text, **kw)
        data = [dict(dd, type=fig.data[i].type) for i, dd in zip([0, 1, 2, 3] + dynamic, m + data)]
        frames.append(go.Frame(data=data, traces=[0, 1, 2, 3] + dynamic, layout=layout, name=str(len(frames))))
        slider_labels.append(f"stage {stage} · frame {len(frames)}")

    az0 = -2.2 + 1.6 + 0.5  # where the first animation's camera ends
    ctr_pt = sheet(w, anchor, zero, np.zeros(2))
    focus = scene_point(0.3 * a_pt + 0.7 * ctr_pt + np.array([0.0, 0.0, 0.2]))
    ind_w = f"frozen: w = ({w[0]:+.2f}, {w[1]:+.2f}, {w[2]:+.2f}), b = {b:+.2f}"

    t1 = "The fitted probe of the first animation. From here on w and b stay fixed; nothing below refits them."
    for i in range(1, 9):
        add(1, camera(az0), t1, anchor_on=i > 3, indicator=ind_w)
    zoom = dict(dist=1.15, elev=0.8)
    for i in range(1, 11):
        e = _e(i / 10)
        cen = {k: focus[k] * e for k in "xyz"}
        add(1, camera(az0 - 1.1 * e, dist=2.0 - (2.0 - zoom["dist"]) * e, elev=0.5 + 0.3 * e, center=cen), t1,
            anchor_on=True, m_op=1.0 - 0.65 * e, m_surf_op=0.45 * (1 - e), indicator=ind_w)
    az1 = az0 - 1.1  # looking down onto M'

    def cam(az):
        return camera(az, center=focus, **zoom)

    off = dict(m_op=0.35, m_surf_op=0.0, anchor_on=True)
    t2 = ("New data near a, on a sheet M′ off M. M′ is displaced along a direction the probe ignores (w·Δ = 0), so "
          "only its bending can change a prediction.")
    for i in range(1, 9):
        add(2, cam(az1), t2, sheet_op=_e(i / 8), indicator=ind_w, **off)
    t2b = "Each new point carries the label of its coordinates (u, v): the same label field y as on M, drawn in orange."
    for i in range(1, 7):
        add(2, cam(az1), t2b, sheet_op=1.0, label_op=0.5 * _e(i / 6), cut=i > 3, indicator=ind_w,
            **off)
    t2c = ("The frozen probe predicts on M′ (green); red is what it misses. M′ is flat: t = 0, the baseline. Right: y and "
           "ŷ along the dark cut, minus their tangent lines.")
    lab = dict(sheet_op=1.0, label_op=0.5, cut=True)
    for i in range(1, 9):
        add(2, cam(az1), t2c, probe_op=0.5 * _e(i / 8), resid=_e((i - 3) / 5), indicator=readout("flat sheet", 0.0, BT),
            marker_B=BT, curve_T_upto=(0, 0), **lab, **off)
    pr = dict(probe_op=0.5, resid=1.0, **lab, **off)
    t3 = ("Bend M′ so that the probe-facing curvature K′ = (w·n)B approaches the label's H′: the green cut takes the "
          "orange cut's shape and the error falls.")
    for i in range(1, 19):
        t = _e(i / 18)
        add(3, cam(az1 + 0.25 * t), t3, B=BT, t=t, indicator=readout("toward bend", t, BT), curve_T_upto=(0, t),
            marker_B=BT, **pr)
    az2 = az1 + 0.25
    t4 = "Reverse the same bend. At t = −1 the probe's curvature points away from the label's, and the error grows."
    for i in range(1, 25):
        t = 1.0 - 2.0 * _e(i / 24)
        add(4, cam(az2), t4, B=BT, t=t, indicator=readout("toward bend", t, BT), curve_T_upto=(t, 1.0), marker_B=BT,
            **pr)
    full = (-1.25, 1.25)
    signs = [("helps" if d_r2(BR, t) > 0 else "hurts") for t in (1.0, -1.0)]
    t5 = ("Control: a random symmetric bend with the same centred strength on these points. This draw "
          f"{signs[0]} at t = +1 and {signs[1]} at t = −1; over {N_ANCHORS} anchors each sign helps at only about "
          f"{100 * (R['help'] + R['minus_help']) / 2:.0f}%.")
    for i in range(1, 7):
        t = -1.0 + _e(i / 6)
        add(5, cam(az2), t5, B=BT, t=t, indicator=readout("toward bend", t, BT), curve_T_upto=full, marker_B=BT, **pr)
    for i in range(1, 13):
        t = _e(i / 12)
        add(5, cam(az2 - 0.3 * t), t5, B=BR, t=t, indicator=readout("random bend", t, BR), curve_T_upto=full,
            curve_R_upto=(0, t), marker_B=BR, **pr)
    az3 = az2 - 0.3
    for i in range(1, 17):
        t = 1.0 - 2.0 * _e(i / 16)
        add(5, cam(az3), t5, B=BR, t=t, indicator=readout("random bend", t, BR), curve_T_upto=full,
            curve_R_upto=(t, 1.0), marker_B=BR, **pr)
    ind6 = (f"{N_ANCHORS} random anchors, {N_LOCAL} new points each<br>"
            f"toward bend: +1 helps at {T['help']:.0%}, −1 hurts at {T['hurt']:.0%}<br>"
            f"random bend: +1 helps at {R['help']:.0%}, −1 helps at {R['minus_help']:.0%}<br>"
            f"M's own bend: +1 helps at {O['help']:.0%}, −1 hurts at {O['hurt']:.0%}<br>"
            "paper (galaxies, black ranges): 79–99% / 97–100%;<br>"
            "  random direction 22–36% / 64–80%")
    t6 = ("At random anchors, bending toward the label helps and bending away hurts nearly everywhere; the random bend "
          "helps about equally rarely with either sign.")
    for i in range(1, 21):
        t = -1.0 + 2.0 * _e(min(1.0, i / 10))
        add(6, cam(az3 + 0.4 * np.sin(np.pi * i / 20)), t6, B=BT, t=t, indicator=ind6, curve_T_upto=full,
            curve_R_upto=full, marker_B=BT, bars=_e(i / 14), **pr)

    frame_opts = dict(frame=dict(duration=mpa.FRAME_MS, redraw=True), transition=dict(duration=0), mode="immediate")
    fig.update(frames=frames)
    first = frames[0]
    for idx, tr in zip(first.traces, first.data):
        fig.data[idx].update(tr)
    fig.update_layout(first.layout)

    def span(*arrays):
        lo, hi = min(a.min() for a in arrays), max(a.max() for a in arrays)
        return [lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo)]

    fig.update_layout(
        template="simple_white", font=dict(family="Helvetica, Arial, sans-serif", color=mpa.INK),
        margin=dict(l=10, r=20, t=95, b=115),
        legend=dict(x=0.01, y=0.9, bgcolor="rgba(255,255,255,0.75)", font=dict(size=11), itemclick="toggle"),
        scene=dict(xaxis=dict(range=ranges["x"], title="x₁", showbackground=False),
                   yaxis=dict(range=ranges["y"], title="x₂", showbackground=False),
                   zaxis=dict(range=ranges["z"], title="x₃", showbackground=False),
                   aspectmode="manual", aspectratio=aspect),
        xaxis=dict(range=[tau[0], tau[-1]], title="position along the cut through a", zeroline=True),
        yaxis=dict(title="minus tangent line", range=span(y_cut, *probe_cuts), zeroline=True),
        xaxis2=dict(range=[ts[0], ts[-1]], title="bend scale t (0 flat, +1 bend, −1 reversed)", zeroline=True),
        yaxis2=dict(title="local R² − flat", range=span(curve_T, curve_R), zeroline=True),
        xaxis3=dict(tickfont=dict(size=10)),
        yaxis3=dict(range=[0, 1.15], tickformat=".0%", title="share of anchors"),
        updatemenus=[
            dict(type="buttons", direction="left", x=0.0, y=-0.005, xanchor="left", yanchor="top", showactive=False,
                 pad=dict(t=0, r=6), buttons=[
                     dict(label="▶ Play", method="animate", args=[None, dict(fromcurrent=True, **frame_opts)]),
                     dict(label="❚❚ Pause", method="animate",
                          args=[[None], dict(frame=dict(duration=0, redraw=False), transition=dict(duration=0),
                                             mode="immediate")]),
                     dict(label="↺ Restart", method="animate", args=[None, dict(fromcurrent=False, **frame_opts)])])],
        sliders=[dict(active=0, x=0.2, len=0.44, y=0.0, yanchor="top", pad=dict(t=0, b=0),
                      currentvalue=dict(visible=True, prefix="", xanchor="right", font=dict(size=12, color=mpa.INK)),
                      font=dict(color="rgba(0,0,0,0)"),  # tick labels hidden; the current value names the stage
                      steps=[dict(label=lab_, method="animate",
                                  args=[[fr.name], dict(frame=dict(duration=0, redraw=True), transition=dict(duration=0),
                                                        mode="immediate")])
                             for fr, lab_ in zip(frames, slider_labels)])])
    return fig


def _e(x):
    return float(mpa._ease(np.clip(x, 0.0, 1.0)))


# Layer toggles for the HTML, as in the first animation
TOGGLES = [("manifold M", [0, 1]), ("sheet M′", [5, 6, 11]), ("label on M′", [7]), ("probe on M′", [8]),
           ("residuals", [9])]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=HERE)
    ap.add_argument("--skip-video", action="store_true", help="write the HTML only")
    ap.add_argument("--fps", type=float, default=1000 / mpa.FRAME_MS)
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig = build_figure(mpa.make_problem())
    html = args.out_dir / "out_of_sample_probe_animation.html"
    fig.write_html(html, include_plotlyjs=True, auto_play=False, full_html=True, default_width="100%",
                   default_height="100vh", config=dict(displaylogo=False, scrollZoom=True, responsive=True),
                   post_script=f"const TOGGLES = {json.dumps(TOGGLES)};" + mpa.TOGGLE_SCRIPT)
    print(f"wrote {html} ({html.stat().st_size / 1e6:.1f} MB, {len(fig.frames)} frames)")
    if not args.skip_video:
        mp4 = args.out_dir / "out_of_sample_probe_animation.mp4"
        mpa.write_video(fig, mp4, args.fps)
        print(f"wrote {mp4} ({mp4.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
