# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.5.1", "plotly==7.1.0", "kaleido==1.4.0"]
# ///
"""Why a flat probe curves on M: the split of w into w_T and w_N, in two dimensions.

The manifold is a curve M in R^2, an arc of the ellipse x(theta) = (1.6 cos theta, sin theta). A synthetic label y on M
is an affine function of x plus a term no affine function can produce. An affine probe yhat(x) = w.x + b is fitted by
plain gradient descent on the ordinary least-squares loss mean_i (y_i - w.x_i - b)^2: it squares the vertical gaps in y
at fixed x. In R^2 the probe's level sets w.x + b = c are parallel straight lines and w is their normal, so the probe has
zero Hessian there. At each point of M the fixed w splits into w_T along M and w_N off M, and the split turns as M turns.
Walking a distance h along M, the curve leaves its tangent line by about (1/2) II(T, T) h^2, and the probe reads that gap
through w, so along M the probe's second derivative is K = <w_N, II(T, T)>. The last stage sets K against the label's own
second derivative along M, H = Hess_M y = d^2 y / ds^2, s the arc length.

The math (first half of this file) needs numpy only, so tests import it without plotly. The figure, the HTML and the
MP4 need plotly, kaleido (with a Chrome) and ffmpeg, and reuse the first animation's controls and video writer:

    uv run tools/animation/probe_normal_split_animation.py               # HTML and MP4 next to this file
    uv run tools/animation/probe_normal_split_animation.py --skip-video  # HTML only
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
# The manifold M: an arc of an ellipse. Over the arc the tangent turns through 270 degrees, so it is parallel to any
# fixed w somewhere, and there w_N = 0.

A_AX, B_AX = 1.6, 1.0
THETA = (-0.5 * np.pi, 1.0 * np.pi)


def embed(th, a=A_AX, b=B_AX):
    th = np.asarray(th, dtype=float)
    return np.stack([a * np.cos(th), b * np.sin(th)], axis=-1)


def d_embed(th, a=A_AX, b=B_AX):
    th = np.asarray(th, dtype=float)
    return np.stack([-a * np.sin(th), b * np.cos(th)], axis=-1)


def dd_embed(th, a=A_AX, b=B_AX):
    th = np.asarray(th, dtype=float)
    return np.stack([-a * np.cos(th), -b * np.sin(th)], axis=-1)


def speed(th, a=A_AX, b=B_AX):
    return np.linalg.norm(d_embed(th, a, b), axis=-1)


def tangent(th, a=A_AX, b=B_AX):
    return d_embed(th, a, b) / speed(th, a, b)[..., None]


def normal(th, a=A_AX, b=B_AX):
    t = tangent(th, a, b)
    return np.stack([-t[..., 1], t[..., 0]], axis=-1)


def second_fundamental_form(th, a=A_AX, b=B_AX):
    """II(T, T) = d^2 x / ds^2, a vector normal to M (the curve's curvature vector kappa N)."""
    t, dd, sp = tangent(th, a, b), dd_embed(th, a, b), speed(th, a, b)
    return (dd - np.sum(dd * t, axis=-1, keepdims=True) * t) / sp[..., None] ** 2


def split(w, th, a=A_AX, b=B_AX):
    """w = w_T + w_N against M at theta: w_T along the tangent, w_N along the normal."""
    t = tangent(th, a, b)
    w_t = np.sum(t * w, axis=-1, keepdims=True) * t
    return w_t, np.asarray(w, dtype=float) - w_t


def probe_hessian(w, th, a=A_AX, b=B_AX):
    """K = <w_N, II(T, T)>, the second derivative of w.x along M in arc length."""
    return second_fundamental_form(th, a, b) @ np.asarray(w, dtype=float)


def gap(th, h, a=A_AX, b=B_AX):
    """x(s + h) - [x(s) + h T(s)]: how far M has left its tangent line after arc length h."""
    s0 = float(np.interp(th, TH_GRID, S_GRID))
    return embed(theta_of_s(s0 + h), a, b) - embed(th, a, b) - h * tangent(th, a, b)


# arc length s(theta) on a fine grid, and its inverse
TH_GRID = np.linspace(*THETA, 8001)
S_GRID = np.concatenate([[0.0], np.cumsum(0.5 * (speed(TH_GRID[1:]) + speed(TH_GRID[:-1])) * np.diff(TH_GRID))])
S_TOTAL = float(S_GRID[-1])


def theta_of_s(s):
    return np.interp(s, S_GRID, TH_GRID)


# ---------------------------------------------------------------------------------------------------------------------
# The label: affine in x plus a term along M that no affine function of x reaches.

TRUE_W = np.array([0.8, -0.6])
TRUE_B = 0.3
EXTRA_AMP, EXTRA_FREQ = 0.25, 3.0


def label(th):
    th = np.asarray(th, dtype=float)
    return embed(th) @ TRUE_W + TRUE_B + EXTRA_AMP * np.sin(EXTRA_FREQ * th)


def label_hessian(th):
    """H = d^2 y / ds^2 along M: TRUE_W.II plus the extra term's second derivative in arc length."""
    th = np.asarray(th, dtype=float)
    sp = speed(th)
    sp_th = np.sum(dd_embed(th) * d_embed(th), axis=-1) / sp
    g1 = EXTRA_AMP * EXTRA_FREQ * np.cos(EXTRA_FREQ * th)
    g2 = -EXTRA_AMP * EXTRA_FREQ**2 * np.sin(EXTRA_FREQ * th)
    return probe_hessian(TRUE_W, th) + g2 / sp**2 - g1 * sp_th / sp**3


def predict(w, b, th):
    return embed(th) @ np.asarray(w, dtype=float) + b


# ---------------------------------------------------------------------------------------------------------------------
# Ordinary least squares, by its closed form and by plain gradient descent.

def ols_loss(X, y, w, b):
    return float(np.mean((y - X @ w - b) ** 2))


def ols_closed_form(X, y):
    Z = np.column_stack([X, np.ones(len(X))])
    p = np.linalg.lstsq(Z, y, rcond=None)[0]
    return p[:-1], float(p[-1])


def ols_gd(X, y, w0, b0, steps):
    """Gradient descent on mean (y - Xw - b)^2 with step 1 / (largest eigenvalue of its Hessian); every iterate."""
    Z = np.column_stack([X, np.ones(len(X))])
    step = 1.0 / np.linalg.eigvalsh(2.0 * Z.T @ Z / len(X)).max()
    p = np.concatenate([w0, [b0]]).astype(float)
    path = [p.copy()]
    for _ in range(steps):
        p = p + step * 2.0 * Z.T @ (y - Z @ p) / len(X)
        path.append(p.copy())
    path = np.array(path)
    return path[:, :-1], path[:, -1]


N_POINTS = 48
GD_STEPS = 300
W0, B0 = np.array([-0.5, 0.9]), 0.0
SEED = 0


def make_problem():
    rng = np.random.default_rng(SEED)
    s = np.sort(rng.uniform(0.0, S_TOTAL, N_POINTS))  # uniform in arc length
    th = theta_of_s(s)
    X, y = embed(th), label(th)
    W, B = ols_gd(X, y, W0, B0, GD_STEPS)
    w_star, b_star = ols_closed_form(X, y)
    losses = np.array([ols_loss(X, y, w, b) for w, b in zip(W, B)])
    return dict(s=s, th=th, X=X, y=y, W=W, B=B, losses=losses, w_star=w_star, b_star=b_star,
                loss_star=ols_loss(X, y, w_star, b_star))


# ---------------------------------------------------------------------------------------------------------------------
# The figure. Everything below needs plotly.

BLUE, ORANGE, GREEN, RESID, INK = mpa.BLUE, mpa.ORANGE, mpa.GREEN, mpa.RESID, mpa.INK
PURPLE, GREY = "#7b4fa6", "#8a8a8a"
ARROW = 0.7          # drawn arrow length per unit of w
PEEL_H = 0.45        # largest arc length h in the peel-off stage
XR, YR = (-2.35, 2.35), (-1.55, 1.55)
ZOOM_HALF = 0.36     # half-width of the left panel's window around p in stage 4
TITLES = {1: "Stage 1 · a curved manifold M and a label y on it",
          2: "Stage 2 · ordinary least squares fits one global w",
          3: "Stage 3 · one fixed w, split against M point by point",
          4: "Stage 4 · why the probe curves: M leaves its tangent line",
          5: "Stage 5 · the label's curvature against the probe's"}
CAPTION = ("Codimension one: in R² the normal space of M is a line, so w_N = (w·N)N and ⟨w_N, II⟩ = (w·N)κ. In the "
           "paper's setting (R^768 for ViT-B) the normal space has many<br>directions and II(u, v) is a vector in it; "
           "the same split and the same ⟨w_N, II⟩ apply. y is a synthetic field on M, not something M causes.")


def _arrow(p, v, color, name, width=3, showlegend=True):
    import plotly.graph_objects as go
    return go.Scatter(x=[], y=[], mode="lines+markers", line=dict(color=color, width=width), name=name,
                      marker=dict(symbol=["circle", "arrow"], size=[1, 13], angleref="previous", color=color),
                      showlegend=showlegend, hoverinfo="skip", xaxis="x", yaxis="y")


def _arrow_xy(p, v):
    return dict(x=[p[0], p[0] + ARROW * v[0]], y=[p[1], p[1] + ARROW * v[1]])


def build_figure(prob):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    s_d, th_d, y_d, W, B = prob["s"], prob["th"], prob["y"], prob["W"], prob["B"]
    w_fin, b_fin = W[-1], B[-1]
    s_plot = np.linspace(0.0, S_TOTAL, 500)
    th_plot = theta_of_s(s_plot)
    curve = embed(th_plot)
    y_curve = label(th_plot)
    K = probe_hessian(w_fin, th_plot)
    H = label_hessian(th_plot)
    gx, gy = np.linspace(-3.2, 3.2, 65), np.linspace(-2.6, 2.6, 53)  # past the axes
    GX, GY = np.meshgrid(gx, gy)

    fig = make_subplots(rows=2, cols=2, column_widths=[0.56, 0.44], row_heights=[0.5, 0.5],
                        specs=[[{"rowspan": 2}, {}], [None, {}]], horizontal_spacing=0.08, vertical_spacing=0.16)
    traces = [
        go.Contour(x=gx, y=gy, z=np.zeros_like(GX), showscale=False, name="level lines wᵀx + b = c",
                   contours=dict(coloring="lines", start=-3.0, end=3.0, size=0.25),
                   colorscale=[[0, GREEN], [1, GREEN]], line=dict(width=1), opacity=0.55, hoverinfo="skip",
                   showlegend=True),                                                                          # 0
        go.Scatter(mode="lines", line=dict(color=BLUE, width=4), name="manifold M", hoverinfo="skip"),          # 1
        go.Scatter(mode="markers", marker=dict(color=BLUE, size=6), name="data points x_i", hoverinfo="skip"),  # 2
        go.Scatter(mode="lines", line=dict(color=GREY, width=1.5, dash="dash"), name="tangent line at p",
                   hoverinfo="skip"),                                                                         # 3
        _arrow(None, None, GREEN, "w (fixed)", 4),                                                            # 4
        _arrow(None, None, GREY, "w_T, along M"),                                                             # 5
        _arrow(None, None, PURPLE, "w_N, off M"),                                                             # 6
        go.Scatter(mode="lines", line=dict(color=RESID, width=4), name="gap from tangent line",
                   hoverinfo="skip"),                                                                         # 7
        go.Scatter(mode="markers", marker=dict(color=INK, size=10, symbol="diamond"), name="point p",
                   hoverinfo="skip"),                                                                         # 8
    ]
    for tr in traces:
        fig.add_trace(tr, row=1, col=1)
    top = [
        go.Scatter(mode="lines", line=dict(color=ORANGE, width=3), name="label y along M"),                    # 9
        go.Scatter(mode="markers", marker=dict(color=ORANGE, size=6), name="labels y_i", showlegend=False),   # 10
        go.Scatter(mode="lines", line=dict(color=GREEN, width=3), name="probe ŷ along M"),                    # 11
        go.Scatter(mode="lines", line=dict(color=RESID, width=2), name="residuals y_i − ŷ_i (vertical)"),     # 12
        go.Scatter(mode="lines", line=dict(color=GREEN, width=4), showlegend=False),                          # 13
        go.Scatter(mode="lines", line=dict(color=INK, width=2, dash="dash"), name="½ K_p h²"),                # 14
    ]
    for tr in top:
        tr.update(hoverinfo="skip")
        fig.add_trace(tr, row=1, col=2)
    bottom = [
        go.Scatter(mode="lines", line=dict(color=GREEN, width=3), name="K = ⟨w_N, II⟩ (probe)"),               # 15
        go.Scatter(mode="lines", line=dict(width=0), showlegend=False),                                       # 16
        go.Scatter(mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(184,66,58,0.28)",
                   name="mismatch H − K"),                                                                    # 17
        go.Scatter(mode="lines", line=dict(color=ORANGE, width=3), name="H = Hess_M y (label)"),               # 18
        go.Scatter(mode="markers", marker=dict(color=INK, size=9, symbol="diamond"), showlegend=False),       # 19
    ]
    for tr in bottom:
        tr.update(hoverinfo="skip")
        fig.add_trace(tr, row=2, col=2)
    walks = [
        go.Scatter(mode="lines", line=dict(color=BLUE, width=10), opacity=0.4, name="walk h along M"),         # 20
        go.Scatter(mode="lines", line=dict(color=GREY, width=5), name="walk h along the tangent"),             # 21
        go.Scatter(mode="markers", marker=dict(color="white", size=12, line=dict(color=BLUE, width=3)),
                   name="end on M: x(s + h)"),                                                                # 22
        go.Scatter(mode="markers", marker=dict(color="white", size=12, line=dict(color=GREY, width=3)),
                   name="end on the tangent: p + hT"),                                                        # 23
    ]
    for tr in walks:
        tr.update(hoverinfo="skip")
        fig.add_trace(tr, row=1, col=1)
    n_tr = len(fig.data)

    y_lo, y_hi = min(y_curve.min(), predict(W[0], B[0], th_plot).min()), max(y_curve.max(),
                                                                             predict(W[0], B[0], th_plot).max())
    global_y2 = [y_lo - 0.15, y_hi + 0.15]
    curv_lo, curv_hi = min(K.min(), H.min()), max(K.max(), H.max())
    pad = 0.1 * (curv_hi - curv_lo)

    # the peel-off point: where the fitted probe's curvature is largest in size, kept off the arc's ends
    inner = (s_plot > 0.12 * S_TOTAL) & (s_plot < 0.88 * S_TOTAL)
    j_p = int(np.flatnonzero(inner)[np.argmax(np.abs(K[inner]))])
    s_p, th_p = s_plot[j_p], th_plot[j_p]
    x_p, t_p, n_p = embed(th_p), tangent(th_p), normal(th_p)
    c_zoom = 0.5 * (x_p + embed(theta_of_s(s_p + PEEL_H)))  # the stage-4 window's centre: between p and the walk's end
    K_p = float(probe_hessian(w_fin, th_p))
    h_win = np.linspace(-PEEL_H, PEEL_H, 201)
    yhat_win = predict(w_fin, b_fin, theta_of_s(np.clip(s_p + h_win, 0, S_TOTAL)))
    detr = yhat_win - (predict(w_fin, b_fin, th_p) + (w_fin @ t_p) * h_win)
    para = 0.5 * K_p * h_win**2
    peel_y2 = [min(detr.min(), para.min()) - 0.05, max(detr.max(), para.max()) + 0.05]

    frames, slider_labels = [], []
    E = dict(x=[], y=[])

    def add(stage, text, *, m_upto=1.0, data_on=True, label_upto=1.0, probe=None, resid=False, contour=None,
            p_th=None, split_w=None, k_upto=None, peel_h=None, h_on=False, zoom=0.0, indicator=""):
        d = {i: dict(E) for i in range(n_tr)}
        jm = max(2, int(round(m_upto * len(s_plot))))
        d[1] = dict(x=curve[:jm, 0], y=curve[:jm, 1])
        d[2] = dict(x=prob["X"][:, 0], y=prob["X"][:, 1]) if data_on else dict(E)
        d[0] = dict(z=np.zeros_like(GX), opacity=0.0)
        if contour is not None:
            w, b = contour
            d[0] = dict(z=w[0] * GX + w[1] * GY + b, opacity=0.55)
        if peel_h is None:
            jl = max(2, int(round(label_upto * len(s_plot))))
            d[9] = dict(x=s_plot[:jl], y=y_curve[:jl])
            d[10] = dict(x=s_d, y=y_d) if data_on else dict(E)
            if probe is not None:
                w, b = probe
                d[11] = dict(x=s_plot, y=predict(w, b, th_plot))
                if resid:
                    yh = predict(w, b, th_d)
                    nan = np.full_like(s_d, np.nan)
                    d[12] = dict(x=np.column_stack([s_d, s_d, nan]).ravel(),
                                 y=np.column_stack([y_d, yh, nan]).ravel())
        if p_th is not None:
            p, t = embed(p_th), tangent(p_th)
            d[3] = dict(x=[p[0] - 2.2 * t[0], p[0] + 2.2 * t[0]], y=[p[1] - 2.2 * t[1], p[1] + 2.2 * t[1]])
            d[8] = dict(x=[p[0]], y=[p[1]])
            if split_w is not None:
                wt, wn = split(split_w, p_th)
                sc = 1.0 - 0.6 * zoom
                d[4], d[5], d[6] = _arrow_xy(p, sc * split_w), _arrow_xy(p, sc * wt), _arrow_xy(p, sc * wn)
        elif split_w is not None:
            d[4] = _arrow_xy(np.zeros(2), split_w)
        # always two walk labels, hidden when unused: every frame keeps the same number of annotations, which
        # plotly needs to update them by position
        walk_notes = [dict(text="", x=0, y=0, xref="x", yref="y", showarrow=False, visible=False) for _ in range(2)]
        if peel_h is not None:
            # two walks of the same length h from p: along M, and straight along the tangent line
            path = embed(theta_of_s(np.linspace(s_p, min(s_p + peel_h, S_TOTAL), 40)))
            end_t, end_m = x_p + peel_h * t_p, path[-1]
            d[20] = dict(x=path[:, 0], y=path[:, 1])
            d[21] = dict(x=[x_p[0], end_t[0]], y=[x_p[1], end_t[1]])
            d[22] = dict(x=[end_m[0]], y=[end_m[1]])
            d[23] = dict(x=[end_t[0]], y=[end_t[1]])
            d[7] = dict(x=[end_t[0], end_m[0]], y=[end_t[1], end_m[1]])
            if peel_h > 0.15:
                walk_notes = []
                # labels pushed off the curve: the M end toward N (M bends that way), the tangent end away from it
                for pt, sign, txt, col in ((end_m, 1, "end of the walk along M", BLUE),
                                           (end_t, -1, "end of the walk along the tangent", GREY)):
                    walk_notes.append(dict(x=pt[0], y=pt[1], xref="x", yref="y", text=txt, showarrow=True,
                                           arrowhead=0, arrowcolor=col, ax=70 * sign * n_p[0], ay=-70 * sign * n_p[1],
                                           font=dict(size=11, color=col), bgcolor="rgba(255,255,255,0.85)",
                                           visible=True))
            on = np.abs(h_win) <= peel_h + 1e-12
            d[13] = dict(x=s_p + h_win[on], y=detr[on])
            d[14] = dict(x=s_p + h_win, y=para)
        if k_upto is not None:
            jk = max(2, int(round(k_upto * len(s_plot))))
            d[15] = dict(x=s_plot[:jk], y=K[:jk])
            jp = min(jk - 1, len(s_plot) - 1)
            d[19] = dict(x=[s_p], y=[K_p]) if peel_h is not None else dict(x=[s_plot[jp]], y=[K[jp]])
        if h_on:
            d[15] = dict(x=s_plot, y=K)
            d[16] = dict(x=s_plot, y=K)
            d[17] = dict(x=s_plot, y=H)
            d[18] = dict(x=s_plot, y=H)
            if p_th is not None:
                sp_ = float(np.interp(p_th, TH_GRID, S_GRID))
                d[19] = dict(x=[sp_, sp_], y=[float(np.interp(sp_, s_plot, K)), float(np.interp(sp_, s_plot, H))])
        conv = {}
        for i, v in d.items():
            conv[i] = {k: (mpa._f32(val) if k in ("x", "y", "z") and len(np.shape(val)) else val)
                       for k, val in v.items()}
        if peel_h is None:
            xr2, yr2, yt2 = [0, S_TOTAL], global_y2, "y (orange), ŷ (green) along M"
        else:
            xr2, yr2, yt2 = [s_p - PEEL_H, s_p + PEEL_H], peel_y2, "ŷ along M minus its tangent line at p"
        # the left panel zooms from the whole plane (zoom 0) onto a window around p (zoom 1)
        xr1 = [XR[0] + zoom * (c_zoom[0] - ZOOM_HALF - XR[0]), XR[1] + zoom * (c_zoom[0] + ZOOM_HALF - XR[1])]
        yr1 = [YR[0] + zoom * (c_zoom[1] - ZOOM_HALF - YR[0]), YR[1] + zoom * (c_zoom[1] + ZOOM_HALF - YR[1])]
        lay = dict(
            title=dict(text=f"<b>{TITLES[stage]}</b><br><span style='font-size:13px'>{text}</span>"),
            xaxis=dict(range=xr1), yaxis=dict(range=yr1), xaxis2=dict(range=xr2), yaxis2=dict(range=yr2, title=dict(text=yt2)),
            annotations=[dict(text=CAPTION, xref="paper", yref="paper", x=0.0, y=-0.13, showarrow=False,
                              align="left", xanchor="left", yanchor="top", font=dict(size=11, color=GREY)),
                         dict(text=indicator, xref="paper", yref="paper", x=0.005, y=0.995, showarrow=False,
                              align="left", xanchor="left", yanchor="top", font=dict(size=12, family="monospace"),
                              bgcolor="rgba(255,255,255,0.8)" if indicator else "rgba(0,0,0,0)")] + walk_notes)
        frames.append(go.Frame(name=str(len(frames)), traces=list(range(n_tr)),
                               data=[go.Scatter(**conv[i]) if i else go.Contour(**conv[i]) for i in range(n_tr)],
                               layout=lay))
        slider_labels.append(f"stage {stage} · frame {len(frames)}")

    # Stage 1: M and the label
    t1 = ("M is a curved 1-D manifold in the representation space R². The label y is a scalar field on M,<br>"
          "drawn on the right against arc length s along M, with its N = 48 sampled values y_i.")
    for i in range(1, 13):
        e = mpa._ease(i / 12)
        add(1, t1, m_upto=e, data_on=i == 12, label_upto=e)
    for _ in range(3):
        add(1, t1)

    # Stage 2: OLS by gradient descent
    gd_frames = np.unique(np.round(np.geomspace(1, GD_STEPS + 1, 30)).astype(int) - 1)
    t2 = ("OLS minimizes (1/N) Σ (y_i − wᵀx_i − b)²: the squared vertical gaps in y at fixed x (red), not a distance "
          "to a surface.<br>The probe is affine in x: its level lines wᵀx + b = c (green) are straight and parallel, "
          "w is their normal, and its Hessian in R² is 0.")
    for k in gd_frames:
        w, b = W[k], B[k]
        ind = (f"iteration {k:3d} / {GD_STEPS}<br>loss {prob['losses'][k]:.4f} (OLS {prob['loss_star']:.4f})<br>"
               f"w = ({w[0]:+.2f}, {w[1]:+.2f}), b = {b:+.2f}")
        add(2, t2, probe=(w, b), resid=True, contour=(w, b), split_w=w, indicator=ind)
    for _ in range(3):
        add(2, t2, probe=(w_fin, b_fin), resid=True, contour=(w_fin, b_fin), split_w=w_fin, indicator=ind)

    # Stage 3: the split along M
    t3 = ("w is one vector, but M turns. At each p it splits into w_T along M (grey) and w_N off M (purple). "
          "Where M runs along a level line,<br>w is all w_N, so K = ±|w|κ; where M runs along w, "
          "w_N = 0 and K = 0. Below: K = ⟨w_N, II⟩ along M.")
    fit = dict(probe=(w_fin, b_fin), contour=(w_fin, b_fin), split_w=w_fin)
    n3 = 48
    for i in range(n3 + 1):
        f = i / n3
        th = theta_of_s(f * S_TOTAL * 0.999 + 0.0005 * S_TOTAL)
        wt, wn = split(w_fin, th)
        k_ = float(probe_hessian(w_fin, th))
        ind = (f"s = {f * S_TOTAL:4.2f}<br>|w_T| = {np.linalg.norm(wt):.2f}, |w_N| = {np.linalg.norm(wn):.2f}<br>"
               f"K = ⟨w_N, II⟩ = {k_:+.2f}")
        add(3, t3, p_th=th, k_upto=max(f, 0.004), indicator=ind, **fit)

    # Stage 4: peel-off at p
    t4 = ("From p, take two walks of the same length h: along M (blue) and straight along the tangent line (grey). "
          "The red gap between their ends is ≈ ½ II(T, T) h², along N.<br>Along the tangent the probe changes linearly; "
          "along M it also picks up w·gap ≈ ½ ⟨w_N, II⟩ h², which only w_N sees. Right: ŷ along M minus the tangent "
          "walk's ŷ, against ½ K_p h² (dashed).")
    k_of = dict(k_upto=1.0)
    for i in range(1, 25):
        h = PEEL_H * mpa._ease(i / 24)
        g = gap(th_p, h)
        ind = (f"h = {h:4.2f}<br>w·gap = {w_fin @ g:+.4f}<br>½ K_p h² = {0.5 * K_p * h * h:+.4f}<br>"
               f"K_p = ⟨w_N, II⟩ = {K_p:+.2f}")
        add(4, t4, p_th=th_p, peel_h=h, zoom=mpa._ease(min(1.0, i / 8)), indicator=ind, **fit, **k_of)
    for _ in range(6):
        add(4, t4, p_th=th_p, peel_h=PEEL_H, zoom=1.0, indicator=ind, **fit, **k_of)

    # Stage 5: H against K
    t5 = ("Orange: how the label curves along M, H = d²y/ds². Green: how the fitted probe curves along M, ⟨w_N, II⟩. "
          "Red: the gap between them.<br>OLS picks w once for all of M, and K is linear in w: two numbers set the "
          "whole green curve, so it cannot follow H at every point.")
    n5 = 30
    for i in range(n5 + 1):
        f = i / n5
        th = theta_of_s(f * S_TOTAL * 0.999 + 0.0005 * S_TOTAL)
        k_, h_ = float(probe_hessian(w_fin, th)), float(label_hessian(th))
        ind = f"s = {f * S_TOTAL:4.2f}<br>H = {h_:+.2f}, K = {k_:+.2f}<br>H − K = {h_ - k_:+.2f}"
        add(5, t5, p_th=th, h_on=True, resid=True, indicator=ind, **fit)
    for _ in range(4):
        add(5, t5, p_th=th, h_on=True, resid=True, indicator=ind, **fit)

    frame_opts = dict(frame=dict(duration=mpa.FRAME_MS, redraw=True), transition=dict(duration=0), mode="immediate")
    fig.update(frames=frames)
    first = frames[0]
    for idx, tr in zip(first.traces, first.data):
        fig.data[idx].update(tr)
    fig.update_layout(first.layout)
    fig.update_layout(
        template="simple_white", font=dict(family="Helvetica, Arial, sans-serif", color=INK),
        margin=dict(l=60, r=215, t=105, b=125),
        legend=dict(x=1.02, y=1.0, xanchor="left", traceorder="normal", font=dict(size=10), itemclick="toggle"),
        xaxis=dict(range=list(XR), title="x₁", zeroline=False, constrain="domain"),
        yaxis=dict(range=list(YR), title="x₂", zeroline=False, scaleanchor="x", scaleratio=1),
        xaxis2=dict(title="arc length s along M"),
        xaxis3=dict(range=[0, S_TOTAL], title="arc length s along M"),
        yaxis3=dict(range=[curv_lo - pad, curv_hi + pad], title="second derivative along M", zeroline=True),
        updatemenus=[
            dict(type="buttons", direction="left", x=0.0, y=-0.035, xanchor="left", yanchor="top", showactive=False,
                 pad=dict(t=0, r=6), buttons=[
                     dict(label="▶ Play", method="animate", args=[None, dict(fromcurrent=True, **frame_opts)]),
                     dict(label="❚❚ Pause", method="animate",
                          args=[[None], dict(frame=dict(duration=0, redraw=False), transition=dict(duration=0),
                                             mode="immediate")]),
                     dict(label="↺ Restart", method="animate", args=[None, dict(fromcurrent=False, **frame_opts)])])],
        sliders=[dict(active=0, x=0.2, len=0.5, y=-0.03, yanchor="top", pad=dict(t=0, b=0),
                      currentvalue=dict(visible=True, prefix="", xanchor="right", font=dict(size=12, color=INK)),
                      font=dict(color="rgba(0,0,0,0)"),
                      steps=[dict(label=lab_, method="animate",
                                  args=[[fr.name], dict(frame=dict(duration=0, redraw=True), transition=dict(duration=0),
                                                        mode="immediate")])
                             for fr, lab_ in zip(frames, slider_labels)])])
    return fig


TOGGLES = [("level lines", [0]), ("w split", [3, 4, 5, 6]), ("residuals", [12]), ("mismatch fill", [16, 17])]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=HERE)
    ap.add_argument("--skip-video", action="store_true", help="write the HTML only")
    ap.add_argument("--fps", type=float, default=1000 / mpa.FRAME_MS)
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig = build_figure(make_problem())
    html = args.out_dir / "probe_normal_split_animation.html"
    fig.write_html(html, include_plotlyjs=True, auto_play=False, full_html=True, default_width="100%",
                   default_height="100vh", config=dict(displaylogo=False, scrollZoom=True, responsive=True),
                   post_script=f"const TOGGLES = {json.dumps(TOGGLES)};" + mpa.TOGGLE_SCRIPT)
    print(f"wrote {html} ({html.stat().st_size / 1e6:.1f} MB, {len(fig.frames)} frames)")
    if not args.skip_video:
        mp4 = args.out_dir / "probe_normal_split_animation.mp4"
        mpa.write_video(fig, mp4, args.fps)
        print(f"wrote {mp4} ({mp4.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
