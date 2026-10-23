# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.5.1", "plotly==7.1.0", "kaleido==1.4.0"]
# ///
"""The probe read along M, in three dimensions: a flat sheet, a bent wall, and where w_N lives.

Same curve M, label and OLS probe as the 2-D animation (probe_normal_split_animation.py). Here the third axis is the
probe's output yhat, not an input direction. The probe's graph is a flat tilted sheet over the input plane (the floor).
yhat read only on M is a 1-D curve in this 3-D space, and two pictures give it: the part of the sheet directly above M,
and the cut of the sheet through a vertical wall raised along M. Then w, w_T and w_N are drawn: they lie in the floor
(the input space), unlike the sheet's own normal (-w, 1), which points up into the output axis. Last, the wall is
unrolled flat, which gives yhat(s) and y(s) against arc length, the 2-D animation's upper right panel.

The math (first half) needs numpy only. The figure, the HTML and the MP4 need plotly, kaleido and ffmpeg:

    uv run tools/animation/probe_sheet_wall_animation.py               # HTML and MP4 next to this file
    uv run tools/animation/probe_sheet_wall_animation.py --skip-video  # HTML only
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import manifold_probe_animation as mpa  # noqa: E402
import probe_normal_split_animation as pns  # noqa: E402


HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------------------------------------------------
# Geometry of the 3-D picture: the floor is the input plane at height Z0; heights are yhat.

XR, YR = pns.XR, pns.YR
Z0 = -3.0          # the floor's height, below every yhat and y drawn
UNROLL_Y = -2.05   # the unrolled wall stands on the line x2 = UNROLL_Y


def sheet_normal(w):
    """Unit normal of the probe's graph z = w.x + b: it has a component along the output axis, so it is not w_N."""
    n = np.array([-w[0], -w[1], 1.0])
    return n / np.linalg.norm(n)


def unroll_base(s, lam):
    """Foot of the wall at arc length s, a fraction lam of the way from M (lam = 0) to a straight line (lam = 1).

    The straight line keeps the order of s and squeezes it to fit the floor: x1 from -2.2 to 2.2 over the arc.
    """
    s = np.asarray(s, dtype=float)
    on_m = pns.embed(pns.theta_of_s(s))
    flat = np.stack([-2.2 + 4.4 * s / pns.S_TOTAL, np.full_like(s, UNROLL_Y)], axis=-1)
    return (1.0 - lam) * on_m + lam * flat


def osculating_circle(th):
    """Centre and radius of the circle that best fits M at theta: centre p + II / |II|^2, radius 1 / |II| = 1 / kappa."""
    v = pns.second_fundamental_form(th)
    k2 = float(v @ v)
    return pns.embed(th) + v / k2, 1.0 / np.sqrt(k2)


def walls_heights(w, b, s):
    """yhat and y at arc length s along M: the heights of the two curves on the wall."""
    th = pns.theta_of_s(s)
    return pns.predict(w, b, th), pns.label(th)


# ---------------------------------------------------------------------------------------------------------------------
# The figure. Everything below needs plotly.

BLUE, ORANGE, GREEN, INK, PURPLE, GREY = pns.BLUE, pns.ORANGE, pns.GREEN, pns.INK, pns.PURPLE, pns.GREY
DARK = "#555555"
RED = pns.RESID
II_SCALE = 0.9     # drawn arrow length per unit of curvature
ARROW = 1.4
TITLES = {1: "Stage 1 · the floor is the input plane: M and the probe's level lines",
          2: "Picture 1 · the probe's graph is a flat sheet; ŷ on M is the part of it above M",
          3: "Picture 2 · a wall stands on M; the sheet cuts it in the same curve",
          4: "Where w_N lives: in the floor, not along the output axis",
          5: "What II looks like: M's bending, a vector in the floor",
          6: "Unroll the wall: ŷ and y against arc length s along M"}
CAPTION = ("The vertical axis is the probe's output ŷ, not an input direction; the floor is the input plane (x₁, x₂). "
           "Unrolling keeps the order of s along M and squeezes it to fit.<br>The probe's graph is flat, but the wall "
           "bends with M, so their cut bends: its curvature along M is K = ⟨w_N, II⟩.")


def _f32(a):
    return mpa._f32(a)


def _segments(starts, ends):
    nan = np.full((len(starts), 1), np.nan)
    pts = np.concatenate([starts[:, None, :], ends[:, None, :], np.repeat(nan[:, None, :], 3, axis=2)], axis=1)
    pts = pts.reshape(-1, 3)
    return dict(x=_f32(pts[:, 0]), y=_f32(pts[:, 1]), z=_f32(pts[:, 2]))


def _line3(a, b_):
    return dict(x=[a[0], b_[0]], y=[a[1], b_[1]], z=[a[2], b_[2]])


def _cone(tip, direction):
    d = np.asarray(direction, dtype=float)
    d = d / (np.linalg.norm(d) + 1e-12)
    return dict(x=[tip[0]], y=[tip[1]], z=[tip[2]], u=[d[0]], v=[d[1]], w=[d[2]])


EMPTY3 = dict(x=[], y=[], z=[])
EMPTYC = dict(x=[], y=[], z=[], u=[], v=[], w=[])


def build_figure(prob):
    import plotly.graph_objects as go

    W, B = prob["W"], prob["B"]
    w, b = W[-1], B[-1]
    s_plot = np.linspace(0.0, pns.S_TOTAL, 300)
    yh_s, y_s = walls_heights(w, b, s_plot)
    z_top = max(yh_s.max(), y_s.max()) + 0.5

    gx, gy = np.linspace(*XR, 24), np.linspace(*YR, 16)
    GX, GY = np.meshgrid(gx, gy)
    sheet_z = w[0] * GX + w[1] * GY + b

    # level lines of the probe on the floor: the floor segments where w.x + b = c, clipped to the box
    levels = np.arange(-3.0, 3.25, 0.5)
    lev = []
    d_ = np.array([-w[1], w[0]]) / np.linalg.norm(w)        # along a level line
    for c in levels:
        x0 = (c - b) * w / (w @ w)                          # the point of the line nearest the origin
        ts = np.linspace(-5, 5, 200)
        pts = x0 + ts[:, None] * d_
        ok = (pts[:, 0] >= XR[0]) & (pts[:, 0] <= XR[1]) & (pts[:, 1] >= YR[0]) & (pts[:, 1] <= YR[1])
        if ok.sum() > 1:
            seg = pts[ok][[0, -1]]
            lev += [[seg[0, 0], seg[0, 1], Z0], [seg[1, 0], seg[1, 1], Z0], [np.nan] * 3]
    lev = np.array(lev)

    def cs(c):
        return [[0, c], [1, c]]

    traces = [
        go.Scatter3d(x=_f32(lev[:, 0]), y=_f32(lev[:, 1]), z=_f32(lev[:, 2]), mode="lines",
                     line=dict(color=GREEN, width=2), opacity=0.5, name="level lines wᵀx + b = c (floor)"),   # 0
        go.Scatter3d(mode="lines", line=dict(color=BLUE, width=7), name="M (on the floor)"),                   # 1
        go.Surface(x=_f32(GX), y=_f32(GY), colorscale=cs(GREEN), showscale=False, opacity=0.35,
                   name="probe sheet z = wᵀx + b", showlegend=True),                                           # 2
        go.Scatter3d(mode="lines", line=dict(color=GREY, width=2), name="straight up from M"),                 # 3
        go.Scatter3d(mode="lines", line=dict(color=GREEN, width=9), name="ŷ on M (a curve in 3-D)"),           # 4
        go.Surface(colorscale=cs(BLUE), showscale=False, opacity=0.22, name="wall on M", showlegend=True),     # 5
        go.Scatter3d(mode="lines", line=dict(color=ORANGE, width=7), name="label y on M"),                     # 6
        go.Scatter3d(mode="lines", line=dict(color=GREEN, width=7), name="w (in the floor)"),                  # 7
        go.Cone(colorscale=cs(GREEN), showscale=False, anchor="tip", sizemode="absolute", sizeref=0.3,
                showlegend=False),                                                                             # 8
        go.Scatter3d(mode="lines", line=dict(color=GREY, width=7), name="w_T, along M"),                       # 9
        go.Cone(colorscale=cs(GREY), showscale=False, anchor="tip", sizemode="absolute", sizeref=0.3,
                showlegend=False),                                                                             # 10
        go.Scatter3d(mode="lines", line=dict(color=PURPLE, width=9), name="w_N, off M (in the floor)"),        # 11
        go.Cone(colorscale=cs(PURPLE), showscale=False, anchor="tip", sizemode="absolute", sizeref=0.3,
                showlegend=False),                                                                             # 12
        go.Scatter3d(mode="lines", line=dict(color=DARK, width=5, dash="dash"),
                     name="normal of the sheet: not w_N"),                                                     # 13
        go.Cone(colorscale=cs(DARK), showscale=False, anchor="tip", sizemode="absolute", sizeref=0.3,
                showlegend=False),                                                                             # 14
        go.Scatter3d(mode="markers", marker=dict(color=INK, size=5, symbol="diamond"), name="p and ŷ(p)"),     # 15
        go.Scatter3d(mode="lines", line=dict(color=PURPLE, width=4), opacity=0.7,
                     name="w_N along M (scaled)"),                                                             # 16
        go.Scatter3d(mode="lines", line=dict(color=INK, width=3, dash="dot"), showlegend=False),               # 17
        go.Scatter3d(mode="lines", line=dict(color=RED, width=9), name="II(T, T) = d²x/ds² (in the floor)"),   # 18
        go.Cone(colorscale=cs(RED), showscale=False, anchor="tip", sizemode="absolute", sizeref=0.3,
                showlegend=False),                                                                             # 19
        go.Scatter3d(mode="lines", line=dict(color=INK, width=3, dash="dot"),
                     name="circle that best fits M at p (radius 1/κ)"),                                        # 20
        go.Scatter3d(mode="lines", line=dict(color=RED, width=4), opacity=0.7, name="II along M (scaled)"),    # 21
    ]
    for tr in traces:
        tr.update(hoverinfo="skip")
        if isinstance(tr, go.Surface):
            tr.update(lighting=dict(ambient=0.8, diffuse=0.4, specular=0.05))
    fig = go.Figure(data=traces)
    n_tr = len(fig.data)

    s_drop = np.linspace(0.0, pns.S_TOTAL, 26)
    s_tick = np.linspace(0.02, 0.98, 22) * pns.S_TOTAL

    frames, slider_labels = [], []

    def camera(az, el=0.55, dist=2.3, center=(0, 0, -0.05)):
        return dict(eye=dict(x=dist * np.cos(az), y=dist * np.sin(az), z=el), center=dict(zip("xyz", center)),
                    up=dict(x=0, y=0, z=1))

    def add(stage, text, cam, *, m_on=1.0, lev_on=True, sheet=0.0, drops=0.0, curve=False, wall=0.0, lab=False,
            p_s=None, ticks=False, unroll=0.0, sheet_op=0.35, wall_op=0.22, ii=False, wn_only=False,
            indicator=""):
        d = {i: dict(EMPTY3) for i in range(n_tr)}
        for i in (8, 10, 12, 14, 19):
            d[i] = dict(EMPTYC)
        d[0] = dict(opacity=0.5 * (1 - unroll) if lev_on else 0.0)
        jm = max(2, int(round(m_on * len(s_plot))))
        base = unroll_base(s_plot, unroll)
        d[1] = dict(x=_f32(base[:jm, 0]), y=_f32(base[:jm, 1]), z=_f32(np.full(jm, Z0)))
        if sheet > 0:
            d[2] = dict(z=_f32(Z0 + sheet * (sheet_z - Z0)), opacity=sheet_op * (1 - unroll))
        else:
            d[2] = dict(z=_f32(np.full_like(sheet_z, np.nan)), opacity=0.0)
        if drops > 0:
            bd = unroll_base(s_drop, unroll)
            hd, _ = walls_heights(w, b, s_drop)
            st = np.column_stack([bd, np.full(len(s_drop), Z0)])
            en = np.column_stack([bd, Z0 + drops * (hd - Z0)])
            d[3] = _segments(st, en)
        if curve:
            d[4] = dict(x=_f32(base[:, 0]), y=_f32(base[:, 1]), z=_f32(yh_s))
        if wall > 0:
            top = Z0 + wall * (z_top - Z0)
            d[5] = dict(x=_f32(np.stack([base[:, 0], base[:, 0]])), y=_f32(np.stack([base[:, 1], base[:, 1]])),
                        z=_f32(np.stack([np.full(len(s_plot), Z0), np.full(len(s_plot), top)])), opacity=wall_op)
        else:
            d[5] = dict(x=_f32(np.zeros((2, 2))), y=_f32(np.zeros((2, 2))), z=_f32(np.full((2, 2), np.nan)),
                        opacity=0.0)
        if lab:
            d[6] = dict(x=_f32(base[:, 0]), y=_f32(base[:, 1]), z=_f32(y_s))
        if p_s is not None:
            th = pns.theta_of_s(p_s)
            p2 = pns.embed(th)
            p3 = np.array([p2[0], p2[1], Z0])
            wt, wn = pns.split(w, th)
            arrows = (((11, 12), wn),) if wn_only else (((7, 8), w), ((9, 10), wt), ((11, 12), wn))
            for (li, ci), vec in arrows:
                tip = p3 + ARROW * np.array([vec[0], vec[1], 0.0])
                d[li] = _line3(p3, tip)
                if np.linalg.norm(vec) > 0.04:
                    d[ci] = _cone(tip, [vec[0], vec[1], 0.0])
            if wn_only:
                d[15] = dict(x=[p3[0]], y=[p3[1]], z=[p3[2]])
            else:
                hp = float(pns.predict(w, b, th))
                q3 = np.array([p2[0], p2[1], hp])
                ntip = q3 + 1.1 * sheet_normal(w)
                d[13] = _line3(q3, ntip)
                d[14] = _cone(ntip, sheet_normal(w))
                d[15] = dict(x=[p3[0], q3[0]], y=[p3[1], q3[1]], z=[p3[2], q3[2]])
                d[17] = _line3(p3, q3)
            if ii:
                v = pns.second_fundamental_form(th)
                tip = p3 + II_SCALE * np.array([v[0], v[1], 0.0])
                d[18] = _line3(p3, tip)
                d[19] = _cone(tip, [v[0], v[1], 0.0])
                c2, r = osculating_circle(th)
                ang = np.linspace(0, 2 * np.pi, 160)
                d[20] = dict(x=_f32(c2[0] + r * np.cos(ang)), y=_f32(c2[1] + r * np.sin(ang)),
                             z=_f32(np.full(len(ang), Z0)))
        if ii:
            th_t = pns.theta_of_s(s_tick)
            p2t = pns.embed(th_t)
            st = np.column_stack([p2t, np.full(len(s_tick), Z0)])
            en = np.column_stack([p2t + 0.5 * II_SCALE * pns.second_fundamental_form(th_t), np.full(len(s_tick), Z0)])
            d[21] = _segments(st, en)
        if ticks:
            th = pns.theta_of_s(s_tick)
            p2 = pns.embed(th)
            nn = pns.normal(th)
            wn_len = nn @ w
            st = np.column_stack([p2, np.full(len(s_tick), Z0)])
            en = np.column_stack([p2 + 0.35 * wn_len[:, None] * nn, np.full(len(s_tick), Z0)])
            d[16] = _segments(st, en)
        data = []
        for i in range(n_tr):
            v = {k: (_f32(val) if k in "xyzuvw" and isinstance(val, list) else val) for k, val in d[i].items()}
            kind = type(fig.data[i])
            data.append(kind(**v))
        lay = dict(scene=dict(camera=cam),
                   title=dict(text=f"<b>{TITLES[stage]}</b><br><span style='font-size:13px'>{text}</span>"),
                   annotations=[dict(text=CAPTION, xref="paper", yref="paper", x=0.0, y=-0.02, showarrow=False,
                                     align="left", xanchor="left", yanchor="top", font=dict(size=11, color=GREY)),
                                dict(text=indicator, xref="paper", yref="paper", x=0.005, y=0.93, showarrow=False,
                                     align="left", xanchor="left", yanchor="top",
                                     font=dict(size=12, family="monospace"),
                                     bgcolor="rgba(255,255,255,0.8)" if indicator else "rgba(0,0,0,0)")])
        frames.append(go.Frame(name=str(len(frames)), traces=list(range(n_tr)), data=data, layout=lay))
        slider_labels.append(f"stage {stage} · frame {len(frames)}")

    az0 = -1.95
    t1 = ("The floor is the input space: points x = (x₁, x₂). M is the curve where the data lie. The green lines are the "
          "probe's level lines wᵀx + b = c,<br>spaced 0.5 apart in ŷ. The vertical axis is the probe's output ŷ; "
          "nothing is up there yet.")
    for i in range(1, 11):
        add(1, t1, camera(az0, el=1.6 - 0.6 * mpa._ease(i / 10)), m_on=mpa._ease(i / 10))
    for _ in range(3):
        add(1, t1, camera(az0))

    t2 = ("Lift every floor point x to height ŷ(x) = wᵀx + b: the probe's graph is a flat tilted sheet. ŷ evaluated "
          "only on M is the part of that sheet<br>directly above M (grey lines go straight up from M): a 1-D curve "
          "in 3-D. Flat sheet, but the curve is not straight.")
    for i in range(1, 13):
        add(2, t2, camera(az0 + 0.15 * i / 12), sheet=mpa._ease(i / 12))
    for i in range(1, 9):
        add(2, t2, camera(az0 + 0.15 + 0.1 * i / 8), sheet=1.0, drops=mpa._ease(i / 8))
    for i in range(1, 7):
        add(2, t2, camera(az0 + 0.25 + 0.05 * i / 6), sheet=1.0, drops=1.0, curve=True)

    t3 = ("Raise a vertical wall on M. The flat sheet cuts the bent wall in the same green curve. The label y on M "
          "(orange) lies on the wall too,<br>but on no flat sheet: no linear readout reaches its extra wiggle. "
          "A straight wall (M straight) would give a straight cut.")
    az3 = az0 + 0.3
    for i in range(1, 11):
        add(3, t3, camera(az3 + 0.2 * i / 10), sheet=1.0, drops=1.0 - mpa._ease(i / 10), curve=True,
            wall=mpa._ease(i / 10), sheet_op=0.35 - 0.15 * mpa._ease(i / 10))
    for i in range(1, 9):
        add(3, t3, camera(az3 + 0.2 + 0.15 * i / 8), sheet=1.0, curve=True, wall=1.0, lab=True, sheet_op=0.2)

    t4 = ("w, w_T and w_N lie in the floor: they are directions in the input space. w_N is the part of w that points "
          "off M within the floor.<br>The dashed arrow is the sheet's normal (−w, 1): it points up into the output "
          "axis and is not w_N. Purple ticks: w_N along M.")
    az4 = az3 + 0.35
    n4 = 34
    for i in range(n4 + 1):
        f = i / n4
        p_s = (0.03 + 0.94 * f) * pns.S_TOTAL
        th = pns.theta_of_s(p_s)
        wt, wn = pns.split(w, th)
        ind = (f"s = {p_s:4.2f}<br>|w_T| = {np.linalg.norm(wt):.2f}, |w_N| = {np.linalg.norm(wn):.2f}<br>"
               f"K = ⟨w_N, II⟩ = {float(pns.probe_hessian(w, th)):+.2f}")
        add(4, t4, camera(az4 + 0.5 * np.sin(np.pi * f), el=0.9), sheet=1.0, curve=True, wall=1.0, lab=True,
            sheet_op=0.2, p_s=p_s, ticks=True, indicator=ind)

    t6 = ("Unroll the wall flat: its foot, M, straightens into an axis of arc length s (the horizontal axis now "
          "stands for s, not x₁),<br>and the two curves become ŷ(s) (green) and y(s) (orange), the upper right panel "
          "of the 2-D animation. Their bends came from M; the green one's is K = ⟨w_N, II⟩.")
    t5 = ("II is how M bends, drawn in the floor: at p, II(T, T) = d²x/ds² (red) points toward the side M curves to, "
          "and its length is the curvature κ,<br>1 / the radius of the circle that best fits M at p (dotted). Both II "
          "and w_N lie on the normal line through p, so K = ⟨w_N, II⟩ = (w·N)κ:<br>positive when they point the same "
          "way, negative when opposite, zero where M is straight or w runs along M.")
    az5 = -np.pi / 2
    FLOOR_C = (0, 0, -0.4)  # the camera's centre on the floor in the top-down view
    for i in range(1, 11):
        e = mpa._ease(i / 10)
        add(5, t5, camera(az4 + (az5 - az4) * e, el=0.9 + 1.1 * e, dist=2.3 - 1.4 * e,
                          center=(0, 0, -0.05 + e * (FLOOR_C[2] + 0.05))), sheet=1.0 - e,
            curve=i < 6, wall=1.0, wall_op=0.22 * (1 - e), lab=i < 6, sheet_op=0.2 * (1 - e),
            p_s=0.97 * pns.S_TOTAL, wn_only=True, ii=True)
    n5 = 34
    for i in range(n5 + 1):
        f = i / n5
        p_s = (0.97 - 0.94 * f) * pns.S_TOTAL      # walk back along M
        th = pns.theta_of_s(p_s)
        v = pns.second_fundamental_form(th)
        kap = float(np.linalg.norm(v))
        wn_dot = float(w @ (v / kap))
        k_ = float(pns.probe_hessian(w, th))
        how = "same way: K > 0" if k_ > 0 else "opposite ways: K < 0"
        ind = (f"s = {p_s:4.2f}<br>κ = |II| = {kap:.2f} (radius {1 / kap:.2f})<br>w·(II/|II|) = {wn_dot:+.2f}<br>"
               f"K = ⟨w_N, II⟩ = {k_:+.2f}<br>w_N and II point {how}")
        add(5, t5, camera(az5, el=2.0, dist=0.9, center=FLOOR_C), p_s=p_s, wn_only=True, ii=True, indicator=ind)
    az_end = -np.pi / 2
    for i in range(1, 19):
        e = mpa._ease(i / 18)
        add(6, t6, camera(az5 + (az_end - az5) * e, el=2.0 - 1.85 * e, dist=0.9 + 1.2 * e), sheet=1.0, curve=True,
            wall=1.0, lab=True, sheet_op=0.2, wall_op=0.22 * min(1.0, 3 * e), unroll=e)
    for _ in range(5):
        add(6, t6, camera(az_end, el=0.15, dist=2.1), sheet=1.0, curve=True, wall=1.0, lab=True, unroll=1.0)

    frame_opts = dict(frame=dict(duration=mpa.FRAME_MS, redraw=True), transition=dict(duration=0), mode="immediate")
    fig.update(frames=frames)
    first = frames[0]
    for idx, tr in zip(first.traces, first.data):
        fig.data[idx].update(tr)
    fig.update_layout(first.layout)
    fig.update_layout(
        template="simple_white", font=dict(family="Helvetica, Arial, sans-serif", color=INK),
        margin=dict(l=10, r=10, t=95, b=95),
        legend=dict(x=0.99, y=0.92, xanchor="right", bgcolor="rgba(255,255,255,0.8)", font=dict(size=10),
                    itemclick="toggle"),
        scene=dict(xaxis=dict(range=[XR[0], XR[1]], title="x₁", showbackground=False),
                   yaxis=dict(range=[UNROLL_Y - 0.2, YR[1]], title="x₂", showbackground=False),
                   zaxis=dict(range=[Z0, z_top + 0.6], title="ŷ (output)", showbackground=False),
                   aspectmode="manual", aspectratio=dict(x=1.5, y=1.15, z=0.95)),
        updatemenus=[
            dict(type="buttons", direction="left", x=0.0, y=-0.075, xanchor="left", yanchor="top", showactive=False,
                 pad=dict(t=0, r=6), buttons=[
                     dict(label="▶ Play", method="animate", args=[None, dict(fromcurrent=True, **frame_opts)]),
                     dict(label="❚❚ Pause", method="animate",
                          args=[[None], dict(frame=dict(duration=0, redraw=False), transition=dict(duration=0),
                                             mode="immediate")]),
                     dict(label="↺ Restart", method="animate", args=[None, dict(fromcurrent=False, **frame_opts)])])],
        sliders=[dict(active=0, x=0.2, len=0.5, y=-0.07, yanchor="top", pad=dict(t=0, b=0),
                      currentvalue=dict(visible=True, prefix="", xanchor="right", font=dict(size=12, color=INK)),
                      font=dict(color="rgba(0,0,0,0)"),
                      steps=[dict(label=lab_, method="animate",
                                  args=[[fr.name], dict(frame=dict(duration=0, redraw=True), transition=dict(duration=0),
                                                        mode="immediate")])
                             for fr, lab_ in zip(frames, slider_labels)])])
    return fig


TOGGLES = [("probe sheet", [2]), ("wall", [5]), ("level lines", [0]), ("sheet normal", [13, 14]),
           ("II", [18, 19, 20, 21])]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=HERE)
    ap.add_argument("--skip-video", action="store_true", help="write the HTML only")
    ap.add_argument("--fps", type=float, default=1000 / mpa.FRAME_MS)
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig = build_figure(pns.make_problem())
    html = args.out_dir / "probe_sheet_wall_animation.html"
    fig.write_html(html, include_plotlyjs=True, auto_play=False, full_html=True, default_width="100%",
                   default_height="100vh", config=dict(displaylogo=False, scrollZoom=True, responsive=True),
                   post_script=f"const TOGGLES = {json.dumps(TOGGLES)};" + mpa.TOGGLE_SCRIPT)
    print(f"wrote {html} ({html.stat().st_size / 1e6:.1f} MB, {len(fig.frames)} frames)")
    if not args.skip_video:
        mp4 = args.out_dir / "probe_sheet_wall_animation.mp4"
        mpa.write_video(fig, mp4, args.fps)
        print(f"wrote {mp4} ({mp4.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
