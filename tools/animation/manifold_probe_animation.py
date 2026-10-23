# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.5.1", "plotly==7.1.0", "kaleido==1.4.0"]
# ///
"""A linear readout on a curved representation manifold: an interactive 3-D animation.

The manifold is the graph surface M = {x(u, v) = (u, v, f(u, v))} in R^3 with f = 0.5u^2 - 0.25v^2 + 0.15uv. A
synthetic scalar label y on M is an affine function of the ambient coordinates plus a small term no affine function of x
can produce. An affine probe yhat(x) = w.x + b is fitted to the labels by plain gradient descent on the ridge objective
L(w, b) = mean_i (y_i - w.x_i - b)^2 + lam |w|^2, and every frame of the fitting stage shows a recorded iterate. The probe
stays linear in x; restricted to M its intrinsic Hessian is K = <w_N, II>, the normal part of w against the second
fundamental form, which the last stage compares with the label's intrinsic Hessian H at an anchor.

The math (first half of this file) needs numpy only, so tests import it without plotly. The figure, the HTML and the
MP4 need plotly, kaleido (with a Chrome) and ffmpeg. Run it with uv, which reads the dependencies above:

    uv run tools/animation/manifold_probe_animation.py               # HTML and MP4 next to this file
    uv run tools/animation/manifold_probe_animation.py --skip-video  # HTML only
"""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------------------------------------------------
# The manifold M: the graph of f over the square [-DOMAIN, DOMAIN]^2.

DOMAIN = 1.3
HESS_F = np.array([[1.0, 0.15], [0.15, -0.5]])  # f = 0.5u^2 - 0.25v^2 + 0.15uv has a constant Hessian


def surface_f(u, v):
    return 0.5 * u**2 - 0.25 * v**2 + 0.15 * u * v


def surface_grad(u, v):
    """(f_u, f_v), stacked on the last axis."""
    return np.stack([u + 0.15 * v, 0.15 * u - 0.5 * v], axis=-1)


def embed(u, v):
    """x(u, v) = (u, v, f(u, v)), stacked on the last axis."""
    return np.stack([u, v, surface_f(u, v)], axis=-1)


def unit_normal(u, v):
    """The upward unit normal n = (-f_u, -f_v, 1) / sqrt(1 + |grad f|^2)."""
    g = surface_grad(u, v)
    n = np.concatenate([-g, np.ones_like(g[..., :1])], axis=-1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def second_fundamental_form(u, v):
    """Vector-valued II_ij = (d_i d_j x)^normal at one point, shape (2, 2, 3). d_i d_j x = (0, 0, f_ij)."""
    n = unit_normal(u, v)
    return HESS_F[:, :, None] * n[2] * n[None, None, :]


def christoffel(u, v):
    """Christoffel symbols G[k, i, j] of the induced metric g = I + grad f grad f^T: f_ij f_k / (1 + |grad f|^2)."""
    g = surface_grad(u, v)
    return g[:, None, None] * HESS_F[None, :, :] / (1.0 + g @ g)


def covariant_hessian(grad, hess, u, v):
    """Intrinsic Hessian of a function on M from its coordinate gradient and Hessian: hess_ij - G^k_ij grad_k.
    Components in the coordinate basis (d_u, d_v)."""
    return hess - np.einsum("kij,k->ij", christoffel(u, v), grad)


# ---------------------------------------------------------------------------------------------------------------------
# The label y on M and the probe yhat = w.x + b.

TRUE_W = np.array([0.6, -0.5, 1.2])  # the part of y an affine function of x can reach
TRUE_B = 1.0
AMP, P, Q = 0.25, 2.2, 1.6  # the part it cannot: AMP sin(P u) cos(Q v)


def label(u, v):
    return embed(u, v) @ TRUE_W + TRUE_B + AMP * np.sin(P * u) * np.cos(Q * v)


def label_grad(u, v):
    """Coordinate gradient of y(x(u, v)) at one point."""
    fu, fv = surface_grad(u, v)
    a1, a2, a3 = TRUE_W
    return np.array([a1 + a3 * fu + AMP * P * np.cos(P * u) * np.cos(Q * v),
                     a2 + a3 * fv - AMP * Q * np.sin(P * u) * np.sin(Q * v)])


def label_hess(u, v):
    """Coordinate Hessian of y(x(u, v)) at one point."""
    s, c = np.sin(P * u) * np.cos(Q * v), np.cos(P * u) * np.sin(Q * v)
    return TRUE_W[2] * HESS_F - AMP * np.array([[P * P * s, P * Q * c], [P * Q * c, Q * Q * s]])


def predict(w, b, u, v):
    return embed(u, v) @ w + b


def target_hessian(u, v):
    """H_a = Hess_M y at a = x(u, v)."""
    return covariant_hessian(label_grad(u, v), label_hess(u, v), u, v)


def probe_hessian(w, u, v):
    """K_a = Hess_M yhat = <w_N, II_a> at a = x(u, v). II is normal, so <w, II> = <w_N, II>."""
    return np.einsum("ijk,k->ij", second_fundamental_form(u, v), w)


# ---------------------------------------------------------------------------------------------------------------------
# Ridge regression: the objective, its closed form, and plain gradient descent on it.

def ridge_loss(X, y, w, b, lam):
    r = y - X @ w - b
    return float(np.mean(r**2) + lam * w @ w)


def ridge_closed_form(X, y, lam):
    """The minimiser of ridge_loss: b = mean(y) - mean(X).w, w = (Xc^T Xc / N + lam I)^-1 Xc^T yc / N."""
    xm, ym = X.mean(axis=0), y.mean()
    Xc, yc = X - xm, y - ym
    w = np.linalg.solve(Xc.T @ Xc / len(y) + lam * np.eye(X.shape[1]), Xc.T @ yc / len(y))
    return w, float(ym - xm @ w)


def ridge_gd(X, y, lam, w0, b0, steps):
    """Gradient descent on ridge_loss with step 1 / (largest eigenvalue of its Hessian). Returns every iterate:
    W (steps + 1, d), B (steps + 1,), losses (steps + 1,)."""
    n = len(y)
    Xa = np.column_stack([X, np.ones(n)])
    hess = 2.0 / n * Xa.T @ Xa
    hess[:-1, :-1] += 2.0 * lam * np.eye(X.shape[1])
    lr = 1.0 / np.linalg.eigvalsh(hess)[-1]
    w, b = np.asarray(w0, float).copy(), float(b0)
    W, B, losses = [w.copy()], [b], [ridge_loss(X, y, w, b, lam)]
    for _ in range(steps):
        r = y - X @ w - b
        w, b = w - lr * (-2.0 / n * X.T @ r + 2.0 * lam * w), b - lr * (-2.0 / n * r.sum())
        W.append(w.copy())
        B.append(b)
        losses.append(ridge_loss(X, y, w, b, lam))
    return np.array(W), np.array(B), np.array(losses)


# ---------------------------------------------------------------------------------------------------------------------
# Geodesics on M, for the cross-section through the anchor.

def geodesic(u0, v0, direction, t_max, n):
    """Unit-speed geodesic through x(u0, v0) with initial coordinate velocity along `direction`, by RK4 on
    u''^k = -G^k_ij u'^i u'^j. Returns t (2n + 1,) and the coordinates (2n + 1, 2) for t in [-t_max, t_max]."""
    p0 = np.array([u0, v0], float)
    d = np.asarray(direction, float)
    gu = surface_grad(u0, v0)
    d = d / np.sqrt(d @ d + (gu @ d) ** 2)  # unit length in the induced metric

    def rhs(s):
        G = christoffel(*s[:2])
        return np.concatenate([s[2:], -np.einsum("kij,i,j->k", G, s[2:], s[2:])])

    def run(vel):
        h, s, out = t_max / n, np.concatenate([p0, vel]), [p0]
        for _ in range(n):
            k1 = rhs(s)
            k2 = rhs(s + h / 2 * k1)
            k3 = rhs(s + h / 2 * k2)
            k4 = rhs(s + h * k3)
            s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            out.append(s[:2])
        return np.array(out)

    fwd, bwd = run(d), run(-d)
    return np.linspace(-t_max, t_max, 2 * n + 1), np.concatenate([bwd[::-1], fwd[1:]])


# ---------------------------------------------------------------------------------------------------------------------
# The experiment: the sample, the fit, the anchor.

N_POINTS = 150
LAMBDA = 1e-3
GD_STEPS = 150
W0, B0 = np.array([-0.6, 0.7, -0.8]), 0.2  # a deliberately poor starting probe
ANCHOR = (0.55, 0.75)
SEED = 0


def make_problem():
    rng = np.random.default_rng(SEED)
    u, v = rng.uniform(-DOMAIN, DOMAIN, N_POINTS), rng.uniform(-DOMAIN, DOMAIN, N_POINTS)
    X, y = embed(u, v), label(u, v)
    W, B, losses = ridge_gd(X, y, LAMBDA, W0, B0, GD_STEPS)
    w_star, b_star = ridge_closed_form(X, y, LAMBDA)
    return dict(u=u, v=v, X=X, y=y, W=W, B=B, losses=losses, w_star=w_star, b_star=b_star,
                loss_star=ridge_loss(X, y, w_star, b_star, LAMBDA))


# ---------------------------------------------------------------------------------------------------------------------
# The figure. Everything below needs plotly.

BLUE, ORANGE, GREEN, RESID, INK = "#3a6ea5", "#e08a2c", "#2f9e5a", "#b8423a", "#2b2b2b"
SCALE = 0.5  # drawn spike length per unit of label
GRID = 29
FRAME_MS = 110
VIDEO_SIZE = (1280, 760)
TITLES = {1: "Stage 1 · the representation manifold M", 2: "Stage 2 · the label y, a scalar field on M",
          3: "Stage 3 · an affine probe ŷ(x) = wᵀx + b", 4: "Stage 4 · global ridge regression by gradient descent",
          5: "Stage 5 · curvature at an anchor a: H_a = Hess_M y versus K_a = Hess_M ŷ = ⟨w_N, II_a⟩"}
CAPTION = ("Schematic: label values are drawn as heights along x₃ above each point of M. The exact graph of y: M → R "
           "lives in R⁴; the spikes are a projection for display.<br>y is a scalar field defined on M, not something "
           "the manifold causes. The probe is linear in x; its curvature on M comes from restricting it to M.")


def _surface(color, name, opacity, showlegend=True):
    import plotly.graph_objects as go
    return go.Surface(colorscale=[[0, color], [1, color]], showscale=False, opacity=opacity, name=name,
                      showlegend=showlegend, hoverinfo="skip", lighting=dict(ambient=0.65, diffuse=0.6, specular=0.08,
                                                                            roughness=0.9))


def _f32(a):
    return np.asarray(a, dtype=np.float32)


def _spikes(u, v):
    """x and y of vertical segments at (u_i, v_i), NaN-separated."""
    nan = np.full_like(u, np.nan)
    return _f32(np.column_stack([u, u, nan]).ravel()), _f32(np.column_stack([v, v, nan]).ravel())


def _spike_z(lo, hi):
    return _f32(np.column_stack([lo, hi, np.full_like(lo, np.nan)]).ravel())


def _ease(t):
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(t, 0.0, 1.0))


def _matrix(m):
    return f"[[{m[0, 0]:+.2f}, {m[0, 1]:+.2f}], [{m[1, 0]:+.2f}, {m[1, 1]:+.2f}]]"


def build_figure(prob):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    u, v, y, W, B, losses = prob["u"], prob["v"], prob["y"], prob["W"], prob["B"], prob["losses"]
    base = surface_f(u, v)
    g = np.linspace(-DOMAIN, DOMAIN, GRID)
    GU, GV = np.meshgrid(g, g)  # rows run along v
    GF, GY = surface_f(GU, GV), label(GU, GV)
    sx, sy = _spikes(u, v)

    # the anchor: a local patch, a geodesic cross-section, the two intrinsic Hessians
    au, av = ANCHOR
    w_fin, b_fin = W[-1], B[-1]
    H_a, K_a = target_hessian(au, av), probe_hessian(w_fin, au, av)
    r = 0.32
    lg = np.linspace(-r, r, 15)
    LU, LV = np.meshgrid(au + lg, av + lg)
    LF = surface_f(LU, LV)
    t, cs = geodesic(au, av, (1.0, 0.0), 0.45, 30)
    cu, cv = cs[:, 0], cs[:, 1]
    cf = surface_f(cu, cv)
    ycs, pcs = label(cu, cv), predict(w_fin, b_fin, cu, cv)
    mid = len(t) // 2

    def detrend(c):  # value minus the tangent line at the anchor: what is left is second order and up
        return c - c[mid] - t * (c[mid + 1] - c[mid - 1]) / (t[mid + 1] - t[mid - 1])

    gamma_dot = (cs[mid + 1] - cs[mid - 1]) / (t[mid + 1] - t[mid - 1])
    h_dir, k_dir = gamma_dot @ H_a @ gamma_dot, gamma_dot @ K_a @ gamma_dot

    # fixed scene ranges, so nothing rescales while layers appear
    probe_all = embed(GU, GV) @ W[0] + B[0]
    zlo = min(GF.min(), (GF + SCALE * np.minimum(GY, probe_all)).min()) - 0.1
    zhi = max((GF + SCALE * np.maximum(GY, probe_all)).max(), (GF + SCALE * predict(w_fin, b_fin, GU, GV)).max()) + 0.1
    ranges = dict(x=(-DOMAIN, DOMAIN), y=(-DOMAIN, DOMAIN), z=(zlo, zhi))
    aspect = dict(x=1.0, y=1.0, z=0.75)

    def scene_point(p):  # data coordinates to the scene's normalised camera coordinates
        return {k: (p[i] - sum(ranges[k]) / 2) / (ranges[k][1] - ranges[k][0]) * aspect[k]
                for i, k in enumerate("xyz")}

    iso_vals = np.linspace(-DOMAIN, DOMAIN, 7)
    dense = np.linspace(-DOMAIN, DOMAIN, 40)
    iso = []
    for c in iso_vals:
        iso.append(np.column_stack([np.full_like(dense, c), dense, surface_f(c, dense)]))  # u = c: a v-line
        iso.append(np.column_stack([dense, np.full_like(dense, c), surface_f(dense, c)]))  # v = c: a u-line
    iso = np.concatenate([np.vstack([seg, [np.nan] * 3]) for seg in iso])

    fig = make_subplots(rows=2, cols=2, column_widths=[0.7, 0.3], row_heights=[0.5, 0.5],
                        specs=[[{"type": "scene", "rowspan": 2}, {"type": "xy"}], [None, {"type": "xy"}]],
                        horizontal_spacing=0.06, vertical_spacing=0.16)
    traces = [
        _surface(BLUE, "manifold M", 0.85).update(x=_f32(GU), y=_f32(GV)),                         # 0
        go.Scatter3d(x=_f32(iso[:, 0]), y=_f32(iso[:, 1]), mode="lines", line=dict(color="#24476b", width=2),
                     opacity=0.5, hoverinfo="skip", showlegend=False, name="coordinate lines u, v"),                                  # 1
        go.Scatter3d(x=_f32(u), y=_f32(v), mode="markers", marker=dict(size=2.6, color="#1d3557"),
                     name="data points x_i", hoverinfo="skip"),                                         # 2
        go.Scatter3d(x=sx, y=sy, mode="lines", line=dict(color=ORANGE, width=3), name="label spikes y_i",
                     hoverinfo="skip"),                                                                 # 3
        _surface(ORANGE, "label surface y", 0.45).update(x=_f32(GU), y=_f32(GV)),                   # 4
        go.Scatter3d(x=sx, y=sy, mode="lines", line=dict(color=GREEN, width=3), name="probe spikes ŷ_i",
                     hoverinfo="skip"),                                                                 # 5
        _surface(GREEN, "probe surface ŷ", 0.45).update(x=_f32(GU), y=_f32(GV)),                    # 6
        go.Scatter3d(x=sx, y=sy, mode="lines", line=dict(color=RESID, width=4), name="residuals y_i − ŷ_i",
                     hoverinfo="skip"),                                                                 # 7
        _surface("#1f4e86", "anchor patch", 0.95, False).update(x=_f32(LU), y=_f32(LV)),             # 8
        _surface(ORANGE, "label patch", 0.85, False).update(x=_f32(LU), y=_f32(LV)),                 # 9
        _surface(GREEN, "probe patch", 0.85, False).update(x=_f32(LU), y=_f32(LV)),                  # 10
        go.Scatter3d(x=_f32(cu), y=_f32(cv), mode="lines", line=dict(color="#0b2545", width=7),
                     showlegend=False, hoverinfo="skip"),                                               # 11
        go.Scatter3d(x=_f32(cu), y=_f32(cv), mode="lines", line=dict(color="#a85a10", width=7),
                     showlegend=False, hoverinfo="skip"),                                               # 12
        go.Scatter3d(x=_f32(cu), y=_f32(cv), mode="lines", line=dict(color="#1d6b3b", width=7),
                     showlegend=False, hoverinfo="skip"),                                               # 13
        go.Scatter3d(x=[au], y=[av], mode="markers", marker=dict(size=6, color=INK, symbol="diamond"),
                     showlegend=False, hoverinfo="skip"),                                               # 14
    ]
    for tr in traces:
        fig.add_trace(tr, row=1, col=1)
    curve_steps = np.unique(np.round(np.geomspace(1, GD_STEPS + 1, 160)).astype(int) - 1)  # the loss curve's points
    fig.add_trace(go.Scatter(mode="lines", line=dict(color=INK, width=2), showlegend=False, hoverinfo="skip"),
                  row=1, col=2)                                                                         # 15
    fig.add_trace(go.Scatter(mode="markers", marker=dict(color=GREEN, size=9), showlegend=False,
                             hoverinfo="skip"), row=1, col=2)                                           # 16
    fig.add_trace(go.Scatter(mode="lines", line=dict(color=ORANGE, width=3), showlegend=False, hoverinfo="skip"),
                  row=2, col=2)                                                                         # 17
    fig.add_trace(go.Scatter(mode="lines", line=dict(color=GREEN, width=3), showlegend=False, hoverinfo="skip"),
                  row=2, col=2)                                                                         # 18
    dynamic = list(range(19))

    gd_frames = np.unique(np.round(np.geomspace(1, GD_STEPS + 1, 46)).astype(int) - 1)

    def camera(az, elev=0.55, dist=2.0, center=None, up=(0, 0, 1)):
        c = center or dict(x=0, y=0, z=0)
        return dict(eye=dict(x=c["x"] + dist * np.cos(az), y=c["y"] + dist * np.sin(az), z=c["z"] + dist * elev),
                    center=c, up=dict(zip("xyz", up)))

    nan_grid = np.full_like(GF, np.nan)
    nan_patch = np.full_like(LF, np.nan)
    empty = np.array([], dtype=np.float32)

    def state(stage, cam, text, *, reveal=1.0, points=1.0, iso_on=True, label_grow=0.0, label_op=0.0,
              probe=None, probe_grow=0.0, probe_op=0.0, resid=False, k=None, anchor=0.0, global_op=1.0,
              indicator=""):
        """One frame: data for every dynamic trace and the layout parts that change."""
        rows = int(round(reveal * GRID))
        mz = GF.copy()
        mz[rows:] = np.nan
        npts = int(round(points * len(u)))
        pz = base.copy()
        pz[npts:] = np.nan
        d = [dict(z=_f32(mz), opacity=0.85 * global_op),
             dict(z=_f32(iso[:, 2] if iso_on else np.full(len(iso), np.nan))),
             dict(z=_f32(pz)),
             dict(z=_spike_z(base, base + SCALE * y * label_grow), opacity=global_op),
             dict(z=_f32(GF + SCALE * GY) if label_op > 0 else _f32(nan_grid), opacity=label_op * global_op)]
        if probe is None:
            d += [dict(z=_spike_z(base, base)), dict(z=_f32(nan_grid), opacity=0.0)]
        else:
            w, b = probe
            yh = predict(w, b, u, v)
            d += [dict(z=_spike_z(base, base + SCALE * yh * probe_grow), opacity=global_op),
                  dict(z=_f32(GF + SCALE * predict(w, b, GU, GV)) if probe_op > 0 else _f32(nan_grid),
                       opacity=probe_op * global_op)]
        if resid and probe is not None:
            d.append(dict(z=_spike_z(base + SCALE * predict(*probe, u, v), base + SCALE * y), opacity=global_op))
        else:
            d.append(dict(z=_spike_z(base, base)))
        if anchor > 0:
            yl, pl = label(LU, LV), predict(w_fin, b_fin, LU, LV)
            d += [dict(z=_f32(LF + 0.004), opacity=0.95 * anchor), dict(z=_f32(LF + SCALE * yl), opacity=0.85 * anchor),
                  dict(z=_f32(LF + SCALE * pl), opacity=0.6 * anchor),
                  dict(z=_f32(cf + 0.01), opacity=anchor), dict(z=_f32(cf + SCALE * ycs + 0.01), opacity=anchor),
                  dict(z=_f32(cf + SCALE * pcs + 0.01), opacity=anchor), dict(z=_f32([surface_f(au, av)]))]
        else:
            d += [dict(z=_f32(nan_patch), opacity=0.0)] * 3 + [dict(z=_f32(np.full_like(cf, np.nan)))] * 3
            d.append(dict(z=_f32([np.nan])))
        if k is None:
            d += [dict(x=empty, y=empty), dict(x=empty, y=empty)]
        else:
            shown = curve_steps[curve_steps <= k]
            d += [dict(x=_f32(shown + 1), y=_f32(losses[shown])), dict(x=_f32([k + 1]), y=_f32([losses[k]]))]
        if anchor > 0:
            d += [dict(x=_f32(t), y=_f32(detrend(ycs))), dict(x=_f32(t), y=_f32(detrend(pcs)))]
        else:
            d += [dict(x=empty, y=empty), dict(x=empty, y=empty)]
        scene_ann = []
        if reveal >= 1.0 and iso_on:
            scene_ann = [dict(x=DOMAIN, y=-DOMAIN - 0.12, z=surface_f(DOMAIN, -DOMAIN), text="u →", showarrow=False,
                              font=dict(size=14, color="#24476b")),
                         dict(x=-DOMAIN - 0.12, y=DOMAIN, z=surface_f(-DOMAIN, DOMAIN), text="v →", showarrow=False,
                              font=dict(size=14, color="#24476b")),
                         dict(x=-DOMAIN, y=-DOMAIN, z=surface_f(-DOMAIN, -DOMAIN) - 0.15, text="<b>M</b>",
                              showarrow=False, font=dict(size=18, color=BLUE))]
        if anchor > 0:
            scene_ann.append(dict(x=au, y=av, z=surface_f(au, av), text="<b>a</b>", showarrow=True, arrowhead=0,
                                  ax=-30, ay=30, font=dict(size=16, color=INK)))
        ann = [dict(x=0.0, y=1.075, xref="paper", yref="paper", xanchor="left", text=f"<b>{TITLES[stage]}</b>",
                    showarrow=False, font=dict(size=17, color=INK)),
               dict(x=0.0, y=1.03, xref="paper", yref="paper", xanchor="left", text=text, showarrow=False,
                    font=dict(size=13, color="#444"), align="left"),
               dict(x=0.0, y=-0.085, xref="paper", yref="paper", xanchor="left", yanchor="top", text=CAPTION,
                    showarrow=False, font=dict(size=11, color="#666"), align="left"),
               dict(x=0.69, y=0.97, xref="paper", yref="paper", xanchor="right", yanchor="top", text=indicator,
                    showarrow=False, font=dict(size=12, color=INK, family="monospace"), align="left",
                    bgcolor="rgba(255,255,255,0.8)" if indicator else None)]
        return d, dict(scene=dict(camera=cam, annotations=scene_ann), annotations=ann)

    frames, slider_labels = [], []

    def add(stage, cam, text, **kw):
        data, layout = state(stage, cam, text, **kw)
        data = [dict(d, type=fig.data[i].type) for i, d in zip(dynamic, data)]
        frames.append(go.Frame(data=data, traces=dynamic, layout=layout, name=str(len(frames))))
        slider_labels.append(f"stage {stage} · frame {len(frames)}")

    az0 = -2.2
    t1 = "A curved 2-D sheet in ambient R³: the learned representation space, with intrinsic coordinates (u, v)."
    for _ in range(2):
        add(1, camera(az0), t1, reveal=0.0, points=0.0, iso_on=False)
    for i in range(1, 15):
        add(1, camera(az0), t1, reveal=i / 14, points=0.0, iso_on=False)
    for i in range(1, 5):
        add(1, camera(az0), "Observations x_i ∈ M; the grid lines are curves of constant u and constant v.",
            points=i / 4)
    for i in range(1, 15):
        add(1, camera(az0 + 1.6 * _ease(i / 14)), "M is curved: a flat 2-D chart bent through a third ambient "
            "direction.")
    az1 = az0 + 1.6
    t2 = "Each x_i carries a scalar label y_i, drawn as a spike up from M (reference level y = 0 is M itself)."
    for i in range(1, 13):
        add(2, camera(az1), t2, label_grow=_ease(i / 12))
    for i in range(1, 7):
        add(2, camera(az1), "The orange surface joins the spike tips: the label field y over M, like terrain over a "
            "curved floor.", label_grow=1.0, label_op=0.45 * i / 6)
    for _ in range(3):
        add(2, camera(az1), "The orange surface joins the spike tips: the label field y over M, like terrain over a "
            "curved floor.", label_grow=1.0, label_op=0.45)
    t3 = ("ŷ(x) = wᵀx + b is affine in the ambient coordinates x = (u, v, f(u, v)). On M it reads "
          "w₁u + w₂v + w₃f(u, v) + b: curved only through f.")
    lab = dict(label_grow=1.0, label_op=0.45)
    w0, b0 = W[0], B[0]
    ind0 = f"w = ({w0[0]:+.2f}, {w0[1]:+.2f}, {w0[2]:+.2f})<br>b = {b0:+.2f}"
    for i in range(1, 9):
        add(3, camera(az1), t3, probe=(w0, b0), probe_grow=_ease(i / 8), indicator=ind0, **lab)
    for i in range(1, 9):
        add(3, camera(az1), "Blue: manifold M · Orange: true label y · Green: probe prediction ŷ (an untrained "
            "starting probe).", probe=(w0, b0), probe_grow=1.0, probe_op=0.45 * min(1.0, i / 4), indicator=ind0,
            **lab)
    t4 = (f"Gradient descent on L(w, b) = (1/N) Σ (y_i − wᵀx_i − b)² + λ|w|², λ = {LAMBDA:g}, N = {len(u)}. "
          "M stays fixed; only w and b move.")
    for j, k in enumerate(gd_frames):
        w, b = W[k], B[k]
        ind = (f"iteration {k:4d} / {GD_STEPS}<br>L = {losses[k]:.4f}  (closed form {prob['loss_star']:.4f})<br>"
               f"w = ({w[0]:+.2f}, {w[1]:+.2f}, {w[2]:+.2f})<br>b = {b:+.2f}")
        add(4, camera(az1 + 0.5 * j / len(gd_frames)), t4, probe=(w, b), probe_grow=1.0, probe_op=0.45, resid=True,
            k=k, indicator=ind, **lab)
    az2 = az1 + 0.5
    k_last = gd_frames[-1]
    ind_fin = (f"iteration {k_last} · L = {losses[k_last]:.4f}<br>w = ({w_fin[0]:+.2f}, {w_fin[1]:+.2f}, "
               f"{w_fin[2]:+.2f}), b = {b_fin:+.2f}<br>H_a = {_matrix(H_a)}<br>K_a = {_matrix(K_a)}<br>"
               f"along γ: H_a(γ̇,γ̇) = {h_dir:+.2f}<br>          K_a(γ̇,γ̇) = {k_dir:+.2f}")
    t5 = ("Near a, compare second-order shape: the label's intrinsic Hessian H_a against the probe's K_a = ⟨w_N, II_a⟩. "
          "A global fit does not make them equal at every anchor.")
    fit = dict(probe=(w_fin, b_fin), probe_grow=1.0, probe_op=0.45, resid=True, k=k_last, indicator=ind_fin, **lab)
    ca = scene_point((au, av, surface_f(au, av) + SCALE * label(au, av) * 0.4))
    for i in range(1, 13):
        e = _ease(i / 12)
        cen = {k_: ca[k_] * e for k_ in "xyz"}
        add(5, camera(az2, dist=2.0 - 0.9 * e, center=cen), t5, anchor=e, global_op=1.0 - 0.8 * e, **fit)
    for i in range(1, 15):
        add(5, camera(az2 + 0.5 * np.sin(np.pi * i / 14), dist=1.1, center=ca), t5, anchor=1.0, global_op=0.2,
            **fit)

    frame_opts = dict(frame=dict(duration=FRAME_MS, redraw=True), transition=dict(duration=0), mode="immediate")
    fig.update(frames=frames)
    first = frames[0]
    for idx, tr in zip(first.traces, first.data):
        fig.data[idx].update(tr)
    fig.update_layout(first.layout)

    fig.update_layout(
        template="simple_white", font=dict(family="Helvetica, Arial, sans-serif", color=INK),
        margin=dict(l=10, r=20, t=95, b=105),
        legend=dict(x=0.01, y=0.9, bgcolor="rgba(255,255,255,0.75)", font=dict(size=11), itemclick="toggle"),
        scene=dict(xaxis=dict(range=ranges["x"], title="x₁", showbackground=False),
                   yaxis=dict(range=ranges["y"], title="x₂", showbackground=False),
                   zaxis=dict(range=ranges["z"], title="x₃", showbackground=False),
                   aspectmode="manual", aspectratio=aspect),
        xaxis=dict(type="log", range=[0, np.log10(GD_STEPS + 1) + 0.05], title="gradient-descent iteration + 1"),
        yaxis=dict(type="log", title="ridge loss L(w, b)",
                   range=[np.log10(prob["loss_star"]) - 0.25, np.log10(losses.max()) + 0.15]),
        xaxis2=dict(range=[t[0], t[-1]], title="arc length t along the geodesic γ through a (along ∂_u)",
                    zeroline=True),
        yaxis2=dict(title="y (orange), ŷ (green) minus tangent line",
                    range=[min(detrend(ycs).min(), detrend(pcs).min()) - 0.03,
                           max(detrend(ycs).max(), detrend(pcs).max()) + 0.03]),
        updatemenus=[
            dict(type="buttons", direction="left", x=0.0, y=-0.005, xanchor="left", yanchor="top", showactive=False,
                 pad=dict(t=0, r=6), buttons=[
                     dict(label="▶ Play", method="animate", args=[None, dict(fromcurrent=True, **frame_opts)]),
                     dict(label="❚❚ Pause", method="animate",
                          args=[[None], dict(frame=dict(duration=0, redraw=False), transition=dict(duration=0),
                                             mode="immediate")]),
                     dict(label="↺ Restart", method="animate", args=[None, dict(fromcurrent=False, **frame_opts)])])],
        sliders=[dict(active=0, x=0.2, len=0.48, y=0.0, yanchor="top", pad=dict(t=0, b=0),
                      currentvalue=dict(visible=True, prefix="", xanchor="right", font=dict(size=12, color=INK)),
                      font=dict(color="rgba(0,0,0,0)"),  # tick labels hidden; the current value names the stage
                      steps=[dict(label=lab_, method="animate",
                                  args=[[fr.name], dict(frame=dict(duration=0, redraw=True), transition=dict(duration=0),
                                                        mode="immediate")])
                             for fr, lab_ in zip(frames, slider_labels)])])
    return fig


# Layer toggles for the HTML: checkboxes over the figure. (Plotly toggle buttons that share one menu share its active
# index, so their on/off states get crossed.) Frames never set `visible`, so a hidden layer stays hidden while playing.
TOGGLES = [("manifold M", [0, 1, 2]), ("label surface", [4]), ("probe surface", [6]), ("residual spikes", [7])]
TOGGLE_SCRIPT = """
const gd = document.getElementById('{plot_id}');
const bar = document.createElement('div');
bar.style.cssText = 'position:absolute;left:24px;top:104px;z-index:10;font:12px Helvetica,Arial,sans-serif;'
  + 'color:#2b2b2b;background:rgba(255,255,255,0.85);padding:2px 6px;border-radius:4px';
for (const [name, idx] of TOGGLES) {
  const label = document.createElement('label');
  label.style.marginRight = '12px';
  const box = document.createElement('input');
  box.type = 'checkbox'; box.checked = true;
  box.onchange = () => Plotly.restyle(gd, {visible: box.checked}, idx);
  label.append(box, ' ' + name);
  bar.append(label);
}
gd.parentNode.style.position = 'relative';
gd.parentNode.insertBefore(bar, gd);
"""


def frame_figure(fig, i):
    """A static copy of `fig` showing frame i, without the playback controls (for the video)."""
    import plotly.graph_objects as go
    g = go.Figure(fig)
    fr = fig.frames[i]
    for idx, tr in zip(fr.traces, fr.data):
        g.data[idx].update(tr.to_plotly_json())
    g.update_layout(fr.layout.to_plotly_json())
    g.layout.updatemenus, g.layout.sliders = (), ()
    g.frames = ()
    return g


def write_video(fig, path, fps):
    import plotly.io as pio
    with tempfile.TemporaryDirectory() as tmp:
        figs = [frame_figure(fig, i) for i in range(len(fig.frames))]
        pngs = [str(Path(tmp) / f"f{i:04d}.png") for i in range(len(figs))]
        pio.write_images(figs, pngs, width=VIDEO_SIZE[0], height=VIDEO_SIZE[1])
        encoders = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
        # H.264 either way; some ffmpeg builds (Fedora's ffmpeg-free) ship OpenH264 instead of x264
        codec = ["libx264", "-crf", "24"] if " libx264 " in encoders else ["libopenh264", "-b:v", "2M"]
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(Path(tmp) / "f%04d.png"),
                        "-c:v", *codec, "-pix_fmt", "yuv420p", str(path)], check=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=HERE)
    ap.add_argument("--skip-video", action="store_true", help="write the HTML only")
    ap.add_argument("--fps", type=float, default=1000 / FRAME_MS)
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    prob = make_problem()
    fig = build_figure(prob)
    html = args.out_dir / "manifold_probe_animation.html"
    fig.write_html(html, include_plotlyjs=True, auto_play=False, full_html=True, default_width="100%",
                   default_height="100vh", config=dict(displaylogo=False, scrollZoom=True, responsive=True),
                   post_script=f"const TOGGLES = {json.dumps(TOGGLES)};" + TOGGLE_SCRIPT)
    print(f"wrote {html} ({html.stat().st_size / 1e6:.1f} MB, {len(fig.frames)} frames)")
    if not args.skip_video:
        mp4 = args.out_dir / "manifold_probe_animation.mp4"
        write_video(fig, mp4, args.fps)
        print(f"wrote {mp4} ({mp4.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
