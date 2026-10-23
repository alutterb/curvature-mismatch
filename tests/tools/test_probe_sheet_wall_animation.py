"""tools/animation/probe_sheet_wall_animation.py: the geometry of the 3-D sheet-and-wall picture (numpy only).

The sheet's normal is perpendicular to the sheet and has a component along the output axis, so it is not w_N, which
lies in the input plane. The unrolled wall starts on M and ends on a straight line, keeping the order of arc length.
"""
import sys
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "animation"))
import probe_normal_split_animation as pns  # noqa: E402
import probe_sheet_wall_animation as psw  # noqa: E402


W, B0 = np.array([0.74, -0.73]), 0.36


def test_sheet_normal_is_perpendicular_to_the_sheet_and_points_into_the_output_axis():
    n = psw.sheet_normal(W)
    for e in (np.array([1.0, 0.0]), np.array([0.0, 1.0])):
        along_sheet = np.array([e[0], e[1], W @ e])       # moving by e in the floor climbs w.e on the sheet
        assert abs(n @ along_sheet) < 1e-12
    assert n[2] > 0.5 and abs(np.linalg.norm(n) - 1) < 1e-12


def test_w_n_lies_in_the_input_plane_and_differs_from_the_sheet_normal():
    th = 0.6
    _, wn = pns.split(W, th)
    wn3 = np.array([wn[0], wn[1], 0.0])
    assert abs(psw.sheet_normal(W) @ wn3 / (np.linalg.norm(wn3) + 1e-12)) < 0.99


def test_unroll_starts_on_m_ends_on_a_line_and_keeps_order():
    s = np.linspace(0.0, pns.S_TOTAL, 50)
    assert np.allclose(psw.unroll_base(s, 0.0), pns.embed(pns.theta_of_s(s)))
    flat = psw.unroll_base(s, 1.0)
    assert np.allclose(flat[:, 1], psw.UNROLL_Y) and np.all(np.diff(flat[:, 0]) > 0)


def test_wall_heights_are_the_probe_and_label_on_m():
    s = np.linspace(0.0, pns.S_TOTAL, 20)
    yh, y = psw.walls_heights(W, B0, s)
    th = pns.theta_of_s(s)
    assert np.allclose(yh, pns.embed(th) @ W + B0) and np.allclose(y, pns.label(th))
    assert yh.min() > psw.Z0 and y.min() > psw.Z0


def test_osculating_circle_touches_m_at_p_with_radius_one_over_kappa():
    for th in (-1.2, 0.0, 0.6, 2.4):
        c, r = psw.osculating_circle(th)
        p = pns.embed(th)
        assert abs(np.linalg.norm(p - c) - r) < 1e-12                   # passes through p
        assert abs((p - c) @ pns.tangent(th)) < 1e-12                   # tangent to M there
        assert r == np.float64(1.0 / np.linalg.norm(pns.second_fundamental_form(th)))
        # M stays within O(h^3) of the circle near p, not O(h^2) as it does from the tangent line
        for h in (0.02, 0.01):
            s0 = float(np.interp(th, pns.TH_GRID, pns.S_GRID))
            q = pns.embed(pns.theta_of_s(s0 + h))
            assert abs(np.linalg.norm(q - c) - r) < 3.0 * h**3 + 1e-6
