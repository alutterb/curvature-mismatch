"""Tensor fidelity: full probe-facing tensors vs exact truth on the in-sphere fixture: the experiment's helpers. Split from curvature-experiment/tests/test_tensor_fidelity.py (P3 step 14)."""
import importlib.util
import sys
from pathlib import Path
import numpy as np
import pytest
import torch
import json
from curvyprobes.geometry import algebra
from curvyprobes import fixtures
from curvyprobes.probes import probe_facing
from curvyprobes.experiments import tensor_fidelity


def _small_generator(seed=20260905):
    c = fixtures.SMOKE
    return fixtures.InSphereGenerator(c["d"], c["D"], c["a"], c["bump_widths"], c["bump_amps"], seed=seed)


class _Reparam(torch.nn.Module):
    """G'(z') = G(A z'): the same manifold in another chart."""
    def __init__(self, G, A):
        super().__init__(); self.G = G; self.A = torch.as_tensor(A, dtype=torch.float64)
        self.d, self.D = G.d, G.D
    def decode(self, z):
        return self.G.decode(z @ self.A.T)


def test_truth_exactness():
    G = _small_generator()
    z = fixtures.draw_latents(8, G.d, (0.4, 0.6, 0.9), (0.2, 0.5, 0.3), seed=1)
    geo = tensor_fidelity.truth_geometry(G, z)
    assert geo["max_abs_H_rad_plus_d"] < 1e-8


def test_ambient_lift_is_chart_invariant():
    G = _small_generator()
    rng = np.random.default_rng(3)
    A = rng.standard_normal((G.d, G.d)) + 2 * np.eye(G.d)
    z = fixtures.draw_latents(6, G.d, (0.4, 0.6, 0.9), (0.2, 0.5, 0.3), seed=2)
    zp = np.linalg.solve(A, z.T).T                       # A z' = z
    geo = tensor_fidelity.truth_geometry(G, z)
    geo_p = tensor_fidelity.truth_geometry(_Reparam(G, A), zp)
    w = rng.standard_normal(G.D)
    T = probe_facing.probe_facing_tensors(geo, w)["pf_full"]
    Tp = probe_facing.probe_facing_tensors(geo_p, w)["pf_full"]
    np.testing.assert_allclose(algebra.tensor_cosine(T, geo, Tp, geo_p), 1.0, atol=1e-10)
    # the difference norm comes from |a|^2 + |b|^2 - 2<a,b>; its floor is ~sqrt(machine eps)
    np.testing.assert_allclose(algebra.relative_error(Tp, geo_p, T, geo), 0.0, atol=1e-6)


def test_probe_facing_tensors_match_split_columns_norms():
    G = _small_generator()
    z = fixtures.draw_latents(6, G.d, (0.4, 0.6, 0.9), (0.2, 0.5, 0.3), seed=4)
    geo = tensor_fidelity.truth_geometry(G, z)
    w = np.random.default_rng(5).standard_normal(G.D)
    pt = probe_facing.probe_facing_tensors(geo, w)
    hess = np.zeros_like(pt["pf_full"])
    cols = probe_facing.split_columns(geo, w, 0.0, hess, pt["pf_full"], G.d)["cols"]
    np.testing.assert_allclose(algebra.metric_norms(pt["pf_full"], geo["ginv"])["fro"], cols["pf_full"], rtol=1e-12)
    np.testing.assert_allclose(algebra.metric_norms(pt["pf_tan"], geo["ginv"])["fro"], cols["pf_tan"], rtol=1e-12)


def test_scoring_self_and_negative():
    G = _small_generator()
    z = fixtures.draw_latents(6, G.d, (0.4, 0.6, 0.9), (0.2, 0.5, 0.3), seed=6)
    geo = tensor_fidelity.truth_geometry(G, z)
    T = probe_facing.probe_facing_tensors(geo, np.random.default_rng(7).standard_normal(G.D))["pf_full"]
    np.testing.assert_allclose(algebra.tensor_cosine(T, geo, T, geo), 1.0, atol=1e-12)
    np.testing.assert_allclose(algebra.tensor_cosine(-T, geo, T, geo), -1.0, atol=1e-12)
    np.testing.assert_allclose(algebra.relative_error(T, geo, T, geo), 0.0, atol=1e-12)


def _four(T):
    return {"pf_full": T, "pf_tan": T, "hess_y": T, "mismatch": T}


def test_score_skips_nan_anchors():
    G = _small_generator()
    z = fixtures.draw_latents(6, G.d, (0.4, 0.6, 0.9), (0.2, 0.5, 0.3), seed=8)
    geo = tensor_fidelity.truth_geometry(G, z)
    T = probe_facing.probe_facing_tensors(geo, np.random.default_rng(9).standard_normal(G.D))["pf_full"]
    T_est = T.copy(); T_est[2] = np.nan
    s = tensor_fidelity.score_tensors(_four(T_est), _four(T), geo, geo)
    assert s["n_valid_pf_full"] == 5
    assert s["cos_pf_full_p50"] == pytest.approx(1.0, abs=1e-12)


def test_mismatch_scoring_near_zero_truth():
    G = _small_generator()
    z = fixtures.draw_latents(6, G.d, (0.4, 0.6, 0.9), (0.2, 0.5, 0.3), seed=10)
    geo = tensor_fidelity.truth_geometry(G, z)
    H = probe_facing.probe_facing_tensors(geo, np.random.default_rng(11).standard_normal(G.D))["pf_full"]
    est = _four(H); truth = _four(H)
    truth["mismatch"] = np.zeros_like(H)                     # true mismatch exactly zero
    est["mismatch"] = 1e-3 * H                               # small estimated mismatch
    s = tensor_fidelity.score_tensors(est, truth, geo, geo)
    assert s["n_valid_mismatch"] == 0 and np.isnan(s["cos_mismatch_p50"])
    assert s["relerr_mismatch_p50"] == pytest.approx(1e-3, rel=1e-9)   # normalised by |hess_y_true|


def test_labels_names_and_scaling():
    G = _small_generator()
    z = fixtures.draw_latents(2000, G.d, (0.4, 0.6, 0.9), (0.2, 0.5, 0.3), seed=12)
    lab = fixtures.make_tf_labels(G, z)
    assert list(lab["y"]) == ["lin", "nonlin", "lam0", "lam0.5", "lam1", "lam2"]
    assert np.std(lab["y"]["lam0"]) == pytest.approx(1.0, rel=1e-9)     # ambient term at unit std
    for name, y in lab["y"].items():
        assert y.shape == (2000,) and np.all(np.isfinite(y)), name


def test_covariant_hessian_identity_at_lambda_zero():
    """At lambda = 0 the label is <w0, G(z)>/s: its covariant Hessian is <w0, II>/s = <w0_N, II>/s."""
    G = _small_generator()
    z = fixtures.draw_latents(500, G.d, (0.4, 0.6, 0.9), (0.2, 0.5, 0.3), seed=13)
    lab = fixtures.make_tf_labels(G, z)
    za = z[:8]
    geo = tensor_fidelity.truth_geometry(G, za)
    got = fixtures.covariant_hessian(lab["f"]["lam0"], geo, za)
    want = probe_facing.probe_facing_tensors(geo, lab["w0"])["pf_full"] / lab["scales"]["ambient"]
    np.testing.assert_allclose(got, want, atol=1e-10, rtol=1e-8)


def test_label_functions_match_values():
    G = _small_generator()
    z = fixtures.draw_latents(300, G.d, (0.4, 0.6, 0.9), (0.2, 0.5, 0.3), seed=14)
    lab = fixtures.make_tf_labels(G, z)
    zt = torch.as_tensor(z[:5], dtype=torch.float64)
    for name, f in lab["f"].items():
        with torch.no_grad():
            np.testing.assert_allclose(f(zt).numpy(), lab["y"][name][:5], rtol=1e-12, err_msg=name)


def test_config_for():
    c = tensor_fidelity.config_for("small", 16000)
    assert (c["d"], c["D"], c["n"], c["k"], c["n_anchors"]) == (4, 64, 16000, 500, 64)
    assert tensor_fidelity.config_for("small", None)["k"] == 128
    p = tensor_fidelity.config_for("full", None)
    assert (p["d"], p["D"], p["n"], p["k"], p["n_anchors"]) == (16, 768, 86471, 2048, 512)


def test_end_to_end_smoke(tmp_path):
    rec = tmp_path / "10_tensor_fidelity.jsonl"
    rows = tensor_fidelity.run_config(tensor_fidelity.config_for("small", 4000), 0.0, 0, 3, "cpu", "small", rec)
    assert [r["label"] for r in rows] == ["lin", "nonlin", "lam0", "lam0.5", "lam1", "lam2"]
    on_disk = [json.loads(l) for l in rec.read_text().splitlines()]
    assert [r["label"] for r in on_disk] == [r["label"] for r in rows]
    for r in rows:
        for t in ("pf_full", "pf_tan", "hess_y"):
            assert np.isfinite(r[f"cos_{t}_p50"]) and -1.0 <= r[f"cos_{t}_p50"] <= 1.0, (r["label"], t)
        assert np.isfinite(r["rho_mismatch"]) and np.isfinite(r["rho_align"])
        assert r["max_abs_H_rad_plus_d"] < 1e-8
