"""Test 1 end-to-end positive control (user decision 2026-10-14, "Add control, then run"): on a synthetic curved sheet,
y = beta.x + r with r a heat-diffusion field on the run's own kNN graph (so the surrogate match can succeed) reads
"no excess"; adding a planted component whose local Hessian replaces r's own local Hessian by one along the top II
direction (1.5 times its norm) reads "geometric excess" in both versions.

The planted component lives on disjoint cores (each anchor's 50 nearest points) of overlapping 100-point panels: on
its core it is the exact quadratic 1/2 u^T (H'_a - H_a) u in the anchor's tangent coordinates, elsewhere 0.

Seed 1 (the first). Under the band-relative match rule the planning scan of seeds 1-4 gave "no excess" for the
diffusion residual alone and "geometric excess" with the planted component for all four (E +0.20 to +0.36, lower
bound +0.10 to +0.24, every match good), so the assertions below hold for each of them."""
import numpy as np
import pytest

from curvyprobes.data.surrogates import knn_graph, surrogate_fields
from curvyprobes.experiments.curvature_capacity import Config, Inputs, freeze_panel, run
from curvyprobes.geometry.local_fit import ii_frames, local_fit, sym_unflatten, traceless_projector
from curvyprobes.probes.panels import knn_panel

N, K_PANEL, CORE, TAU0, R_SEED, GAIN = 30000, 100, 50, 10**1.5, 1, 1.5
CFG = Config(k_panel=K_PANEL, n_splits=3, ks=(1,), k_primary=1, n_surrogates=40, n_haar=40, n_boot=400, n_blocks=16,
             graph_k=10, n_match=8, tau_grid=tuple(float(t) for t in np.logspace(0.5, 2.5, 13)), n_leak=3,
             min_rows=20)


def _sheet():
    """x(z) = (z, z^T A z / 2), z in [-1, 1]^2: one normal direction, so the traceless II is one line (N0 = 1/2)."""
    rng = np.random.default_rng(0)
    A = rng.standard_normal((1, 2, 2))
    A = 0.5 * (A + np.swapaxes(A, 1, 2))
    Z = rng.uniform(-1.0, 1.0, (N, 2))
    X = np.concatenate([Z, 0.5 * np.einsum("ni,jik,nk->nj", Z, A, Z)], axis=1)
    cand = knn_panel(X, rng.permutation(N)[: N // 10], CORE)["indices"]
    used = np.zeros(N, bool)
    keep = []
    for row in cand:  # anchors with disjoint cores
        if not used[row].any():
            keep.append(row[0])
            used[row] = True
    a = np.sort(np.array(keep))
    b = a.size
    J = np.concatenate([np.broadcast_to(np.eye(2), (b, 2, 2)), np.einsum("jik,nk->nji", A, Z[a])], axis=1)
    H = np.concatenate([np.zeros((b, 2, 2, 2)), np.broadcast_to(A, (b, 1, 2, 2))], axis=1)
    return X, a, J, H


@pytest.fixture(scope="module")
def control():
    X, a, J, H = _sheet()
    panel = freeze_panel(X, a, CFG)
    fr = ii_frames(J, H, X[a], radial=False, traceless=True)
    r = surrogate_fields(X, knn_graph(panel["knn"]), np.ones(N, bool), TAU0, 1, seed=R_SEED)[:, 0]
    r = r / r.std()
    K = 3.0 * X[:, 0] + 2.0 * X[:, 1]
    h0 = local_fit(X, a, panel["indices"][:, :CORE], fr["Q"], r[:, None], 20)["hess"][:, 0] @ traceless_projector(2)
    v = fr["V"][:, :, 0]
    sign = np.where(np.einsum("bm,bm->b", h0, v) < 0, -1.0, 1.0)
    turned = GAIN * np.linalg.norm(h0, axis=1, keepdims=True) * sign[:, None] * v  # along the top II direction
    D = sym_unflatten(turned - h0, 2)
    planted = np.zeros(N)
    for i in range(a.size):
        idx = panel["indices"][i, :CORE]
        u = (X[idx] - X[a[i]]) @ fr["Q"][i]
        planted[idx] = 0.5 * np.einsum("ki,ij,kj->k", u, D[i], u)
    null, _ = run(Inputs(X, K + r, a, J, H, X[a], radial=False), CFG, "null", panel)
    plant, _ = run(Inputs(X, K + r + planted, a, J, H, X[a], radial=False), CFG, "planted", panel)
    return null, plant


@pytest.mark.slow
def test_the_diffusion_residual_alone_reads_no_excess(control):
    null, _ = control
    assert null["n_blocks_found"] == CFG.n_blocks
    assert null["linear"]["reading"] == null["link"]["reading"] == null["reading"] == "no excess"


@pytest.mark.slow
def test_the_planted_alignment_reads_geometric_excess_in_both_versions(control):
    _, plant = control
    assert plant["n_blocks_found"] == CFG.n_blocks and plant["leak"]["clean"]
    for name in ("linear", "link"):
        v = plant[name]
        assert v["match"]["ok"] and v["haar"]["erases"] and v["excess"], name
        assert v["per_k"]["1"]["E"] > 0.15 and v["per_k"]["1"]["E_lower_98.75"] > 0.05, name  # above the SESOI 0.10
        assert v["reading"] == "geometric excess", name
    assert plant["reading"] == "geometric excess"
