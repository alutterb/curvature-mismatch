"""Cross-fit product (U2 of docs/plans/2026-11-06-2149-feat-hess-denoise-plan.md): on a known-Hessian label plus noise
the product <Hess_A, Hess_B> is unbiased for ||H||^2 while the plain squared norm sits at ||H||^2 plus the floor
predicted from the design; and the smoke run with both flags writes the denoise rows."""

import json

import numpy as np
import pytest

from curvyprobes.experiments import hessian_denoise as hd
from curvyprobes.geometry.algebra import local_quadratics, metric_norms, quad_design
from curvyprobes.probes.panels import knn_panel


N, B, K, D, SIGMA = 60000, 256, 600, 3, 0.05


def _flat(seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1.0, 1.0, (N, D))
    H = np.array([[1.0, 0.3, 0.0], [0.3, -0.6, 0.2], [0.0, 0.2, 0.4]])
    b = rng.standard_normal(D)
    y = 0.2 + X @ b + 0.5 * np.einsum("ni,ij,nj->n", X, H, X) + SIGMA * rng.standard_normal(N)
    a = np.sort(rng.choice(N, B, replace=False))
    eye = np.broadcast_to(np.eye(D), (B, D, D)).copy()
    geo = {"J": eye.copy(), "ginv": eye.copy(), "g": eye.copy()}
    return X, y, a, geo, H


def _predicted_floor(X, a, neigh):
    """sigma^2 (sum_i C[ii,ii] + 2 sum_{i<j} C[ij,ij]) per anchor, C the quadratic block of (A^T A)^-1."""
    iu, ju = np.triu_indices(D)
    out = np.empty(len(a))
    for i in range(len(a)):
        A = quad_design(X[neigh[i]] - X[a[i]][None, :])
        C = np.linalg.inv(A.T @ A)[1 + D :, 1 + D :]
        var = np.diag(C)
        out[i] = SIGMA**2 * (var[iu == ju].sum() + 2 * var[iu != ju].sum())
    return out


def test_crossfit_product_is_unbiased_and_plain_norm_shows_the_floor():
    X, y, a, geo, H = _flat()
    neigh = knn_panel(X, a, K)["indices"]
    nA, nB, half = hd.random_halves(neigh)
    assert half == K // 2 and np.intersect1d(nA[0], nB[0]).size == 0
    full = local_quadratics(X, a, neigh, geo, {"y": y}, 32)["hess"]["y"]
    HA = local_quadratics(X, a, nA, geo, {"y": y}, 32)["hess"]["y"]
    HB = local_quadratics(X, a, nB, geo, {"y": y}, 32)["hess"]["y"]
    K0 = np.zeros_like(full)
    cols = hd.crossfit_columns(HA, HB, full, K0, geo["ginv"])
    H2 = float((H * H).sum())
    assert abs(cols["xfit_hess_sq"].mean() - H2) < 0.05 * H2
    floor = _predicted_floor(X, a, neigh)
    excess = metric_norms(full, geo["ginv"])["fro"] ** 2 - H2
    assert floor.mean() > 0.2 * H2
    assert abs(excess.mean() - floor.mean()) < 0.15 * floor.mean()
    assert (cols["hess_full_sq"] > H2).mean() > 0.6  # the plain norm is inflated at most anchors
    np.testing.assert_allclose(cols["xfit_mismatch_sq"], cols["xfit_hess_sq"])  # Delta = H when K = 0
    summ = hd.crossfit_summary(cols, np.full(B, np.sqrt(H2) / 2))
    assert 0.0 < summ["noise_share_p50"] < 1.0 and 1.5 < summ["H_over_K_xfit_medians"] < 2.5
    # a constant K: the mismatch product is unbiased for ||H - K||^2
    Kc = np.array([[0.4, 0.1, 0.0], [0.1, 0.2, -0.3], [0.0, -0.3, 0.5]])
    colsK = hd.crossfit_columns(HA, HB, full, np.broadcast_to(Kc, full.shape).copy(), geo["ginv"])
    HK2 = float(((H - Kc) ** 2).sum())
    assert abs(colsK["xfit_mismatch_sq"].mean() - HK2) < 0.08 * HK2
    # a non-identity metric: the contraction is g^-1 on both slots, tr(ginv H ginv H)
    M = np.random.default_rng(5).standard_normal((D, D))
    ginv = np.broadcast_to(M @ M.T + np.eye(D), full.shape).copy()
    colsG = hd.crossfit_columns(HA, HB, full, K0, ginv)
    HG2 = float(np.trace(ginv[0] @ H @ ginv[0] @ H))
    assert abs(colsG["xfit_hess_sq"].mean() - HG2) < 0.08 * HG2
    # the halving control: each half's plain squared norm carries about twice the full-patch floor, no cancellation
    hc = hd.half_columns(HA, HB, K0, geo["ginv"])
    np.testing.assert_allclose(hc["half_hess_mean"], 0.5 * (hc["half_hess_A"] + hc["half_hess_B"]))
    np.testing.assert_allclose(hc["half_mismatch_mean"], hc["half_hess_mean"])  # K = 0
    half_excess = 0.5 * (hc["half_hess_A"] ** 2 + hc["half_hess_B"] ** 2) - H2
    assert 1.6 * floor.mean() < half_excess.mean() < 2.6 * floor.mean()
    assert hc["half_hess_mean"].mean() > metric_norms(full, geo["ginv"])["fro"].mean() > np.sqrt(H2)


@pytest.fixture(scope="module")
def smoke_record(tmp_path_factory):
    from curvyprobes import runtime
    from curvyprobes.experiments import probe_facing_split

    applied = runtime._applied
    runtime._applied = 8
    try:
        rec = tmp_path_factory.mktemp("denoise") / "r.jsonl"
        probe_facing_split.main(
            [
                "--mode",
                "smoke",
                "--xfit-product",
                "--phi-hessian",
                "--threads",
                "8",
                "--n-permutations",
                "20",
                "--record-path",
                str(rec),
            ]
        )
    finally:
        runtime._applied = applied
    return rec


def test_smoke_run_with_both_flags_writes_denoise_rows(smoke_record):
    rows = [json.loads(l) for l in smoke_record.read_text().splitlines()]
    env = rows[0]
    assert env["xfit_product"] and env["phi_hessian"] and env["phi_cfg"]["activation"] == "silu"
    assert env["xfit_seed"] == hd.XFIT_SEED and env["half"] == env["k"] // 2
    dn = [r for r in rows if r["row"] == "denoise"]
    assert [r["label"] for r in dn] == ["lin", "nonlin_with_nan"]
    for r in dn:
        assert set(r) >= {"plain", "plain_partials", "xfit", "half", "phi", "agreement", "n_boot", "n_blocks"}
        assert 0.0 < r["xfit"]["noise_share_p50"] < 1.0
        assert set(r["plain_partials"]) == {"hess_label", "hess_mismatch_dec"}
        assert set(r["xfit"]["partials"]) == {"xfit_hess_sq", "xfit_mismatch_sq", "noise_energy"}
        assert set(r["phi"]["partials"]) == {"phi_hess", "phi_mismatch_dec"}
        assert set(r["half"]["partials"]) == set(hd.HALF_PARTIALS) and r["half"]["half_hess_p50"] > 0.0
        for p in (
            list(r["xfit"]["partials"].values())
            + list(r["phi"]["partials"].values())
            + list(r["half"]["partials"].values())
        ):
            assert {"partial", "p", "boot"} <= set(p) and {"lo", "hi", "excludes_zero"} <= set(p["boot"])
        assert r["phi"]["r2_holdout"] > 0.5
        assert r["phi"]["cos_H_p25_p50_p75"][1] < 0.999 and r["phi"]["phi_hess_p50"] != r["plain"]["hess_label"]
        assert r["phi"]["holdout_fit_anchors"] > 0 and len(r["phi"]["cos_holdout_y_p25_p50_p75"]) == 3
    assert len([r for r in rows if r["row"] == "result"]) == 2 and not [r for r in rows if r["row"] == "xfit"]


def test_env_keys_absent_when_both_flags_are_off():
    from curvyprobes.experiments import probe_facing_split

    off = probe_facing_split.config_from_args(probe_facing_split.build_parser().parse_args(["--mode", "smoke"]))
    assert hd.env_keys(off, 2048) == {}
    phi_only = probe_facing_split.config_from_args(
        probe_facing_split.build_parser().parse_args(["--mode", "smoke", "--phi-hessian"])
    )
    assert list(hd.env_keys(phi_only, 2048)) == ["phi_hessian", "phi_cfg"]
    on = probe_facing_split.config_from_args(
        probe_facing_split.build_parser().parse_args(["--mode", "smoke", "--xfit-product", "--phi-hessian"])
    )
    keys = hd.env_keys(on, 2048)
    assert list(keys) == ["xfit_product", "xfit_seed", "half", "phi_hessian", "phi_cfg"]
    assert (keys["xfit_seed"], keys["half"]) == (hd.XFIT_SEED, 1024)


def test_report_renders_one_row_per_label(smoke_record, capsys):
    from curvyprobes.reports import hess_denoise

    hess_denoise.main([str(smoke_record)])
    text = capsys.readouterr().out
    assert text.count("| ViT-B | alpha=100 | lin ") == 3 and text.count("| ViT-B | alpha=100 | nonlin_with_nan ") == 3
    assert "## 3. Agreement of the two methods" in text
