"""--floor-correction: the smoke run writes a ``floor`` block per denoise row with the corrected
norms, the probe gain, the scale-free comparisons, the SSE shares, the agreement with the cross-fit and the partials of
every new column; the environment row records the flag; the report renders the floor sections."""

import json

import numpy as np
import pytest

from curvyprobes.experiments import hessian_denoise as hd
from curvyprobes.experiments import hessian_floor as hf


@pytest.fixture(scope="module")
def floor_record(tmp_path_factory):
    from curvyprobes import runtime
    from curvyprobes.experiments import probe_facing_split

    applied = runtime._applied
    runtime._applied = 8
    try:
        rec = tmp_path_factory.mktemp("floor") / "r.jsonl"
        probe_facing_split.main(
            [
                "--mode",
                "smoke",
                "--xfit-product",
                "--floor-correction",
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


def test_floor_block_written_with_every_column_and_partial(floor_record):
    rows = [json.loads(line) for line in floor_record.read_text().splitlines()]
    env = rows[0]
    assert env["floor_correction"] is True and env["xfit_product"] and "phi_hessian" not in env
    dn = [r for r in rows if r["row"] == "denoise"]
    assert [r["label"] for r in dn] == ["lin", "nonlin_with_nan"]
    for r in dn:
        f = r["floor"]
        assert r["phi"] is None and r["agreement"] is None and r["xfit"] is not None
        assert set(f["partials"]) == set(hf.FLOOR_PARTIALS)
        for p in f["partials"].values():
            assert {"partial", "p", "boot", "median"} <= set(p) and {"lo", "hi", "excludes_zero"} <= set(p["boot"])
        assert 0.0 < f["noise_share_hom_p50"] < 1.0 and 0.0 < f["noise_share_hc2_p50"] < 1.0
        assert f["hess_hc2_p50"] < r["plain"]["hess_label"] and f["hess_hom_p50"] < r["plain"]["hess_label"]
        assert np.isclose(f["hess_sq_plain_p50"], r["plain"]["hess_label"] ** 2, rtol=1e-2)
        assert f["H_over_K_hc2_medians"] == pytest.approx(f["hess_hc2_p50"] / r["plain"]["pf_full"], rel=1e-9)
        assert 0.0 <= f["gamma_positive_share"] <= 1.0 and 0.0 <= f["sigma_bound_holds_share"] <= 1.0
        shares = sum(f[f"sse_{k}_p50"] for k in ("label_resid", "probe_offquad", "cross", "const", "lin", "quad"))
        assert abs(shares - 1.0) < 0.3
        g = f["vs_crossfit"]
        assert {"rho_hom_vs_xfit", "rho_hc2_vs_xfit", "hc2_over_xfit_medians", "rho_floor_hc2_vs_noise_energy"} <= set(
            g
        )
        assert g["rho_hc2_vs_xfit"] > 0.5 and 0.5 < g["hc2_over_xfit_medians"] < 2.0


def test_floor_columns_on_synthetic_arrays():
    rng = np.random.default_rng(0)
    b = 50
    lf = {
        "sigma_q2": rng.uniform(0.5, 1.5, b),
        "tau": rng.uniform(1.0, 2.0, b),
        "hess_sq": rng.uniform(5.0, 10.0, b),
        "label_resid": rng.uniform(0.6, 0.8, b),
        "probe_offquad": rng.uniform(0.0, 0.05, b),
        "cross": rng.uniform(-0.1, 0.0, b),
        "const": rng.uniform(0.0, 0.05, b),
        "lin": rng.uniform(0.05, 0.15, b),
        "quad": rng.uniform(0.05, 0.15, b),
        "label_resid_over_sst": rng.uniform(0.2, 0.5, b),
    }
    lf["floor_hom"] = lf["sigma_q2"] * lf["tau"]
    lf["floor_hc2"] = lf["floor_hom"] * rng.uniform(0.9, 1.1, b)
    K = rng.uniform(0.5, 1.5, b)
    sc = {
        "pf_full": K,
        "pf_tan": 0.8 * K,
        "cross_full": rng.uniform(0.0, 2.0, b),
        "cross_tan": rng.uniform(0.0, 1.5, b),
    }
    fc = hf.floor_columns(lf, sc)
    assert set(fc) >= set(hf.FLOOR_PARTIALS)
    np.testing.assert_allclose(fc["gamma_full"], 2 * sc["cross_full"] - K**2)
    np.testing.assert_allclose(fc["resid_best_scale"], 1 - fc["align_denoised"] ** 2)
    np.testing.assert_allclose(fc["capture"] * fc["hess_sq_hc2"], fc["gamma_full"])
    s = hf.floor_summary(fc, K)
    assert s["negative_share_hc2"] == 0.0 and s["H_over_K_hc2_medians"] > 0 and 0 < s["noise_share_hom_p50"] < 1


def test_negative_corrected_norm_gives_nan_scale_free_columns():
    rng = np.random.default_rng(1)
    b = 10
    lf = {
        k: rng.uniform(0.5, 1.0, b)
        for k in (
            "sigma_q2",
            "tau",
            "label_resid",
            "probe_offquad",
            "cross",
            "const",
            "lin",
            "quad",
            "label_resid_over_sst",
        )
    }
    lf["hess_sq"] = np.full(b, 2.0)
    lf["floor_hom"] = lf["floor_hc2"] = np.full(b, 3.0)
    sc = {"pf_full": np.ones(b), "pf_tan": np.ones(b), "cross_full": np.ones(b), "cross_tan": np.ones(b)}
    fc = hf.floor_columns(lf, sc)
    assert np.all(np.isnan(fc["align_denoised"])) and np.all(np.isnan(fc["capture"])) and np.all(fc["hess_sq_hc2"] < 0)
    assert hf.floor_summary(fc, sc["pf_full"])["negative_share_hc2"] == 1.0


def test_env_keys_record_the_flag_only_when_on():
    from curvyprobes.experiments import probe_facing_split

    parse = lambda argv: probe_facing_split.config_from_args(probe_facing_split.build_parser().parse_args(argv))
    assert "floor_correction" not in hd.env_keys(parse(["--mode", "smoke", "--xfit-product"]), 2048)
    keys = hd.env_keys(parse(["--mode", "smoke", "--xfit-product", "--phi-hessian", "--floor-correction"]), 2048)
    assert list(keys) == ["xfit_product", "xfit_seed", "half", "phi_hessian", "phi_cfg", "floor_correction"]
    assert list(hd.env_keys(parse(["--mode", "smoke", "--floor-correction"]), 2048)) == ["floor_correction"]


def test_report_renders_floor_sections(floor_record, capsys):
    from curvyprobes.reports import hess_denoise

    hess_denoise.main([str(floor_record)])
    text = capsys.readouterr().out
    for head in (
        "## 4. Analytic floor correction",
        "### 5a. Estimator columns",
        "### 5c. SSE shares",
        "### Cells with a negative / positive partial",
        "## 6. Agreement of the analytic correction with the cross-fit product",
    ):
        assert head in text
    denoise_tables, floor_tables = 3, 5
    assert text.count("| ViT-B | alpha=100 | lin ") == denoise_tables + floor_tables
    lines = text.splitlines()
    for i, line in enumerate(lines[:-1]):
        if line.startswith("|---"):  # a delimiter row has as many cells as its header and its first data row
            assert line.count("|") == lines[i - 1].count("|") == lines[i + 1].count("|"), lines[i - 1][:60]
