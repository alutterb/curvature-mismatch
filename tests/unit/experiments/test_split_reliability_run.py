"""experiments/split_reliability.py: the agreement categories, and run_label end to end on the smoke fixture."""

import numpy as np
import pytest
from _reliability_fixture import Smoke

from curvyprobes.experiments import split_reliability as sr


CFG = sr.Config(d=4, n_perm=200, n_boot=40, n_blocks=8)


def test_categories():
    assert [sr.category(r) for r in (0.95, 0.7, 0.69, 0.4, 0.39, -0.2)] == [
        "high",
        "high",
        "moderate",
        "moderate",
        "low",
        "low",
    ]


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    s = Smoke(tmp_path_factory.mktemp("relrun"))
    name, y = next(iter(s.labels.items()))
    ref = sr.reference_from_record(s.rows, s.d)[name]
    row, arrays = sr.run_label(
        s.X, np.asarray(y, float), s.a, s.panel, s.Z_radii, s.geo, s.part, ref, name, CFG, s.probe
    )
    return s, name, ref, row, arrays


def test_run_label_end_to_end(ran):
    s, name, ref, row, arrays = ran
    assert row["reference"]["pass"] and row["n_blocks_found"] == CFG.n_blocks
    assert set(row["agreement"]) == set(sr.AGREE_COLUMNS) | {"local_r2", "local_label_variance", "count"}
    for c, g in row["agreement"].items():
        assert np.isfinite(g["rho"]) and g["category"] == sr.category(g["rho"]) and len(g["rho_interval"]) == 2, c
        sb = g["spearman_brown"]
        assert np.isclose(sb, 2 * g["rho"] / (1 + g["rho"])) if g["rho"] > 0 else np.isnan(sb), c
    assert np.isfinite(row["agreement"]["hess_label"]["partial_given_lv_count"])
    assert row["agreement"]["count"]["rho"] < -0.9  # the halves' counts add up to the full count: degenerate by design
    assert set(row["cross_half"]) == set(sr.PREDICTORS)
    for g in row["cross_half"].values():
        assert np.isfinite([g["raw_rho"], g["partial"]]).all() and set(g["freedman_lane"]) == {"P0_to_P1", "P1_to_P0"}
    assert set(row["aggregate"]) == set(sr.AGGREGATE_COLUMNS)
    assert np.isclose(
        row["aggregate"]["hess_mismatch_dec"]["full"]["raw_rho"], ref["columns"]["hess_mismatch_dec"]["raw_rho"]
    )
    assert sum(h["n_rows"] for h in row["halves"]) == int(np.isfinite(s.labels[name]).sum())
    assert arrays["P0_hess_label"].shape == arrays["full_hess_label"].shape == (s.a.size,)


def test_the_run_stops_on_missing_blocks_before_any_pass(ran):
    s, name, ref, _, _ = ran
    with pytest.raises(SystemExit, match="found .* blocks, not 99"):
        sr.run_label(
            s.X,
            np.asarray(s.labels[name], float),
            s.a,
            s.panel,
            s.Z_radii,
            s.geo,
            s.part,
            ref,
            name,
            sr.Config(d=4, n_perm=200, n_boot=4, n_blocks=99),
            s.probe,
        )
