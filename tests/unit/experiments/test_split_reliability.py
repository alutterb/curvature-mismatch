"""experiments/split_reliability.py: the composition reproduces the published code's smoke run, an altered record stops
the run, a half reads only its own labels, restricting to all points changes nothing, the halves split each
neighbourhood."""

import copy

import numpy as np
import pytest
from _reliability_fixture import Smoke

from curvyprobes.experiments import probe_facing_split as pfs
from curvyprobes.experiments import split_reliability as sr


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    return Smoke(tmp_path_factory.mktemp("rel"))


def _pass(s, y, mask=None):
    return sr.label_pass(s.X, np.asarray(y, dtype=np.float64), s.a, s.panel, s.Z_radii, s.geo, s.d, s.probe, mask)


def test_the_composition_reproduces_the_published_smoke_run(smoke):
    assert sr.COLUMNS == tuple(pfs.COLUMNS)
    ref = sr.reference_from_record(smoke.rows, smoke.d)
    assert set(ref) == set(smoke.labels)
    for name, y in smoke.labels.items():
        got = sr.summaries(_pass(smoke, y), smoke.panel["log_knn_radius"], 200)
        assert sr.compare_reference(got, ref[name]) == [], name
        assert sr.reference_check(got, ref[name], name)["pass"]


def test_an_altered_record_stops_the_run(smoke):
    name, y = next(iter(smoke.labels.items()))
    got = sr.summaries(_pass(smoke, y), smoke.panel["log_knn_radius"], 200)
    ref = copy.deepcopy(sr.reference_from_record(smoke.rows, smoke.d)[name])
    ref["columns"]["hess_mismatch_dec"]["raw_rho"] += 1e-4
    with pytest.raises(SystemExit, match="reference check failed .*hess_mismatch_dec.raw_rho"):
        sr.reference_check(got, ref, name)
    ref = copy.deepcopy(sr.reference_from_record(smoke.rows, smoke.d)[name])
    ref["columns"]["align_cos_full"]["sealed"]["p"] *= 2
    assert any(b.startswith("align_cos_full.sealed.p") for b in sr.compare_reference(got, ref))
    ref = copy.deepcopy(sr.reference_from_record(smoke.rows, smoke.d)[name])
    for side in (got, ref):  # an undefined partial (p NaN on both sides) is not a difference
        side["columns"]["bias_sq"]["sealed"] = {"n_finite": 3, "partial": np.nan, "p": np.nan, "undefined": True}
    assert sr.compare_reference(got, ref) == []


def test_restricting_to_all_points_changes_nothing(smoke):
    for y in smoke.labels.values():
        a, b = _pass(smoke, y), _pass(smoke, y, np.ones(smoke.X.shape[0], bool))
        for c in sr.COLUMNS:
            assert np.array_equal(a["cols"][c], b["cols"][c], equal_nan=True), c
        assert np.array_equal(a["r2"], b["r2"], equal_nan=True) and a["global_oof_r2"] == b["global_oof_r2"]


def test_the_halves_split_each_neighbourhood_and_read_only_their_labels(smoke):
    name, y = next(iter(smoke.labels.items()))
    full = _pass(smoke, y)
    h0, h1 = (_pass(smoke, y, smoke.part == p) for p in (0, 1))
    assert np.array_equal(h0["count"] + h1["count"], full["count"])  # the halves' points partition each neighbourhood
    y2 = np.array(y, dtype=np.float64)
    other = smoke.part == 1
    y2[other] = np.random.default_rng(3).standard_normal(other.sum())
    h0b = _pass(smoke, y2, smoke.part == 0)
    for c in sr.COLUMNS:
        assert np.array_equal(h0["cols"][c], h0b["cols"][c], equal_nan=True), c
    assert np.array_equal(h0["r2"], h0b["r2"], equal_nan=True) and np.array_equal(h0["lv"], h0b["lv"], equal_nan=True)
    in_p1 = smoke.part[smoke.a] == 1
    assert np.isnan(h0["cols"]["bias_sq"][in_p1]).all() and np.isfinite(h0["cols"]["bias_sq"][~in_p1]).all()
