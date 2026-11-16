"""The pooled statistics and marks of stage R1 (experiments/real_r1_summary.py) on fabricated per-anchor sums.

Every view and both penalties get different values, so a mark that reads the wrong band or the wrong penalty fails
here (the lesson of stage K's summary tests)."""

import numpy as np
import pytest

from curvyprobes.experiments import real_r1_summary as rs
from curvyprobes.experiments.real_r1_fit import R1Config


CFG = R1Config(bands=((0, 2), (2, 6)), strong=(0, 2), weak=(4, 6))
B, N_TWINS = 40, 3
I_STRONG, I_WEAK, I_ALL = 2, 3, 4  # views: two bands, strong, weak, all


def _weights(seed=0, n_boot=400):
    """Block-bootstrap counts for B anchors in 8 blocks of 5."""
    rng = np.random.default_rng(seed)
    blocks = np.repeat(np.arange(8), 5)
    draws = rng.integers(0, 8, size=(n_boot, 8))
    return np.stack([np.bincount(d, minlength=8)[blocks] for d in draws]).astype(float)


def _sums(label, twin, linear=None, noise=0.02, seed=1):
    """Per-anchor sums whose pooled captures are ``label`` and ``twin``: dicts penalty index -> (strong, weak, all)
    capture. HH is 1 per anchor and view up to noise, N is the capture times HH, KK equals N (size 1)."""
    rng = np.random.default_rng(seed)
    T, V = 2 + N_TWINS, 5
    HH = 1.0 + noise * rng.standard_normal((B, T, V))
    N = np.empty((2, B, T, V))
    for a in range(2):
        for t in range(T):
            c = label[a] if t == 0 else (linear or twin)[a] if t == 1 else twin[a]
            per_view = np.array([c[0], c[1], c[0], c[1], c[2]])
            N[a, :, t] = per_view * HH[:, t] * (1.0 + noise * rng.standard_normal((B, V)))
    return {"HH": HH, "N": N, "KK": N.copy()}


def _marks(label, twin, **kw):
    row, read = rs.label_row(_sums(label, twin, **kw), _weights(), ("fixed", "tuned"), CFG)
    return {m["id"].split(":")[0]: m for m in rs.label_marks("y", read, "fixed", "tuned")}, row


TWIN = {0: (0.45, 0.25, 0.32), 1: (0.99, 1.01, 1.00)}
LABEL_BELOW = {0: (0.40, 0.20, 0.28), 1: (0.90, 0.60, 0.75)}


def test_view_names_follow_the_views():
    assert rs.view_names(CFG) == ["1-2", "3-6", "strong", "weak", "all"]
    assert rs.view_names(R1Config())[:2] == ["1", "2-4"]


def test_a_denominator_that_is_not_told_from_zero_is_flagged():
    sums = _sums(LABEL_BELOW, TWIN)
    sums["HH"][:, 0, I_WEAK] = np.random.default_rng(4).standard_normal(B)  # the label's weak-band energy: noise about zero
    row, _ = rs.label_row(sums, _weights(), ("fixed", "tuned"), CFG)
    lo = row["penalties"]["tuned"]["label"]["denominator_lo"]
    assert lo[I_WEAK] < 0.0 < lo[I_STRONG]


def test_ratio_pools_sums_and_skips_anchors_that_did_not_enter():
    num = np.array([[1.0], [3.0], [np.nan]])
    den = np.array([[2.0], [2.0], [np.nan]])
    value, reps = rs.ratio(num, den, np.array([[1.0, 1.0, 1.0], [2.0, 0.0, 5.0]]))
    assert value[0] == 1.0
    np.testing.assert_allclose(reps[:, 0], [1.0, 0.5])


def test_a_constant_ratio_has_a_zero_width_interval():
    den = np.random.default_rng(0).uniform(1, 2, size=(B, 5))
    value, reps = rs.ratio(0.7 * den, den, _weights())
    stat = rs._stat(value, reps)
    np.testing.assert_allclose(stat["lo"], 0.7, atol=1e-12)
    np.testing.assert_allclose(stat["hi"], 0.7, atol=1e-12)


def test_label_row_reports_each_capture_in_its_own_view_and_penalty():
    marks, row = _marks(LABEL_BELOW, TWIN)
    tuned, fixed = row["penalties"]["tuned"], row["penalties"]["fixed"]
    assert tuned["label"]["capture"]["value"][I_STRONG] == pytest.approx(0.90, abs=0.02)
    assert tuned["label"]["capture"]["value"][I_WEAK] == pytest.approx(0.60, abs=0.02)
    assert tuned["twin"]["capture"]["value"][I_ALL] == pytest.approx(1.00, abs=0.02)
    assert fixed["twin"]["capture"]["value"][I_STRONG] == pytest.approx(0.45, abs=0.02)
    assert tuned["label_minus_twin"]["value"][I_ALL] == pytest.approx(-0.25, abs=0.03)
    assert tuned["contrast_of_difference"]["value"] == pytest.approx((0.90 - 0.99) - (0.60 - 1.01), abs=0.04)
    assert fixed["twin_strong_minus_weak"]["value"] == pytest.approx(0.20, abs=0.03)
    assert len(tuned["twin_per_draw"]) == N_TWINS
    null = np.array(tuned["twin_draw_minus_others"])  # the twins share one capture, so a draw differs from the rest by noise
    assert null.shape == (N_TWINS, 5) and np.abs(null).max() < 0.03
    draws, sums = np.array(tuned["twin_per_draw"]), _sums(LABEL_BELOW, TWIN)
    rest = (sums["N"][1][:, 3:].sum((0, 1)) / sums["HH"][:, 3:].sum((0, 1)))  # the first draw against the other two
    np.testing.assert_allclose(null[0], draws[0] - rest, atol=1e-12)
    assert min(tuned["label"]["denominator_lo"]) > 0.9  # HH is 1 at every anchor up to 2% noise
    assert row["n_anchors_entered"] == B
    assert tuned["label"]["size"][I_ALL] == pytest.approx(1.0)  # KK was set equal to N
    assert tuned["label"]["alignment"][I_ALL] == pytest.approx(0.75, abs=0.02)  # so alignment equals the capture


def test_marks_for_a_label_below_its_twin_more_so_in_the_weak_band():
    marks, _ = _marks(LABEL_BELOW, TWIN)
    assert {k: m["result"] for k, m in marks.items()} == {
        "P1": "held", "F3": "not met", "P2": "held", "F4": "not met", "O1": "held", "O2": "held",
    }  # fmt: skip


def test_f4_is_met_only_when_all_three_intervals_include_zero():
    same, _ = _marks(TWIN, TWIN)
    assert same["F4"]["result"] == "met" and same["O1"]["result"] == "failed" and same["O2"]["result"] == "failed"
    weak_only = {0: TWIN[0], 1: (0.99, 0.80, 1.00)}  # equal over all patterns and in the strong band
    assert _marks(weak_only, TWIN)[0]["F4"]["result"] == "not met"
    strong_only = {0: TWIN[0], 1: (0.80, 1.01, 1.00)}
    assert _marks(strong_only, TWIN)[0]["F4"]["result"] == "not met"
    all_only = {0: TWIN[0], 1: (0.99, 1.01, 0.80)}
    assert _marks(all_only, TWIN)[0]["F4"]["result"] == "not met"


def test_p1_and_f3_read_the_twin_at_the_fixed_penalty():
    flat_fixed = {0: (0.30, 0.30, 0.30), 1: TWIN[1]}
    marks, _ = _marks(LABEL_BELOW, flat_fixed)
    assert marks["P1"]["result"] == "failed" and marks["F3"]["result"] == "met"
    rising_tuned_only = {0: (0.30, 0.30, 0.30), 1: (1.05, 0.97, 1.00)}  # a rise at the tuned penalty does not count
    assert _marks(LABEL_BELOW, rising_tuned_only)[0]["P1"]["result"] == "failed"


def test_p2_reads_the_twin_at_the_tuned_penalty():
    assert _marks(LABEL_BELOW, {0: TWIN[0], 1: (0.99, 1.01, 0.85)})[0]["P2"]["result"] == "failed"  # level
    assert _marks(LABEL_BELOW, {0: TWIN[0], 1: (1.08, 0.92, 1.00)})[0]["P2"]["result"] == "failed"  # not flat
    assert _marks(LABEL_BELOW, {0: (0.99, 0.5, 0.5), 1: TWIN[1]})[0]["P2"]["result"] == "held"  # fixed is not read


def test_o2_fails_when_the_shortfall_is_the_same_in_both_bands():
    uniform = {0: LABEL_BELOW[0], 1: (0.74, 0.76, 0.75)}
    marks, _ = _marks(uniform, TWIN)
    assert marks["O1"]["result"] == "held" and marks["O2"]["result"] == "failed" and marks["F4"]["result"] == "not met"


def _gate(clean=1.0, noisy=(1.0, 1.0, 1.0), cfg=CFG):
    """Gate sums for two families and three penalties; the last penalty reads ``clean`` in every view for the
    noise-free targets and ``noisy`` = (strong, weak, all) for the noisy ones; the other penalties read 0.5."""
    rng = np.random.default_rng(3)
    HH = 1.0 + 0.01 * rng.standard_normal((2, 2, B, 5))
    N = np.empty((3, 2, 2, B, 5))
    N[:2] = 0.5 * HH
    N[2, 0] = clean * HH[0]
    N[2, 1] = np.array([noisy[0], noisy[1], noisy[0], noisy[1], noisy[2]]) * HH[1]
    return rs.gate_row({"HH": HH, "N": N, "KK": N.copy()}, _weights(), ("fixed", "tuned", "ols"), ("principal", "random"), cfg)


def test_gate_passes_inside_its_tolerances_and_reads_the_last_penalty():
    row, verdict = _gate(noisy=(1.08, 0.93, 1.04))
    assert verdict["id"] == "G" and verdict["result"] == "held"
    assert row["checks"]["noisy_all"] == pytest.approx(1.04) and row["checks"]["noisy_weak"] == pytest.approx(0.93)
    assert row["penalties"]["fixed"]["noisy_pooled"]["capture"]["value"][I_ALL] == pytest.approx(0.5)
    assert set(row["penalties"]["ols"]) == {
        "noise_free_principal", "noise_free_random", "noise_free_pooled", "noisy_principal", "noisy_random", "noisy_pooled",
    }  # fmt: skip


@pytest.mark.parametrize(
    "kw",
    [{"noisy": (1.0, 1.0, 1.06)}, {"noisy": (1.11, 1.0, 1.0)}, {"noisy": (1.0, 0.89, 1.0)}, {"clean": 0.98}],
    ids=["all patterns", "strong band", "weak band", "noise-free"],
)
def test_gate_fails_outside_a_tolerance(kw):
    assert _gate(**kw)[1]["result"] == "failed"
