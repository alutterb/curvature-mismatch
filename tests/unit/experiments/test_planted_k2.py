"""K2 of the planted-label test (experiments/planted_k2.py, planted_k2_summary.py) on inputs with known answers.

The toy for the shared weight: a sheet with two far patches that bend the same way. A label whose curvature is the
same in both is read by one weight; a label whose curvature reverses between them is read by a probe per patch and
lost by one weight, which is the synthetic study's fourth result."""

import numpy as np
import pytest
from _planted_sheet import orthonormal_patterns, patch, two_regions

from curvyprobes.experiments import planted_k2 as k2
from curvyprobes.experiments import planted_k2_summary as ks


TOY = k2.K2Config(n_draws=2, local_grid=(1e-8, 1e-2, 1.0), light=0, heavy=1, min_side=50)


def _stack(rows):
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def _score(X, Z, T, anchors, neigh, cfg, alphas=(1e-8,), Yfit=None):
    Y, side = k2.plant(Z, X, cfg)
    Yfit = np.concatenate([Y, Y], axis=1) if Yfit is None else Yfit
    Pg = k2.global_oof(X, Yfit, alphas, cfg)
    per = [k2.k2_at_anchor(X[neigh[i]] - X[anchors[i]], T, side[neigh[i]] == side[anchors[i]], Y[neigh[i]], Yfit[neigh[i]],
                           Pg[:, neigh[i]], i, cfg) for i in range(len(anchors))]  # fmt: skip
    return _stack(per), Y, side


def test_one_weight_reads_curvature_that_keeps_its_sign_and_loses_curvature_that_reverses():
    per, _, _ = _score(*two_regions(0), TOY)
    P, _ = ks.share_table(per, TOY)  # (scoring, probe, version, kind, draw); probes: global, local light, heavy, selected
    even, flip, linear = (P[0, :, 0, k] for k in range(3))
    assert np.all(np.abs(even[0] - 1.0) < 0.05)  # global: seed-to-seed range 0.97 to 1.02
    assert np.all(np.abs(flip[0]) < 0.03)
    assert np.allclose(linear[0], 1.0, atol=1e-6)
    assert np.allclose(even[1], 1.0, atol=1e-6) and np.allclose(flip[1], 1.0, atol=1e-6)  # a probe per patch reads both


def test_an_anchor_with_every_neighbour_on_its_side_scores_the_same_both_ways():
    per, _, _ = _score(*two_regions(1), TOY)
    for k in ("den", "num_global", "num_local", "r2_local", "r2_flat", "r2_global", "curved", "not_quadratic"):
        assert np.array_equal(per[k][:, 0], per[k][:, 1]), k
    assert np.array_equal(per["n_rows"][:, 0], per["n_rows"][:, 1])


def _straddling_patch(seed=0, n=2400, d=3):
    """One patch centred on the flip boundary, so about half of its rows are on the anchor's side."""
    rng = np.random.default_rng(seed)
    patterns, _ = orthonormal_patterns(rng, d, 6)
    X, T, u = patch(patterns, n=n, seed=seed)
    u = np.concatenate([np.full((1, d), 1e-3), u])  # the anchor sits just on the positive side
    X = np.concatenate([u[:1] @ T.T, X])
    return X, u, T, np.array([0]), np.arange(n + 1)[None, :]


def test_on_its_own_side_a_flip_label_is_read_exactly_as_its_even_partner_by_the_local_probe():
    X, Z, T, anchors, neigh = _straddling_patch()
    per, Y, side = _score(X, Z, T, anchors, neigh, TOY)
    assert 0.3 < side.mean() < 0.7 and per["n_rows"][0, 1] < per["n_rows"][0, 0]
    share = per["num_local"][0, 1] / np.tile(per["den"][0, 1], 2)  # (penalty, column), own side
    for j in range(TOY.n_draws):
        e, f = TOY.column("even", j), TOY.column("flip", j)
        assert np.allclose(share[:, e], share[:, f], atol=1e-9)
        assert per["curved"][0, 1, e] == pytest.approx(per["curved"][0, 1, f], rel=1e-9)
    # on the full patch the sign change runs through the rows, and the chart quadratic no longer fits the flip label
    assert np.all(per["not_quadratic"][0, 0, [TOY.column("flip", j) for j in range(2)]] > 0.2)
    assert np.all(per["not_quadratic"][0, 1] < 1e-6)


def test_an_anchor_with_too_few_neighbours_on_its_side_is_left_out_of_the_own_side_sums():
    X, Z, T, anchors, neigh = _straddling_patch(1)
    cfg = k2.K2Config(n_draws=2, local_grid=(1e-8, 1e-2, 1.0), light=0, heavy=1, min_side=5000)
    per, _, _ = _score(X, Z, T, anchors, neigh, cfg)
    assert np.all(np.isnan(per["den"][0, 1])) and np.all(np.isfinite(per["den"][0, 0]))
    assert per["n_rows"][0, 1] < 5000
    both = {k: np.concatenate([v, _score(*two_regions(2), TOY)[0][k][:1]]) for k, v in per.items()}
    P, _ = ks.share_table(both, TOY)
    assert np.all(np.isfinite(P[1]))  # pooled over the anchor that was scored
    R, _ = ks.share_table(both, TOY, np.array([[1.0, 1.0], [3.0, 2.0], [0.0, 1.0]]))
    assert np.allclose(R[:, 1], P[1])  # under any counts the own side holds one anchor, so its share is unchanged
    assert np.allclose(R[0, 0], P[0]) and not np.allclose(R[1, 0], P[0])  # the full patch is reweighted


def test_captured_share_is_the_regression_coefficient_on_the_curved_part():
    X, Z, T, anchors, neigh = _straddling_patch(2)
    Y, side = k2.plant(Z, X, TOY)
    u = X @ T
    fit = k2.chart_fit(u, Y)
    rng = np.random.default_rng(0)
    other = rng.standard_normal(Y.shape)
    other -= fit["c"] * (other * fit["c"]).sum(0) / (fit["c"] ** 2).sum(0)  # orthogonal to each curved part
    Pg = (0.7 * fit["c"] + (u @ rng.standard_normal((3, Y.shape[1])) + 2.0) + other)[None]
    per = k2.k2_at_anchor(X, T, np.ones(len(X), dtype=bool), Y, Y, Pg, 0, TOY)
    assert np.allclose(per["num_global"][0, 0] / per["den"][0], 0.7, atol=1e-9)
    # the curved part and the quadratic fit's residual are orthogonal pieces of the label's variance
    assert np.all(per["curved"][0] > 0) and np.all(per["not_quadratic"][0] >= 0)
    assert np.all(per["curved"][0] + per["not_quadratic"][0] <= 1 + 1e-12)


def test_planted_labels_are_standardised_and_a_flip_label_is_its_even_partner_up_to_sign_on_each_side():
    rng = np.random.default_rng(3)
    Z = rng.standard_normal((5000, 4)) @ rng.standard_normal((4, 4)) + 2.0
    X = rng.standard_normal((5000, 9))
    cfg = k2.K2Config(n_draws=3)
    Y, side = k2.plant(Z, X, cfg)
    assert Y.shape == (5000, 9) and np.allclose(Y.mean(0), 0, atol=1e-12) and np.allclose(Y.std(0), 1, atol=1e-12)
    Zw = k2.whiten(Z)
    assert np.allclose(np.cov(Zw.T), np.eye(4), atol=1e-10)
    assert np.corrcoef(Zw[:, 0], Z[:, 0])[0, 1] == pytest.approx(1.0, abs=1e-12)
    assert np.array_equal(side, Zw[:, 0] > 0)
    for j in range(3):
        e, f = Y[:, cfg.column("even", j)], Y[:, cfg.column("flip", j)]
        assert np.corrcoef(e[side], f[side])[0, 1] == pytest.approx(1.0, abs=1e-12)
        assert np.corrcoef(e[~side], f[~side])[0, 1] == pytest.approx(-1.0, abs=1e-12)
    lin = Y[:, cfg.column("linear", 0)]
    assert np.linalg.lstsq(np.c_[np.ones(5000), X], lin, rcond=None)[1][0] < 1e-18  # exactly linear in the embedding
    assert np.array_equal(Y, k2.plant(Z, X, cfg)[0])


def test_noise_variance_puts_the_median_residual_share_on_the_target():
    rng = np.random.default_rng(4)
    sst = rng.uniform(50.0, 200.0, 300)
    rss = sst * rng.uniform(0.05, 0.3, 300)
    v = k2.noise_variance(rss, sst, 2048, 153, 0.4774)
    assert np.median((rss + v * (2048 - 153)) / (sst + v * 2047)) == pytest.approx(0.4774, abs=1e-10)
    assert k2.noise_variance(0.6 * sst, sst, 2048, 153, 0.4774) == 0.0  # already above the target
    with pytest.raises(ValueError):
        k2.noise_variance(rss, sst, 200, 153, 0.4774)  # the residual share of pure noise is below the target


def test_noise_at_the_solved_variance_gives_the_target_share_on_real_draws():
    rng = np.random.default_rng(5)
    patterns, _ = orthonormal_patterns(rng, 3, 2)
    n_patch, n_rows, target = 60, 400, 0.45
    fits, labels, charts = [], [], []
    for a in range(n_patch):
        _, _, u = patch(patterns, n=n_rows, seed=100 + a)
        y = (u @ rng.standard_normal(3) + 0.5 * np.einsum("ni,ij,nj->n", u, 3.0 * patterns[0], u) + 0.02 * u[:, 0] ** 3)[:, None]
        fits.append(k2.chart_fit(u, y))
        labels.append(y)
        charts.append(u)
    rss, sst = (np.array([f[k][0] for f in fits]) for k in ("rss", "sst"))
    v = k2.noise_variance(rss, sst, n_rows, 10, target)
    assert v > 0
    realised = []
    for u, y in zip(charts, labels):
        f = k2.chart_fit(u, y + np.sqrt(v) * rng.standard_normal(y.shape))
        realised.append(f["rss"][0] / f["sst"][0])
    assert np.median(realised) == pytest.approx(target, abs=0.03)  # seed-to-seed sd about 0.01


def test_noisy_copies_share_noise_between_a_flip_label_and_its_even_partner():
    rng = np.random.default_rng(6)
    cfg = k2.K2Config(n_draws=2)
    Y = rng.standard_normal((20000, 6))
    variance = np.array([0.5, 0.2, 9.0, 9.0, 0.0, 0.3])  # the flip entries are ignored
    N = k2.add_noise(Y, variance, cfg) - Y
    for j in range(2):
        e, f, lin = (cfg.column(k, j) for k in k2.KINDS)
        assert np.allclose(N[:, e], N[:, f], atol=1e-12)  # same draw, same level
        assert N[:, e].var() == pytest.approx(variance[e], rel=0.05)
        assert N[:, lin].var() == pytest.approx(variance[lin], rel=0.05, abs=1e-20)
    pair, own = N[:, cfg.column("even", 1)], N[:, cfg.column("linear", 1)]
    assert abs(np.corrcoef(pair, own)[0, 1]) < 0.03  # the linear label has its own draw
    assert abs(np.corrcoef(N[:, cfg.column("even", 0)], pair)[0, 1]) < 0.03
    assert np.array_equal(k2.add_noise(Y, variance, cfg), k2.add_noise(Y, variance, cfg))


def test_at_a_fixed_penalty_noise_leaves_the_expected_captured_share_where_it_was():
    X, Z, T, anchors, neigh = _straddling_patch(3, n=1500)
    Y, _ = k2.plant(Z, X, k2.K2Config(n_draws=1))
    y = Y[:, :1]
    rng = np.random.default_rng(7)
    Yfit = np.concatenate([y, y + 0.7 * rng.standard_normal((len(y), 200))], axis=1)
    cfg = k2.K2Config(n_draws=1, local_grid=(0.01, 0.1), light=0, heavy=1, min_side=50)
    Pg = k2.global_oof(X, Yfit, (0.05,), cfg)
    per = k2.k2_at_anchor(X, T, np.ones(len(X), dtype=bool), y, Yfit, Pg, 0, cfg)
    for num in (per["num_local"][0, 0], per["num_local"][0, 1], per["num_global"][0, 0]):
        share = num / per["den"][0, 0]
        assert abs(share[1:].mean() - share[0]) < 4 * share[1:].std() / np.sqrt(200)


def _fabricated(b=12, global_100=(0.07, 0.05, 0.30), star=(0.45, 0.29, 0.97), ols=(0.50, 0.32, 1.0), local=(0.62, 0.62, 0.95),
                heavy=(0.43, 0.43, 0.62), noisy_pick=5, noise_shift=0.0, side_scale=1.0, n_star=1):  # fmt: skip
    """Per-anchor arrays whose pooled shares are the given values per kind (even, flip, linear), equal across anchors
    and draws; the noisy columns select the grid index ``noisy_pick``. ``side_scale`` multiplies the noise-free flip
    labels' share at alpha* on the own side only, so the two scorings differ; ``n_star`` repeats the alpha* probe."""
    cfg = k2.K2Config()
    T, F, L = cfg.n_labels, 2 * cfg.n_labels, len(cfg.local_grid)
    by_kind = lambda v: np.tile(np.repeat(np.asarray(v, float), cfg.n_draws), 2)  # (F,)
    num_global = np.stack([by_kind(global_100)] + [by_kind(star)] * n_star + [by_kind(ols)])
    num_global[:, T:] += noise_shift
    num_local = np.tile(by_kind(local) * 0.5, (L, 1))
    num_local[cfg.light], num_local[cfg.heavy] = by_kind(local), by_kind(heavy)
    r2 = np.zeros((L, F))
    r2[cfg.light, :T], r2[noisy_pick, T:] = 1.0, 1.0
    per = {"den": np.ones((b, 2, T)), "num_global": np.tile(num_global, (b, 2, 1, 1)), "num_local": np.tile(num_local, (b, 2, 1, 1)),
           "r2_local": np.tile(r2, (b, 2, 1, 1)), "r2_flat": np.full((b, 2, F), 0.4), "r2_global": np.full((b, 2, 2 + n_star, F), 0.3),
           "curved": np.full((b, 2, T), 0.4), "not_quadratic": np.full((b, 2, T), 0.1), "n_rows": np.full((b, 2), 2048.0)}  # fmt: skip
    flip = slice(cfg.n_draws, 2 * cfg.n_draws)  # the noise-free flip labels
    per["num_global"][:, 1, 1 : 1 + n_star, flip] *= side_scale  # their share at alpha*, on the own side only
    W = np.random.default_rng(1).integers(0, 3, size=(100, b)).astype(float)
    return per, W, cfg


def _results(marks):
    return {m["id"]: m["result"] for m in marks}


def test_summary_marks_the_pilot_values_held_and_the_falsifier_not_met():
    per, W, cfg = _fabricated()
    row, marks = ks.k2_summary(per, W, (10.0**-0.5,), np.full(cfg.n_labels, 0.2), 0.4774, cfg)
    assert _results(marks) == {"K2-P1": "held", "K2-P2": "held", "K2-P3": "held", "K2-P4": "held", "K2-N1": "held",
                               "K2-N2": "held", "K2-N3": "held", "F2": "not met"}  # fmt: skip
    even = row["shares"]["clean"]["full"]["even"]
    assert even["global_star_0.316"]["mean"] == pytest.approx(0.45) and even["local_light"]["mean"] == pytest.approx(0.62)
    assert row["ratios"]["0.316"]["clean"]["full"]["even"]["value"] == pytest.approx(0.45 / 0.62)
    assert row["ratios"]["0.316"]["clean"]["side"]["flip_minus_even"]["value"] == pytest.approx((0.29 - 0.45) / 0.62)
    assert row["noise"]["selected_alpha"]["noisy"]["side"]["flip"] == [pytest.approx(10.0**-0.5)] * 8
    assert row["noise"]["selected_alpha"]["clean"]["full"]["even"] == [pytest.approx(0.01)] * 8
    assert row["shares"]["noisy"]["full"]["even"]["local_selected"]["mean"] == pytest.approx(0.43)
    assert row["n_anchors"] == 12 and row["n_scored_side"] == 12 and row["probes"][0] == "global_100"


def test_summary_marks_failures_plainly():
    per, W, cfg = _fabricated(star=(0.45, 0.45, 0.85), global_100=(0.30, 0.05, 0.30), noisy_pick=2, noise_shift=0.05)
    _, marks = ks.k2_summary(per, W, (10.0**-0.5,), np.full(cfg.n_labels, 0.2), 0.4774, cfg)
    got = _results(marks)
    assert got["K2-P1"] == "failed"  # the control reads 0.85
    assert got["K2-P2"] == "failed"  # even: 0.30 at alpha = 100 against 0.45
    assert got["K2-P4"] == "failed" and got["F2"] == "met"  # flip reads the same as even
    assert got["K2-N1"] == "failed" and got["K2-N3"] == "failed"


def _marks(**kwargs):
    per, W, cfg = _fabricated(**kwargs)
    row, marks = ks.k2_summary(per, W, (10.0**-0.5,), np.full(cfg.n_labels, 0.2), 0.4774, cfg)
    return row, _results(marks)


def test_flip_statements_read_the_own_side_and_even_statements_the_full_patch():
    # on the own side only, the noise-free flip labels' share at alpha* doubles: 0.58 against the even labels' 0.45
    row, got = _marks(side_scale=2.0)
    assert got["K2-P4"] == "failed" and got["F2"] == "met"  # they read the own side
    assert got["K2-P3"] == "held" and got["K2-P1"] == "held"  # the even and linear statements read the full patch
    assert got["K2-N2"] == "held"  # the noisy labels were not changed
    assert row["ratios"]["0.316"]["clean"]["full"]["flip"]["value"] == pytest.approx(0.29 / 0.62)
    assert row["ratios"]["0.316"]["clean"]["side"]["flip"]["value"] == pytest.approx(0.58 / 0.62)
    # K2-P2 reads the flip labels on the own side too: there 0.05 at alpha = 100 is not below half of 0.087 at alpha*,
    # while on the full patch it is below half of 0.29
    _, got = _marks(side_scale=0.3)
    assert got["K2-P2"] == "failed"


def test_noisy_ratios_read_the_selected_penalty():
    row, got = _marks()
    noisy = row["ratios"]["0.316"]["noisy"]["side"]["even"]
    assert noisy["value"] == pytest.approx(0.45 / 0.43)  # the local share at the selected grid value, not at 0.01
    assert row["ratios"]["0.316"]["clean"]["side"]["even"]["value"] == pytest.approx(0.45 / 0.62)
    # at the selected penalty the local probe reads half as much as elsewhere on the grid
    row, got = _marks(noisy_pick=7)
    assert row["ratios"]["0.316"]["noisy"]["side"]["even"]["value"] == pytest.approx(0.45 / 0.31)
    assert row["noise"]["selected_alpha"]["noisy"]["full"]["linear"] == [pytest.approx(10.0**0.5)] * 8


def test_the_fixed_penalty_statement_is_decided_on_the_shares_not_on_their_ratio():
    # a negative share at alpha* makes the ratio negative, which is below 0.5, while the statement is false
    _, got = _marks(star=(0.45, 0.29, -0.2), global_100=(0.07, 0.05, 0.30))
    assert got["K2-P2"] == "failed"


def test_an_encoder_with_two_alpha_stars_is_marked_at_each():
    per, W, cfg = _fabricated(n_star=2)
    row, marks = ks.k2_summary(per, W, (0.1, 10.0**-0.5), np.full(cfg.n_labels, 0.2), 0.4774, cfg)
    assert row["probes"] == ["global_100", "global_star_0.1", "global_star_0.316", "global_ols", "local_light", "local_heavy", "local_selected"]
    assert set(row["ratios"]) == {"0.1", "0.316"}
    ids = [m["id"] for m in marks]
    for stem in ("K2-P1", "K2-P2", "K2-P3", "K2-P4", "K2-N1", "K2-N2", "F2"):
        assert f"{stem}@0.1" in ids and f"{stem}@0.316" in ids
    assert ids.count("K2-N3") == 1 and len(ids) == 15
    assert row["shares"]["clean"]["full"]["linear"]["global_ols"]["mean"] == pytest.approx(1.0)


def test_penalty_selection_reads_only_the_noisy_label_r2():
    per, W, cfg = _fabricated()
    _, before = ks.share_table(per, cfg)
    rng = np.random.default_rng(2)
    scrambled = dict(per, num_local=rng.standard_normal(per["num_local"].shape), num_global=rng.standard_normal(per["num_global"].shape),
                     den=rng.uniform(1, 2, per["den"].shape))  # fmt: skip
    _, after = ks.share_table(scrambled, cfg)
    assert np.array_equal(before, after)
    tie = dict(per, r2_local=np.ones_like(per["r2_local"]))
    assert np.all(ks.share_table(tie, cfg)[1] == 0)  # the smallest penalty wins a tie


def test_pooled_shares_under_the_bootstrap_reweight_numerators_and_denominators():
    num = np.array([[1.0], [3.0], [np.nan]])
    den = np.array([[2.0], [2.0], [5.0]])
    assert ks.pooled(num, den)[0] == pytest.approx(1.0)  # the NaN anchor is left out of both sums
    W = np.array([[2.0, 0.0, 1.0], [1.0, 1.0, 1.0]])
    assert np.allclose(ks.pooled(num, den, W)[:, 0], [0.5, 1.0])


def test_constants_are_the_pre_registered_ones():
    cfg = k2.K2Config()
    assert (cfg.n_draws, cfg.label_seed, cfg.noise_seed, cfg.fold_seed) == (8, 20261122, 20261123, 20261124)
    assert (cfg.global_fold_seed, cfg.alpha_fixed, cfg.alpha_ols, cfg.min_side, cfg.n_folds) == (20260902, 100.0, 1e-3, 512, 5)
    assert np.allclose(cfg.local_grid, 10.0 ** (-3 + np.arange(11) / 2))
    assert cfg.local_grid[cfg.light] == pytest.approx(0.01) and cfg.local_grid[cfg.heavy] == pytest.approx(10.0**-0.5)
    assert (ks.CONTROL_ABOVE, ks.FIXED_BELOW, ks.EVEN_RATIO, ks.NOISE_MOVES_GLOBAL_BY) == (0.9, 0.5, (0.6, 0.85), 0.03)
    assert ks.PRIMARY == {"even": "full", "flip": "side", "linear": "full"}
