# Geometry controls for the normal-scaling intervention

These controls ask whether the decoder's second fundamental form adds anything to the intervention of Section 5 beyond
the fit of the probe. They are exploratory, not pre-registered, and gate nothing; no claim bar or pre-committed choice
changes. `make_table.py` writes `TABLE.md` from `records/`.

The paper cites two shares from these records, in Section 5 and on its response page. Both are fields of the
`control` rows:

- `variants.shuffle.real_beats`: the share of anchors where the anchor's own bending beats a distant anchor's bending
  of the same size, with the fitted weight kept (`thin_real_beats` is the same share on the thinned anchors).
- `variants.placebo:S_model.help`: the share of anchors where the decoder's quadratic helps when scored against the
  probe's own prediction.

## Why the controls are needed

The intervention scores each anchor's 2,048 neighbours by a shape-flat readout plus `t q`, with
`q = (1/2) <w_S, II^S>(u,u)`: the decoder's in-sphere second-order term contracted with the in-sphere normal part of
the fitted ridge weight (variant `S_model` of `experiments/normal_scaling.py`). The sign and the `t*` pattern follow
from the ridge normal equations for the data-side readout `X w_S`: for any projector `P`,
`t* = 1 + alpha |P w|^2 / |X P w|^2 >= 1` over the fitted rows. The paper's random-direction control cannot separate
geometry from fitting, because a random direction was never fitted.

## Controls

`normal-scaling --controls` (`experiments/normal_scaling_controls.py`) adds one `control` row per label. Every row
keeps the fitted `w_S` and changes one thing. Every control quadratic is rescaled to `S_model`'s centred amplitude
`|q_c|` on the anchor's actual neighbours, so the rows differ only in `<e0, q_c>`.

| row | what changes |
|---|---|
| `S` | reference: the data-side normal readout `X w_S` (the fitted probe at `t = 1`) |
| `S_model` | reference: the paper's row, recomputed (asserted equal to the runner's) |
| `shuffle` | `w_S` contracted with `II^S` of another anchor whose neighbourhood shares no point with this one. The chart coordinates are the decoder's latent coordinates, the same at every anchor |
| `rot_normal` | `II^S` rotated by a Haar rotation `R` of the in-sphere normal space. `<w_S, R II^S> = <R^T w_S, II^S>` and `R^T w_S` is uniform on the sphere of radius `|w_S|` in that space, so this row is equal in law to the paper's `random_qmatched`; it is an independent draw of that control, not a new one |
| `rot_tangent` | `<w_S, II^S>` conjugated by a Haar rotation of the chart in a `g`-orthonormal frame: same normal direction, same principal curvatures, same metric norm, wrong tangent directions. Added because `rot_normal` repeats an existing control |
| `placebo:*` | fixed-weight placebo (no probe refit): the same four quadratics scored against the probe's own prediction `X w` in place of `y`, with the fitted `w` kept as it is. The label then enters only through `w`; `e0 = X w_S` and `t*` measures decoder fidelity to the fitted readout. Its change in local R^2 is in units of the prediction's local variance |
| `oof:S`, `oof:S_model` | out-of-fold weights: five folds on the finite rows (the fold seed of the out-of-fold probe), each neighbour scored with the fit that excluded it (base, `w_S` and intercept from that fit) |

Columns: help rate (`t = 1` beats shape-flat), hurt rate (`t = -1` worse than shape-flat), median change in local R^2
at `t = +1` and `-1`, median `t*`, and the one-sided sign tests on a maximal set of anchors with pairwise
neighbourhood overlap at most 5% of `k` (min-degree greedy, the paper's rule). For rows scored against `y`, also the
share of thinned anchors where `S_model`'s gain exceeds the row's, with a two-sided sign test.

## Readings, fixed before the run

The readings below were written before any control was computed on the galaxy data. On the unsquashed development
branch they are in commit `72041ad` (2026-11-09 18:04 -0500) and the ten records in commit `7a6348d` (19:07 the same
day); the squash merge `fa1fded` (https://github.com/alutterb/CurvyProbes/pull/32) keeps the content but not that
order.

1. **Anchor-specific geometry.** The decoder geometry is anchor-specific if `S_model`'s gain exceeds `shuffle`'s at a
   majority of the thinned anchors with two-sided paired sign test `p < 0.05`, in at least three of the five encoders,
   per label and probe. The same rule for `rot_tangent` says the tangent orientation of the bending matters.
2. **Target or probe.** The gain is decoder-probe consistency, not a property of the target, if
   `placebo:S_model`'s help rate is within 0.05 of `S_model`'s. `placebo:S_model` against `placebo:shuffle` is the
   label-free version of reading 1.
3. **In-sample fit.** The in-sample probe is not the driver if `oof:S_model`'s help rate is within 0.05 of `S_model`'s.

A null on reading 1 would have two explanations the control cannot separate: the decoder quadratic is generic, or the
manifold's bending is homogeneous in latent coordinates. `rot_tangent` separates them in part, since it fails under
either only if the form is isotropic.

## Results

Ten runs on a remote CPU server at commit `72041ad`: the five paper encoders at d = 16, the alpha = 100 and the alpha*
probe, four labels each, 512 anchors, 19 to 21 thinned anchors per run.

With the fitted weight held fixed, the anchor's own form helps more often than another anchor's form or a rotated
one. Taking the label out lowers the help rate by at most 0.002, so the label enters only through the fitted weight.

- **The anchor's own form does better than another anchor's.** With the fitted `w_S` fixed, the anchor's `II^S` gains
  +0.013 to +0.030 in median local R^2 at alpha = 100 and +0.022 to +0.057 at alpha*. Another anchor's `II^S` at the
  same amplitude gains -0.000 to +0.011 and -0.012 to +0.010. The real form beats the shuffled one at 75 to 100% of
  the thinned anchors in all 40 cells (two-sided paired sign test, p at most 0.041).
- **The tangent directions carry it.** The same form with its tangent frame rotated (same principal curvatures, same
  metric norm) helps at 17 to 34% of anchors at alpha = 100 and 3 to 9% at alpha*, about as often as a random normal
  direction (21 to 35% and 4 to 13%).
- **The label is not needed.** In the fixed-weight placebo, with `y` replaced by the probe's own prediction, the
  decoder quadratic helps at 96 to 100% of anchors at both probes. Its help rate is higher than with the real label in
  almost every cell and is never more than 0.002 lower. The label-free cross term `<X w_S, q>` is 0.35 to 0.73 of the
  real `<e0, q>` at alpha = 100 and 0.87 to 1.01 at alpha*.
- **The in-sample fit is not the driver.** With out-of-fold weights the help rate moves by at most 0.008 and the
  median gain by at most 0.002.

So the intervention measures decoder-probe consistency: how well the decoder's second fundamental form at an anchor
reproduces the fitted probe's in-sphere normal readout over that anchor's neighbours. The median cosine on the
neighbours between `X w_S` and the decoder quadratic is 0.45 to 0.59 at alpha = 100 and 0.35 to 0.45 at alpha*.
Another anchor's form reaches 0.14 to 0.33 and 0.10 to 0.24, and a rotated one stays within 0.03 of zero. The 79 to
99% help rate is that consistency plus least squares. The objection that the intervention cannot separate geometry
from fit therefore holds for the label, which enters only through the fitted weight. It does not hold for the
geometry, since the anchor's own form beats both a distant anchor's and a rotated one.

`TABLE.md` gives, per probe, the ranges of every row over the 20 encoder-label cells, the readings per label, the
cross terms relative to the real row with the decoder fidelity, and every cell. The placebo rows' changes in R^2 are in
units of the prediction's local variance, so they are not comparable in size with the other rows; their help rates
and `t*` are.

### The readings

1. **Anchor-specific geometry** holds in 20 of 20 cells at both probes, against the shuffle and against both
   rotations.
2. **Target or probe.** By the rule as written (placebo help within 0.05 of `S_model`'s), 13 of 20 cells meet it at
   alpha = 100 and 19 of 20 at alpha*. Every cell that misses it does so because the placebo helps more often than the
   real label (by up to 0.21, smooth fraction at alpha = 100). That points the same way: taking the label out never
   lowers the help rate by more than 0.002. The label-free version of reading 1 holds too: the placebo's help rate
   drops by 0.31 to 0.71 at alpha = 100 and 0.30 to 0.71 at alpha* when the form is shuffled.
3. **In-sample fit** is not the driver in 20 of 20 cells at both probes. The in-sample gain exceeds the out-of-fold gain
   at a majority of thinned anchors with p < 0.05 in 14 of 20 cells at alpha = 100 and 3 of 20 at alpha*, a difference
   of at most 0.002 in median R^2.

### What the rows do not show

- A foreign form still helps somewhat. The shuffled form keeps 0.25 to 0.53 of the real cross term at both probes and
  helps at more than half the anchors in 18 of 20 cells at alpha = 100 and 6 of 20 at alpha*; its own thinned sign
  test clears p < 0.05 in 3 and 0 cells. Part of the bending the probe reads is shared across anchors in latent
  coordinates.
- At alpha = 100 the label-free term is about half the cross term and at alpha* nearly all of it. The remainder at
  alpha = 100 is consistent with the ridge stationarity term (a regularised fit leaves a residual correlated with its
  own readout), since it vanishes at the tuned probe. That is an inference from the two probes, not a separate
  measurement, because the fixed-weight placebo has `t* = 1` on the data side by construction. A refit variant
  (`Ridge(alpha).fit(X, X w)`, then the same rows) was not run.
- `rot_normal` is the paper's `random_qmatched` control drawn again: 21 to 35% help against the paper's 22 to 36% at
  alpha = 100, 4 to 13% against 5 to 12% at alpha*.
- One shuffle partner per anchor, drawn once (`prepare`, seed 20260915) and shared by the four labels and both
  probes; one rotation per anchor and label. An encoder's eight cells therefore share partners, thinned anchors and
  `II^S`, and the 40 agreeing cells are closer to five encoder-level results than to 40 independent ones. The thinned
  sets have 19 to 21 anchors, so each sign test alone is weak.
- The first label's (`mag_r`) rotation draws and the shuffle-partner picks come from the same bit stream
  (`default_rng([seed, 1, 0])` equals `default_rng([seed, 1])`, because numpy's `SeedSequence` zero-pads). The shared
  bits feed different quantities: the partner identity against a Gaussian direction and a Haar matrix. The other three
  labels use distinct streams. No row is recomputed.
- The decoder quadratic carries a median 0.24 (alpha = 100) and 0.18 (alpha*) of the data-side normal readout's local
  gain, computed from the committed records. These controls do not change that.
- The fidelity is to the fitted readout on the data, at a decoder whose image sits a median cosine 0.982 to 0.993
  from the data row. It is not a check that `II^S` is the curvature of a manifold the data lie on.

## Reproducing

    python -m curvyprobes normal-scaling --mode physics --d 16 --controls --threads <T> \
      --geometry-npz <stored d = 16 geometry> --parquet-path <embeddings parquet> --embedding-column <enc>_galaxies \
      --label-table <labels parquet> [--alpha-table curvature-experiment/results/alpha-star/records/12_alpha_select_<enc>.jsonl] \
      --record-path <out>.jsonl --arrays-out <out>.npz
    python curvature-experiment/results/geom-control/make_table.py

`inputs.SHA256SUMS` holds the sha256 of the 11 inputs (labels, five geometries, five embedding parquets). Without
`--controls` the runner's outputs are unchanged. With it, the rows and arrays the runner already wrote are recomputed
alongside: against the committed records they are bit-identical for ViT-B at alpha = 100 (same 16 threads) and agree
to 3e-14 (alpha = 100) and 6e-10 (alpha*) for the runs made at another thread count.

Record layout: one `control` row per label (`variants[row]` with `help`, `hurt`, `dR2_pos_p50`, `dR2_neg_p50`,
`t_star_p50`, `thin_*`, and `real_beats`, `thin_real_beats`, `thin_p_real_beats` where the row shares `S_model`'s
target) and per-anchor arrays `<label>:ctl:<row>:{eq,qq,sst}`, with `SSE(t) = |e0|^2 - 2 t eq + t^2 qq`.

## Compute

| run | threads | wall | CPU (user + sys) |
|---|---|---|---|
| ViT-B alpha = 100 (first, alone, cold caches) | 16 | 23.8 min | 0.69 h |
| ViT-B alpha* | 16 | 3.7 min | 0.59 h |
| DINOv3, CLIP-B (stream A, both probes) | 8 | 17.4 min | 1.17 h |
| ConvNeXt-B, ViT-L (stream B, both probes) | 8 | 23.6 min | 1.51 h |
| total | | 52 min elapsed | 3.96 h |

CPU time is the shell's `time` of each run. The controls themselves take 11 to 14 s per label; the rest is the
runner's existing work (the neighbour panel and the local quadratics). No GPU, no decoder refit.
