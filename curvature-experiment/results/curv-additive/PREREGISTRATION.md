# cp-curv-additive: pre-registration

Written 2026-11-11, before any run that reads a label. Nothing below was changed after the first labelled run; later
changes go in a dated "Deviations" list in the report.

## Question

Keep the whole fitted probe. Add the decoder's curvature term on top:

    readout(x) = b + x.w + gamma * q(x),    q(x) = 1/2 <w_S, II^S>(u, u)

Here u are the chart coordinates of x at an anchor, II^S is the decoder's in-sphere second fundamental form at that
anchor, and w_S is the probe weight's in-sphere normal part there. Does held-out error fall for some gamma > 0?

## What is held out

Per label, the finite rows are cut into the five folds of the published out-of-fold probe
(`KFold(5, shuffle=True, random_state=20260902)`). For each fold f everything is fitted on the other four folds and
scored on fold f:

1. The ridge weight w_f and intercept b_f. At alpha = 100 every fold uses 100. At alpha* fold f uses the alpha that
   the committed `12_alpha_select_<enc>.jsonl` chose for it on its own training rows (`fold_alphas`).
2. The feature. At anchor a, q_f(x) = 1/2 <w_{f,S}, II^S_a>(u_a(x), u_a(x)) for every row of the anchor's patch (its
   2,048 nearest neighbours). It uses w_f and the label-free stored geometry, nothing else.
3. The coefficient. On the patch rows outside fold f, least squares of the residual e = y - x.w_f - b_f on [1, q_f]
   gives an intercept and gamma for that anchor. The baseline fits the intercept alone on the same rows.
4. The score. Squared error on the patch rows inside fold f, with and without gamma q_f. Summed over the five folds
   and divided by the patch's total sum of squares of y, the difference is the anchor's held-out gain in local R^2.

Shared gamma: one gamma per label and fold for all anchors, gamma_f = sum_a (<e, q>_a / SST_a) / sum_a (<q, q>_a / SST_a)
over training rows (cross products centred per anchor, SST_a the training rows' sum of squares of y), each anchor
keeping its own intercept. Scored the same way.

Sensitivity (reported, not primary): the same fits with every row's residual and feature taken from the fold that
excluded that row ("all-out-of-fold"), instead of w_f on its own training rows.

## Features

Primary: `curv`, the q above.

Variant: `curv_full` = 1/2 <w_N, II>(u, u), which adds the sphere term.

Controls. Each is one function per anchor, built without labels, rescaled to `curv`'s centred amplitude on the patch.
- (a) `rand_normal`: w_S replaced by a random in-sphere normal direction of the same length.
- (b) `rot_tangent`: the form <w_S, II^S> conjugated by a random rotation of the chart, so the same eigenvalues in the
  wrong tangent directions (a random symmetric pattern of matched spectrum). Also `shuffle`: w_S contracted with the
  II^S of an anchor whose patch shares no row with this one.
- (c) `generic`: 1/2 u^T G u with G a random symmetric (GOE) matrix in a g-orthonormal frame. Also `iso` = 1/2 |u|_g^2.
- (d) A synthetic label with no nonlinear part: y = X beta + noise, beta isotropic, noise set for a population R^2
  of 0.70, two seeds. It goes through the whole pipeline at alpha = 100 and at its own alpha* (the committed rule,
  `nested_select`). Any gain it shows comes from the penalty, since there is nothing a linear readout cannot reach.
- (e) `lin_S`: the data-side normal readout x.w_S, a linear function of x, as a one-parameter add-on. If rescaling it
  does as well as `curv`, the curvature term is standing in for shrunk linear weight.

No one-epoch decoder geometry is stored, and I do not refit one.

Theory variant. Write <w_S, II^S> = sum_k kappa_k V_k over the 136 singular patterns, kappa_k = sigma_k (n_k . w_S).
The feature with the filter undone is 1/2 sum_k (kappa_k / c_k) V_k(u, u).
- `undo_lit`: c_k = sigma_k^2 / (sigma_k^2 + 2 lambda / s^4) as the report states it, lambda = alpha / (training rows),
  s^2 the mean variance of an orthonormal chart coordinate over the patch.
- `undo_glob`: c_k = n_k^T F n_k with F = (X^T X + alpha)^-1 X^T X on the fold's centred training rows, the embedding's
  own ridge filter averaged along the bending direction.
Each is scored alone and as a second feature beside `curv`.

Ceilings, fitted to the same residual on the same training rows and scored on the same test rows:
- `loc_lin`: intercept plus the 16 chart coordinates (17 coefficients).
- `loc_quad`: the full chart quadratic (153 coefficients), the label's own chart quadratic for what the probe left.
  Reported two ways: the realised held-out gain, and the cross-fitted explained variance (mean of test residual times
  train-fitted prediction), which does not pay for estimating 153 coefficients.
- The floor run's flexible readout: the local floor G^_a in `results/floor/floor_<label>_arrays.npz` (ViT-B).

## Metrics

Per label and feature: mean and median over anchors of the held-out gain in local R^2; share of anchors with a
positive gain; 2.5 to 97.5 percentile intervals from 2,000 draws of the 32-block bootstrap over anchors
(`overlap_blocks`, `block_weights`), with the shared gamma refitted in every draw; paired intervals for `curv` minus
each control. Share of the affine floor recovered: sum over anchors of the drop in local mean squared error, divided
by the sum over anchors of G^_a (mean of the floor run's two sides). Also the pooled relative drop in held-out local
error, to set beside the floor's 12 to 18%.

## Predictions

From the committed geometry-control arrays I computed the in-sample version of this test before writing the runner
(`predict_from_records.py`: <e, q> = `S_model:eq` - `placebo:S_model:eq`, all-rows weights, gamma fitted and scored on
the same rows, so an upper bound). On ViT-B:

| | in-sample gamma, median over anchors | anchors with gamma > 0 | in-sample gain, mean | shuffled II, mean | rotated chart, mean |
|---|---|---|---|---|---|
| alpha = 100 | +0.62 to +1.63 | 0.72 to 0.97 | 0.013 to 0.020 | 0.006 to 0.007 | 0.003 |
| alpha* | +0.05 to +0.15 | 0.59 to 0.74 | 0.0010 to 0.0031 | 0.0007 to 0.0022 | 0.0006 to 0.0008 |

So:

- P1 (alpha*, the headline). Mean held-out gain of `curv` with a per-anchor gamma between -0.0005 and +0.002 in local
  R^2 on every ViT-B label. Shared gamma between 0 and +0.2 with a gain under +0.001. Share of the affine floor
  recovered under 5%, most likely under 2%.
- P2 (alpha*, controls). `curv` beats `rand_normal`, `rot_tangent` and `generic` by less than 0.002. I expect every
  one-parameter quadratic, real or control, within 0.001 of zero.
- P3 (alpha = 100). `curv` gains +0.004 to +0.02 with its interval above zero on at least three of four labels, shared
  gamma between +0.5 and +2, and it beats the three random controls. It recovers under 15% of the local R^2 the tuned
  probe gains over alpha = 100.
- P4 (the linear synthetic label). At alpha = 100 `curv` gains on it too, the same order as P3. At its own alpha* the
  mean gain is within 0.0005 of zero and the shared gamma within 0.1 of zero.
- P5 (filter undone). `undo_lit` is dominated by the weak patterns (1 / c_k grows like 1 / sigma_k^2) and does no better
  than `curv` at either penalty. `undo_glob` adds to `curv` at alpha = 100 and is collinear with it at alpha*.
- P6 (ceilings). At alpha* the 153-coefficient chart quadratic has a realised held-out gain at or below zero (the cost
  of its coefficients is about 0.04 of local R^2) and a cross-fitted explained variance between 0.01 and 0.05.

## Bars

The claim "the manifold's curvature carries label information the tuned linear probe cannot reach" needs all three,
on ViT-B at alpha*:

1. Shared gamma: the interval of `curv`'s mean gain lies above zero on at least three of the four labels, with
   gamma > 0 in every fold.
2. Per-anchor gamma: `curv` minus each of `rand_normal`, `rot_tangent`, `generic` has its paired interval above zero
   on at least three of the four labels.
3. The linear synthetic label at its own alpha* does not show it: its shared-gamma interval includes zero, or its
   mean gain is under half the median of the four real labels' gains.

Size, by the share of the local affine floor recovered on at least three of four labels: material at 10% or more,
small from 2% to 10%, negligible below 2%.

If bar 1 fails the result is a null and the report says so. The alpha = 100 column cannot carry the claim, because
the tuned probe is linear and already better; it is reported as the part of the tuning gain the curvature term
stands in for. The other four encoders run only if ViT-B runs cleanly; "replicates" means the same verdict in at
least four of five.

## Check that the test can return a positive

Before the pod run, the scoring code is run on a quadratic graph with a known answer: chart u ~ N(0, s^2 I_4),
bending coordinates 1/2 sigma_k V_k(u, u) plus off-sheet noise of variance tau^2, label with curvature h_k in the
sheet's patterns. Least squares under-bends pattern k by c_k = var_k / (var_k + tau^2 + alpha / n), so the best
added gamma is sum c_k (1 - c_k) h_k^2 / sum c_k^2 h_k^2 and the two-feature fit [curv, filter undone] recovers the
whole on-sheet remainder (s^4 / 2) sum (1 - c_k)^2 h_k^2. The code must return these within sampling error, and a
label with h = 0 must return zero.

## Addendum, 2026-11-11, still before any run that reads a label

One control added and one bar tightened, after a 32-anchor dry run on a synthetic label (no real label involved).

- (d') The linear-null twin of each real label: the label's own ridge fit at alpha* on all rows, plus its residuals
  in a random order (`null_<label>`). It has the real label's fitted signal spectrum and residual distribution and no
  nonlinear part. It goes through the whole pipeline, with its own alpha* from `nested_select`. The isotropic synthetic
  label (d) cannot rule out one thing: a real label puts its linear signal unevenly over the spectrum, so a single
  penalty over-shrinks some directions even at alpha*, and the curvature term could gain from that alone. The twin has
  that unevenness.
- Bar 3 becomes: on at least three of the four labels, the real label's shared-gamma gain minus its twin's has its
  paired block-bootstrap interval above zero. The isotropic label stays as a second check with the old wording.

Prediction P4': the twins behave like the real labels at alpha = 100 (gain within a factor of two) and show a
shared-gamma gain within 0.0003 of zero at their alpha*.

Storage: the Gram stacks are written as float32 (the pod's volume is 98% full). The test statistic is unchanged.
