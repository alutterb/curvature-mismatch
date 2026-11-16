# Pre-registration: real labels by band of decoder bending (stage R1), ViT-B

**Date:** 2026-11-12. **Status:** committed before this task has read any real label. No number computed from a real
label by this statistic exists yet. The commit that first holds this file precedes every commit that holds a record;
`README.md` will name both hashes, and the run writes this file's sha256 into its record.

**What this fixes:** the statistic, the gate and its tolerances, the twins, the seeds, the anchors, the bootstrap, the
predictions, the falsifiers, and how a label is read against its twin. A change after any real label is read is a
dated clarification at the end of this file that says why. The text above it stays.

## 1. The question

Stage K wrote labels with known curvature on the real ViT-B embeddings and asked how much of that curvature a linear
probe reads. This stage asks the same of the paper's four real labels: for each label, how much of its curvature
does the paper's probe read, and does the answer depend on how strongly the decoder's surface bends in the pattern
the curvature lies in?

A real label's curvature is not known in advance, so the answer needs a reference. The reference is the label's
linear twin: a label that is linear in the embedding by construction, with the real label's noise level. A linear
function on a bent surface is curved in the surface's own coordinates. So the twin says what the probe reads when
all of a label's curvature is of that kind. What a real label reads below its twin is curvature of the label's own
that the probe does not have.

## 2. Terms

- **Anchor, patch.** ViT-B has 512 held-out anchor galaxies, the committed draw
  (`results/reliability/anchor_labels.npz`). A patch is an anchor's 2,048 nearest neighbours in the embedding.
- **Chart coordinates u.** The 16 coordinates u = Qᵀ(x − x_anchor) of a neighbour x, with Q an orthonormal frame of
  the decoder's tangent plane at the anchor.
- **Bending pattern, strength, band.** At an anchor the decoder's in-sphere second fundamental form lists 136
  patterns V_1, …, V_136 with strengths σ_1 ≥ … ≥ σ_136. The patterns are an orthonormal basis of the symmetric
  16 × 16 matrices; unit weight along the k-th normal direction bends a probe by σ_k V_k. A band is a range of
  ranks k. The **strong band** is the 16 strongest patterns and the **weak band** the 36 weakest, as in stage K.
- **Chart quadratic, Hessian.** On a set of rows of a patch, the least-squares fit of a function by a constant, a
  linear term and a quadratic term ½uᵀBu in u (153 coefficients). B is the fitted Hessian.
- **Probe, penalty.** Ridge regression on the 768 embedding coordinates with a fitted intercept, fitted on all rows
  where the label is finite. The penalty α is added to the Gram matrix of the centred training rows. The paper uses
  α = 100 (the **fixed penalty**) and a tuned α\* (the **tuned penalty**), which is 0.316 on ViT-B with one fold
  penalty per outer fold (`curvature-experiment/results/alpha-star/records/12_alpha_select_vit_base.jsonl`).
- **Out of fold.** The rows are split into the paper's five folds; each row is predicted by the fit that left its
  fold out.
- **Half-patch components.** A patch is split into two random halves, A and B. On each half we fit the chart
  quadratic of the label and of the probe's out-of-fold prediction, on the same rows, and write each fitted Hessian
  in the basis of the patterns. h_A, h_B are the label's components and κ_A, κ_B the probe's.
- **Capture.** For a band, Σ (κ_A h_B + κ_B h_A)/2 ÷ Σ h_A h_B, both sums over the anchors and the band's patterns.
  It is the regression coefficient of the probe's curvature on the label's. The two halves' fitting errors are
  independent, so the label's fitting noise does not inflate the denominator. A label the probe reproduces reads 1.
- **Alignment, size.** With N = Σ (κ_A h_B + κ_B h_A)/2, HH = Σ h_A h_B and KK = Σ κ_A κ_B, the capture N/HH equals
  alignment ÷ size, where alignment = N²/(HH · KK) and size = N/KK. The alignment is the share of the label's
  curvature energy that is of the probe's kind. The size says how much larger the label's curvature is than the
  probe's along the probe's own pattern.
- **Linear part, twin.** The linear part s of a label is its ridge fit at α\* on all its finite rows. A twin is
  s + σε, with ε independent standard normal noise and σ set so that the twin's out-of-fold R² at the tuned penalty
  equals the label's.
- **Interval.** The 2.5 to 97.5 percentile range of a 32-block bootstrap over anchors, 2,000 resamples, the blocks
  and the seed of stage K (`planted_labels.boot_weights`, seed 20261125).

## 3. What was seen before this file

- The scale review (an internal report, 2026-11-11), whose section 8 defines this
  stage, and stage K's records and README (PR 39).
- Committed records: the alpha-select record (α\* and each label's out-of-fold R²: 0.665, 0.667, 0.675, 0.640), and
  an earlier estimate from committed medians that the probe's prediction removes 0.67 to 0.77 of the label's local
  quadratic part at α\* on ViT-B and 0.28 to 0.43 at α = 100 (`data/cp-vv-capture-ceiling/report.md`). That estimate
  is in the patch's function metric and comes from medians of per-anchor quantities. It is the basis of our forecast
  O1 below.
- A label-free pilot of this session on 128 anchors, and a label-free run of the gate on all 512 anchors, both with
  scratch code on the workstation. The second gave, for linear functions of the embedding along 8 principal and 8
  random directions, five half-splits, four noise draws per direction:

  | probe | noise-free, all patterns | noisy, all patterns | noisy, strong band | noisy, weak band | noisy, strong − weak |
  |---|---|---|---|---|---|
  | near least squares, α = 0.001 | 1.000 | 1.011 [1.003, 1.020] | 1.007 [0.997, 1.016] | 1.015 [0.996, 1.031] | −0.008 [−0.026, 0.010] |
  | tuned, α = 0.316 | 0.979 | 0.988 [0.980, 0.998] | 0.991 [0.982, 0.999] | 0.982 [0.965, 0.998] | 0.009 [−0.009, 0.026] |
  | fixed, α = 100 | 0.294 | 0.294 [0.286, 0.303] | 0.357 [0.345, 0.369] | 0.250 [0.238, 0.264] | 0.107 [0.093, 0.121] |

  The gate's constants in section 6 were written into the plan (an internal planning note,
  KTD4) after the 128-anchor pilot and before this 512-anchor run.
- In the 128-anchor pilot, a planted label with curvature of its own (a random linear function plus 0.3 of one of
  stage K's even labels, plus noise) read 0.797 over all patterns without noise and 0.797 to 0.806 with it, 0.89 in
  the strong band and 0.67 in the weak band. So the statistic recovers a known answer below 1 at the real noise level.
- Unit tests on synthetic sheets. The repository code and the scratch code agree at the same 8 anchors to 1e-7 for
  the noise-free sums.
- No real label. The label table is on the pod and has not been opened in this task.

## 4. Inputs and checks

- **Encoder.** ViT-B (`vit_base`), 86,471 unit-norm rows of dimension 768, the pinned parquet on the pod
  (`physics/vit_base_test.parquet`, column `vit_base_galaxies`), read by the readers of the earlier runs.
- **Geometry.** The stored seed-0, d = 16 geometry at the anchors
  (`sweep-out/geometry/vit_base/09_probe_facing_geometry_d16_seed0.npz`, the file Test 1 read). The in-sphere
  singular values it gives are compared with the committed
  `curvature-experiment/results/ii-rank/ii_rank_vit_base_d16_spectra.npz`; the run goes on only if the relative
  difference has median at most 1e-3 and 95th percentile at most 1e-2 (stage K's check).
- **Anchors.** The draw must equal the committed anchors, or the run stops.
- **Labels.** `mag_r`, `photo_z`, `smooth_fraction`, `stellar_mass` from the label table
  (sha256 `60f2f82e…d9dabfd9`), joined to the rows as in every paper run. `photo_z` and `stellar_mass` have missing
  rows; a label is fitted and scored on its finite rows only.
- **The probe is the paper's.** For each label the run compares its out-of-fold predictions with the paper's own code
  path (`oof_ridge_predictions` at α = 100, `oof_fold_alphas` at the tuned fold penalties) and stops if they differ
  by more than 1e-6 of the label's standard deviation. It also stops if the label's out-of-fold R² at the tuned
  penalty differs from the committed value by more than 1e-4. These two checks say that the rows, the folds and the
  labels are the paper's.
- **Compute.** Pod CPU, 8 threads. Records hold pooled statistics and per-anchor sums only.

## 5. The statistic

At each anchor:

1. Take the patch, its chart coordinates and the 136 patterns.
2. Split the 2,048 neighbours into two halves of 1,024, five times, from
   `numpy.random.default_rng([20261201, a, s])` with a the anchor's position in the draw and s the split: a
   permutation, first half A, second half B. No label enters, so every label and twin has the same halves.
3. On each half, fit the chart quadratic of each target and of each probe prediction, on the half's rows where the
   label is finite. An anchor enters for a label when at least 1,024 of its neighbours are finite; the number that
   do not enter is reported.
4. Per pattern, average over the five splits: N = (κ_A h_B + κ_B h_A)/2, HH = h_A h_B, KK = κ_A κ_B.

The sums are kept per anchor for eleven **views**: stage K's eight bands (ranks 1, 2–4, 5–8, 9–16, 17–32, 33–64,
65–100, 101–136), the strong band, the weak band, and all 136 patterns. The capture of a view is ΣN ÷ ΣHH over
anchors. Statements below use three views: all patterns, the strong band and the weak band. The eight bands are
reported in the table and carry no statement.

Ridge and least squares are linear in the label. So the run fits the columns y, s and the noise columns once, and
forms a twin's components as those of s plus σ times those of its noise column.

## 6. The gate

The gate runs before the label table is opened, in the same command. If it fails the run writes the gate's row,
stops, and reads no real label.

**Targets.** Linear functions t = v · x of the embedding, standardised, along 16 directions v: the principal
directions of the centred embeddings at ranks 1, 2, 4, 8, 16, 32, 64, 128, and 8 random unit directions from
`numpy.random.default_rng(20261202)`. Each has four noisy copies t + σε, with ε from
`numpy.random.default_rng([20261203, j, r])` for direction j and draw r, and σ set so that the copy's out-of-fold R²
at the tuned penalty equals the median of the four labels' committed values (0.6656; the label-free run of
section 3 used 0.6655).

**Probe.** The paper's out-of-fold ridge on its five folds, near least squares (α = 0.001). A probe that can be exact
reproduces a linear function, so the true capture is 1.

**The gate passes when, pooled over the 16 directions:**

- the noise-free capture is within 0.01 of 1 in every view. This is true by construction if the rows, halves, folds
  and patterns are paired correctly;
- the noisy capture is within 0.05 of 1 over all patterns, and within 0.10 of 1 in the strong band and in the weak
  band. This is the part that can fail: the cross-fit has to take the noise out of the numerator and the
  denominator.

**Why a tolerance and not "the interval includes 1".** The probe's out-of-fold prediction for a row is fitted on four
fifths of the row's neighbours. So it holds a small part of their noise, which the other half's label fit also
holds. The label-free run above reads 1.011 with an interval of [1.003, 1.020]: a bias of about one part in a
hundred, resolved from zero. The tolerances are a sixth and a third of the difference we expect to read between a
label and its twin (about 0.3, section 9). Each twin carries the same leak as its label.

The same targets are also read at α = 100 and at α\*, and recorded. They are label-free twins of no particular label.

## 7. The twins

For each real label y, on its finite rows:

- **Linear part.** s = Xβ + b, the ridge fit of y at its committed α\* on all finite rows (`ridge.global_probe`).
- **Noise.** Eight draws ε_j from `numpy.random.default_rng([20261204, i, j])`, i the label's position in the list of
  section 4 and j the draw. σ_j is the level at which the out-of-fold R² of s + σ_j ε_j at the tuned penalty equals
  the label's own out-of-fold R² at the tuned penalty, as this run computes it.
- **Probe.** As for the label: out of fold on the same folds, at α = 100 and at the label's tuned fold penalties.
  The penalties are not selected again on a twin.
- **Statistic.** A twin's capture pools numerators and denominators over its eight draws. The eight per-draw captures
  are recorded, and so is the capture of the noise-free linear part s.

What a twin is not: its noise is Gaussian, equal across rows and independent of x. A real label's residual is none
of these. The twin matches the amount of what the probe leaves unexplained and nothing about its structure.

## 8. Reading a label against its twin

We read the difference **D = capture(label) − capture(twin)** per view, with an interval from resampling the same
blocks for both, and the **contrast T = D(strong band) − D(weak band)**.

The review's section 8 says that real labels above their twins in the well-read bands would show that bending helps
a linear probe read a real label's nonlinear structure, and that equal to their twins would show that the probe
reads only the curvature of its own linear fit. Before reading any label we note what the ratio can and cannot do.

Write the label's curvature as that of its linear part plus a remainder, the label's own curvature. At the tuned
penalty the probe is close to the linear part. If the remainder is not correlated with the probe's curvature, the
numerator N is the same for the label and its twin, and the label's denominator HH is larger by the remainder's
energy. So:

- **D = 0** means no remainder is detected: at this patch size and noise level the label's curvature is what a linear
  function of the embedding has on this surface.
- **D < 0 with alignment below the twin's** means the label has curvature of its own that the probe does not have.
  The shortfall 1 − alignment is its share of the label's curvature energy.
- **D > 0** cannot come from unread curvature. It needs a size below 1: the probe bends more than the label along
  the probe's own pattern. We will report it as that.

The question of the owner's hypothesis is then where the shortfall sits. **T > 0** means the probe reads less of the
label's curvature in the weakly bent patterns than in the strongly bent ones, beyond what its twin does. **T = 0**
with D < 0 means the unread share is the same where the surface bends strongly and where it bends weakly.

## 9. Predictions and falsifiers

Each is marked by code from the full run on all 512 anchors, once per label. "Fixed" is α = 100, "tuned" is α\*.

From the review (its section 8 and items 3 and 4 of its section 4.6):

| id | statement | basis |
|---|---|---|
| P1 | the twin's capture in the strong band minus the weak band, at the fixed penalty, has an interval above zero | label-free targets: 0.107 [0.093, 0.121] |
| F3 | falsifier, the negation of P1: that interval includes zero or lies below it | the review's item 3 |
| P2 | the twin's capture at the tuned penalty is in [0.90, 1.10] over all patterns, and its strong and weak bands differ by at most 0.10 | label-free targets: 0.988, and 0.009 |
| F4 | falsifier: at the tuned penalty the interval of D includes zero over all patterns, in the strong band and in the weak band | the review's item 4 |

The review forecasts, with low confidence, that F4 will be met: "capture close to the twins' in every band".

Ours, each with low confidence:

| id | statement | basis |
|---|---|---|
| O1 | at the tuned penalty the interval of D over all patterns lies below zero | the earlier estimate of 0.67 to 0.77 for the labels against 0.98 for a linear target |
| O2 | at the tuned penalty the interval of T lies above zero | the review's section 5.2: the labels' Hessian energy in the 16 strongest patterns is 0.33 to 0.38 where a linear readout's, from the decoder's spectra, is 0.66; the planted label of section 3 read 0.89 and 0.67 |

O1 and F4 cannot both hold for a label. If O1 holds we expect the label's capture over all patterns at the tuned
penalty between 0.5 and 0.9; this range is a forecast and carries no mark.

Recorded without a statement: the eight bands; the alignment and the size of every capture; the labels and their
twins at the fixed penalty; the per-draw twin captures; the capture of each noise-free linear part; the noise
levels; the number of anchors that entered.

## 10. What each outcome would mean

The owner's hypothesis is that the bending of the embedding surface limits what a linear probe reads of a label's
curvature.

- **P1 holds, F3 not met.** At the paper's fixed penalty a linear label's curvature is read better in the strongly
  bent patterns. The penalty prices the weakly bent patterns out, on real embeddings, with no label curvature in
  play.
- **F3 met.** The price list fails on real embeddings even for a linear label.
- **P2 holds.** At the tuned penalty a linear label's curvature is read whole in every band. The penalty is then not
  what limits a tuned probe.
- **F4 met.** The label's curvature at this scale is that of its own linear fit. The probe reads it, and there is
  nothing more to read that a chart quadratic on 2,048 neighbours can see. The synthetic result stands; the galaxies
  sit where one shared weight is the limit (stage K's K2), and R1 shows no label curvature beyond the linear fit's.
- **O1 and O2 hold.** The label has curvature the probe does not have, and more of it goes unread where the surface
  bends weakly. This is the hypothesis in its direct form, with one alternative left open: a label's own curvature
  spread evenly over the patterns gives the same sign, because a linear function's curvature concentrates in the
  strong patterns. The energies per band in the table say which.
- **O1 holds, O2 fails.** The label has curvature the probe does not have, the same share in strong and weak bands.
  Then bending strength does not order what a tuned probe reads of a real label. What limits it is something the
  bands do not see: one weight for all neighbourhoods, or curvature that no linear function of the embedding has.
- **D > 0.** The probe bends more than the label along its own pattern. This would be new and would be reported as
  measured.

A failed prediction is reported as failed. No constant is changed after a label is read.

## 11. What this run cannot show

- More than one encoder, one decoder seed, one patch size and one chart dimension.
- Curvature that a quadratic in 16 chart coordinates on 2,048 neighbours does not hold. Signal off the chart, which
  a linear probe reads and a chart quadratic cannot, is outside both the numerator and the denominator.
- That the bands are the data's. They are the decoder's ranking of its own bending patterns. Stage K found that the
  ranking orders what a local probe reads, weakly, and the review measured a cosine of 0.58 to 0.68 between the
  decoder's curvature and the data's.
- A twin with the label's residual structure. See section 7.
- That more bending in a pattern would let the probe read more there. The run is observational: it compares bands
  on one surface.
- A capture free of the instrument's small leak (section 6). The label and its twin share it, so D is less exposed
  than either capture.

## 12. Order of work

1. This file is committed alone.
2. The code, its unit tests, a simplification pass and a code review, all before any label is read. The code is
   committed once stage K's modules are on `main`.
3. On the pod: a gate-only run on 8 anchors to check that the code runs on the pod's inputs. Its numbers are not
   reported.
4. The full run on all 512 anchors from the deployed commit: the spectra check, the gate, then the four labels.
5. Records, table, README, notebook.

## Clarifications

### Clarification 1, 2026-11-12, before any real label is read

No real label had been read when this was written, and the label table had not been opened. What had run since the
text above: the unit tests, a simplification pass and a code review of the uncommitted code, and three label-free
8-anchor runs of the gate on the workstation, whose per-anchor sums were identical bit for bit before and after
each change.

The code review found four things that the text above does not settle or that the code did not yet enforce. None
changes a constant, a seed, a statistic or a statement.

- **Twin seeds.** Section 7 seeds a label's twins by the label's position in the list of section 4. The code took
  the position in the command's `--labels` argument, which is the same only for the default list. It now takes the
  position in the list of section 4 whatever the argument says, and writes it into the label's row.
- **A label-free check that the probe is the paper's.** Section 4 compares this code's out-of-fold predictions with
  the paper's code path for each label, which happens after that label is read. The gate stage now makes the same
  comparison first, on one of its noisy linear targets, at the fixed penalty and at every tuple of tuned fold
  penalties the labels will use, with the same limit of 1e-6 of the target's standard deviation. Above the limit the
  run stops and reads no label. On the workstation the differences were 1e-14 at the fixed penalty and 9e-13 at the
  tuned ones.
- **No label on a subset of anchors.** The command refuses to read labels when it is given a subset of anchors, and
  refuses a label-reading run that cannot record its commit and this file's sha256.
- **Sums are saved as the run goes.** The per-anchor sums are written after the gate and after each label, so a stop
  at a later label keeps the earlier ones.

The gate's capture, near least squares, does not test the pattern basis or the order of the bands: there the probe
reproduces the target, so the capture is 1 in any basis. The order of the bands rests on the spectra check, on stage
K's result that the strong band is read better than the weak one, and on the rise with band strength that the
label-free targets show at the fixed penalty (section 3).

### Clarification 2, 2026-11-12, before any real label is read

Still no real label read, and the label table not opened. Two things came in after Clarification 1. Neither changes
a constant, a seed, a statistic or a statement of section 9.

**Information on power.** An independent check of the committed records
(an internal report, section 1) puts a real label's curvature, with the fitting
error removed, at 0.02 to 0.09 of the patch variance, and finds that the tuned probe owes 0.05 to 0.22 of its local
R² to the part of its function that no chart quadratic holds. The first says the denominator Σ h_A h_B is a small
sum. The second is outside this statistic (section 11).

**A dress rehearsal with stand-in labels.** To run the label stage at full size before the one run that counts, we
ran the whole command on the workstation, on the real embeddings and all 512 anchors, with four labels we wrote
ourselves in place of the real ones (scratch, 31 minutes). Each had noise at an out-of-fold R² of 0.65 to 0.67.

| stand-in | what it is | label − twin, all patterns | strong band | weak band | contrast T |
|---|---|---|---|---|---|
| twin-like | a random linear function plus noise | +0.009 [−0.047, 0.062] | +0.052 [−0.040, 0.147] | +0.020 [−0.219, 0.371] | 0.031 [−0.316, 0.310] |
| own | linear plus 0.3 of a planted even quadratic, plus noise | −0.186 [−0.231, −0.144] | −0.113 [−0.187, −0.031] | −0.406 [−0.470, −0.350] | 0.293 [0.205, 0.387] |
| own, rows missing | the same kind, 7.5% of rows missing, mixed fold penalties | −0.122 [−0.172, −0.071] | −0.095 [−0.132, −0.054] | −0.291 [−0.447, −0.143] | 0.196 [0.052, 0.349] |
| nearly flat | the 8th principal direction plus noise | +0.067 [−0.221, 0.486] | +0.288 [0.054, 0.603] | +0.037 [−24.4, 26.9] | 0.25 [−26.5, 24.9] |

What it showed:

- The known answers come back. A label with no curvature of its own sits on its twin; a label with planted curvature
  of its own sits below it, more so in the weak band.
- What one label can resolve. For a label whose linear part curves like a random direction's, the interval of label
  minus twin has a half-width of about 0.05 over all patterns, 0.09 in the strong band and 0.3 in the weak band, and
  the contrast T about 0.3. O2 can then hold only for a contrast of that size.
- A label whose linear part is nearly flat in the chart cannot be read. The fourth stand-in's weak-band denominator
  is not told from zero and its ratios are noise. Its strong-band interval excludes zero although the label has no
  curvature of its own.
- The intervals are a little narrow for one noisy draw. Taking each twin draw as the label against the other seven,
  the 95% interval of the difference held zero in 84 of 96 cases.

So the record now also holds, per label, penalty and view, two quantities that enter no statement:

- **the denominator's lower bound**: the 2.5th percentile of the pooled Σ h_A h_B over the size of its value, for
  the label and for its twin;
- **each twin draw against the others**: the capture of one twin draw minus that of the other seven pooled, eight
  values. This is what label minus twin looks like for a label that is a twin.

And we fix how the README will word a result, before seeing one. The marks of section 9 are computed as written. A
view is read only where the denominator's lower bound is above zero for the label and for its twin; a mark that
rests on a view that is not is reported as not readable beside its computed result. A difference between a label and
its twin is called established only when its interval excludes zero and it lies outside the range of the eight
draw-against-others values.
