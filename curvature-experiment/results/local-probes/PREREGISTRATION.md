# Pre-registration: local probes on the real labels, ViT-B

**Date:** 2026-11-13. **Status:** committed before this task has read any real label. No number computed from a real
label by this code exists yet. The commit that first holds this file precedes every commit that holds a label record;
`README.md` will name both hashes, and the run writes this file's sha256 into its record.

**What this fixes:** the probes, the statistics, the gate and its tolerances, the twins, the seeds, the anchors, the
bootstrap, the owner's test, the predictions with their confidence, the falsifiers, and how each outcome is read. A
change after any real label is read is a dated clarification at the end of this file that says why. The text above it
stays.

## 1. The question

Stage R1 (`curvature-experiment/results/real-r1/`) found that the paper's tuned probe captures 0.58 to 0.64 of a real
label's curvature on ViT-B, where it captures 0.95 to 0.99 of a linear twin's. It did not say why, or what reading the
rest would buy. The paper owner's experiment, in their words: "1. find the optimal linear probe 2. estimate how much
"shadow" exists 3. calculate spearman of shadow quantity v R^2 of the probe 4. create a new probe that reduces that
shadow significantly and then check its performance."

So, per label:

- **Step 3.** Across neighbourhoods, is the optimal probe's local R² lower where its shadow is larger?
- **Step 4.** If, in each neighbourhood, we change only the probe's curvature, so that it reads what it left unread,
  how much local R² does that buy on held-out rows? With two new probes, as the owner chose: (a) the bend refit, which
  stays linear in the embedding and moves the probe's weight only along the decoder's 136 normal bending directions
  at the anchor; (b) the ceiling, which adds any quadratic in the chart and is no longer linear.

The owner's concern, before the design was settled: "my concern with doing the local linear probe is that its
automatic because of course it improves over a global right?" Here no gain is automatic: every refit is scored on
rows it was not fitted on, may choose to make no correction, and is read against linear twins, which have nothing
local to find.

## 2. Terms

- **Anchor, patch, chart coordinates u, bending patterns V_k, strengths σ_k, bands, views.** As in stage R1: the 512
  committed ViT-B anchors, each anchor's 2,048 nearest neighbours, the 16 coordinates in the seed-0 decoder's tangent
  plane, the 136 patterns of the decoder's in-sphere second fundamental form, strongest first; the strong band (16
  strongest), the weak band (36 weakest), all patterns, and stage K's eight bands.
- **Normal direction n_k.** The unit direction in the 768-dimensional embedding along which unit weight bends a probe
  by σ_k V_k: the left singular vector of the same in-sphere second fundamental form (`local_probes_fit.bending_frames`;
  its V and σ are stage R1's).
- **Halves.** Stage R1's five random half-splits of each patch (`real_r1_fit.half_rows`, seed 20261201). For each split
  every new probe is fitted on one half and scored on the other, both ways. Every probe is scored on the same held-out
  rows.
- **The optimal probe.** The paper's ridge probe out of fold on the paper's five folds, at the tuned penalty α\* (0.316
  on ViT-B, the label's committed fold penalties; primary) and at the fixed penalty α = 100 (secondary). Stage R1's
  probe exactly.
- **Level.** The optimal probe plus the training half's mean residual: the reference every refit is read against, so
  that no refit gains from a shift of level alone.
- **Refit.** Level plus a ridge correction fitted to the optimal probe's residuals on the training half, on one block
  of 136 features. Every block is first residualized on the chart-affine terms (1, u) over the training half and scaled
  to unit mean variance there, so the correction changes the probe's curvature and not its slope; the same linear map
  is applied at the scored rows. The penalty is chosen by exact leave-one-out inside the training half over
  10^(−2 + i/2), i = 0 to 12, and an infinite penalty, "no correction"; ties go to the larger penalty.
  - **Bend refit (4a).** The features n_k·(x − x0): the owner's probe, linear in the embedding. A weight t_k on n_k
    bends the probe by t_k σ_k V_k and, at the anchor, leaves its slope alone.
  - **Sheet refit.** The features σ_k ½uᵀV_k u, the decoder's own heights: what n_k·(x − x0) is on the decoder's sheet
    to second order. Not linear in the embedding. It is the bend refit without the scatter off the sheet.
  - **Ceiling (4b).** The 136 chart monomials ½u_i u_j: any quadratic in the chart.
- **Local R².** 1 − Σ (y − p)² / Σ (y − ȳ_half)² over the held-out halves, ȳ_half the held-out half's own mean. The
  optimal probe's local R² for the owner's test is the paper's (all finite neighbours, about the patch mean).
- **Gain and its split.** A refit's gain is the drop in held-out squared error from level, over Σ (y − ȳ_half)². The
  change of prediction D from level to the refit is a function of the embedding fixed by the training half. Over the
  whole patch D is split into its least-squares chart-affine part, its chart-quadratic part beyond that (curved), and
  the rest (off-chart); the held-out error is reduced in that order, and the three reductions are the straight-line,
  curved and off-chart parts of the gain. After residualization the straight-line part should be near zero.
- **Capture, alignment, size.** Stage R1's, for each probe: capture = Σ N / Σ HH, alignment = (Σ N)² / (Σ HH Σ KK),
  size = Σ N / Σ KK, with κ on a half from that probe's fit on that half (for the optimal probe, stage R1's κ).
- **Shadow** of a neighbourhood, from one anchor's sums N, HH, KK over all patterns at the tuned penalty: the shape gap
  1 − alignment and the length error alignment × (1 − 1/size)². Their sum is |H − K|²/|H|². Not defined at an anchor
  where HH or KK is not positive.
- **Unread curvature, in patch variance.** For a probe p, the energy over the patch of the curved part of y − p, its
  noise kept out by taking the label's curvature from one half and the probe's from its fit on the other. In units of
  the held-out label variance it is the share of local variance the probe leaves in the label's curvature.
- **Predicted gain.** A refit's unread curvature removed (level's minus the refit's), in units of the held-out label
  variance. If a refit changes only curvature, its curved gain should equal it.
- **Bend ratio.** The bends the bend refit fitted on one half, t_k σ_k, against the optimal probe's unread pattern
  amounts (h − κ)_k on the other half, pooled over anchors and patterns: Σ (t σ)_A (h − κ)_B / Σ (h − κ)_A (h − κ)_B,
  averaged both ways. 1 means the refit bends the probe by exactly the curvature it left unread.
- **Linear twin.** Stage R1's: the label's tuned ridge fit plus Gaussian noise at the level that gives the twin the
  label's out-of-fold R², eight draws, the same seeds (`twin_seed` 20261204, the label's position in stage R1's list).
- **Interval.** The 2.5 to 97.5 percentile range of stage K's 32-block bootstrap over anchors, 2,000 resamples, seed
  20261125. A label-minus-twin difference resamples the same blocks for both.
- **Twin range.** For a statistic, the range over the eight twin draws of one draw minus the other seven pooled (for a
  pooled ratio) or of each draw's own value (for a rank correlation): what a label that is a twin gives.

## 3. What was seen before this file

No real label. The label table has not been opened in this task. What was seen, in order (details in
an internal planning note, not published):

- Stage R1's README, pre-registration and committed records; stage K's README and pre-registration; the October split
  (`results/ksplit/`), whose curvature-energy estimator failed its own calibration. That failure is why every number
  here is either a held-out R² or a cross-fit product calibrated on planted labels in the gate.
- From stage R1's committed per-anchor sums (no label value): at 502 to 508 of the 509 to 512 anchors both HH and KK
  are positive, so the shadow is defined there; the labels' per-anchor shape gap has median 0.21 to 0.24, a twin
  draw's is centred at 0 with a wider spread.
- A label-free pilot on 4 anchors with one half-split, scratch code, three candidate local probes (a free local refit
  of the weight, a refit along the normal directions, a chart quadratic). On noisy linear targets no refit gained (the
  free refit lost 0.0015 of local R²); on stage K's even labels most of the free refit's gain was slope (+0.055
  straight-line against +0.011 curved), and so was the unresidualized bend refit's (+0.043 against +0.001).
- The owner's decision (inbox message 003): step 4 is the bend refit and the chart-quadratic ceiling on top of the
  optimal probe, every correction residualized on (1, u); the free local probe and a penalised global probe dropped.
- A pilot of that design on 32 anchors, all five splits (scratch driver over this stage's module): the straight-line
  part of every gain on planted labels 0.000 to 0.003; linear targets −0.0006 for every refit at α\*; the bend refit
  did not recover stage K's planted curvature in the strong band (capture 0.35 to 0.38 against 0.89 for the sheet
  refit). A normal coordinate carries the decoder's height at slope 0.97 to 1.23 but the height is 20% (strong),
  14% (middle) and 5% (weak) of its variance. The owner's decision on this (inbox message 004): keep the bend refit
  as chosen, require recovery from the sheet refit and the ceiling only, forecast the bend refit low.
- Exact chart quadratics planted on 8 real patches: the realised curved gain of the sheet refit and the ceiling is
  0.94 to 0.98 of the gain predicted from the unread curvature they remove (an earlier in-sample version of the
  predicted gain overstated it by a third to more than double on stage K's labels; the version fixed here takes each refit's curvature from the half it was
  not fitted on).
- Code review of the committed code (six reviewers and a validator) found one defect, now fixed: a missing label row
  made every gain of that anchor NaN. Results with all rows finite were bit-identical before and after.
- The full gate on all 512 anchors on the pod (label-free; commit `33b87bb`, from the stored geometry):

  | statement | value | tolerance | result |
  |---|---|---|---|
  | G1, largest gain of any refit on the linear targets | 0.00017 | at most 0.002 | held |
  | G2, straight-line part beyond max(0.10 × curved, 0.0005) | −0.0005 (none beyond) | at most 0 | held |
  | G3, unread curvature removed: noise-free (sheet, ceiling); noisy all-pattern (ceiling); noisy strong-band (sheet) | 1.01; 0.53; 1.10 | 0.9; 0.3; 0.3 | held |
  | G4, realised over predicted curved gain, sheet and ceiling, both penalties | 0.89 to 1.00 | 1 ± 0.15 | held |
  | G5, the gain split's curved part, both penalties; straight-line part, fixed penalty | 0.998, 0.996; 0.996 | 1 ± 0.10 | held |

  At the tuned penalty, on the noisy linear targets every refit loses 0.0005 to 0.0006 of local R² and chooses no
  correction at 74 to 78% of fits. On quadratics planted in every pattern at 6% of the patch variance, with noise,
  the ceiling gains 0.029 of local R² (curved part 0.028, predicted 0.030), the sheet refit 0.018, the bend refit
  0.0015 (curved +0.0056, off-chart −0.0041); the share of the planted unread curvature they remove is 0.53, 0.36 and
  0.11. Planted in the strong band: 0.71, 1.10 and 0.42. Noise-free, the sheet refit and the ceiling remove all of it
  and the bend refit 0.49 (every pattern) and 0.83 (strong band). The bend ratio is 0.02 to 0.21 on the planted
  targets. What a normal coordinate is on a patch, medians over anchors: the decoder's height is 0.19 of its variance
  in the strong band, 0.10 in ranks 65 to 100 and 0.05 in the weak band; any chart quadratic, fitted and scored on
  the same 2,048 rows, 0.32, 0.25 and 0.22; slope on the decoder's height 0.99, 1.12 and 1.20. The in-sample
  "any chart quadratic" share is inflated by its 153 coefficients: on 32 anchors (scratch, label-free), fitted on one
  half and scored on the other, the free chart quadratic explains 0.10 (strong band), 0.06 (middle) and −0.03 (weak
  band) of a normal coordinate, less than the decoder's height scored the same way (0.19, 0.13, 0.05). So within
  what 1,024 rows resolve, the decoder's height is the better second-order description of a normal coordinate, and
  about four fifths of each one is not quadratic in the chart at all.

A workstation run of the gate was started and stopped before its first 64 anchors were logged, under load; its
numbers were not read.

## 4. Inputs and checks

As stage R1's section 4: the pinned ViT-B parquet on the pod, the stored seed-0 d = 16 geometry at the anchors, the
spectra check against the committed ii-rank spectra (median at most 1e-3, 95th percentile at most 1e-2), the anchor
draw, the label table (sha256 `60f2f82e…d9dabfd9`), and for each label the check that the probe's out-of-fold
predictions are the paper's code path (1e-6 of the label's standard deviation) and that its out-of-fold R² at the
tuned penalty is the committed value (1e-4). Labels with missing rows are fitted and scored on their finite rows; an
anchor enters for a label when at least 1,024 of its neighbours are finite. At an anchor every fit, projection and
sum uses the label's finite neighbours only, with stage R1's halves drawn on all 2,048 neighbours and then restricted,
and the run stops if an entered anchor gives a sum that is not finite. The record also holds, per anchor, the
optimal probe's stage R1 sums, which must equal stage R1's committed per-anchor sums up to float32 rounding.

## 5. The gate

The gate runs before the label table is opened, in the same command, on all 512 anchors. If any statement fails the
run writes the gate's rows, stops, and reads no real label. Targets, all label-free:

- Stage R1's gate targets: linear functions of the embedding along 8 principal and 8 random directions, noise-free
  and with four noisy copies at the noise level where their out-of-fold R² at the tuned penalty is the median of the
  labels' committed values (0.6656).
- Quadratics planted on each patch: for the first eight directions, the noise-free target and its first noisy copy
  plus γ q, with q a quadratic in the chart known exactly (`planted_curvature`, seed [20261301, anchor position]):
  four with curvature in every pattern, four in the strong band only; chart-affine part removed over the patch;
  γ² var(q) = 0.06 of the noisy target's patch variance (the real labels' curved part is 0.045 to 0.094 of it). The
  optimal probe is fitted on all rows and cannot see q.

Statements, at the tuned penalty unless said (`local_probes_summary.GateTolerances`):

| id | statement |
|---|---|
| G1 | on the linear targets, noise-free and noisy, no refit gains more than 0.002 of local R² over level |
| G2 | on the planted targets, at both penalties, with and without noise, the straight-line part of every refit's gain is within 0.10 of its curved part |
| G3 | the sheet refit and the ceiling remove at least 0.9 of the unread curvature of the noise-free planted targets; with noise, the ceiling at least 0.3 of curvature planted in every pattern, the sheet refit at least 0.3 of curvature planted in the strong band |
| G4 | on the planted targets, at both penalties, the realised curved gain of the sheet refit and of the ceiling is the predicted gain within a factor 1 ± 0.15 |
| G5 | for the step from the optimal probe to the noise-free truth on the planted targets, the gain split returns the planted curved part within 1 ± 0.10 at both penalties, and the planted straight-line part at the fixed penalty |

The bend refit is not required to recover planted curvature. On a real patch a normal coordinate carries the
decoder's height at about the right scale (regression slope 0.97 in the strong band, 1.07 in the middle, 1.23 in the
weak band in the pilot), but the height is only 20%, 14% and 5% of its variance; 70 to 80% of each normal coordinate
lies outside the chart quadratics. A linear readout can bend only through those coordinates, so we forecast that the
bend refit recovers little planted curvature with noise (section 9). The gate records, per anchor and pattern, the
three numbers behind this (`normal_shares`): the share of n_k·(x − x0) that is the decoder's height, the share that
is any chart quadratic, and the slope. The share that is a chart quadratic but not the decoder's height is
second-order structure along n_k that the decoder's sheet does not have: the gate's measure of the decoder's misfit
at second order. The rest is not quadratic in the chart at all.

**The data-side check of the height share** (`local_probes_fit.heldout_shares`; per anchor and pattern in the
arrays, band medians in the gate row). The height share goes through the decoder's sheet, and stage R1's review
measured a cosine of only 0.58 to 0.68 between the decoder's curvature and the data's. So a low height share could
mean that the data's normal coordinates carry little second-order structure, or that the decoder misdescribes it.
The in-sample "any chart quadratic" share above cannot tell these apart, because its 153 coefficients fit chance. So
for each normal coordinate, with its chart-affine part over the training half removed, three second-order
descriptions are fitted on one half and scored on the other, over stage R1's five splits both ways, as a share of the
held-out variance:

- the decoder's height, with one free coefficient;
- any chart quadratic by least squares: 136 coefficients on about 1,024 rows, so its held-out share carries a fitting
  cost and is a lower bound on what the data hold;
- any chart quadratic by ridge, on the same features residualized and scaled as the ceiling's, its penalty chosen by
  exact leave-one-out over the refits' grid, no correction included.

On a random patch of the real size (no data) the ridge form gives about 0 and the least-squares form about −0.17;
this is the fitting cost the ridge form removes. The check is not a gate statement: its marks D1 and D2 (section 9) are
recorded and the run goes on whatever they read. Cost: about 1 s per anchor on two workstation threads, a few
minutes of pod time over 512 anchors.

**Stage K's planted labels**, label-free, in a run of their own on the pod alongside the label run, from the
decoder weights (they need every row's latent code): the even, flip and linear labels of stage K2, eight draws each, noise-free and with
stage K's noise (its committed variances), all arms, both penalties. Recorded as known answers and descriptors, not
gate statements: what the bend refit, the sheet refit and the ceiling recover of curvature that is not a chart
quadratic exactly.

## 6. The twins

As stage R1's section 7. All arms run on the label, its noise-free linear part and its eight twins, as explicit
columns (a refit chooses its penalty per column, so a twin is not formed by linearity here).

## 7. The owner's test (step 3)

For each label, at the tuned penalty, across the anchors where it is defined:

- **The association.** Spearman correlation of a shadow quantity (shape gap; length error) in a view (all patterns,
  the strong band, the weak band) with the optimal probe's local R²: raw, and partial on ranks under the paper's
  controls (the label's local variance and count of finite neighbours, and the log distance to the 16th, 64th, 256th,
  1,024th and 2,048th neighbour), with the Freedman–Lane p of the partial (10,000 permutations, seed 20260902,
  `stats.partial_row_with_raw`) and its block-bootstrap interval.
- **The null.** The same partial for each of the eight twins, with the twin's own shadow, local R², variance and count.
- **Established** means: p < 0.05, the bootstrap interval excludes zero, and the label's partial lies outside the
  twins' range.
- **Where the refits gain.** The same association of the bend refit's per-anchor curved gain with the alignment ("is
  the gain larger where alignment is lower?"), and of each refit's per-anchor gain with the optimal probe's unread
  curvature in units of the anchor's held-out variance ("does it land where the shadow was large?").

The shadow at one anchor is a ratio of noisy cross-fit sums. In stage R1's records the labels' per-anchor shape gap
has median 0.21 to 0.24 with 10th to 90th percentiles about 0 and 0.5, while a twin draw's is centred at 0 with a
wider spread (−0.9 to 0.4). So a single anchor's value is mostly noise, and only a rank association over about 500
anchors, read against the twins, can carry the owner's hypothesis.

## 8. The new probes (step 4)

Per label and penalty, pooled over anchors: local R² of every arm; each refit's gain over level, total and by part,
for the label, its linear part and its twins; label minus twin; the twin range; capture, alignment and size of every
arm by view (the shadow after); the unread curvature of every arm in units of the label's own curvature (the share of
the shadow left) and in units of the held-out variance; the predicted gain of each refit; the bend ratio; the share of
fits that chose no correction; and, in each of stage R1's eight bands, the bend refit's reach (section 9) with the
sheet refit's added capture behind it.

## 9. Predictions and falsifiers

Each is marked by code, once per label, at the tuned penalty, from the full run on all anchors: the statements on the
new probes by the run itself (`local_probes_summary.label_marks`), the owner's test afterwards from the records
(`local_probes_hypothesis`). Confidence is our probability that the statement holds.

**Checks of the instrument on the real labels' twins and on stage R1.** These are not forecasts. If one fails, the
gains of that label are reported as not readable.

| id | statement |
|---|---|
| T1 | on the twins, pooled over the eight draws, no refit gains more than 0.002 of local R² over level |
| T2 | the optimal probe's pooled capture over all patterns equals stage R1's committed value within 0.001, for the label and for its twins |

**Step 4, the new probes.** The basis of each forecast: stage R1's unread curvature, 0.26 to 0.31 of a label's curvature
energy, and the label's curved part, 0.045 to 0.094 of a neighbourhood's variance, put the unread curvature at about
0.01 to 0.03 of local variance (`data/cp-results-sanity/report.md`, Q10). With noise at the labels' level the gate's
planted quadratics lost about half of that to the ceiling's fitting noise (section 3).

| id | statement | confidence |
|---|---|---|
| N1 | the ceiling's gain over level, label minus twin, has an interval above zero and lies above the twin range | 0.65 |
| N2 | the ceiling's gain over level on the label is between 0.002 and 0.03 of local R² | 0.70 |
| N3 | the bend refit's curved gain is less than half the ceiling's curved gain | 0.75 |
| N4 | the bend refit's total gain on the label is below 0.01 of local R² | 0.70 |
| N5 | the bend ratio (fitted bends against the unread pattern amounts) is below 0.3 | 0.65 |
| N6 | the ceiling's realised curved gain is between 0.6 and 1.2 of its predicted gain | 0.60 |

**The wall.** A linear readout can bend only through the embedding's normal coordinates, and on these patches a
normal coordinate is mostly scatter off the decoder's sheet (section 3). If that is what stops the bend refit, it
should reach more of a label's curvature in the patterns whose normal coordinate carries more of the sheet's own
bending, and the low height share should be the data's and not the decoder's misfit.

- **Height share** of a band: the median over anchors and the band's patterns of the share of n_k·(x − x0) that is
  the decoder's height σ_k ½uᵀV_k u, in sample (the gate row's `decoder_height`; 0.05 in the weak band to 0.19 in
  the strong band in the gate of section 3).
- **Reach** of the bend refit in a band: its capture minus the optimal probe's, over the sheet refit's capture minus
  the optimal probe's, a ratio of pooled sums at the tuned penalty. The sheet refit bends in the same patterns without
  the scatter, so reach is the share of the curvature the sheet refit adds that the linear bend refit also reaches. A
  band is read when the sheet refit's added capture is at least the half-width of its interval; the bands left out
  are counted in the record.

| id | statement | confidence |
|---|---|---|
| W1 | per label, across the bands read (at least four of the eight), the Spearman correlation of reach with height share is positive | 0.60 |
| D1 | held out, the decoder's height explains at least as much of a normal coordinate as a least-squares chart quadratic, in each of the eight bands (median over anchors and the band's patterns) | 0.80 |
| D2 | held out, a ridge chart quadratic explains at most 0.05 more of a normal coordinate than the decoder's height, in the strong band | 0.65 |

W1's rough size, recorded and not marked: reach about 0.3 to 0.4 in the strong band and below 0.15 in the weak band,
from the gate's planted quadratics with noise, where the bend refit removed 0.42 of the sheet refit's 1.10 in the
strong band and 0.11 of its 0.36 across all patterns. With eight bands and noisy capture differences the correlation
is a coarse ordering; we give 0.60 per label, and expect it to hold for at least three of the four labels. D1 is
partly seen: a scratch version on 32 anchors gave the decoder's height above the least-squares chart quadratic in the
strong band, ranks 65 to 100 and the weak band (section 3); the eight bands, the 512 anchors and the ridge form are
new. D1 and D2 are label-free and are marked by the gate run (stage `data_side` in the record).

**Step 3, the owner's test.** The owner's hypothesis, as a stated test (section 7's "established"):

| id | statement | our confidence it holds |
|---|---|---|
| H1 | the shape gap over all patterns is negatively associated with the optimal probe's local R², established | 0.30 |
| H2 | the length error over all patterns is negatively associated with the optimal probe's local R², established | 0.25 |
| H3 | the bend refit's curved gain is negatively associated with the alignment, established | 0.25 |
| H4 | the ceiling's gain is positively associated with the optimal probe's unread curvature, established | 0.65 |

Why we expect H1 to fail. The shadow is a share of the label's curvature, and the curvature it describes is 1 to 3% of
a neighbourhood's variance. Local R² moves with the label's local variance, its noise and its off-chart signal far
more than with that. And the per-anchor shadow is a ratio of noisy sums (section 7). H4 differs: there the gain and
the unread curvature are both measured in variance units, at the same anchor.

The strong-band and weak-band versions of H1 and H2, and every statement at the fixed penalty, are recorded without
a statement.

**Falsifiers of the reading.** F1: N2's upper bound is exceeded for any label (the ceiling gains more than 0.03): the
unread curvature is a larger part of local variance than the records said, and the reading of section 10 changes. F2:
the bend refit's curved gain is at least the ceiling's for any label: a linear readout along the normal directions
reaches the curvature, against the gate's evidence that those directions are mostly scatter. F3: W1 fails for all
four labels (read from the four W1 marks): the height share does not order what the bend refit reaches, and the wall
is not, or not only, the scatter off the sheet. F4: D2 fails: the data hold second-order structure along the normal
directions that the decoder's sheet misses, so the wall is partly the decoder's, and the sheet refit understates
what a curvature-only refit could read along those directions.

## 10. What each outcome would mean

For the two causes stage R1 named:

- **(a) one shared weight.** The bend refit is the optimal probe with its weight moved, in each neighbourhood, along
  the 136 normal directions only. Its curved gain is the curvature that a local change of the linear weight can add.
  If it is near zero while the ceiling gains, a local weight does not reach the unread curvature on these patches.
- **(b) curvature no linear readout reaches.** The ceiling's curved gain beyond the bend refit's. The sheet refit
  sits between them: the same 136 patterns as the bend refit, without the scatter off the sheet. If the sheet refit
  gains about what the ceiling gains and the bend refit does not, the curvature is of the decoder's kind, and the
  probe cannot reach it because the embedding's normal coordinates are mostly scatter off the sheet. That is (b) in
  the data's terms rather than the sheet's.
- **N1 fails** (the ceiling gains no more on a label than on its twins): there is no unread curvature that 2,048
  neighbours can show in held-out R², and the shortfall of stage R1 has no cost in local R² at this scale.
- **N1 holds, N2 holds.** Reading all of a label's curvature would buy a few points of local R² at most. The shadow is
  real and small.
- **H1 holds.** The owner's hypothesis in its direct form: neighbourhoods where the label's curvature lines up with
  the probe's read better. **H1 fails, H4 holds.** Where a neighbourhood has more unread curvature, reading it gains
  more, but that is too small a part of local R² to order neighbourhoods by the optimal probe's accuracy.
- **N4 holds with N1.** The owner's linear probe that bends differently in each neighbourhood does not buy the
  ceiling's gain; a nonlinear readout does.
- **W1 holds, D1 and D2 hold.** The bend refit reaches more where a normal coordinate carries more of the sheet's own
  bending, and the data's normal coordinates hold no second-order structure beyond the decoder's height that 1,024
  rows resolve. Then what stops a local linear probe is the scatter off the sheet along the directions it would have
  to bend in, and that scatter is in the data, not an artefact of the decoder.
- **W1 holds, D2 fails.** The same ordering, but along the normal directions the data hold second-order structure the
  decoder misses: part of the wall is the decoder's description, and a better chart could move it.
- **W1 fails.** The bend refit's reach does not follow the height share. Its low gain then has some other cause (the
  fitting cost of 136 bends on 1,024 rows, or label noise along n_k), and the scatter reading of section 3 is not
  enough to explain it.

A failed prediction is reported as failed. No constant is changed after a label is read.

## 11. What this run cannot show

- More than one encoder, one decoder seed, one patch size and one chart dimension.
- Curvature that a quadratic in 16 chart coordinates on 2,048 neighbours does not hold. The off-chart part of each
  gain is reported, not read as curvature.
- A local probe on more rows. Each refit is fitted on a half of a patch, 1,024 rows at most, so the gain is what a
  refit on 1,024 rows reads, below what one on unlimited rows would.
- That a refit's gain is caused by the shadow. The owner's test is an association across neighbourhoods of one
  surface.
- The twins' residual structure (stage R1, section 7).

## 12. Order of work

1. This file is committed alone.
2. The marks' code, its unit tests, a simplification pass and a code review, all before any label is read.
3. On the pod: the gate alone on all 512 anchors from the deployed commit, label-free, with the data-side check (D1,
   D2). It also checks that the code runs on the pod's inputs, and it is reported.
4. The full run on all 512 anchors from the same commit: the spectra check, the gate (again; it must reproduce step
   3), then the four labels, with W1.
5. Records, table, README, figures, notebook.

## Clarifications
