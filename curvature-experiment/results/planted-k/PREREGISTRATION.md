# Pre-registration: planted labels on the real embeddings (stage K)

**Date:** 2026-11-12. **Status:** committed before this code has run on the real embeddings. The commit that first
holds this file precedes every commit that holds a record; `README.md` names both hashes.

**What this fixes:** the design, the statistics, the penalties, the draws, the seeds, the bootstrap, the predictions
and the two results that would count against a transfer of the synthetic bending result to the galaxy embeddings.
A change after any result is a dated amendment at the end of this file that says why. The text above it stays.

## 1. The question

The synthetic study found that on one patch a linear probe captures cos²θ of a label's curvature, with θ the
Frobenius angle between the sheet's bending and the label's Hessian, and that one weight shared across regions is
where bending away hurts. On galaxies that angle cannot be the independent variable. The decoder bends in all 136
patterns at every anchor, so the angle is set by the penalty and by the noise in the fitted Hessian, and a real
label's true curvature is unknown.

So we keep the manifold real and write the label ourselves. A label we write has a curvature we know, and we can
read how much of it a probe captures without fitting any Hessian. Two questions:

- **K1.** On one neighbourhood, which curvatures does a linear probe read, and does the decoder's ranking of its
  bending patterns say which?
- **K2.** What does one weight shared by all neighbourhoods cost against a probe fitted on each neighbourhood, when
  the label's curvature keeps its sign and when it reverses across the latent space?

No real label is read anywhere in this run.

## 2. Terms

- **Anchor, patch.** The encoder has 512 held-out anchor galaxies, the committed draw
  (`results/reliability/anchor_labels.npz`). A patch is an anchor's 2,048 nearest neighbours in the embedding, the
  anchor included.
- **Chart coordinates u.** The 16 coordinates u = Qᵀ(x − x_anchor) of a neighbour x, with Q an orthonormal frame of
  the decoder's tangent plane at the anchor.
- **Bending pattern, strength.** The decoder's in-sphere second fundamental form at an anchor maps a normal direction
  to a symmetric 16 × 16 matrix. Its singular value decomposition lists 136 strengths σ_1 ≥ … ≥ σ_136 and 136
  patterns V_1, …, V_136, an orthonormal basis of the symmetric matrices under the Frobenius product. Unit weight
  along the k-th normal direction bends a probe by σ_k V_k.
- **Planted label.** A label we write on the real embeddings, so that its curvature is known.
- **Flat readout.** The least-squares affine function of u.
- **Probe.** Ridge regression on the 768 embedding coordinates with a fitted intercept that is not penalised. The
  **penalty** α is added to the Gram matrix of the centred training rows (sums of squares, as in
  `sklearn.linear_model.Ridge(alpha)`). A **local probe** is fitted on one patch. The **global probe** is fitted on
  all rows.
- **Out of fold.** Rows are split into five folds; each row is predicted by the fit that left its fold out.
- **Normalised gain.** (SSE_flat − SSE_probe)/SSE_flat, both sums of squared out-of-fold errors on the same points.
  For a noise-free quadratic label the chart quadratic is exact, so this is the share of what the flat readout
  misses that the probe recovers.
- **Curved part.** On a set of rows of a patch, the label's least-squares chart quadratic (153 coefficients) minus
  its least-squares chart-affine fit. It is orthogonal to every affine function of u on those rows.
- **Captured share.** The regression coefficient of a probe's prediction p on the curved part c, pooled over
  anchors: Σ_a ⟨p, c⟩ / Σ_a ⟨c, c⟩. It is 1 when the probe reproduces the curved part and 0 when it reads none of it.
- **Block bootstrap.** Anchors whose patches overlap are not independent. We cluster the 512 anchors into 32 blocks
  by average linkage on one minus the patch overlap (`stats.overlap_blocks`) and resample blocks with replacement.

## 3. What was seen before this file

- An internal review (2026-11-11) and the output of its checks. Its pilot
  ran K1 on 32 and 64 anchors and K2 on 64 anchors, four draws per kind, with penalties read off the scored folds
  and nothing fixed in advance. Every pilot anchor sits at a position divisible by 4 in the committed draw.
- The committed records named in section 4.
- Nothing computed by this code on the real embeddings. The unit tests use synthetic sheets.

The pilot's numbers are the predictions below. The full run contains the pilot's anchors, so each K1 headline is
also reported on the 384 anchors at positions not divisible by 4, which no check of the review touched.

## 4. Inputs and the decoder gate

- **Encoder.** ViT-B (`vit_base`), 86,471 unit-norm rows of dimension 768, file
  `physics_embeddings_ecb80982ad81fd93.npz` (sha256 `14e6f496…47eb926c`).
- **Decoder.** The seed-0, d = 16 plain auto-encoder with the sphere-projected decoder, the paper's instrument. The
  run either loads weights by path and records their sha256, or refits with the repository's production call
  (`fit_decoder(X, 16, 768, 600, ae=AEConfig(), split=SplitConfig(), projection="sphere")`). The intended file is
  the local refit `decoder_d16_seed0.pt`, sha256
  `593274be3a160595a1c1e59ead84ef4f734042dcd931d0412ea812ba856c8163`.
- **Gate, before any label is planted.** The in-sphere singular values at the 512 anchors are compared with the
  committed `curvature-experiment/results/ii-rank/ii_rank_vit_base_d16_spectra.npz`. The run goes on only if the
  relative difference has median at most 1e-3 and 95th percentile at most 1e-2 over all 512 × 136 values. The
  review's copy of these weights read 5e-5 and 1.6e-4 at 128 anchors.
- **Anchors.** The draw must equal the committed anchors, or the run stops.
- **α\*.** Read from `curvature-experiment/results/alpha-star/records/12_alpha_select_vit_base.jsonl`: 10^(−1/2) =
  0.316 for all four labels. It is not selected again on a planted label. For an encoder whose four labels selected
  different values, the global probe runs at each distinct value and every statement about α\* is read at each.
- **Noise target.** Read from
  `curvature-experiment/results/hess-denoise/records/09_physics_probe_facing_split_denoise_alphastar_vit_base.jsonl`
  (section 6.4).
- **Compute.** Workstation CPU, at most 8 BLAS threads.

## 5. K1: which curvature a probe on one neighbourhood reads

### 5.1 Design

At each of the 512 anchors:

1. Take the patch, its chart coordinates u and the 136 patterns V_k.
2. Plant 136 noise-free labels, y_k = ½uᵀV_k u. The manifold has a normal direction that bends exactly as V_k, so
   the chosen-direction angle is 0 for every k and a law in cos²θ predicts a gain of 1 for all of them.
3. Split the 2,048 neighbours into five folds, from `numpy.random.default_rng([20261121, a])` with a the anchor's
   position in the draw: a permutation of the rows, modulo 5.
4. Fit the flat readout and the local probe out of fold, the probe at the two penalties 0.01 and 10^(−1/2) = 0.316.
   The pilot found 0.01 best for a noise-free label; 0.316 is what its noisy labels selected.

Every readout is linear in the label. So we fit the 136 basis labels once and read the gain of any Hessian as a
ratio of two quadratic forms in the error matrices.

### 5.2 Statistics

- **Pattern gain** g_k: the normalised gain of y_k on all 2,048 out-of-fold predictions.
- **Band gain:** the mean of g_k over the patterns of a band. Two bands carry predictions: the 16 strongest
  (k = 1 to 16) and the 36 weakest (k = 101 to 136). The table also shows the pilot's eight bands (1, 2–4, 5–8, 9–16,
  17–32, 33–64, 65–100, 101–136).
- **Best-read and worst-read tenth.** On the test points of folds 0, 1 and 2 we solve the generalised eigenproblem
  that orders Hessian directions by gain, and take the 14 directions with the largest gain and the 14 with the
  smallest (14 is a tenth of 136, rounded up). Each is scored on the test points of folds 3 and 4. The statistic is
  the median of those 14 scores. Choosing on one set of points and scoring on another keeps the choice from
  inflating the spread.
- **Headline:** the median over anchors, with the 2.5 to 97.5 percentile interval of a 32-block bootstrap, 2,000
  resamples, seed 20261125.
- **Strength contrast** D(α): the median band gain of the 16 strongest minus that of the 36 weakest, both medians
  recomputed on the same resample for its interval.

Recorded without a prediction: σ_k/σ_1 and the flat readout's R² by band; the band gains scored on the test points
of folds 3 and 4 only, which is how the pilot scored them; the share of anchors where the 16 strongest read above
the 36 weakest; the share of each tenth's energy in the 16 strongest patterns (chance 16/136); the variance of each
tenth's height on the patch in units of s⁴/2, with s² the mean variance of a chart coordinate.

### 5.3 Predictions

From the pilot on 32 anchors (the review's check C6), each within 0.05 as its section 8 states:

| id | statement | pilot |
|---|---|---|
| K1-P1 | band gain of the 16 strongest at α = 0.01 is in [0.48, 0.58] | 0.53 |
| K1-P2 | band gain of the 36 weakest at α = 0.01 is in [0.33, 0.43] | 0.38 |
| K1-P3 | band gain of the 16 strongest at α = 0.316 is in [0.32, 0.42] | 0.37 |
| K1-P4 | band gain of the 36 weakest at α = 0.316 is in [0.13, 0.23] | 0.18 |
| K1-P5 | best-read tenth at α = 0.01 is above 0.6 | 0.72 |
| K1-P6 | worst-read tenth at α = 0.01 is below 0.05 | −0.01 |

The pilot scored its band gains on two folds' test points. Here they are scored on all out-of-fold points. On the
pilot's 64 anchors with all points (its saved output `planted.npz`, check C4) the four band gains read 0.534, 0.381,
0.367 and 0.176, within 0.01 of the values above.

## 6. K2: one weight against a probe per neighbourhood

### 6.1 Labels

All labels live on the 86,471 rows and are standardised to mean 0 and variance 1 over all rows. z is the decoder's
latent code of a row, whitened: centred and multiplied by the inverse Cholesky factor of the latent covariance, so
its covariance is the identity. The first whitened coordinate z_1 is the first latent coordinate, centred and
rescaled.

Eight draws j = 0, …, 7 from `numpy.random.default_rng(20261122)`, in this order: the eight matrices B_j, then the
eight vectors v_j.

- **even_j:** ½zᵀB_j z, with B_j = (G + Gᵀ)/2 and G a 16 × 16 standard normal matrix. Its curvature keeps its sign
  everywhere.
- **flip_j:** sign(z_1) × even_j, standardised again. Its curvature reverses across the hyperplane z_1 = 0, the
  **flip boundary**.
- **linear_j:** v_j · x, with v_j a standard normal vector in R^768. The control: a probe can fit it exactly, so it
  should capture all of its curvature.

### 6.2 Probes

- **Global probe, the paper's.** Out of fold on `KFold(n_splits=5, shuffle=True, random_state=20260902)`, the
  paper's folds, at α = 100 and at α\*. Also at α = 10⁻³, near least squares, recorded as a descriptor and scored
  against no prediction.
- **Local probe.** On the scored rows of a patch, five folds from `numpy.random.default_rng([20261124, a])` (the
  stream is restarted for each scoring, so an anchor whose patch lies on one side gets the same folds twice), on
  the penalty grid 10^(−3 + i/2), i = 0, …, 10 (0.001 to 100). For a noise-free label we report 0.01 and 0.316. For
  a noisy label we report the selected penalty (section 6.5) and also 0.01 and 0.316.

### 6.3 Scoring, and the anchor's own side of the flip boundary

For a label and an anchor, the curved part c is computed on the scored rows from the noise-free label. A probe's
numerator is ⟨p, c⟩ on those rows and the denominator ⟨c, c⟩. The captured share of a draw is the ratio of the two
sums over anchors. The value for a kind is the mean over its eight draws.

Two scorings, both for all three kinds:

- **Full patch:** all 2,048 neighbours. This is the pilot's scoring.
- **Own side:** the neighbours with the same sign of z_1 as the anchor. The chart fits, the local probe and the
  score all use only those rows. An anchor enters when at least 512 neighbours are on its side; the number left
  out is reported.

Why the own side. In the pilot the sign change ran through many patches. There the flip label is not a quadratic in
u, and its chart quadratic missed 0.40 of the patch variance against 0.11 for the even labels. On its own side an
anchor sees flip_j = ±even_j, up to a constant and a scale. Ridge with an intercept commutes with that map, so the
local probe captures exactly the same share of flip_j and of even_j there. The comparison between the two kinds
then isolates the global probe: the same rows, the same curved part up to sign, the same local reference.

Which scoring each statement uses: a statement about the linear or the even labels alone uses the full patch, the
statistic its pilot value came from. Every statement about flip labels, and every comparison of flip with even,
uses the own side for both kinds.

### 6.4 Label noise at the real level

**What "the real level" is.** For each real label the committed hess-denoise record holds
`floor.sigma_share_sst_p50`: the median over anchors of RSS/SST, the share of a patch's label variance that the
label's own least-squares chart quadratic leaves unexplained. On ViT-B the four labels read 0.449, 0.470, 0.577 and
0.485. The target ρ is their median, 0.4774.

**How the noise is set.** A noisy label is y + σε, with ε standard normal and independent across rows. For a
noise-free label y, let RSS_a and SST_a be the residual and total sums of squares of its chart-quadratic fit on the
full patch of anchor a. Adding noise of variance v changes their expectations to RSS_a + v(n − 153) and
SST_a + v(n − 1), with n = 2,048. σ² is the v at which the median over anchors of

  (RSS_a + v(n − 153)) / (SST_a + v(n − 1))

equals ρ, found by bisection. If a noise-free label already sits at or above ρ, it gets no noise and the record
says so.

- even_j and linear_j are each calibrated on themselves.
- flip_j takes σ and ε from even_j. On each side of the boundary the two are the same function up to sign, and the
  flip label's extra residual on a full patch is its discontinuity, which is structure and not noise.
- ε comes from `numpy.random.default_rng([20261123, j, kind])`, kind 0 for the even and flip pair and 1 for linear.

**What this level is and is not.** It puts the planted label where a real label sits for a probe fitted on a patch:
the same share of the patch variance is unexplained by a quadratic in the chart. It treats all of a real label's
residual as noise. Part of that residual is signal off the chart that a linear probe can read (the review puts it
near 0.14 of the patch variance), so this is the noisy end of what the records allow. The planted curvature is
also larger against the noise than a real label's.

**What noise changes.** At a fixed penalty a probe's prediction is linear in the label, and ε is independent of the
curved part. So the expected captured share with noise equals the noise-free one. Noise changes the variance of
the estimate and the penalty a label selects.

### 6.5 Penalty selection for a noisy label

For each noisy label and each scoring, the local probe's penalty is the grid value with the highest mean over
anchors of the local out-of-fold R² against the noisy label, on the scored rows. The smallest penalty wins a tie.
The rule reads the noisy label and nothing else: no curved part, no captured share. The global probe keeps α = 100
and α\*.

### 6.6 Statistics

- C_probe(kind): the captured share, per draw and as the mean over draws, for the global probe at α = 100 and α\*
  and for the local probe, noise-free and noisy, under both scorings.
- r_j = C_global,α\*(draw j) / C_local(draw j), per draw. R(kind) = mean_j C_global,α\* / mean_j C_local.
- Intervals: the same 32-block bootstrap as K1 (2,000 resamples, seed 20261125), with the anchors' numerators and
  denominators reweighted by the block counts and every draw sharing a resample. The eight draws are fixed; their
  spread is shown per draw. A noisy label's penalty is selected once, on all anchors, and kept inside every
  resample.

Recorded without a prediction: the curved part's share of the patch variance, the share the chart quadratic does
not fit, the local R² of each readout, the full-patch flip numbers, the local captured share of noisy labels at
0.01 and 0.316, and the selected penalties.

### 6.7 Predictions

Noise-free, from the review's section 8 and its pilot on 64 anchors (check C10):

| id | statement | pilot |
|---|---|---|
| K2-P1 | control: C_global,α\*(linear), full patch, is above 0.9 | 0.97 |
| K2-P2 | for every kind, C_global,100 is below half of C_global,α\* | 0.30 / 0.97, 0.07 / 0.45, 0.05 / 0.29 |
| K2-P3 | R(even), full patch, local probe at 0.01, is in [0.6, 0.85] | 0.73 |
| K2-P4 | r_j(flip) is below r_j(even) for each of the eight draws, own side, local probe at 0.01 | 4 of 4 on the full patch |

If K2-P1 fails the pipeline is wrong, and no other K2 number is read until the cause is found.

With noise. The review asked for this version and made no prediction for it, so these three are ours:

| id | statement | basis |
|---|---|---|
| K2-N1 | for every kind, C_global,α\* with noise is within 0.03 of the noise-free value | linearity (section 6.4) |
| K2-N2 | r_j(flip) is below r_j(even) for each of the eight draws, own side, local probe at its selected penalty | the pilot's gap is 0.29 against 0.45 |
| K2-N3 | every noisy draw of every kind selects a local penalty above 0.01, under both scorings | pilot check C8: 0.03 to 0.316 |

K2-N3 is a forecast with low confidence. What the local probe then captures, and whether it still beats the global
probe on even labels, is reported as measured: the pilot's local probe read 0.43 at 0.316 against 0.45 for the
global probe, so we do not predict the sign.

## 7. What would count against a transfer

The review's section 4.6, items 1 and 2:

- **F1, strength.** The interval of D(0.316) includes zero: at the penalty a noisy label selects, the 16 strongest
  patterns are read no better than the 36 weakest. Then the decoder's ranking of bending patterns means nothing to
  a probe.
- **F2, shared weight.** The interval of R(flip) − R(even), own side, noise-free, local probe at 0.01, includes zero
  or lies above it: one weight costs no more when the curvature reverses than when it keeps its sign. Then the
  synthetic's result on the shared weight does not show on the real manifold.

Each prediction is marked held or failed and each falsifier met or not met, by code, from the full run on all 512
anchors. A failed prediction is reported as failed. Nothing in the design is changed toward the pilot.

## 8. What each outcome would mean

- **K1 as predicted, F1 not met.** On a real patch there are curvatures a linear probe reads well and curvatures it
  cannot read, and the decoder's ranking finds part of that structure. This is the synthetic's result on direction
  with real geometry.
- **F1 met.** The decoder's strengths do not order what a probe reads. Band-wise readings by decoder strength, as
  the review's stage R proposes, would have no footing.
- **K2 as predicted, F2 not met.** One shared weight costs more where the curvature reverses, on the real manifold,
  with a known answer.
- **F2 met.** The shared-weight result stays a statement about the synthetic model.
- **With noise.** If the local probe at its selected penalty still captures more than the global probe on even
  labels, the shared weight is a limit at the real noise level too. If it does not, then at the real noise level a
  probe per neighbourhood buys nothing where the curvature keeps its sign, and the shared weight costs only where
  it reverses, provided K2-N2 holds.

## 9. What this run cannot show

- Anything about a real label. The planted labels are functions of the chart coordinates or of the decoder's
  latent, so the run says what a probe reads of curvature the decoder's coordinates can express.
- More than one encoder, one decoder seed, one patch size and one flip boundary.
- A captured share at a real label's signal-to-noise. The planted curvature is a larger share of the patch variance
  than the review estimates for a real label (0.04 to 0.10), and the noise is independent and equal across rows.
- That the decoder describes the data. K1's patterns are the decoder's; the review measured a cosine of 0.58 to 0.68
  between the decoder's curvature and the data's.
- Independence from the pilot on all 512 anchors. The 384 anchors outside the pilot are reported for that reason.

## 10. Order of work

1. This file is committed alone.
2. Unit tests on synthetic sheets with known answers, among them a sheet with one bending pattern on which the gain
   is cos²θ and the sign of the bend does not matter.
3. A run on 8 anchors to check that the code runs on the real inputs and to time it. Its numbers are not reported,
   and nothing in this file changes after it without an amendment.
4. The full run on 512 anchors, K1 then K2, from a clean tree at a recorded commit.

## Amendments

### Clarification 1, 2026-11-12, before the full run

No number of the full run existed when this was written. What had run on the real embeddings by then: the 8-anchor
run of section 10 (positions 0 to 7), of which we looked at the structure of the record, the timings and, at
position 0 (a pilot anchor), the agreement of the K1 pattern gains with the pilot's; and `pilot_check.py`, which
reruns the pilot's 64 anchors with the pilot's own labels and reproduces numbers the review had already printed.

Section 5.2 lists, among the quantities recorded without a prediction, the variance of each tenth's height on the
patch. The code takes that variance after removing the height's least-squares chart-affine fit. That is how the
pilot computed the values the review quotes (0.8 to 1.05 for the best-read tenth, 0.17 to 0.18 for the worst-read),
and the text above did not say so. A code review before the full run found the gap. The code was not changed, and
no prediction or falsifier uses this quantity.
