# Pre-registration: review checks for the camera-ready, ViT-B

Written 2026-11-14, before any label is read for parts 2, 3 and 5. Committed alone. Parts 1 and 4 commit computations
that exist already and carry no forecast. Plan: an internal planning note (not published).

## 1. The question

A reviewer says Figure 1 is a parabola. With the intercept refit, the local error of the surrogate is
SSE(t) = ||r0 - t q_c||^2, and removing or reversing part of a least-squares solution always hurts. The owner's answer
is that the condition for keeping the probe's inherited bending to beat removing it need not hold in every
neighbourhood. The owner's fifth experiment makes it a test: find the neighbourhoods where the sheet's bending, as the
probe inherits it, does not line up with the label's curvature after denoising, and check that removing the bending
(t = 0) beats keeping it (t = 1) there.

Least squares has nothing to say about which neighbourhoods those are. So we measure the misalignment on one half of
each patch and score keep against remove on the other half, with a probe that never saw the scored rows. If the
misaligned half-A anchors are where t = 0 wins on half B, the per-neighbourhood outcome is set by geometry measured on
independent data, and a parabola does not explain it.

## 2. Terms

- **Anchor, patch.** The committed 512 ViT-B anchors (the `anchor_idx` of the stored geometry) and each anchor's 2,048
  nearest neighbours (`knn_panel` on the row-normalised embeddings).
- **Frame and chart.** The orthonormal tangent frame Q of the decoder Jacobian J = QR at the anchor
  (`local_fit._ii_on`); a neighbour's chart coordinates are u = Q^T (x - x0). Hessians are written in `sym_flatten`
  coordinates, so the paper's g-inner product is the dot product. This is a linear change of the paper's chart
  u = g^-1 J^T (x - x0); fitted functions, residuals and inner products do not change.
- **Weight split.** For a weight w at an anchor: w_T = Q Q^T w, w_N = w - w_T, w_rad = (w_N . x_hat) x_hat with x_hat
  the decoder image normalised, w_S = w_N - w_rad. K_S = <w_S, II^S> is the probe's in-sphere bending, K_sph = <w_rad,
  II> its sphere term, K = K_S + K_sph (`probe_facing.split_columns`: `pf_tan`, `pf_rad`, `pf_full`).
- **Probe.** Ridge on the 768 coordinates at α = 100 or at α* (0.316 for all four labels on ViT-B; `alpha_star` of
  `curvature-experiment/results/alpha-star/records/12_alpha_select_vit_base.jsonl`). The **full fit** uses every
  finite row. The **fold fits** use the paper's five folds over the finite rows (KFold, seed 20260902), one penalty for
  all folds, as `normal_scaling_controls.fold_fits`.
- **Held out.** Each neighbour is scored with the fold fit that excluded it: its base, its bending term and the
  intercept come from that fit. This is `oof:S_model` of the committed geom-control run.
- **Keep against remove.** On a set of rows S of a patch, base_i = b + (w_T + w_rad) . x_i and q_i = 1/2 u_i^T K_S u_i
  with b and w from the fit that scores row i. r0 = y - base and q are centred over S (the intercept refit). Then
  D_S = SSE(0) - SSE(1) = 2 <r0, q> - ||q||^2, exactly, and **t = 0 wins on S iff D_S < 0**.
- **Halves.** `hessian_denoise.random_halves` with seed 20260913: half A is the first 1,024 positions of each anchor's
  permutation, half B the other 1,024. Only the label's finite rows of a half are used; a half with fewer than 306
  finite rows (twice the 153 coefficients) leaves the anchor out for that label.
- **Label curvature on a set of rows.** The least-squares chart quadratic of y on the rows (`quad_design`), its
  Hessian H_hat, and the HC2 sandwich covariance of the Hessian coefficients, Sigma = sum_i r_i^2 / (1 - l_ii) m_i
  m_i^T (theory report B, P1). The floor of any quadratic form Q of H_hat is tr(Q Sigma), so ||H||^2 is estimated by
  ||H_hat||^2 - tr(Sigma) and the share in a band of patterns by its own band floor.
- **R.** R_hat = H_hat - K_sph, the label's curvature after the sphere term that the intervention keeps in its base.
- **Alignment (the owner's statistic).** c = <R_hat, K_S> / (sqrt(||R_hat||^2 - tr Sigma) ||K_S||). Undefined where
  ||R_hat||^2 - tr Sigma <= 0; such anchors are left out of the quintiles and counted.
- **Weak share (probe-free).** The 136 bending patterns at the anchor are the right singular vectors of the in-sphere
  second fundamental form, strongest first (`local_fit.ii_frames(radial=True, traceless=False)`); the weak band is the
  36 weakest (stage R1's band). s = (||V_weak^T H_hat||^2 - tr(V_weak^T Sigma V_weak)) / (||H_hat||^2 - tr Sigma). It
  uses no probe weight. A tensor with no preferred pattern has s = 36/136 = 0.26.
- **Random direction of matched strength.** Per anchor a vector v uniform on the unit sphere of the in-sphere normal
  space (orthogonal to Q and x_hat; stream [20261117, anchor position]), K_v = <v, II^S> rescaled so ||K_v|| = ||K_S||.
- **Γ family.** On a set of rows, with the full fit's weight:
  - Γ = 2 <H_hat, K> - ||K||^2, the whole-K condition (hess-denoise's `gamma_full`);
  - Γ_S = 2 <R_hat, K_S> - ||K_S||^2, the shape-term condition of Section 3 (the intervention's own);
  - Γ_S,spread = 2 <h, q> - ||q||^2 with h_i = 1/2 u_i^T R_hat u_i and q as above, both centred over the rows: the same
    tensors weighted by the patch's actual spread of chart coordinates instead of equally;
  - D, the exact data-side difference above.
  On the same rows D - Γ_S,spread = 2 <r0 - h, q>, the part of the readout's error that the bend absorbs beyond the
  label's chart curvature (the label's linear part and the base's own curvature beyond the sphere term).
  t_hat = <R_hat, K_S> / ||K_S||^2 is the size-aware form (Γ_S = ||K_S||^2 (2 t_hat - 1)).
- **Standard error of Γ on a half.** se = 2 sqrt(k^T Sigma k), k the packed K: Γ is linear in H_hat.
- **Linear twin.** The label's α* full fit plus its residuals over the finite rows in a random order (seed 20261115);
  its probes are refit at the same penalties. A twin is linear in the embedding, so its curvature on the sheet is the
  bending of a linear readout.
- **Within-patch permutation.** Per anchor the label's values are permuted among the patch's finite rows (stream
  [20261116, anchor position]), the halves kept. The permuted label has no curvature; its Γ is noise around -||K||^2.
- **Interval.** 2.5 to 97.5 percentiles over 2,000 resamples of the 32 overlap blocks of the anchors (`anchor_blocks`,
  seed 20260930). Group memberships (quintiles, terciles) are fixed on the full sample; resampling recomputes shares
  and medians within them.
- **Pooled.** The mean over the four labels of a per-label statistic, its interval from the same block resamples.

## 3. What was seen before this file

Committed records only; no label was read for this run.

- `curvature-experiment/results/geom-control/records/09_physics_normal_scaling_controls_{alpha100,alphastar}_vit_base_d16.npz`:
  t = 0 wins on the full patch at 2.5, 0.8, 10.4, 3.7% of anchors in sample (`S_model`) and 2.5, 0.8, 10.5, 3.7% held
  out (`ctl:oof:S_model`) at α = 100; 3.9, 1.0, 1.8, 3.9% and 3.5, 0.8, 1.8, 3.7% at α*. Labels in the order r-band
  magnitude, photometric redshift, smooth fraction, stellar mass. Held out and in sample differ by at most 0.4 points.
- From the same arrays, the **same-patch** version of the owner's test, which is circular: quintiles of the plain
  (not denoised) full-patch cosine `align_cos_tan` against held-out t = 0 wins on the same patch. Bottom minus top
  quintile: +0.087, +0.029, +0.214, +0.126 at α = 100 (pooled +0.114) and +0.107, +0.039, +0.068, +0.059 at α*
  (pooled +0.068). Spearman of the full-patch `dec_t_star` with t*: +0.30 to +0.61.
- `curvature-experiment/results/hess-denoise/TABLE.md` section 4, ViT-B: Γ > 0 at 0.92, 0.90, 0.95, 0.87 of anchors at
  α = 100 and 0.90, 0.96, 0.97, 0.87 at α*; noise share of ||H||^2 about half on the full patch.
- `curvature-experiment/results/real-r1/README.md`: at α* the probe captures 0.65 to 0.72 of a label's curvature in
  the 16 strongest patterns and 0.47 to 0.52 in the 36 weakest.

## 4. Inputs and checks that gate reading any result

Inputs: ViT-B embeddings (`physics/vit_base_test.parquet` of the pinned snapshot), the label table (sha256
`60f2f82e…`, opened once inside the run), the stored seed-0 geometry
`/path/to/data/effdim/probe-facing-out/probe-facing/09_probe_facing_geometry_d16.npz` (sha256 in
`curvature-experiment/results/geom-control/inputs.SHA256SUMS`), the alpha-select record above.

The run stops, and nothing is read, unless:

1. the paper's out-of-fold R² (α = 100, and the record's five fold penalties at α*) equals the alpha-select record's
   `oof_r2_at_100` and `oof_r2` to 1e-6 for every label;
2. on the full patch, the in-sample `S_model` and held-out `ctl:oof:S_model` sums `eq`, `qq` equal the committed
   geom-control arrays to 1e-8 relative at every anchor, both penalties, four labels;
3. the full-patch Γ > 0 share equals hess-denoise's ViT-B value to 0.002 in every cell;
4. the stored geometry's anchors equal the committed draw.

## 5. Part 5 and 2: the owner's test, made decisive (confirmatory)

Per label and penalty (8 cells). Selection on half A only; test on half B only, held out.

- **Statistic.** Δ = (share of anchors with D_B < 0 among the bottom quintile of c_A) minus (the same share among the
  top quintile of c_A). Quintiles over the anchors with c_A defined.
- **Bars, each at each penalty, on the pooled Δ:**
  - B1: pooled Δ has its interval above zero;
  - B2 (null 1, twins): pooled Δ minus the twins' pooled Δ (the same selection and test with the twin as the label)
    has its interval above zero;
  - B3 (null 2, random direction): pooled Δ minus the pooled Δ of the same test with c_A computed against K_v in place
    of K_S has its interval above zero.
  The owner's statement holds at a penalty if B1, B2 and B3 all hold there. Per-label Δ's are reported with their
  intervals and are not bars.
- **Also reported, not bars:** the reverse split (select on B, test on A, with the held-out D_A); the base rate of
  D_B < 0 for labels and twins; Spearman of c_A with t*_B = <r0, q>_B / ||q||^2_B; the same contrast with t_hat_A in
  place of c_A; and the same-half contrast (select and test on A), labelled circular and never read as the result.

**Forecast.**

| | α = 100 | α* |
|---|---|---|
| base rate of D_B < 0, labels | 3 to 15% (smooth fraction highest, redshift lowest) | 2 to 8% |
| base rate, twins | under the labels' in at least 3 of 4 | same |
| pooled Δ | +0.08 (80% range +0.03 to +0.14) | +0.05 (+0.01 to +0.10) |
| B1 holds | 75% | 60% |
| B2 holds (twins' pooled Δ within ±0.04 of 0) | 70% | 50% |
| B3 holds (random-direction pooled Δ within ±0.03 of 0) | 70% | 55% |
| per label, interval above zero | smooth fraction 85%, magnitude 50%, stellar mass 50%, redshift 25% | 30 to 45% each |
| same-half pooled Δ larger than the A to B one | 80% | 80% |
| reverse split's pooled Δ within 0.04 of the forward one | 75% | 75% |

## 6. The probe-free version (secondary, confirmatory)

Same design with the weak share s_A in place of c_A, top quintile (most weakly bent curvature) minus bottom quintile.
Bar B4: pooled Δ_s has its interval above zero. Forecast: pooled Δ_s about +0.02 (−0.02 to +0.06); B4 holds with 30%
at α = 100 and 25% at α*. If it holds, the probe-free view picks the same neighbourhoods; if not, the misalignment
that matters is with the probe's own weight, not with the sheet's weak patterns alone.

## 7. Part 2: are the Γ < 0 anchors real, and where does Γ part from D? (secondary)

Per label and penalty, Γ (whole K) and Γ_S computed on half A and on half B separately, with the full fit's weight.

1. **Reproducibility against the within-patch permutation.** Spearman of t_hat_A with t_hat_B over anchors, for the
   label and for its within-patch permutation. Bar B5: the label's minus the permutation's has its interval above
   zero, pooled. Forecast: the label's 0.3 to 0.5, the permutation's within ±0.1; B5 holds with 90%.
2. **More negatives than noise allows.** The share of anchors with Γ_A < -se_A and Γ_B < -se_B. If every anchor's
   true Γ were non-negative and the halves' errors Gaussian and independent, this share is at most
   0.1587^2 = 0.025. Bar B6: the pooled share's lower interval end exceeds 0.025. Forecast: pooled share about 0.03
   (0.015 to 0.05), stellar mass the highest; B6 holds with 35% at either penalty. The same share is reported for
   Γ_S. It is not a test for the permuted label, whose true Γ is -||K||^2 < 0 at every anchor.
3. **Held-out link.** The share of anchors with D_B < 0 among those with Γ_A < 0, minus the share among Γ_A >= 0, for Γ
   and for Γ_S. Forecast: positive, +0.05 to +0.20 pooled, interval above zero at α = 100 (70%) and at α* (55%).
4. **The chain, full patch, same rows, full fit.** The share of anchors negative for Γ, Γ_S, Γ_S,spread and D, and
   the per-anchor sign agreement of consecutive links. The first equals hess-denoise's (gate check 3) and the last the
   committed `S_model` share. Forecast, descriptive: Γ_S within 0.05 of Γ in every cell; Γ_S,spread between Γ_S and D
   in at least 5 of 8 cells (50%); the absorbed term D - Γ_S,spread has median of either sign. Also on half B with the
   held-out weights for D, to compare with the held-out result.

## 8. Part 3: physics by neighbourhood type (secondary)

For each anchor, the mean over its finite neighbours of the catalogue's r-band magnitude, photometric redshift and
smooth fraction (the neighbourhood's type; per-galaxy values do not reproduce, split-half rho about 0.33,
`results/nlgain/README.md`). Terciles of each over the 512 anchors. Per label, penalty and variable, the top minus
bottom tercile of:

- the floor-corrected mismatch ||H_hat - K||^2 - tr Sigma (median), full patch;
- Γ (median), full patch;
- capture = Γ / (||H_hat||^2 - tr Sigma) (median, scale-free), full patch;
- the share of anchors where t = 0 wins held out on the full patch.

24 cells per quantity (3 variables, 4 labels, 2 penalties). Forecast: the two raw quantities move with the label's own
local variance, so their contrasts are large where the binning variable tracks the label's spread (redshift for
photometric redshift, magnitude for magnitude and stellar mass) and say little about geometry; capture's contrasts
are within ±0.05 in most cells, with at most 6 of 24 intervals excluding zero (60%); the t = 0 share's contrasts have
at most 4 of 24 intervals excluding zero (65%). A null on capture and on the t = 0 share is reported as a null: the
probe follows a label's curvature about equally well in every kind of neighbourhood we can name from the catalogue.

## 9. Part 4: the shrinkage numbers (no forecast; a reproduction)

Theory report A, Proposition 6, computed on ViT-B with scripts that were not kept: calibration slopes of y on the
out-of-fold prediction 1.334, 1.323, 1.280, 1.323 at α = 100 and 1.010, 1.006, 1.007, 1.006 at α*; in local-PCA
frames (top 16 principal directions of each patch), ||w_N|| shrinks by 5.9, 6.6, 5.9, 6.5 from α* to α = 100, ||w_T||
by 1.4, 1.6, 1.2, 1.5 and the predictions by 1.3; 98% of ||w|| is normal to the local chart at α* and 74 to 85% at
α = 100. Definitions used here: the slope is least squares of y on the paper's out-of-fold prediction
(`oof_predictions_finite` at α = 100; `oof_fold_alphas` at the committed fold penalties at α*); w is the full fit at
α = 100 and at the median of the five fold penalties; shrinkage of a part is the median over anchors of its norm at
α* over its norm at α = 100; the prediction shrinkage is the ratio of the standard deviations of X w over the finite
rows; the normal fraction is the median over anchors of ||w_N|| / ||w||. The same in the decoder's tangent frame, and
the ratio of median ||K|| (2.13, 2.25, 1.88, 2.17 in the split records). Where a number differs from report A's, the
definition is the first suspect and the README says so.

## 10. Part 1 (no forecast)

The additive test's summaries (`/path/to/data/effdim/curv-additive/summaries/`) and scripts, unchanged in their
numbers, brought into the repository as its report's section 12 lists.

## 11. What each outcome would mean

- **B1 to B3 hold at a penalty.** Where the label's curvature on one half does not line up with the probe's bending,
  removing the bending fits the other half better, more often than where it lines up, and neither a label with no
  curvature beyond a linear readout nor a random bend of the same size shows this. The per-neighbourhood answer is
  geometry, predictable from independent rows.
- **B1 holds, B2 fails.** The selection works for twins too, so it picks up something that a linear label also has
  (for example where the decoder's quadratic and the probe's own normal readout disagree, or where the patch is noisy),
  and the evidence against "just OLS" is weaker than the owner hopes. Reported as such.
- **B1 fails.** Misalignment on half A does not predict keep against remove on half B. The per-anchor misalignment is
  then too noisy at 1,024 rows to locate the neighbourhoods, and the argument rests on the share of held-out t = 0
  wins alone.
- **B5 holds, B6 fails.** The anchor-to-anchor variation of Γ reproduces, but Γ < 0 at single anchors cannot be told
  from noise; "a single Γ < 0 proves nothing" stays the right sentence.

## 12. What this run cannot show

- Other encoders, decoders or patch sizes; one decoder (seed 0, width 250, d = 16).
- A causal effect of curvature on accuracy; the test is predictive across halves.
- Independence across anchors: neighbourhoods overlap (each galaxy is in about twelve), which the block bootstrap
  addresses only approximately.
- The halves are not fully independent samples of a neighbourhood: they share the anchor and the probe's full-fit
  weight (fitted once on 86,471 rows, of which a half is 1.2%).

## 13. Order of work

1. This file, committed alone.
2. Code and unit tests; a label-free smoke run.
3. The pod run from a clean tree, after which no constant here changes.
4. Summary, README (each forecast against its outcome, failed ones as failed), notebook 10.7, tag `review-checks-run`
   at the records commit.
