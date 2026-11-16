# The linear-readout error split on ViT-B (d = 16)

For four labels, this run splits the held-out squared error of a ridge probe on the ViT-B embeddings into three
parts: what refitting an affine readout removes, what a flexible model of the residual removes beyond that, and the
rest. It then estimates that middle part per anchor and asks whether the curvature the best affine readout inherits
predicts where it is large. The paper cites it in Section 5 (refitting removes 30–32% at α = 100, none once tuned) and
in Appendix B, "The linear floor on ViT-B".

## Run

Code: `src/curvyprobes/experiments/linear_floor.py`, the calibration in `floor_calibration.py` (research-repository
commit 9f02e03). One call per label:

```bash
python -m curvyprobes floor --label calibration --out <dir> --budget reduced --threads 15
for L in mag_r photo_z smooth_fraction stellar_mass; do
  python -m curvyprobes floor --label $L --out <dir> --budget reduced --threads 15
done
```

The run took 2026-10-19 00:50 to 07:07 UTC on a remote CPU server, in two windows of 15 threads each. `--budget
reduced` is the cheaper of the code's two budgets (see Method notes); each record's `budget` field says which ran.

Inputs, each checked by sha256 (the code's default paths are `/path/to/data/...` placeholders): the ViT-B embedding
entry, the galaxy label table, the sealed d = 16 decoder geometry at the 512 anchors, ksplit's frozen point partition
(sha `9b2d4df2...`, not committed), the stored d = 16 summaries
(`results/reliability/reference_09_physics_probe_facing_split_d16.json`), the anchors' own labels
(`results/reliability/anchor_labels.npz`), and the tuned penalty α\* per label from
`curvature-experiment/results/review-robustness/records/11_review_robustness_vit_base.jsonl`. That α\* is 0.1 for
`mag_r` and `stellar_mass` and 0.001 for `photo_z` and `smooth_fraction`; it is not the nested α\* of the paper's
Appendix A.

Outputs in this directory: `floor.jsonl` (one row per label), `floor_<label>.json` (the same row),
`floor_<label>_arrays.npz` (per-anchor terms of each half) and `floor_calibration.json`. Three scripts under
`tools/floor/` add the rest:

- `python tools/floor/eq67_pod.py` writes `eq67.json` (the variance split and the eq. 7 plug-in). Read only; it ran on
  the remote server and its output path is a `/path/to/data/...` placeholder.
- `python tools/floor/ii_rank_pod.py` writes `ii_rank_check.json` (the rank of II at the anchors). Same conditions.
- `python tools/floor/alignment_calibration.py` writes `alignment_calibration.json` (a synthetic check, no galaxy data).

The tables below are read from these records. Equation, theorem and corollary numbers refer to an unpublished theory
note, "Geometric limits of affine probes: setup, proofs, and prior work" (2026-10-18).

## Terms

- R(f^): the out-of-fold mean squared error, over a seeded 5-fold partition of the label's finite rows, of the paper's
  probe (α = 100, `alpha100`) or the tuned probe (α\*, `alpha_star`).
- R_lin\*: the best affine readout, the smaller of near-OLS and a ridge whose α is chosen by inner cross-validation.
- R_flex: the best of near-OLS plus a kernel-ridge or kNN model of its residual.
- G^ = R_lin\* - R_flex, the floor estimate: error that a flexible readout removed and no affine readout we fitted did.
- Shares of R(f^): excess (R(f^) - R_lin\*, what OLS removes), floor (G^) and noise bound (R_flex). The noise bound
  bounds R_Bayes's share, that is noise and information the embedding lacks, from above in the population limit. This
  is eq. (5), R = sigma_irr^2 + G + ||p - p*||^2, with sigma_irr^2 bounded by R_flex.
- Intervals: a row bootstrap of the out-of-fold squared errors, 0.625th to 99.375th percentiles. They cover
  test-sample noise only; the fold-to-fold spread is in the records (`by_fold`).

## Caveats

G^ estimates the floor; it is not a guaranteed lower bound. In out-of-fold expectation G^ = G + ||p^_lin - p*||^2 -
(R_flex - R_Bayes). So G^ <= G holds only when the best affine readout's own fitting excess ||p^_lin - p*||^2 is at
most the flexible readout's excess R_flex - R_Bayes, or in the population limit with a consistent affine fit; R_flex
>= R_Bayes alone does not give it. That condition was not checked for these runs. What holds without it is that a
flexible readout reached lower held-out error than every affine readout we fitted, by the floor shares below. Where the
affine fitting excess is not zero, it sits inside the floor share, and the excess share understates the OLS-removable
part by as much.

R_flex is the smallest of several models scored on the same rows, which biases it low, so the noise bound is not
guaranteed for the reported statistic. The flag `bound_loose` is true for all four labels: R_flex still fell at the
last learning-curve step, so the flexible side biases G^ low. A G^ near 0 means no floor these readouts detect, never
G = 0.

The pooled 5-fold values carry the selection optimism of runtime ruling R1. The kernel ridge's (c, k) and the kNN k
were chosen on fold 0's training rows, which contain the test rows of folds 1-4, so R_flex is slightly optimistic there
and the pooled G^ slightly large. Fold 0's own split is free of it: its hyperparameters saw none of its test labels.

## The error split

The paper's numbers: refitting removes an excess share of 0.303–0.323 at α = 100 and -0.000 to +0.001 at α\*; the
flexible readout removes a further floor share of 0.124–0.179 at α\*.

| label | probe | R(f^) | excess share | floor share (estimate) | noise share (upper bound, population limit) |
|---|---|---|---|---|---|
| mag_r | alpha100 | 0.3235 | +0.310 [+0.298, +0.320] | +0.093 [+0.088, +0.098] | +0.597 [+0.585, +0.611] |
| mag_r | alpha_star | 0.2234 | +0.000 [+0.000, +0.000] | +0.135 [+0.127, +0.143] | +0.865 [+0.857, +0.873] |
| photo_z | alpha100 | 0.003221 | +0.323 [+0.316, +0.331] | +0.100 [+0.096, +0.104] | +0.577 [+0.569, +0.585] |
| photo_z | alpha_star | 0.00218 | +0.001 [-0.000, +0.002] | +0.147 [+0.141, +0.153] | +0.852 [+0.846, +0.858] |
| smooth_fraction | alpha100 | 0.02246 | +0.303 [+0.296, +0.311] | +0.125 [+0.120, +0.129] | +0.572 [+0.563, +0.581] |
| smooth_fraction | alpha_star | 0.01565 | -0.000 [-0.000, +0.001] | +0.179 [+0.172, +0.185] | +0.821 [+0.815, +0.828] |
| stellar_mass | alpha100 | 0.2512 | +0.312 [+0.304, +0.319] | +0.086 [+0.081, +0.090] | +0.603 [+0.595, +0.611] |
| stellar_mass | alpha_star | 0.1729 | +0.000 [+0.000, +0.000] | +0.124 [+0.118, +0.130] | +0.876 [+0.870, +0.882] |

Fold 0 alone:

| label | probe | excess share | floor share | noise share |
|---|---|---|---|---|
| mag_r | alpha100 | +0.291 [+0.267, +0.317] | +0.089 [+0.076, +0.101] | +0.620 [+0.594, +0.647] |
| mag_r | alpha_star | +0.000 [+0.000, +0.000] | +0.125 [+0.107, +0.142] | +0.875 [+0.858, +0.893] |
| photo_z | alpha100 | +0.310 [+0.293, +0.327] | +0.098 [+0.087, +0.109] | +0.591 [+0.574, +0.610] |
| photo_z | alpha_star | +0.001 [+0.000, +0.004] | +0.142 [+0.127, +0.157] | +0.856 [+0.842, +0.872] |
| smooth_fraction | alpha100 | +0.305 [+0.288, +0.324] | +0.124 [+0.113, +0.135] | +0.571 [+0.552, +0.589] |
| smooth_fraction | alpha_star | -0.000 [-0.000, +0.002] | +0.179 [+0.162, +0.194] | +0.821 [+0.806, +0.837] |
| stellar_mass | alpha100 | +0.317 [+0.301, +0.335] | +0.085 [+0.076, +0.094] | +0.597 [+0.579, +0.617] |
| stellar_mass | alpha_star | +0.000 [+0.000, +0.002] | +0.125 [+0.111, +0.138] | +0.875 [+0.861, +0.889] |

The readouts behind the split. "G^ by readout" is G^ with each flexible readout in turn. "curve a, full - a": R_lin\*'s
learning curve a + b/(n - p - 1), its asymptote a and R_lin\* on the full training folds less a. "R_flex last step": the
drop in R_flex's best residual model over its last learning-curve step, with its interval.

| label | R_lin* (readout) | R_flex (readout) | G^ [interval] | G^ by readout | curve a, full - a | R_flex last step |
|---|---|---|---|---|---|---|
| mag_r | 0.2234 (ridge_cv) | 0.1932 (ols_krr) | +0.03017 [+0.028, +0.032] | ols_krr +0.03017, ols_knn_euclidean +0.008033, ols_knn_cosine +0.008033, krr +0.0323, knn_euclidean -0.07882, knn_cosine -0.07882 | 0.222, +0.00137 | ols_krr 34588->69176: +0.00677 [+0.006, +0.008] (bound loose) |
| photo_z | 0.002179 (ridge_cv) | 0.001859 (ols_krr) | +0.0003206 [+0.000, +0.000] | ols_krr +0.0003206, ols_knn_euclidean +6.853e-05, ols_knn_cosine +6.853e-05, krr +0.0003525, knn_euclidean -0.0009202, knn_cosine -0.0009202 | 0.002165, +1.44e-05 | ols_krr 32014->64028: +8.06e-05 [+0.000, +0.000] (bound loose) |
| smooth_fraction | 0.01565 (near_ols) | 0.01285 (ols_krr) | +0.0028 [+0.003, +0.003] | ols_krr +0.0028, ols_knn_euclidean +0.0007722, ols_knn_cosine +0.0007722, krr +0.002963, knn_euclidean -0.005577, knn_cosine -0.005577 | 0.01554, +0.000115 | ols_krr 34588->69176: +0.000701 [+0.001, +0.001] (bound loose) |
| stellar_mass | 0.1729 (ridge_cv) | 0.1514 (ols_krr) | +0.02149 [+0.020, +0.023] | ols_krr +0.02149, ols_knn_euclidean +0.005088, ols_knn_cosine +0.005088, krr +0.02292, knn_euclidean -0.07083, knn_cosine -0.07083 | 0.1717, +0.00121 | ols_krr 31796->63592: +0.00503 [+0.004, +0.006] (bound loose) |

## Does the readout's curvature predict where the floor is?

Each half of ksplit's point partition gives a per-anchor floor G^_a. The local gate is the Spearman ρ between G^_a from
the two halves. The held-out test ranks the anchors by G^_a and fits a rank model on a baseline (in the paper's
description, local label variance, log patch radius, count and density), then adds one predictor; Δρ is the gain in
held-out Spearman. The primary predictor is the whitened ||K\*|| of the best affine readout (`K_star_w`). The design
note behind this run is exploratory but fixed its readings before the run; the paper reports this primary test as its
pre-registered linear-floor test. Intervals are percentiles of a 32-block bootstrap, 1.25th to 98.75th for the primary
labels `mag_r` and `photo_z`.

| label | local gate rho (P0 vs P1) | overlap | primary: whitened K* Δρ [interval] | reading |
|---|---|---|---|---|
| mag_r | +0.733 (ok) | 0.78 | -0.011 [-0.032, +0.011] (1.25-98.75) | no added value |
| photo_z | +0.641 (ok) | 0.78 | -0.002 [-0.078, +0.025] (1.25-98.75) | inconclusive |
| smooth_fraction | +0.835 (ok) | 0.78 | -0.013 [-0.029, +0.014] (2.5-97.5) | exploratory label: not read |
| stellar_mass | +0.765 (ok) | 0.78 | +0.001 [-0.009, +0.008] (2.5-97.5) | exploratory label: not read |

Every other predictor is exploratory, with an unadjusted interval and no reading. Geometry: the manifold's own
bending and the turning of the tangent space between neighbouring anchors. Readout: the curvature the best affine
readout inherits, and its normal share. Label structure (a control): the label's local gradient and its cross-fitted
Hessian. A `_w` suffix means the whitened metric.

| label | predictor | group | Δρ [interval, exploratory unless marked] |
|---|---|---|---|
| mag_r | ii_shape | geometry | +0.011 [-0.012, +0.032] |
| mag_r | turning | geometry | +0.013 [-0.019, +0.050] |
| mag_r | ii_full_w | geometry | -0.016 [-0.034, +0.015] |
| mag_r | turning_w | geometry | -0.008 [-0.023, +0.004] |
| mag_r | K_star | readout | +0.027 [-0.003, +0.055] |
| mag_r | K_star_shape | readout | +0.029 [-0.004, +0.059] |
| mag_r | K_star_sphere | readout | -0.002 [-0.015, +0.005] |
| mag_r | normal_share | readout | -0.003 [-0.013, +0.012] |
| mag_r | K_star_w | readout | -0.011 [-0.032, +0.011] primary |
| mag_r | normal_share_w | readout | -0.006 [-0.018, +0.022] |
| mag_r | grad_norm | label_structure_control | -0.002 [-0.016, +0.018] |
| mag_r | hess_xf | label_structure_control | +0.024 [-0.006, +0.048] |
| mag_r | grad_w_cos | label_structure_control | -0.000 [-0.010, +0.011] |
| mag_r | grad_norm_w | label_structure_control | -0.012 [-0.029, +0.009] |
| mag_r | hess_xf_w | label_structure_control | +0.002 [-0.029, +0.028] |
| mag_r | grad_w_cos_w | label_structure_control | -0.004 [-0.012, +0.001] |
| photo_z | ii_shape | geometry | +0.006 [-0.046, +0.046] |
| photo_z | turning | geometry | +0.013 [-0.043, +0.062] |
| photo_z | ii_full_w | geometry | -0.002 [-0.068, +0.025] |
| photo_z | turning_w | geometry | -0.000 [-0.038, +0.014] |
| photo_z | K_star | readout | -0.015 [-0.068, +0.021] |
| photo_z | K_star_shape | readout | -0.010 [-0.054, +0.014] |
| photo_z | K_star_sphere | readout | +0.008 [-0.031, +0.065] |
| photo_z | normal_share | readout | -0.025 [-0.076, +0.006] |
| photo_z | K_star_w | readout | -0.002 [-0.078, +0.025] primary |
| photo_z | normal_share_w | readout | +0.000 [-0.068, +0.036] |
| photo_z | grad_norm | label_structure_control | -0.017 [-0.053, +0.027] |
| photo_z | hess_xf | label_structure_control | +0.002 [-0.025, +0.012] |
| photo_z | grad_w_cos | label_structure_control | -0.009 [-0.060, +0.006] |
| photo_z | grad_norm_w | label_structure_control | -0.010 [-0.055, +0.011] |
| photo_z | hess_xf_w | label_structure_control | +0.020 [-0.019, +0.052] |
| photo_z | grad_w_cos_w | label_structure_control | -0.005 [-0.033, +0.014] |
| smooth_fraction | ii_shape | geometry | +0.001 [-0.018, +0.030] |
| smooth_fraction | turning | geometry | +0.032 [-0.003, +0.097] |
| smooth_fraction | ii_full_w | geometry | -0.016 [-0.032, +0.007] |
| smooth_fraction | turning_w | geometry | -0.008 [-0.016, +0.008] |
| smooth_fraction | K_star | readout | -0.015 [-0.036, +0.015] |
| smooth_fraction | K_star_shape | readout | -0.015 [-0.035, +0.012] |
| smooth_fraction | K_star_sphere | readout | +0.003 [-0.014, +0.011] |
| smooth_fraction | normal_share | readout | +0.023 [-0.005, +0.056] |
| smooth_fraction | K_star_w | readout | -0.013 [-0.029, +0.014] |
| smooth_fraction | normal_share_w | readout | +0.015 [-0.009, +0.055] |
| smooth_fraction | grad_norm | label_structure_control | +0.006 [-0.021, +0.027] |
| smooth_fraction | hess_xf | label_structure_control | +0.016 [-0.011, +0.049] |
| smooth_fraction | grad_w_cos | label_structure_control | +0.003 [-0.012, +0.023] |
| smooth_fraction | grad_norm_w | label_structure_control | -0.000 [-0.033, +0.046] |
| smooth_fraction | hess_xf_w | label_structure_control | +0.008 [-0.013, +0.068] |
| smooth_fraction | grad_w_cos_w | label_structure_control | -0.000 [-0.007, +0.003] |
| stellar_mass | ii_shape | geometry | +0.008 [-0.005, +0.026] |
| stellar_mass | turning | geometry | +0.003 [-0.013, +0.027] |
| stellar_mass | ii_full_w | geometry | +0.003 [-0.005, +0.013] |
| stellar_mass | turning_w | geometry | +0.002 [-0.004, +0.005] |
| stellar_mass | K_star | readout | -0.000 [-0.008, +0.006] |
| stellar_mass | K_star_shape | readout | +0.001 [-0.008, +0.006] |
| stellar_mass | K_star_sphere | readout | +0.022 [-0.002, +0.037] |
| stellar_mass | normal_share | readout | -0.006 [-0.022, +0.004] |
| stellar_mass | K_star_w | readout | +0.001 [-0.009, +0.008] |
| stellar_mass | normal_share_w | readout | -0.002 [-0.022, +0.006] |
| stellar_mass | grad_norm | label_structure_control | -0.002 [-0.008, +0.004] |
| stellar_mass | hess_xf | label_structure_control | -0.002 [-0.011, +0.001] |
| stellar_mass | grad_w_cos | label_structure_control | -0.005 [-0.017, -0.001] |
| stellar_mass | grad_norm_w | label_structure_control | +0.001 [-0.008, +0.011] |
| stellar_mass | hess_xf_w | label_structure_control | +0.001 [-0.010, +0.006] |
| stellar_mass | grad_w_cos_w | label_structure_control | -0.003 [-0.008, +0.001] |

By the anchor's own redshift (`photo_z`) and magnitude (`mag_r`) in quintiles: quintile edges, anchors per quintile,
and per quintile the mean local G^_a, the α = 100 probe's local excess and the local noise bound, averaged over the two
halves.

```text
mag_r by_redshift: edges [0.105, 0.148, 0.197, 0.247] n [97, 97, 97, 97, 97] G [0.0248, 0.0191, 0.0165, 0.0151, 0.0136] excess(alpha100) [0.1832, 0.1191, 0.0976, 0.085, 0.0749] noise bound [0.2168, 0.1209, 0.1015, 0.0931, 0.114]
mag_r by_magnitude: edges [17.623, 18.154, 18.534, 18.776] n [103, 102, 102, 102, 103] G [0.0245, 0.0184, 0.0166, 0.0161, 0.0155] excess(alpha100) [0.1965, 0.1118, 0.0939, 0.0829, 0.0784] noise bound [0.2204, 0.1363, 0.1084, 0.1202, 0.1228]
photo_z by_redshift: edges [0.105, 0.148, 0.197, 0.247] n [97, 97, 97, 97, 97] G [0.0002, 0.0002, 0.0002, 0.0002, 0.0003] excess(alpha100) [0.0014, 0.0012, 0.0013, 0.0015, 0.0019] noise bound [0.0018, 0.0017, 0.0018, 0.0018, 0.002]
photo_z by_magnitude: edges [17.623, 18.154, 18.534, 18.776] n [103, 102, 102, 102, 103] G [0.0002, 0.0002, 0.0002, 0.0003, 0.0003] excess(alpha100) [0.0016, 0.0014, 0.0015, 0.0015, 0.0014] noise bound [0.0017, 0.0018, 0.0018, 0.002, 0.0021]
smooth_fraction by_redshift: edges [0.105, 0.148, 0.197, 0.247] n [97, 97, 97, 97, 97] G [0.0019, 0.0018, 0.0014, 0.0015, 0.0012] excess(alpha100) [0.0076, 0.0061, 0.0045, 0.0047, 0.0039] noise bound [0.0121, 0.0104, 0.0083, 0.009, 0.0096]
smooth_fraction by_magnitude: edges [17.623, 18.154, 18.534, 18.776] n [103, 102, 102, 102, 103] G [0.0019, 0.0017, 0.0015, 0.0014, 0.0015] excess(alpha100) [0.008, 0.0064, 0.005, 0.0049, 0.0046] noise bound [0.0115, 0.0107, 0.0089, 0.0102, 0.0104]
stellar_mass by_redshift: edges [0.105, 0.148, 0.197, 0.247] n [97, 97, 97, 97, 97] G [0.0165, 0.0135, 0.0118, 0.013, 0.0141] excess(alpha100) [0.107, 0.0847, 0.072, 0.0707, 0.0767] noise bound [0.162, 0.1329, 0.1107, 0.11, 0.1202]
stellar_mass by_magnitude: edges [17.623, 18.154, 18.534, 18.776] n [103, 102, 102, 102, 103] G [0.0151, 0.0128, 0.0129, 0.0148, 0.015] excess(alpha100) [0.0964, 0.0805, 0.0807, 0.0826, 0.0764] noise bound [0.1432, 0.1256, 0.1171, 0.1352, 0.1381]
```

## Calibration on the arc family (Theorem 5)

A planted arc with known floor, in the real data's off-manifold noise scale (q, sigma_x below). Without noise in X, the
calibration's truth equals the closed form (21) to 1e-14 at every kappa, including G(pi/2) = 0.0048219 (23). Record:
`floor_calibration.json`.

```text
calibration: q 0.1224, sigma_x 0.00729
```

| case | G (truth) | G^ | R_Bayes (truth) | R_flex | G in interval | R_Bayes in interval | R_lin in interval |
|---|---|---|---|---|---|---|---|
| kappa0_clean | 0.00000 | -0.00004 | 0.01000 | 0.01004 | False | True | True |
| kappa0_noisy | 0.00000 | -0.00014 | 0.01005 | 0.01025 | False | False | True |
| kappa0.5_clean | 0.00004 | -0.00001 | 0.01000 | 0.01006 | False | True | True |
| kappa0.5_noisy | 0.00004 | -0.00011 | 0.01005 | 0.01011 | False | True | True |
| kappa1_clean | 0.00069 | 0.00064 | 0.01000 | 0.01011 | False | True | True |
| kappa1_noisy | 0.00071 | 0.00055 | 0.01005 | 0.01016 | False | True | True |
| kappa2_clean | 0.01451 | 0.01445 | 0.01000 | 0.01012 | True | True | True |
| kappa2_noisy | 0.01456 | 0.01435 | 0.01005 | 0.01042 | True | False | True |
| kappa3_clean | 0.10498 | 0.10537 | 0.01000 | 0.01009 | True | True | True |
| kappa3_noisy | 0.10502 | 0.10340 | 0.01005 | 0.01152 | False | False | True |

```text
varying arc: rho(G_a, kappa_a) +0.273, G by kappa tercile [0.002309058986478856, 0.0014592894012756365, 0.0068589436204789045]
whitening: OLS max diff 5.07e-13, G^_OLS diff 2.78e-17, near-OLS max diff 8.19e-06, ||II|| 2.000 -> 0.396, condition number 3.4e+03
```

G^ sits below G by the flexible readout's own excess over R_Bayes. On the arc that was about 1.5% of G at kappa = 2
and 3 with noise in X (kappa = 3: 0.10340 against 0.10502) and under 0.5% without it. At kappa <= 1, where the floor is
7e-4 or less, the shortfall was about 4e-5 to 1.6e-4 in absolute terms in both arms: 7 to 22% of the floor at
kappa = 1, and larger than the floor itself at kappa <= 0.5. At kappa = 3 without noise in X, G^ sat above G (0.10537
against 0.10498), by about the best affine readout's own excess there (4.8e-4). The intervals cover test-sample noise
only, not that bias, so the truth can lie outside them.

Under ruling R4 only the kNN residual models were calibrated. The kernel-ridge residual model is checked by unit tests
only. It enters R_flex through a minimum, so it can only lower R_flex, which can only raise G^ and lower the noise
bound; the calibration's downward bias does not cover it. The varying arc's rho(G^_a, kappa_a) = +0.27 is a weak but
positive check of the local design. The calibration does not measure the affine readout's own fitting excess, which
biases G^ high, so it does not show that G^ <= G.

## The label's variance split (eq. 6)

Var(Y) = Var(p*) + G + sigma_irr^2, as fractions of Var(Y) over the label's finite rows: captured by the best affine
readout (Var(Y) - R_lin\*), floor (G^, a lower bound only under the condition in Caveats) and noise bound (R_flex, an
upper bound in the population limit). Var(Y) from `eq67.json`.

| label | Var(Y) | captured | floor (estimate) | noise bound |
|---|---|---|---|---|
| mag_r | 0.66825 | 0.666 | 0.045 | 0.289 |
| photo_z | 0.0065498 | 0.667 | 0.049 | 0.284 |
| smooth_fraction | 0.048198 | 0.675 | 0.058 | 0.267 |
| stellar_mass | 0.48083 | 0.640 | 0.045 | 0.315 |

## In-sample plug-in of eq. 7

Var(Y) - c^T Sigma^+ c on all finite rows, against the out-of-fold R_lin\*. With noisy Y the plug-in is the total
optimal linear risk R_Bayes + G, in sample, so it is optimistic by construction (p = 768 coefficients).

| label | plug-in (in sample) | R_lin* (out of fold) | R_lin* above plug-in |
|---|---|---|---|
| mag_r | 0.21649 | 0.22339 | +0.031 |
| photo_z | 0.0021195 | 0.0021792 | +0.027 |
| smooth_fraction | 0.015225 | 0.015654 | +0.027 |
| stellar_mass | 0.16824 | 0.17289 | +0.027 |

## Local certificate (Corollary 3)

`ii_rank_check.json` holds the rank of the map A_x : N_x -> Sym^2, n -> <n, II_x>, at the 512 sealed anchors. The full
II has rank min / median / max 136 / 136 / 136 of 136, and the in-sphere II 136 / 136 / 136. The smallest over the
largest singular value is 0.0149 / 0.0197 / 0.0254 at the 5th / 50th / 95th percentile. At full rank the local
Hessian mismatch after optimising the normal coefficient, delta_2(x), is 0 at every anchor, so Corollary 3 certifies no
floor here. A floor on this representation is a global constraint (one ambient w serves all anchors), as in the theory
note's Section 5.

## Alignment calibration (Theorem 4, eq. 19)

The quadratic graph F_theta(u) = (u_1, u_2, u^T Q_theta u / 2), Q_theta = diag(cos theta, sin theta), U ~ N(0, I_2),
isometrically embedded in R^768, with target u_2^2 / 2 plus noise sigma = 0.1 and n = 20,000, run through
`global_split` at the reduced budget. Truth G = cos^2(theta) / 2. ||II|| is the manifold's bending at the origin, and
the curvature the in-sample OLS readout inherits there is ||K\*|| (truth sin theta).

| theta | G (truth) | G^ [interval] | ||II|| | ||K*|| (truth) |
|---|---|---|---|---|
| 0.000 | 0.5000 | 0.5001 [0.4636, 0.5355] | 1 | 0.013 (0.000) |
| 0.393 | 0.4268 | 0.4199 [0.3987, 0.4476] | 1 | 0.395 (0.383) |
| 0.785 | 0.2500 | 0.2521 [0.2403, 0.2639] | 1 | 0.708 (0.707) |
| 1.178 | 0.0732 | 0.0712 [0.0673, 0.0749] | 1 | 0.922 (0.924) |
| 1.571 | 0.0000 | -0.0000 [-0.0000, 0.0000] | 1 | 0.999 (1.000) |

## Scope

- Measured here: the three-term split of the probes' held-out error per label with its intervals, the variance split,
  the local floor's reproducibility across halves of the galaxies, and the primary reading.
- Not shown: that G^ is a lower bound on G (see Caveats); that a fitted mismatch statistic estimates the floor; that
  curvature magnitude causes the floor; that learned representations bend toward the labels; anything about
  classification.

## Method notes

`linear_floor.py` and `floor_calibration.py` hold the full method; `readout_predictors` there defines every predictor.
The choices that change how a number reads:

- **Reduced budget.** R1: the hyperparameters chosen in fold 0 are reused in folds 1-4. R2: the pure kernel ridge runs
  at the residual model's (c, k). R3: a 5 x 5 kernel grid with edge extension. R4: the calibration uses kNN residual
  models only. R5: two windows at 15 threads (the spec said 16).
- **Readouts.** Near-OLS is fitted once on all training rows; the kernel ridge (Nystroem RBF, `fit_kernel_residual`)
  and kNN (k by inner 5-fold CV) are fitted to its residual, and the prediction is near-OLS plus the residual model.
  The inner-CV ridge is sklearn `RidgeCV` with alpha in {10^-5, ..., 10^3} (9 values).
- **Learning curve.** Nested subsamples of 10k, 20k and 40k training rows (5 seeds) and the full training folds; a +
  b/(n - p - 1) fitted by least squares. The kernel ridge's last step is n/2 to full, kNN's 40k to full. The bound is
  flagged loose when the lower end (0.625th percentile) of that drop's interval is above 0.
- **Bootstrap.** The minimum choices (R_lin\*, R_flex) are redone in every replicate.
- **Local terms.** On each half, that half's best affine readout and best residual model; G^_a, the local excess and
  the local noise bound are means over the anchor's panel neighbours with a finite label in that half. The overlap 0.78
  is ksplit's `eval_overlap` "same_part" on its frozen split, recomputed.
- **Held-out test.** `rank_ridge_score` (alpha = 1) over 10 halvings x 2 directions x 2 halves = 40 scorings, skipping
  a scoring with fewer than 7 anchors on a side; Δρ is the mean over the scorings. Its bootstrap reweights the 32
  blocks with everything refitted; undefined draws are counted and left out of the percentiles.
- **Reading rule.** The spec's "its Δρ interval excludes 0" is read as the lower end above 0 (an interval below 0 has its
  upper end below 0.02 and reads "no added value"). Otherwise "no added value" if the upper end is below 0.02, else
  "inconclusive"; "not interpretable" comes first if the gate fails.
- **Checks.** The stored geometry passes `split_columns`' checks (`JT_xhat_max`, `II_rad_vs_minus_g_max_rel`) and the
  check ||image|| = 1, each to 1e-6, and `readout_predictors` stops if `split_columns`' ||K|| disagrees with `k_norm`.
- **Arc calibration.** sigma_y = 0.1 (R_Bayes = 0.01 without noise in X), kappa in {0, 0.5, 1, 2, 3} without and with
  noise, n = 86,471, embedded by a seeded random isometry R^2 -> R^768. The isotropic noise in X is scaled by the real
  data's off-manifold ratio q, computed without labels from the panels' variance outside their top 16 principal
  directions. The truth comes
  from quadrature (400 Gauss-Legendre nodes; with noise, 4,001 latent points on 10^6 draws). The varying arc has
  kappa(t) = 3 (1 + t) / 2 and 512 seeded anchors. The whitening check runs on the noisy kappa = 2 arc: OLS
  (near_ols with its ridge set to 0) is tested at 1e-8, and near-OLS's difference is reported, since its numerical
  ridge (1e-8 x trace) is not affine invariant.
- **Seeds.** linear_floor 20261019 (offsets: folds 0, subsample 1, inner CV 2, landmarks 3, kernel CV 4, distance pairs
  5, bootstrap 6, blocks 7; per outer fold + 1000 (f + 1); side s + 50,000 (s + 1)); floor_calibration 20261020; the
  permutations of ksplit's split and halvings are ksplit's.
