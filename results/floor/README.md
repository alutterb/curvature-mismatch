# The linear-readout error split on ViT-B (d = 16): what least squares removes, what no affine readout can, what geometry explains

Spec: an internal design note (2026-10-17; exploratory; the readings fixed
before the run), from an internal theory note.
Theory alignment (owner decision 2026-10-19: add all five) against the white paper "Geometric limits of
affine probes: setup, proofs, and prior work" (2026-10-18; shared by the owner, not in the repo). Code: commit 9f02e03.
Pod run: 2026-10-19 00:50 to 07:07 UTC, CPU, budget reduced (rulings R1-R4 and the two-window layout R5, approved by the owner on 2026-10-18), 15 threads per window.

Per label: R(f^) of the paper's probe (alpha = 100) and of the tuned probe (alpha*), R_lin* (the best affine readout:
the smaller of near-OLS and the inner-CV ridge), R_flex (the best of near-OLS plus a kernel-ridge or kNN model of its
residual). Shares of R(f^): excess (OLS-removable), floor G^ / R(f^) (what no affine readout we fitted removed; an
estimate of G, see below), noise bound R_flex / R(f^) (an upper bound on R_Bayes's share in the population limit: noise
and information the embedding lacks; R_flex is the smallest of several models scored on the same rows, which biases it
low, so for the reported statistic the bound is not guaranteed). This is the white paper's eq. (5), R = sigma_irr^2 + G
+ ||p - p*||^2, with sigma_irr^2 bounded by R_flex. Intervals: row bootstrap of the out-of-fold squared errors
(test-sample noise only; the fold-to-fold spread is in the records), 0.625th to 99.375th percentiles. A G^ near 0 means
"no floor detectable by these readouts", never "G = 0". The flag "bound_loose" is true for all four labels: R_flex still
fell at the last learning-curve step, so the flexible side biases G^ low.

G^ is an estimate of the floor, not a guaranteed lower bound (corrected 2026-10-24, an internal note, M3). In
out-of-fold expectation G^ = G + ||p^_lin - p*||^2 - (R_flex - R_Bayes), so G^ <= G holds only when the best affine
readout's own fitting excess ||p^_lin - p*||^2 is at most the flexible readout's excess R_flex - R_Bayes, or in the
population limit with a consistent affine fit. R_flex >= R_Bayes alone does not give it. That condition has not been
checked for these runs. What holds without it is that a flexible readout reached lower held-out error than every affine
readout we fitted, by the floor shares below. The same affine fitting excess is error an affine readout could remove,
so where it is not zero it sits inside the floor share, and the excess share understates the OLS-removable part by as
much.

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

Fold 0 alone (free of R1's selection optimism; plan review F1):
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

| label | R_lin* (readout) | R_flex (readout) | G^ [interval] | G^ by readout | curve a, full - a | R_flex last step |
|---|---|---|---|---|---|---|
| mag_r | 0.2234 (ridge_cv) | 0.1932 (ols_krr) | +0.03017 [+0.028, +0.032] | ols_krr +0.03017, ols_knn_euclidean +0.008033, ols_knn_cosine +0.008033, krr +0.0323, knn_euclidean -0.07882, knn_cosine -0.07882 | 0.222, +0.00137 | ols_krr 34588->69176: +0.00677 [+0.006, +0.008] (bound loose) |
| photo_z | 0.002179 (ridge_cv) | 0.001859 (ols_krr) | +0.0003206 [+0.000, +0.000] | ols_krr +0.0003206, ols_knn_euclidean +6.853e-05, ols_knn_cosine +6.853e-05, krr +0.0003525, knn_euclidean -0.0009202, knn_cosine -0.0009202 | 0.002165, +1.44e-05 | ols_krr 32014->64028: +8.06e-05 [+0.000, +0.000] (bound loose) |
| smooth_fraction | 0.01565 (near_ols) | 0.01285 (ols_krr) | +0.0028 [+0.003, +0.003] | ols_krr +0.0028, ols_knn_euclidean +0.0007722, ols_knn_cosine +0.0007722, krr +0.002963, knn_euclidean -0.005577, knn_cosine -0.005577 | 0.01554, +0.000115 | ols_krr 34588->69176: +0.000701 [+0.001, +0.001] (bound loose) |
| stellar_mass | 0.1729 (ridge_cv) | 0.1514 (ols_krr) | +0.02149 [+0.020, +0.023] | ols_krr +0.02149, ols_knn_euclidean +0.005088, ols_knn_cosine +0.005088, krr +0.02292, knn_euclidean -0.07083, knn_cosine -0.07083 | 0.1717, +0.00121 | ols_krr 31796->63592: +0.00503 [+0.004, +0.006] (bound loose) |

| label | local gate rho (P0 vs P1) | overlap | primary: whitened K* Δρ [interval] | reading |
|---|---|---|---|---|
| mag_r | +0.733 (ok) | 0.78 | -0.011 [-0.032, +0.011] (1.25-98.75) | no added value |
| photo_z | +0.641 (ok) | 0.78 | -0.002 [-0.078, +0.025] (1.25-98.75) | inconclusive |
| smooth_fraction | +0.835 (ok) | 0.78 | -0.013 [-0.029, +0.014] (2.5-97.5) | exploratory label: not read |
| stellar_mass | +0.765 (ok) | 0.78 | +0.001 [-0.009, +0.008] (2.5-97.5) | exploratory label: not read |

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

mag_r by_redshift: edges [0.105, 0.148, 0.197, 0.247] n [97, 97, 97, 97, 97] G [0.0248, 0.0191, 0.0165, 0.0151, 0.0136] excess(alpha100) [0.1832, 0.1191, 0.0976, 0.085, 0.0749] noise bound [0.2168, 0.1209, 0.1015, 0.0931, 0.114]
mag_r by_magnitude: edges [17.623, 18.154, 18.534, 18.776] n [103, 102, 102, 102, 103] G [0.0245, 0.0184, 0.0166, 0.0161, 0.0155] excess(alpha100) [0.1965, 0.1118, 0.0939, 0.0829, 0.0784] noise bound [0.2204, 0.1363, 0.1084, 0.1202, 0.1228]
photo_z by_redshift: edges [0.105, 0.148, 0.197, 0.247] n [97, 97, 97, 97, 97] G [0.0002, 0.0002, 0.0002, 0.0002, 0.0003] excess(alpha100) [0.0014, 0.0012, 0.0013, 0.0015, 0.0019] noise bound [0.0018, 0.0017, 0.0018, 0.0018, 0.002]
photo_z by_magnitude: edges [17.623, 18.154, 18.534, 18.776] n [103, 102, 102, 102, 103] G [0.0002, 0.0002, 0.0002, 0.0003, 0.0003] excess(alpha100) [0.0016, 0.0014, 0.0015, 0.0015, 0.0014] noise bound [0.0017, 0.0018, 0.0018, 0.002, 0.0021]
smooth_fraction by_redshift: edges [0.105, 0.148, 0.197, 0.247] n [97, 97, 97, 97, 97] G [0.0019, 0.0018, 0.0014, 0.0015, 0.0012] excess(alpha100) [0.0076, 0.0061, 0.0045, 0.0047, 0.0039] noise bound [0.0121, 0.0104, 0.0083, 0.009, 0.0096]
smooth_fraction by_magnitude: edges [17.623, 18.154, 18.534, 18.776] n [103, 102, 102, 102, 103] G [0.0019, 0.0017, 0.0015, 0.0014, 0.0015] excess(alpha100) [0.008, 0.0064, 0.005, 0.0049, 0.0046] noise bound [0.0115, 0.0107, 0.0089, 0.0102, 0.0104]
stellar_mass by_redshift: edges [0.105, 0.148, 0.197, 0.247] n [97, 97, 97, 97, 97] G [0.0165, 0.0135, 0.0118, 0.013, 0.0141] excess(alpha100) [0.107, 0.0847, 0.072, 0.0707, 0.0767] noise bound [0.162, 0.1329, 0.1107, 0.11, 0.1202]
stellar_mass by_magnitude: edges [17.623, 18.154, 18.534, 18.776] n [103, 102, 102, 102, 103] G [0.0151, 0.0128, 0.0129, 0.0148, 0.015] excess(alpha100) [0.0964, 0.0805, 0.0807, 0.0826, 0.0764] noise bound [0.1432, 0.1256, 0.1171, 0.1352, 0.1381]

calibration: q 0.1224, sigma_x 0.00729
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
varying arc: rho(G_a, kappa_a) +0.273, G by kappa tercile [0.002309058986478856, 0.0014592894012756365, 0.0068589436204789045]
whitening: OLS max diff 5.07e-13, G^_OLS diff 2.78e-17, near-OLS max diff 8.19e-06, ||II|| 2.000 -> 0.396, condition number 3.4e+03

The pooled 5-fold values carry ruling R1's selection optimism: the kernel ridge's (c, k) and the kNN k were chosen
on fold 0's training rows, which contain the test rows of folds 1-4, so R_flex is slightly optimistic there and the
pooled G^ slightly large; fold 0's own split (its hyperparameters saw none of its test labels) is free of that optimism
(plan review F1).

## The label's variance split (white paper eq. 6)

Var(Y) = Var(p*) + G + sigma_irr^2, estimated as: captured by the best affine readout (Var(Y) - R_lin*), floor (G^, an
estimate, a lower bound only under the condition above), noise and missing information (R_flex, an upper bound in
the population limit). Fractions of Var(Y); Var(Y) over the label's
finite rows (`results/floor/eq67.json`, from `tools/floor/eq67_pod.py`).

| label | Var(Y) | captured | floor (estimate) | noise bound |
|---|---|---|---|---|
| mag_r | 0.66825 | 0.666 | 0.045 | 0.289 |
| photo_z | 0.0065498 | 0.667 | 0.049 | 0.284 |
| smooth_fraction | 0.048198 | 0.675 | 0.058 | 0.267 |
| stellar_mass | 0.48083 | 0.640 | 0.045 | 0.315 |

## In-sample plug-in of eq. 7

Var(Y) - c^T Sigma^+ c on all finite rows (with noisy Y this is the total optimal linear risk R_Bayes + G, in sample),
against the out-of-fold R_lin*. The plug-in is optimistic by construction (in-sample fit, p = 768 coefficients).

| label | plug-in (in sample) | R_lin* (out of fold) | R_lin* above plug-in |
|---|---|---|---|
| mag_r | 0.21649 | 0.22339 | +0.031 |
| photo_z | 0.0021195 | 0.0021792 | +0.027 |
| smooth_fraction | 0.015225 | 0.015654 | +0.027 |
| stellar_mass | 0.16824 | 0.17289 | +0.027 |

## Local certificate (white paper Corollary 3)

Rank of the map A_x : N_x -> Sym^2, n -> <n, II_x>, at the 512 sealed anchors (`results/floor/ii_rank_check.json`,
from `tools/floor/ii_rank_pod.py`): full II rank min / median / max 136 / 136 / 136 of 136; in-sphere II
136 / 136 / 136; smallest over largest singular value (5th / 50th / 95th percentile)
0.0149 / 0.0197 / 0.0254. At full rank the local Hessian mismatch after optimising the normal
coefficient, delta_2(x), is 0 at every anchor, so Corollary 3 certifies no floor here; a floor on this representation is
a global constraint (one ambient w for all anchors), as in the white paper's Section 5.

## Alignment calibration (white paper Theorem 4, eq. 19)

The quadratic graph F_theta(u) = (u_1, u_2, u^T Q_theta u / 2), Q_theta = diag(cos theta, sin theta), U ~ N(0, I_2),
isometrically embedded in R^768, target u_2^2 / 2 plus noise sigma = 0.1, n = 20,000, through `global_split` (reduced
budget) (`tools/floor/alignment_calibration.py`, `results/floor/alignment_calibration.json`). Truth G = cos^2(theta) / 2.
||II|| is the manifold's bending at the origin; ||K*|| the curvature the in-sample OLS readout inherits there (truth
sin theta).

| theta | G (truth) | G^ [interval] | ||II|| | ||K*|| (truth) |
|---|---|---|---|---|
| 0.000 | 0.5000 | 0.5001 [0.4636, 0.5355] | 1 | 0.013 (0.000) |
| 0.393 | 0.4268 | 0.4199 [0.3987, 0.4476] | 1 | 0.395 (0.383) |
| 0.785 | 0.2500 | 0.2521 [0.2403, 0.2639] | 1 | 0.708 (0.707) |
| 1.178 | 0.0732 | 0.0712 [0.0673, 0.0749] | 1 | 0.922 (0.924) |
| 1.571 | 0.0000 | -0.0000 [-0.0000, 0.0000] | 1 | 0.999 (1.000) |

## Calibration (the arc family, white paper Theorem 5)

The calibration's truth without noise in X equals the white paper's closed form (21) to 1e-14 at every kappa,
including G(pi/2) = 0.0048219 (23).

What the calibration shows about G^ (plan review F2): G^ is biased low by the flexible readout's own excess over
R_Bayes; on the arc that was about 1.5% of G at kappa = 2 and 3 with noise in X (kappa = 3: 0.10340 against 0.10502)
and under 0.5% without it; at kappa <= 1, where the floor is 7e-4 or less, it was about 4e-5 to 1.6e-4 in absolute
terms in both arms, which is 7 to 22% of the floor at kappa = 1 and larger than the floor itself at kappa <= 0.5. At
kappa = 3 without noise in X, G^ sat above G (0.10537 against 0.10498), by about the best affine readout's own excess
there (4.8e-4). The intervals cover test-sample noise only, not that bias, so the truth can lie outside them. Under R4
only the kNN residual models were calibrated; the kernel-ridge residual model is checked by unit tests only, and since
it enters R_flex through a minimum it can only lower R_flex, which can only raise G^ and lower the noise bound, so the
calibration's downward bias does not cover it (`results/floor/floor_calibration.json`; an internal note, M3).
The varying arc's rho(G^_a, kappa_a) = +0.27 is a weak but positive check of the local design. The calibration does not
measure the affine readout's own fitting excess, which biases G^ high, so it does not show that G^ <= G.

## What these results do and do not establish (after the white paper's table)

- Established here, as measurements: the three-term split of the probes' held-out error per label with its intervals,
  the variance split, the local floor's reproducibility across halves of the galaxies, and the primary reading.
- Not established: that G^ is a lower bound on G (see above); that a fitted mismatch statistic estimates the floor;
  that the floor is caused by curvature magnitude; that learned representations bend toward the labels; anything about
  classification.

## Decisions made while planning

- Runtime: budget reduced (R1 fold-0 hyperparameter choice reused in folds 1-4; R2 pure kernel ridge at the residual
  model's (c, k); R3 5 x 5 kernel grid with edge extension; R4 kNN-only calibration; R5 two windows at 15 threads),
  approved by the owner on 2026-10-18.
- **Runtime: approved by the owner on 2026-10-18: reduced R1-R4 plus R5.** The run uses `--budget reduced` and the R5 layout (two windows at 15 threads). See the RUNTIME section above; the code carries both budgets and the record says which one ran.
- **Plan review fixes (approve with fixes; internal review):** F1 the global record carries `fold0`, the split on fold 0's rows alone with its bootstrap (under R1 the only fold whose hyperparameters saw none of its test labels: the strict lower bound), and the README says the pooled values carry R1's selection optimism; F2 the README states the calibration's findings (G^ low by the flexible readout's own excess, intervals for test noise only, only the kNN residual models calibrated under R4, the varying arc's rho); F3 `floor_<label>_partial.json` after the global split and after each side; F4 under R5 at least 40 GB available at launch, threads=15 in the Expected lines, `run2.log` in the completion grep, Task 8 checks that `floor.jsonl` holds 4 lines; F5 `readout_predictors` checks `split_columns`' ||K|| against `k_norm` (w_N = (I - Q Q^T) w, no image), SystemExit otherwise, unit-tested on a whitened random geometry.
- **"Reusing nlgain's kernel ridge".** `fit_kernel_residual` (inner 5-fold CV over the grid with its edge extension) is called as is; the refit at a chosen (c, k) at another size (the learning curve's n/2; and, under the reduced budget, folds 1-4) is the new `fit_kernel_fixed`, which shares the landmark draw and the final solve with `fit_kernel_residual` (moved into two helpers with the same arithmetic; nlgain's five kernel tests pass unchanged, and `test_a_fixed_refit_reproduces_the_cv_fit_at_its_choice` checks that the refit at the CV's choice is the CV fit). lam = 10^k x (rows of the fit), gamma = 1 / (c m^2) with m^2 from the fit's own rows.
- **Residual models.** Kernel ridge and kNN are fitted to near-OLS's residual on the training rows (near-OLS fitted once on all training rows, not refitted per inner fold, as nlgain's I1); the prediction is near-OLS plus the residual model. The pure versions fit y minus its training mean. kNN: sklearn's brute-force `NearestNeighbors`, the mean over the k nearest training rows; one neighbour search serves the residual and the pure column; k by inner 5-fold CV (pooled MSE).
- **The inner-CV ridge.** sklearn `RidgeCV` with intercept, alpha in {10^-5, ..., 10^3} (9 values; it contains 0.001, 0.1 and 100), seeded 5-fold `KFold`; its alpha per fold is recorded. R_lin* is the smaller of its and near-OLS's out-of-fold MSE (spec).
- **Learning curve.** Per outer fold and seed s < 5, one seeded permutation of the training rows; the first n rows for n in {10k, 20k, 40k} (nested), and its first half for the kernel ridge (seed 0 only, refitted at the fold's full-n (c, k)). Every subsample is scored on the whole held-out fold. R_lin* at a size is the mean over the seeds of the smaller affine MSE; (a, b) by least squares over the four sizes (10k, 20k, 40k and the full training folds, n = 4/5 of the finite rows); `R_lin_full_minus_a` is the remaining finite-sample excess.
- **"R_flex still falls clearly."** The last step of R_flex's best residual model (kernel ridge: n/2 to full; kNN: 40k, averaged over the seeds, to full), as a paired row bootstrap of the drop in squared error; "the G bound is loose" when the interval's lower end (0.625th percentile) is above 0.
- **Bootstrap.** Rows of the paired out-of-fold squared-error vectors resampled; the min choices (R_lin*, R_flex) redone in every replicate; the fold-to-fold MSEs are in `by_fold`.
- **Local terms.** On each side the best affine readout and the best residual model are the side's (by their MSE over the side); G^_a, the probes' local excess and the local noise bound are means over the anchor's panel neighbours with a finite label in that side. The gate compares G^_a from side 0 with side 1 over the anchors finite in both. The quintile tables average the two sides, by the anchor's own `photo_z` (redshift) and `mag_r` (magnitude), quintile edges from the anchors with a finite value. The spec's 0.78 overlap is ksplit's `eval_overlap` "same_part" on its frozen split, recomputed and reported.
- **Predictors.** ||II^S||_g (Euclidean, in-sphere) = the root sum of squares of `ii_frames`' singular values (orthonormal coordinates; with `radial=True`); the whitened ||II'|| from `ii_frames` of the whitened geometry with `radial=False` (no sphere split, spec). ||K*||, its in-sphere shape and sphere parts are `split_columns`' `pf_full`, `pf_tan`, `pf_rad` for w* = near-OLS fitted on all of P_e's finite rows; the normal share sqrt(1 - ||Q^T w*||^2 / ||w*||^2). Whitened: J' = A J, the second derivatives A d2F, the image A (image - mean), `geometry_from_arrays` (so II' = (I - P_T') A d2F and g' = J'^T J'), w*' = A^-1 w* (the same affine readout). Turning: principal angles between the column spaces of Q (QR of J; of A J when whitened) at the anchor and at its 10 nearest anchors by the chordal distance between their decoder images (whitened images in the whitened metric). Label structure (a control): the gradient from `local_fit` on the anchor's panel neighbours in P_e (chart u = Q^T (x - x_a)), its norm and its cosine with Q^T w*; the cross-fitted Hessian norm sqrt(max(mean_s <h_s^A, h_s^B>, 0)) from `curvature_split.label_fits` on ksplit's evaluation halves of P_e; in the whitened metric the same fits in X' = (X - mean) A with the frames of A J.
- **The held-out test.** Per predictor, the anchors where the baseline, the predictor and the target are finite (the baseline scored on the same anchors); features ranked over them; `rank_ridge_score` (alpha = 1, ksplit's `sec_ridge`); 10 halvings x 2 directions x 2 halves = 40 scorings; a scoring with fewer than 7 anchors on a side is skipped; Δρ is the mean over the scorings, its draws from `block_weights` over the 32 blocks with everything refitted; undefined draws are counted and left out of the percentiles.
- **The primary reading.** The spec's "its Δρ interval excludes 0" is read as the lower end above 0 (an interval below 0 has its upper end below 0.02 and reads "no added value"); then "no added value" if the upper end is below 0.02, else "inconclusive"; "not interpretable" first if the gate fails. Exploratory predictors get Δρ and an unadjusted interval, no reading; one adding value only in the Euclidean metric is described as metric-dependent in the README.
- **The projected-decoder check (F1).** `split_columns`' checks of the stored geometry (`JT_xhat_max`, `II_rad_vs_minus_g_max_rel`, from the reference pass) and ||image|| = 1, each at most 1e-6.
- **Calibration.** sigma_y = 0.1 (R_Bayes = 0.01 without noise in X); U a seeded random isometry R^2 -> R^768; kappa in {0, 0.5, 1, 2, 3} without and with noise; n = 86,471. The real data's off-manifold scale: q = v_off / (trace(Sigma) - v_off), v_off the median over the anchors of the mean squared residual of their 2,048 panel points outside the panel's top 16 principal directions (label-free); the arc's isotropic noise has total variance D sigma_x^2 = q V_arc, V_arc = E|F_0(T) - E F_0(T)|^2 = 1/3, one sigma_x for every kappa. Truth: the closed-form floor by Gauss-Legendre quadrature (400 nodes); with noise, E[T | z] and Var(T | z) by quadrature over 4,001 latent points (z the in-plane coordinates; the other 766 noise coordinates are independent of T and get weight 0 in the population OLS), on 10^6 draws. The calibration runs the global split without the learning curve and without the pure readouts (they enter no recovery check): under `--budget spec` with every readout of the bound and every inner CV; under `--budget reduced` with the fold-0 choices and kNN only (ruling R4); the varying arc kappa(t) = 3 (1 + t) / 2 with 512 seeded anchors, their 2,048-neighbour panels and a seeded half partition; the whitening check on the noisy kappa = 2 arc, with OLS (near_ols with its ridge set to 0, which is exactly affine invariant) tested at 1e-8 and near-OLS's difference (its numerical ridge 1e-8 x trace is not affine invariant) reported, the residual kNN at k = 20 in the raw coordinates.
- **Seeds.** linear_floor 20261019 (offsets: folds 0, subsample 1, inner CV 2, landmarks 3, kernel CV 4, distance pairs 5, bootstrap 6, blocks 7; per outer fold + 1000 (f + 1); side s + 50,000 (s + 1)); floor_calibration 20261020; the permutations of ksplit's split and halvings are ksplit's.
- **Threads**: 16, as the spec says; the calibration and the four labels one after another in one tmux job (primary labels first); with R5, two windows at 15 threads.
