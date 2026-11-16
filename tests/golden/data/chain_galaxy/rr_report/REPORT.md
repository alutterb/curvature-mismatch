# Review robustness (concerns 2-5)

All numbers recomputed from the published decoder geometry (sha256-verified). Mismatch = `hess_mismatch_emp`, alignment = `align_cos_tan`, partial Spearman with the published multi-scale controls unless stated.

- synth: guard: exact PASS -- reproduced at alpha = 100: 12 split cells and 36 counterfactual values, max |diff| 0 (split), 0 (counterfactual); tolerance 1e-06

## Concern 2: validation-tuned probe

alpha* is chosen by RidgeCV (leave-one-out) on all rows and sets the global probe w (and so w_N, the geometry columns and the counterfactual); the local R2 outcome uses out-of-fold predictions whose alpha is chosen inside each outer fold (fold alphas column). The two can differ. `grid edge` marks alpha* at the end of the grid (0.001..1e+04): the optimum is then not interior and the tuned w is the least regularised the grid allows. p-values are anchor-level permutation p's; Concern 4 gives dependence-aware intervals, which are the ones to quote.

| encoder | label | alpha* | fold alphas | OOF R2 @100 | OOF R2 @alpha* | mismatch @100 (p) | mismatch @alpha* (p) | align @100 (p) | align @alpha* (p) | help/hurt @100 | help/hurt @alpha* | random-null help @100/@alpha* | median t* @100/@alpha* | thinned sign-test p(help) @100/@alpha* |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| synth | mag_r | 0.1 | 0.1 x5 | 0.699 | 0.770 | +0.182 (0.048) | +0.196 (0.048) | -0.140 (0.048) | +0.133 (0.048) | 0.42/0.54 | 0.28/0.65 | 0.46/0.32 | -0.14/-0.07 | 0.500/1.000 |
| synth | photo_z | 0.1 | 0.1 x5 | 0.797 | 0.868 | +0.018 (0.476) | +0.086 (0.190) | +0.092 (0.048) | +0.147 (0.048) | 0.24/0.75 | 0.09/0.97 | 0.29/0.07 | 0.03/0.14 | 0.500/1.000 |
| synth | smooth_fraction | 0.0316 | 0.0316 x5 | 0.873 | 0.964 | +0.032 (0.476) | +0.037 (0.381) | +0.102 (0.048) | -0.063 (0.190) | 0.18/0.78 | 0.04/0.98 | 0.16/0.03 | -0.04/0.03 | 1.000/1.000 |
| synth | stellar_mass | 1e+04 (grid edge) | 1e+04 x5 | -0.005 | -0.000 | -0.710 (0.048) | -0.768 (0.048) | -0.056 (0.429) | -0.087 (0.048) | 0.53/0.54 | 0.53/0.53 | 0.46/0.47 | 3.80/224.07 | 1.000/1.000 |

## Concern 3: added value beyond target difficulty (alpha=100)

Extended controls = published controls + label-Hessian norm + local label roughness (1 - the label's linear R2 in the decoder's tangent chart; it shares J and g^-1 with the Hessian estimate). With the label-Hessian norm as a control the mismatch partial measures the part of the mismatch the label's own curvature does not explain; a sign change from the published-controls column signals suppression and should be read with care. Held-out: out-of-sample Delta R2 of local R2 from adding mismatch and alignment to the extended controls, fit on half the overlap blocks, scored on the rest (20 splits; ranks).

| encoder | label | mismatch published ctl | mismatch extended ctl (p) | align extended ctl (p) | held-out Delta R2 median [p05, p95] | splits > 0 |
|---|---|---|---|---|---|---|
| synth | mag_r | +0.182 | -0.018 (0.810) | -0.227 (0.048) | +0.002 [-0.027, +0.022] | 0.65 |
| synth | photo_z | +0.018 | +0.107 (0.048) | +0.045 (0.286) | -0.001 [-0.005, +0.001] | 0.45 |
| synth | smooth_fraction | +0.032 | -0.019 (0.762) | +0.085 (0.048) | -0.002 [-0.008, +0.000] | 0.15 |
| synth | stellar_mass | -0.710 | -0.218 (0.048) | -0.026 (0.714) | +0.010 [-0.043, +0.034] | 0.65 |

## Concern 3: added value beyond target difficulty (alpha*)

Extended controls = published controls + label-Hessian norm + local label roughness (1 - the label's linear R2 in the decoder's tangent chart; it shares J and g^-1 with the Hessian estimate). With the label-Hessian norm as a control the mismatch partial measures the part of the mismatch the label's own curvature does not explain; a sign change from the published-controls column signals suppression and should be read with care. Held-out: out-of-sample Delta R2 of local R2 from adding mismatch and alignment to the extended controls, fit on half the overlap blocks, scored on the rest (20 splits; ranks).

| encoder | label | mismatch published ctl | mismatch extended ctl (p) | align extended ctl (p) | held-out Delta R2 median [p05, p95] | splits > 0 |
|---|---|---|---|---|---|---|
| synth | mag_r | +0.196 | -0.039 (0.714) | +0.140 (0.048) | -0.008 [-0.077, +0.004] | 0.35 |
| synth | photo_z | +0.086 | +0.088 (0.143) | +0.155 (0.048) | -0.004 [-0.013, +0.005] | 0.30 |
| synth | smooth_fraction | +0.037 | +0.022 (0.619) | -0.064 (0.238) | -0.002 [-0.008, +0.001] | 0.25 |
| synth | stellar_mass | -0.768 | -0.064 (0.238) | -0.120 (0.048) | -0.005 [-0.033, +0.009] | 0.30 |

## Concern 4: dependence across anchors

Cluster bootstrap: 32 overlap blocks (average linkage on 1 - neighbourhood overlap), 2000 resamples of whole blocks, 95% percentile interval; excludes-0 at 16 and 64 blocks as sensitivity. Adjacent blocks still share boundary points, so these intervals are more honest than anchor-level permutation, not exact. Thinned: anchors with pairwise overlap <= 0.10 (low power).

| encoder | label | probe | column | partial | 95% CI (32 blocks) | excl. 0 at 16/32/64 | thinned partial (p, n) |
|---|---|---|---|---|---|---|---|
| synth | mag_r | alpha=100 | hess_mismatch_emp | +0.182 | [-0.095, +0.481] | n/n/n | +nan (<0.001, 1) |
| synth | mag_r | alpha=100 | align_cos_tan | -0.140 | [-0.299, +0.090] | n/n/y | +nan (<0.001, 1) |
| synth | mag_r | alpha* | hess_mismatch_emp | +0.196 | [-0.083, +0.505] | n/n/y | +nan (<0.001, 1) |
| synth | mag_r | alpha* | align_cos_tan | +0.133 | [-0.076, +0.249] | n/n/n | +nan (<0.001, 1) |
| synth | photo_z | alpha=100 | hess_mismatch_emp | +0.018 | [-0.116, +0.165] | n/n/n | +nan (<0.001, 1) |
| synth | photo_z | alpha=100 | align_cos_tan | +0.092 | [-0.100, +0.188] | n/n/y | +nan (<0.001, 1) |
| synth | photo_z | alpha* | hess_mismatch_emp | +0.086 | [-0.073, +0.284] | n/n/n | +nan (<0.001, 1) |
| synth | photo_z | alpha* | align_cos_tan | +0.147 | [-0.013, +0.310] | n/n/n | +nan (<0.001, 1) |
| synth | smooth_fraction | alpha=100 | hess_mismatch_emp | +0.032 | [-0.085, +0.199] | n/n/n | +nan (<0.001, 1) |
| synth | smooth_fraction | alpha=100 | align_cos_tan | +0.102 | [-0.012, +0.308] | n/n/n | +nan (<0.001, 1) |
| synth | smooth_fraction | alpha* | hess_mismatch_emp | +0.037 | [-0.186, +0.421] | n/n/n | +nan (<0.001, 1) |
| synth | smooth_fraction | alpha* | align_cos_tan | -0.063 | [-0.232, +0.090] | n/n/n | +nan (<0.001, 1) |
| synth | stellar_mass | alpha=100 | hess_mismatch_emp | -0.710 | [-0.772, -0.560] | y/y/y | +nan (<0.001, 1) |
| synth | stellar_mass | alpha=100 | align_cos_tan | -0.056 | [-0.266, +0.112] | n/n/n | +nan (<0.001, 1) |
| synth | stellar_mass | alpha* | hess_mismatch_emp | -0.768 | [-0.812, -0.611] | y/y/y | +nan (<0.001, 1) |
| synth | stellar_mass | alpha* | align_cos_tan | -0.087 | [-0.225, +0.074] | n/n/n | +nan (<0.001, 1) |

## Concern 5: surrogate definition and fidelity

Which baseline each result uses: every counterfactual number in the manuscript -- the Section 4 figure (make_fig_intervention.py) and the appendix counterfactual and sign-test tables (help/hurt, t*, sign tests) -- uses variant `S_model`: the data readout's tangent-plus-radial part w_T.x + w_rad.x is kept exactly on the neighbours (the exact ambient baseline), and only the scaled term is the decoder's second-order in-sphere term (1/2)<w_S, II^S>(u,u). Variant `S` scales the data-side in-sphere readout w_S.x instead, so at t = 1 it is exactly the global probe's own readout (with a local intercept). The median absolute difference below is therefore |local R2(surrogate) - local R2(probe)| at t = 1, per anchor; the probe here is the in-sample global ridge, not the out-of-fold probe whose local R2 is the outcome in Concerns 2-4.

| encoder | label | probe | Spearman(S_model, S) | median abs diff | n |
|---|---|---|---|---|---|
| synth | mag_r | alpha=100 | +0.055 | 0.0544 | 512 |
| synth | mag_r | alpha* | -0.026 | 0.1376 | 512 |
| synth | photo_z | alpha=100 | -0.165 | 0.0886 | 512 |
| synth | photo_z | alpha* | -0.347 | 0.2304 | 512 |
| synth | smooth_fraction | alpha=100 | -0.144 | 0.0835 | 512 |
| synth | smooth_fraction | alpha* | -0.121 | 0.1954 | 512 |
| synth | stellar_mass | alpha=100 | +0.370 | 0.0040 | 512 |
| synth | stellar_mass | alpha* | +0.261 | 0.0001 | 512 |

## Limitation

On a known manifold (results/tensor-fidelity) the label-Hessian estimate has the right direction but a magnitude error of 29 to 118 percent of unknown sign; on real labels about 85 percent of its energy is label noise (results/ksplit). The partials above are rank-based and unaffected; any claim about mismatch magnitudes would be.
