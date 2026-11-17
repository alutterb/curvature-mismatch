# Curvature split on ViT-B: what no linear readout reaches, and what the fitted weights leave

This run asks how much of the gap between a label's curvature and the probe's some linear readout could close, and how
much none can. On planted fields with a known answer the estimator overstates the unreachable share by 0.35 to 0.55,
so the primary split is not interpretable. Two results hold without that calibration: about 85% of the naive
label-curvature energy is label noise, and a linear map reaches far more of the label's residual curvature than of an
unaligned field of the same size.

## Terms

- H is the label's Hessian along the data manifold at an anchor, B_a the local quadratic fit of the 768 embedding
  coordinates in the decoder's tangent frame, and w the ridge probe (α = 100). B w is then the probe's curvature, and
  H - B w the residual curvature.
- w_curv is the linear map whose curvature best matches H. U is the share of residual curvature energy no linear map
  removes, L the share between w_curv and w, X their cross term (U + L + X = 1), and R = 1 - U, bias-corrected from a
  calibration on planted fields.
- Every energy is cross-fitted: weights fitted on one of two parts of the galaxies, norms on the other, so label noise
  cancels. The noise share is the part of the naive energy that cancels this way.
- The Haar and permutation bands give U for fields with no alignment to the geometry: curvature rotated at random, or
  with the anchors permuted (1.25th, 50th and 98.75th percentiles).
- Intervals are the 1.25th to 98.75th percentiles of a 32-block bootstrap (Bonferroni over the two labels).

## Run

Code: `src/curvyprobes/experiments/curvature_split.py` (research-repository commit 8ccacc4):

```bash
for L in mag_r photo_z; do
  python -m curvyprobes ksplit --label $L --out <dir> --threads 4 \
    --calibration-rule revised --allow-monotone-correction
done
```

It ran on a remote CPU server at 4 threads (measured faster than 16), 2026-10-16 13:19 to 14:40 UTC. Inputs: the ViT-B
embeddings, the galaxy label table, the seed-0 ViT-B decoder geometry (d = 16, 512 anchors) and each anchor's
2,048-neighbour panel, frozen by an earlier test and read only. The run freezes the point partition it uses (sha
`9b2d4df2...`, not committed), which nlgain, reliability and floor reuse. Outputs: `ksplit.jsonl` (one row per label),
`ksplit_<label>.json` and `ksplit_<label>_arrays.npz`. w_curv is fitted on the same part's training blocks as w. The
run is exploratory and unblinded; its thresholds were fixed before it ran.

## Result

| label | Hessians | U / L / X | U corrected | R [interval] | calibration max bias | Haar U p1.25 / p50 / p98.75 | permutation U | reading |
|---|---|---|---|---|---|---|---|---|
| mag_r | full | 0.678 / 0.533 / -0.211 | 0.201 | 0.799 [0.000, 0.661] | 0.554 (monotone) | 0.928 / 0.937 / 0.944 | 0.938 / 0.947 / 0.955 | not interpretable: |X| 0.21 > 0.15, calibration bias 0.55 > 0.1 at t = 1.5 |
| mag_r | traceless | 0.759 / 0.414 / -0.173 | 0.205 | 0.795 [0.000, 0.627] | 0.553 (monotone) | 0.933 / 0.942 / 0.950 | 0.960 / 0.968 / 0.976 | not interpretable: |X| 0.17 > 0.15, calibration bias 0.55 > 0.1 at t = 1.0 |
| photo_z | full | 0.691 / 0.208 / +0.101 | 0.207 | 0.793 [0.000, 0.711] | 0.368 (monotone) | 0.963 / 0.970 / 0.977 | 0.960 / 0.969 / 0.975 | not interpretable: calibration bias 0.37 > 0.1 at t = 1.0 |
| photo_z | traceless | 0.706 / 0.198 / +0.096 | 0.211 | 0.789 [0.000, 0.684] | 0.348 (monotone) | 0.953 / 0.959 / 0.967 | 0.965 / 0.973 / 0.980 | mixed; w_curv predicts much worse than the probe (R2 0.12 against 0.47): least squares had a reason to leave that curvature; corrected beyond the gate (calibration bias 0.35 > 0.1 at t = 1.0) |

Details:

- mag_r full: L at alpha 100 / 0.1 / near-OLS 0.533 / 1.083 / 1.150; noise share 0.853; naive U/L/X 0.755/0.287/-0.041; span PR 119.1 (negative eigenvalues 115); lambda at grid edge 0/40, full-data k 8; local PCA U/L/X 0.541/0.504/-0.045; decoder U/L/X 0.709/0.427/-0.136; cost R2 curv 0.407 probe 0.476; calibration (revised rule, t scale 0.459) U_hat [0.439, 0.736, 1.08, 1.269] U_true [0.0, 0.249, 0.548, 0.715] bias [0.205, 0.329, 0.532, 0.554] share bias [0.439, 0.487, 0.532, 0.554] E_pl/E_real [0.47, 0.68, 1.23, 2.12] reachable fraction [0.508, 0.5566]; bootstrap indefinite 19587; gate {'ok': False, 'causes': ['|X| 0.21 > 0.15', 'calibration bias 0.55 > 0.1 at t = 1.5'], 'corrected_beyond_gate': False}
- mag_r traceless: L at alpha 100 / 0.1 / near-OLS 0.414 / 1.127 / 1.200; noise share 0.863; naive U/L/X 0.760/0.282/-0.042; span PR 124.2 (negative eigenvalues 117); lambda at grid edge 0/40, full-data k 8; local PCA U/L/X 0.567/0.498/-0.065; decoder U/L/X 0.744/0.415/-0.159; cost R2 curv 0.456 probe 0.476; calibration (revised rule, t scale 0.469) U_hat [0.553, 0.832, 1.139, 1.297] U_true [0.0, 0.279, 0.586, 0.745] bias [0.245, 0.372, 0.553, 0.552] share bias [0.553, 0.553, 0.553, 0.552] E_pl/E_real [0.44, 0.67, 1.28, 2.27] reachable fraction [0.5416, 0.5956]; bootstrap indefinite 14961; gate {'ok': False, 'causes': ['|X| 0.17 > 0.15', 'calibration bias 0.55 > 0.1 at t = 1.0'], 'corrected_beyond_gate': False}
- photo_z full: L at alpha 100 / 0.001 / near-OLS 0.208 / 0.784 / 0.787; noise share 0.845; naive U/L/X 0.794/0.246/-0.040; span PR 115.7 (negative eigenvalues 134); lambda at grid edge 0/40, full-data k 8; local PCA U/L/X 0.597/0.579/-0.176; decoder U/L/X 0.735/0.364/-0.098; cost R2 curv 0.025 probe 0.467; calibration (revised rule, t scale 0.477) U_hat [0.505, 0.743, 0.972, 1.065] U_true [0.0, 0.264, 0.604, 0.785] bias [0.249, 0.305, 0.368, 0.28] share bias [0.505, 0.478, 0.368, 0.28] E_pl/E_real [0.49, 0.64, 1.13, 1.97] reachable fraction [0.59, 0.5974]; bootstrap indefinite 4879; gate {'ok': False, 'causes': ['calibration bias 0.37 > 0.1 at t = 1.0'], 'corrected_beyond_gate': False}
- photo_z traceless: L at alpha 100 / 0.001 / near-OLS 0.198 / 0.785 / 0.788; noise share 0.853; naive U/L/X 0.797/0.243/-0.040; span PR 120.5 (negative eigenvalues 136); lambda at grid edge 0/40, full-data k 8; local PCA U/L/X 0.617/0.602/-0.219; decoder U/L/X 0.738/0.358/-0.096; cost R2 curv 0.119 probe 0.467; calibration (revised rule, t scale 0.470) U_hat [0.537, 0.757, 0.97, 1.067] U_true [0.0, 0.274, 0.622, 0.802] bias [0.261, 0.301, 0.348, 0.264] share bias [0.537, 0.482, 0.348, 0.264] E_pl/E_real [0.49, 0.62, 1.12, 1.96] reachable fraction [0.6473, 0.6648]; bootstrap indefinite 4980; gate {'ok': False, 'causes': ['calibration bias 0.35 > 0.1 at t = 1.0'], 'corrected_beyond_gate': True}

Secondary:

- mag_r secondary: rho {'baseline': 0.868, 'baseline+curvature': 0.856, 'upper_reference': 0.91}, diff -0.012 [-0.060, +0.002], excludes 0 False
- photo_z secondary: rho {'baseline': 0.853, 'baseline+curvature': 0.842, 'upper_reference': 0.913}, diff -0.011 [-0.037, +0.002], excludes 0 False

Counts:

- mag_r: rows 86471, anchors finite 512, used 512 (local PCA 512), blocks 32, partition {'n_per_part': [43235, 43236], 'same_part': 0.782758253224727, 'cross_part': 0.0}, ring mismatch 0, wall 2457s; stored decoder records (d = 16, medians): {'hess_label': 111.17947157010585, 'pf_full': 18.55975711768568, 'hess_mismatch_dec': 105.65560210223606}
- photo_z: rows 80035, anchors finite 485, used 485 (local PCA 485), blocks 32, partition {'n_per_part': [43235, 43236], 'same_part': 0.7699958385954295, 'cross_part': 0.0}, ring mismatch 0, wall 2190s; stored decoder records (d = 16, medians): {'hess_label': 13.481104119820898, 'pf_full': 1.8566810473331725, 'hess_mismatch_dec': 13.023076749025954}

## Reading

The calibration fails its gate for both labels and both Hessian variants: at a true U of 0, U_hat is 0.44 to 0.55, and
it rises roughly in parallel with the truth. For `mag_r` the cross term also exceeds 0.15 in magnitude. The one cell
allowed a flagged correction, `photo_z` traceless, reads "mixed", but its interval cannot be trusted either. In many
bootstrap replicates the refit of w_curv hit an indefinite reweighted Gram matrix (`bootstrap indefinite`, 4,880 to
19,587 cross-fit solves); those replicates sit well above the point estimate, so no R interval in the table brackets its
own point. The corrected estimates (U about 0.20, R about 0.80 in all four cells) would read "mostly reachable", but
the gate rejects the correction they rest on, so we report them without reading them.

So the run cannot say what share of the mismatch least squares leaves. At the real label's energy scale the estimator
of U is biased by about 0.4 to 0.5, likely from the out-of-sample error of a 768-weight map fitted on half the anchors
with a noisy basis. These results do not need the calibration:

- **Noise.** The noise share is 0.845 to 0.863. The stored decoder-side medians that prompted this run (`hess_label`
  111 and 13.5 against `pf_full` 18.6 and 1.86) therefore overstate the label's curvature by roughly a factor of 2.5 in
  norm, and the ‖H‖ ≫ ‖K‖ comparison was mostly noise.
- **Alignment beyond chance.** The real labels' U (0.68 to 0.76) lies far below the Haar band (1.25th percentile 0.93
  to 0.96) and the permutation band, with the same estimator and its bias. A linear map reaches much more of the
  label's residual curvature than of an unaligned field, and only with the geometry at the right anchor. This does not
  rest on the calibration's absolute level, though a bias that differs between real and rotated fields would affect it.
- **Cost of matching curvature.** w_curv predicts the labels worse than the probe: global R^2 0.41 to 0.46 against 0.48
  for `mag_r`, and 0.03 to 0.12 against 0.47 for `photo_z`. Least squares gives up curvature to fit values, and for
  `photo_z` it gives up a lot.
- **Shrinkage.** L at α = 100 is 0.53 / 0.41 (`mag_r` full / traceless) and 0.21 / 0.20 (`photo_z`). At the tuned α
  and near-OLS, L exceeds 1 for `mag_r` and is 0.78 for `photo_z`, with negative R, so a less regularised probe carries
  far more curvature than the label's residual can absorb. The design expected L to fall as α falls; it rises.
- **Sensitivity.** Local-PCA frames give U about 0.54 to 0.62. The decoder-side split uses the decoder's Hessians in
  place of B, which links it to the paper's K; it gives 0.71 to 0.74 but carries the earlier test's leak and is not
  read. The cross-fitted Gram of the noisy data basis has about 115 to 136 negative eigenvalues and a participation
  ratio of about 120.
- **Secondary.** Adding the curvature parts to a baseline of label variance, radius and count does not improve held-out
  prediction of the probe's error on the ring of further neighbours (Spearman difference -0.012 [-0.060, +0.002] for
  `mag_r`, -0.011 [-0.037, +0.002] for `photo_z`). A gain would not have shown causation either.

## Options adopted before the run

- `--calibration-rule revised` replaces the original share-unit gate with bias(t) = (U_hat - U_true) E_pl / max(E_pl,
  E_real), with t scaled so t = 1 plants the real label's cross-fitted unreachable energy. The original rule also
  fails; its bias per t is `share bias` in the details lines.
- `--allow-monotone-correction` corrects only when the calibration bias is the sole gate cause, U_hat strictly
  increases in t and the bias spreads by at most 0.10 across t, and it flags the reading "corrected beyond the gate".
  Its R interval leaves out the calibration curve's own uncertainty, its "stable" test ignores the calibration's
  bootstrap SD, and the curve maps share units, so it is unreliable for a real U below the t = 0.5 point.

"Much worse" cost means R^2 more than 0.10 below the probe's, and E <= 0 is its own gate cause. The other choices are in
`curvature_split.py` and each record's `config`.
