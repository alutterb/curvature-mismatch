# Reliability of the published per-anchor statistics across independent halves (ViT-B, d = 16, alpha = 100)

This run asks whether each per-anchor statistic of the published computation ranks the 512 anchors the same way when
computed from two disjoint halves of the galaxies. The published computation is `09_physics_probe_facing_split` at
d = 16. The run first recomputes it on all galaxies and checks it against every stored summary of the published record
(sha `09e869ff...`), and stops if any differs. It then computes it on each half of ksplit's point partition (sha
`9b2d4df2...`). Inside each half it refits the probe, its out-of-fold predictions, the label and probe quadratics, and
local R² with its controls. The anchors, the sealed decoder geometry (sha `477886ad...`) and the 2,048-neighbour panel
stay fixed. The run is descriptive; the categories were fixed before it.

The curvature columns (`pf_*`) agree at ρ 0.997 to 0.999 for all four labels, and the label-Hessian and mismatch columns
at 0.904 to 0.936. The alignment cosine `align_cos_full` is the least stable column, at 0.415 to 0.666.

## Run

Code: `src/curvyprobes/experiments/split_reliability.py` (research-repository commit 46cf07f), one label per call:

```bash
for L in mag_r photo_z smooth_fraction stellar_mass; do
  python -m curvyprobes reliability --label $L --out <dir> --threads 16
done
```

It ran on a remote CPU server at 16 threads, 2026-10-17 10:16 to 10:45 UTC. Inputs, each checked by sha256: the ViT-B
embeddings, the galaxy label table, the sealed d = 16 geometry, ksplit's frozen split (its partition only), and the
stored d = 16 summaries in `reference_09_physics_probe_facing_split_d16.json`. Outputs: `reliability.jsonl` (one row per
label), `reliability_<label>.json` and `reliability_<label>_arrays.npz` (per-anchor columns per half).

Two scripts under `tools/reliability/` add the rest:

- `python tools/reliability/anchor_labels_pod.py` wrote `anchor_labels.npz`, the four labels of the 512 anchor galaxies,
  through `split_reliability`'s sha-checked loader. It ran on the remote server; its output path is a
  `/path/to/data/...` placeholder.
- `python tools/reliability/astro_view.py` writes `astro_view.json` from the per-half arrays and `anchor_labels.npz`. It
  is descriptive and post hoc, outside this run's spec: for `photo_z` and `mag_r`, it asks whether the mismatch from one
  half flags low local R² in the other half beyond the anchor's own redshift and magnitude.

## Columns

- ρ: Spearman across the 512 anchors between the values from half P0 and half P1. Category by the point estimate: ρ ≥
  0.7 high, 0.4 ≤ ρ < 0.7 moderate, ρ < 0.4 low. The categories describe the statistic as published, not its label
  signal.
- Partial ρ: controlling both halves' local label variance and point count.
- Spearman-Brown 2ρ/(1 + ρ) is a rough guide only, shown for ρ > 0.
- Count: a neighbourhood's P0 and P1 counts add up to its full count (less the missing labels), so the count's agreement
  is "complementary by construction" and near -1. It is reported because the spec lists the controls.
- Intervals: 32-block bootstrap over anchors, 1,000 replicates, 1.25th to 98.75th percentiles.
- Cross-half: each half's column against the other half's local R², raw and partial with the target half's sealed
  controls, both directions averaged. The Freedman-Lane p is per direction (2,000 permutations), not of the average.
- Aggregate: the published partials, on all galaxies (full) and within each half.

## mag_r
reference check: pass=True (14 columns); blocks 32; rows P0/P1 43235/43236; masked anchors P0/P1 0/0; anchors without a label quadratic P0/P1 0/0; global OOF R² full/P0/P1 0.516/0.450/0.458

| column | ρ (P0 vs P1) [interval] | category | Spearman-Brown | partial ρ given lv, count [interval] | anchors |
|---|---|---|---|---|---|
| hess_label | +0.926 [+0.853, +0.955] | high | +0.962 | +0.875 [+0.752, +0.917] | 512 |
| pf_full | +0.998 [+0.997, +0.999] | high | +0.999 | +0.998 [+0.997, +0.999] | 512 |
| pf_tan | +0.998 [+0.997, +0.999] | high | +0.999 | +0.998 [+0.997, +0.999] | 512 |
| pf_rad | +0.997 [+0.995, +0.998] | high | +0.998 | +0.997 [+0.995, +0.998] | 512 |
| hess_mismatch_dec | +0.929 [+0.861, +0.956] | high | +0.963 | +0.875 [+0.753, +0.916] | 512 |
| hess_mismatch_emp | +0.936 [+0.872, +0.961] | high | +0.967 | +0.885 [+0.758, +0.925] | 512 |
| align_cos_full | +0.666 [+0.549, +0.736] | moderate | +0.800 | +0.591 [+0.390, +0.666] | 512 |
| probe_emp | +0.864 [+0.825, +0.900] | high | +0.927 | +0.866 [+0.829, +0.898] | 512 |
| local_r2 | +0.969 [+0.933, +0.983] | high | +0.984 | +0.971 [+0.933, +0.984] | 512 |
| local_label_variance | +0.989 [+0.980, +0.993] | high | +0.994 | – | 512 |
| count | -1.000 [-1.000, -1.000] | complementary by construction | – | – | 512 |

| cross-half | raw ρ [interval] | partial ρ, target half's controls [interval] | Freedman-Lane P0→P1 | P1→P0 |
|---|---|---|---|---|
| hess_mismatch_dec | +0.006 [-0.387, +0.458] | -0.431 [-0.639, -0.120] | -0.439 (p 0.0005) | -0.422 (p 0.0005) |
| align_cos_full | +0.284 [-0.044, +0.477] | +0.403 [+0.151, +0.548] | +0.409 (p 0.0005) | +0.396 (p 0.0005) |

| aggregate | controls | full | P0 | P1 |
|---|---|---|---|---|
| hess_mismatch_dec | sealed | -0.375 (p 0.0005) | -0.448 (p 0.0005) | -0.442 (p 0.0005) |
| hess_mismatch_dec | multiscale | -0.304 (p 0.0005) | -0.356 (p 0.0005) | -0.380 (p 0.0005) |
| hess_mismatch_emp | sealed | -0.469 (p 0.0005) | -0.501 (p 0.0005) | -0.501 (p 0.0005) |
| hess_mismatch_emp | multiscale | -0.387 (p 0.0005) | -0.406 (p 0.0005) | -0.430 (p 0.0005) |
| align_cos_full | sealed | +0.453 (p 0.0005) | +0.402 (p 0.0005) | +0.403 (p 0.0005) |
| align_cos_full | multiscale | +0.348 (p 0.0005) | +0.308 (p 0.0005) | +0.318 (p 0.0005) |
| align_cos_tan | sealed | +0.460 (p 0.0005) | +0.402 (p 0.0005) | +0.406 (p 0.0005) |
| align_cos_tan | multiscale | +0.353 (p 0.0005) | +0.304 (p 0.0005) | +0.317 (p 0.0005) |

## photo_z
reference check: pass=True (14 columns); blocks 32; rows P0/P1 40023/40012; masked anchors P0/P1 0/0; anchors without a label quadratic P0/P1 0/0; global OOF R² full/P0/P1 0.508/0.442/0.448

| column | ρ (P0 vs P1) [interval] | category | Spearman-Brown | partial ρ given lv, count [interval] | anchors |
|---|---|---|---|---|---|
| hess_label | +0.904 [+0.797, +0.948] | high | +0.950 | +0.896 [+0.796, +0.932] | 512 |
| pf_full | +0.998 [+0.997, +0.998] | high | +0.999 | +0.997 [+0.996, +0.998] | 512 |
| pf_tan | +0.998 [+0.997, +0.998] | high | +0.999 | +0.997 [+0.996, +0.998] | 512 |
| pf_rad | +0.999 [+0.997, +0.999] | high | +0.999 | +0.999 [+0.997, +0.999] | 512 |
| hess_mismatch_dec | +0.905 [+0.799, +0.948] | high | +0.950 | +0.897 [+0.796, +0.932] | 512 |
| hess_mismatch_emp | +0.909 [+0.800, +0.951] | high | +0.952 | +0.900 [+0.797, +0.935] | 512 |
| align_cos_full | +0.415 [+0.285, +0.534] | moderate | +0.586 | +0.382 [+0.272, +0.478] | 512 |
| probe_emp | +0.868 [+0.825, +0.906] | high | +0.929 | +0.866 [+0.823, +0.899] | 512 |
| local_r2 | +0.972 [+0.945, +0.985] | high | +0.986 | +0.973 [+0.939, +0.983] | 512 |
| local_label_variance | +0.976 [+0.952, +0.985] | high | +0.988 | – | 512 |
| count | +0.035 [-0.412, +0.447] | complementary by construction | +0.067 | – | 512 |

| cross-half | raw ρ [interval] | partial ρ, target half's controls [interval] | Freedman-Lane P0→P1 | P1→P0 |
|---|---|---|---|---|
| hess_mismatch_dec | -0.457 [-0.729, -0.092] | -0.375 [-0.580, -0.043] | -0.386 (p 0.0005) | -0.363 (p 0.0005) |
| align_cos_full | +0.146 [+0.012, +0.232] | +0.147 [+0.028, +0.217] | +0.200 (p 0.0005) | +0.095 (p 0.0340) |

| aggregate | controls | full | P0 | P1 |
|---|---|---|---|---|
| hess_mismatch_dec | sealed | -0.445 (p 0.0005) | -0.367 (p 0.0005) | -0.388 (p 0.0005) |
| hess_mismatch_dec | multiscale | -0.386 (p 0.0005) | -0.291 (p 0.0005) | -0.314 (p 0.0005) |
| hess_mismatch_emp | sealed | -0.512 (p 0.0005) | -0.411 (p 0.0005) | -0.422 (p 0.0005) |
| hess_mismatch_emp | multiscale | -0.449 (p 0.0005) | -0.332 (p 0.0005) | -0.344 (p 0.0005) |
| align_cos_full | sealed | +0.227 (p 0.0005) | +0.222 (p 0.0005) | +0.079 (p 0.0735) |
| align_cos_full | multiscale | +0.249 (p 0.0005) | +0.249 (p 0.0005) | +0.095 (p 0.0295) |
| align_cos_tan | sealed | +0.248 (p 0.0005) | +0.214 (p 0.0005) | +0.096 (p 0.0295) |
| align_cos_tan | multiscale | +0.258 (p 0.0005) | +0.237 (p 0.0005) | +0.099 (p 0.0250) |

## smooth_fraction
reference check: pass=True (14 columns); blocks 32; rows P0/P1 43235/43236; masked anchors P0/P1 0/0; anchors without a label quadratic P0/P1 0/0; global OOF R² full/P0/P1 0.534/0.475/0.480

| column | ρ (P0 vs P1) [interval] | category | Spearman-Brown | partial ρ given lv, count [interval] | anchors |
|---|---|---|---|---|---|
| hess_label | +0.917 [+0.852, +0.935] | high | +0.957 | +0.885 [+0.762, +0.915] | 512 |
| pf_full | +0.997 [+0.995, +0.998] | high | +0.999 | +0.996 [+0.993, +0.997] | 512 |
| pf_tan | +0.997 [+0.995, +0.998] | high | +0.998 | +0.996 [+0.993, +0.997] | 512 |
| pf_rad | +0.999 [+0.997, +0.999] | high | +0.999 | +0.994 [+0.991, +0.996] | 512 |
| hess_mismatch_dec | +0.918 [+0.854, +0.934] | high | +0.957 | +0.884 [+0.761, +0.913] | 512 |
| hess_mismatch_emp | +0.916 [+0.850, +0.932] | high | +0.956 | +0.884 [+0.769, +0.913] | 512 |
| align_cos_full | +0.518 [+0.431, +0.567] | moderate | +0.682 | +0.505 [+0.408, +0.555] | 512 |
| probe_emp | +0.834 [+0.787, +0.869] | high | +0.909 | +0.836 [+0.790, +0.872] | 512 |
| local_r2 | +0.960 [+0.939, +0.970] | high | +0.980 | +0.948 [+0.881, +0.962] | 512 |
| local_label_variance | +0.985 [+0.976, +0.989] | high | +0.993 | – | 512 |
| count | -1.000 [-1.000, -1.000] | complementary by construction | – | – | 512 |

| cross-half | raw ρ [interval] | partial ρ, target half's controls [interval] | Freedman-Lane P0→P1 | P1→P0 |
|---|---|---|---|---|
| hess_mismatch_dec | +0.340 [-0.072, +0.671] | -0.265 [-0.521, +0.148] | -0.246 (p 0.0005) | -0.285 (p 0.0005) |
| align_cos_full | +0.139 [-0.079, +0.310] | +0.193 [-0.035, +0.323] | +0.119 (p 0.0085) | +0.267 (p 0.0005) |

| aggregate | controls | full | P0 | P1 |
|---|---|---|---|---|
| hess_mismatch_dec | sealed | -0.206 (p 0.0005) | -0.279 (p 0.0005) | -0.251 (p 0.0005) |
| hess_mismatch_dec | multiscale | -0.087 (p 0.0515) | -0.140 (p 0.0020) | -0.129 (p 0.0070) |
| hess_mismatch_emp | sealed | -0.213 (p 0.0005) | -0.273 (p 0.0005) | -0.261 (p 0.0005) |
| hess_mismatch_emp | multiscale | -0.086 (p 0.0585) | -0.127 (p 0.0065) | -0.133 (p 0.0055) |
| align_cos_full | sealed | +0.273 (p 0.0005) | +0.104 (p 0.0210) | +0.281 (p 0.0005) |
| align_cos_full | multiscale | +0.179 (p 0.0005) | +0.065 (p 0.1444) | +0.170 (p 0.0010) |
| align_cos_tan | sealed | +0.295 (p 0.0005) | +0.135 (p 0.0040) | +0.294 (p 0.0005) |
| align_cos_tan | multiscale | +0.186 (p 0.0005) | +0.073 (p 0.1079) | +0.170 (p 0.0005) |

## stellar_mass
reference check: pass=True (14 columns); blocks 32; rows P0/P1 39747/39743; masked anchors P0/P1 0/0; anchors without a label quadratic P0/P1 0/0; global OOF R² full/P0/P1 0.477/0.418/0.415

| column | ρ (P0 vs P1) [interval] | category | Spearman-Brown | partial ρ given lv, count [interval] | anchors |
|---|---|---|---|---|---|
| hess_label | +0.924 [+0.855, +0.943] | high | +0.960 | +0.872 [+0.778, +0.908] | 512 |
| pf_full | +0.999 [+0.997, +0.999] | high | +0.999 | +0.998 [+0.997, +0.999] | 512 |
| pf_tan | +0.999 [+0.998, +0.999] | high | +0.999 | +0.998 [+0.997, +0.999] | 512 |
| pf_rad | +0.999 [+0.998, +0.999] | high | +0.999 | +0.999 [+0.997, +0.999] | 512 |
| hess_mismatch_dec | +0.927 [+0.863, +0.945] | high | +0.962 | +0.875 [+0.780, +0.910] | 512 |
| hess_mismatch_emp | +0.930 [+0.861, +0.948] | high | +0.964 | +0.878 [+0.787, +0.913] | 512 |
| align_cos_full | +0.481 [+0.362, +0.567] | moderate | +0.649 | +0.429 [+0.330, +0.516] | 512 |
| probe_emp | +0.849 [+0.804, +0.887] | high | +0.918 | +0.858 [+0.818, +0.886] | 512 |
| local_r2 | +0.950 [+0.884, +0.976] | high | +0.974 | +0.936 [+0.875, +0.965] | 512 |
| local_label_variance | +0.969 [+0.948, +0.977] | high | +0.984 | – | 512 |
| count | +0.077 [-0.349, +0.453] | complementary by construction | +0.143 | – | 512 |

| cross-half | raw ρ [interval] | partial ρ, target half's controls [interval] | Freedman-Lane P0→P1 | P1→P0 |
|---|---|---|---|---|
| hess_mismatch_dec | -0.222 [-0.544, +0.162] | -0.155 [-0.321, +0.076] | -0.140 (p 0.0020) | -0.171 (p 0.0005) |
| align_cos_full | +0.081 [-0.153, +0.283] | +0.027 [-0.115, +0.143] | -0.025 (p 0.5652) | +0.080 (p 0.0735) |

| aggregate | controls | full | P0 | P1 |
|---|---|---|---|---|
| hess_mismatch_dec | sealed | -0.010 (p 0.8146) | -0.147 (p 0.0020) | -0.171 (p 0.0010) |
| hess_mismatch_dec | multiscale | +0.001 (p 0.9835) | -0.127 (p 0.0050) | -0.153 (p 0.0010) |
| hess_mismatch_emp | sealed | -0.055 (p 0.2139) | -0.167 (p 0.0005) | -0.188 (p 0.0005) |
| hess_mismatch_emp | multiscale | -0.040 (p 0.3763) | -0.145 (p 0.0010) | -0.166 (p 0.0010) |
| align_cos_full | sealed | +0.020 (p 0.6407) | -0.009 (p 0.8261) | +0.060 (p 0.1694) |
| align_cos_full | multiscale | +0.020 (p 0.6582) | +0.007 (p 0.8671) | +0.077 (p 0.0945) |
| align_cos_tan | sealed | +0.023 (p 0.6117) | -0.016 (p 0.7286) | +0.067 (p 0.1264) |
| align_cos_tan | multiscale | +0.008 (p 0.8556) | -0.010 (p 0.8206) | +0.074 (p 0.1034) |


## Method notes

- `split_reliability.label_pass` calls the library functions of `probe_facing_split.run` in the same order with the same
  arguments, one label at a time; `probe_facing_split` itself runs every label and both d at once and imports torch. The
  reference check on all galaxies and a smoke test against `probe_facing_split --mode smoke` (the published code's small
  mode on the in-sphere fixture `fixtures.SMOKE`) show the two agree.
- The reference file holds the source path and sha, and per label every key of the stored d = 16 result row that the
  check compares (`REFERENCE_KEYS`); the command refuses a file taken from another record. Before the run,
  `compare_reference` found zero differences for all four labels between the stored record and the `r1-main` replication
  output (`/path/to/data/EffDim/curvyprobes-replication/r1/new/r1-main/09_physics_probe_facing_split.jsonl`). The run
  itself checks against the stored summaries only.
- ksplit's split is read by `nonlinear_gain.load_ksplit_split`, a read-only loader with sha, anchor, X and panel checks;
  only its `part` is used.
- One set of 1,000 block draws per label (`block_weights`) serves every column and the cross-half statistics. A draw
  whose partial is undefined is left out of the percentiles.
- Seeds: the permutations keep the published `prereg_stats.PERMUTATION_SEED`; the bootstrap uses 20261018; the half
  partition is ksplit's (`curvature_split.SEED` 20261016, partition offset 0).
