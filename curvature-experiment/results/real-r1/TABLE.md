# Stage R1, real labels by band of decoder bending: table

Written by `make_table.py` from `records/`. Terms and the statements' exact wording: `PREREGISTRATION.md`. Intervals are 2.5 to 97.5 percentiles of the block bootstrap over anchors.

## `real_r1_vit_base_d16.jsonl`

| encoder | anchors | code commit | geometry | spectra check: median, 95th percentile | pre-registration sha256 | threads | wall |
|---|---|---|---|---|---|---|---|
| `vit_base` (d = 16) | 512 (all) | `18c7063` | stored geometry, sha256 `e0e8eca8…721538bf` | 2.1e-08, 4.5e-08 | `f8e51dd4…f05314b3` | 8 | 10.2 min |

### Pre-registered statements

| id | statement | value | result |
|---|---|---|---|
| G | near least squares, a noise-free linear target reads 1 within 0.01 in every view, and a noisy one reads 1 within 0.05 over all patterns and within 0.1 in the strong and the weak band | 0.000109, 1.011, 1.007, 1.015 | **held** |
| P1:mag_r | the twin's capture in the strong band minus the weak band at the fixed penalty has an interval above zero | 0.095, 0.071, 0.120 | **held** |
| F3:mag_r | the interval of the twin's strong-minus-weak capture at the fixed penalty includes zero or lies below it | 0.071, 0.120 | **not met** |
| P2:mag_r | the twin's capture at the tuned penalty is in [0.9, 1.1] over all patterns and its strong and weak bands differ by at most 0.1 | 0.954, 0.013 | **held** |
| F4:mag_r | at the tuned penalty the interval of label minus twin includes zero over all patterns, in the strong band and in the weak band | -0.362, -0.284, -0.297, -0.200, -0.543, -0.371 | **not met** |
| O1:mag_r | ours: at the tuned penalty the interval of label minus twin over all patterns lies below zero | -0.322, -0.362, -0.284 | **held** |
| O2:mag_r | ours: at the tuned penalty the contrast of label minus twin, strong band minus weak band, has an interval above zero | 0.218, 0.133, 0.310 | **held** |
| P1:photo_z | the twin's capture in the strong band minus the weak band at the fixed penalty has an interval above zero | 0.060, 0.028, 0.085 | **held** |
| F3:photo_z | the interval of the twin's strong-minus-weak capture at the fixed penalty includes zero or lies below it | 0.028, 0.085 | **not met** |
| P2:photo_z | the twin's capture at the tuned penalty is in [0.9, 1.1] over all patterns and its strong and weak bands differ by at most 0.1 | 0.984, -0.00784 | **held** |
| F4:photo_z | at the tuned penalty the interval of label minus twin includes zero over all patterns, in the strong band and in the weak band | -0.471, -0.347, -0.394, -0.274, -0.598, -0.402 | **not met** |
| O1:photo_z | ours: at the tuned penalty the interval of label minus twin over all patterns lies below zero | -0.408, -0.471, -0.347 | **held** |
| O2:photo_z | ours: at the tuned penalty the contrast of label minus twin, strong band minus weak band, has an interval above zero | 0.167, 0.093, 0.237 | **held** |
| P1:smooth_fraction | the twin's capture in the strong band minus the weak band at the fixed penalty has an interval above zero | 0.129, 0.091, 0.168 | **held** |
| F3:smooth_fraction | the interval of the twin's strong-minus-weak capture at the fixed penalty includes zero or lies below it | 0.091, 0.168 | **not met** |
| P2:smooth_fraction | the twin's capture at the tuned penalty is in [0.9, 1.1] over all patterns and its strong and weak bands differ by at most 0.1 | 0.987, 0.033 | **held** |
| F4:smooth_fraction | at the tuned penalty the interval of label minus twin includes zero over all patterns, in the strong band and in the weak band | -0.445, -0.364, -0.347, -0.260, -0.574, -0.390 | **not met** |
| O1:smooth_fraction | ours: at the tuned penalty the interval of label minus twin over all patterns lies below zero | -0.408, -0.445, -0.364 | **held** |
| O2:smooth_fraction | ours: at the tuned penalty the contrast of label minus twin, strong band minus weak band, has an interval above zero | 0.167, 0.075, 0.280 | **held** |
| P1:stellar_mass | the twin's capture in the strong band minus the weak band at the fixed penalty has an interval above zero | 0.036, 0.00177, 0.071 | **held** |
| F3:stellar_mass | the interval of the twin's strong-minus-weak capture at the fixed penalty includes zero or lies below it | 0.00177, 0.071 | **not met** |
| P2:stellar_mass | the twin's capture at the tuned penalty is in [0.9, 1.1] over all patterns and its strong and weak bands differ by at most 0.1 | 0.959, -0.029 | **held** |
| F4:stellar_mass | at the tuned penalty the interval of label minus twin includes zero over all patterns, in the strong band and in the weak band | -0.360, -0.266, -0.278, -0.180, -0.537, -0.391 | **not met** |
| O1:stellar_mass | ours: at the tuned penalty the interval of label minus twin over all patterns lies below zero | -0.319, -0.360, -0.266 | **held** |
| O2:stellar_mass | ours: at the tuned penalty the contrast of label minus twin, strong band minus weak band, has an interval above zero | 0.230, 0.175, 0.301 | **held** |

### The gate

16 linear functions of the embedding, 4 noisy copies each, noise set so that the out-of-fold R² at the tuned penalty (0.316) is 0.6656. Capture pooled over anchors, with its interval.

| probe | targets | directions | all | strong | weak |
|---|---|---|---|---|---|
| fixed penalty | noise-free | principal | 0.290 [0.284, 0.295] | 0.337 [0.327, 0.347] | 0.262 [0.251, 0.274] |
| fixed penalty | noise-free | random | 0.299 [0.287, 0.310] | 0.384 [0.363, 0.402] | 0.235 [0.222, 0.250] |
| fixed penalty | noise-free | pooled | 0.294 [0.286, 0.300] | 0.357 [0.343, 0.369] | 0.249 [0.239, 0.263] |
| fixed penalty | noisy | principal | 0.291 [0.282, 0.300] | 0.337 [0.324, 0.351] | 0.264 [0.251, 0.278] |
| fixed penalty | noisy | random | 0.299 [0.289, 0.310] | 0.384 [0.370, 0.398] | 0.234 [0.218, 0.251] |
| fixed penalty | noisy | pooled | 0.294 [0.286, 0.303] | 0.357 [0.345, 0.369] | 0.250 [0.238, 0.264] |
| tuned penalty | noise-free | principal | 0.986 [0.986, 0.987] | 0.989 [0.988, 0.989] | 0.984 [0.984, 0.985] |
| tuned penalty | noise-free | random | 0.969 [0.966, 0.971] | 0.980 [0.977, 0.982] | 0.954 [0.952, 0.958] |
| tuned penalty | noise-free | pooled | 0.979 [0.978, 0.980] | 0.985 [0.984, 0.986] | 0.970 [0.969, 0.972] |
| tuned penalty | noisy | principal | 0.998 [0.980, 1.015] | 0.997 [0.984, 1.010] | 1.003 [0.974, 1.029] |
| tuned penalty | noisy | random | 0.976 [0.961, 0.988] | 0.982 [0.958, 1.011] | 0.957 [0.933, 0.984] |
| tuned penalty | noisy | pooled | 0.988 [0.980, 0.998] | 0.991 [0.982, 0.999] | 0.982 [0.965, 0.998] |
| near least squares | noise-free | principal | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| near least squares | noise-free | random | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| near least squares | noise-free | pooled | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| near least squares | noisy | principal | 1.013 [0.996, 1.030] | 1.010 [0.997, 1.023] | 1.022 [0.993, 1.049] |
| near least squares | noisy | random | 1.009 [0.994, 1.023] | 1.003 [0.977, 1.036] | 1.006 [0.981, 1.034] |
| near least squares | noisy | pooled | 1.011 [1.003, 1.020] | 1.007 [0.997, 1.016] | 1.015 [0.996, 1.031] |

Pooled over the directions, by band of decoder strength (ranks of the patterns):

| probe | targets | 1 | 2-4 | 5-8 | 9-16 | 17-32 | 33-64 | 65-100 | 101-136 |
|---|---|---|---|---|---|---|---|---|---|
| fixed penalty | noise-free | 0.417 | 0.382 | 0.354 | 0.320 | 0.275 | 0.246 | 0.243 | 0.249 |
| fixed penalty | noisy | 0.417 | 0.377 | 0.357 | 0.322 | 0.278 | 0.246 | 0.243 | 0.250 |
| tuned penalty | noise-free | 0.983 | 0.987 | 0.986 | 0.984 | 0.980 | 0.975 | 0.972 | 0.970 |
| tuned penalty | noisy | 0.980 | 0.981 | 0.996 | 0.997 | 0.993 | 0.987 | 0.983 | 0.982 |
| near least squares | noise-free | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| near least squares | noisy | 0.997 | 0.994 | 1.011 | 1.015 | 1.015 | 1.014 | 1.014 | 1.015 |

### mag_r

86471 finite rows; 512 anchors entered. Out-of-fold R²: 0.5159 at the fixed penalty, 0.6645 at the tuned penalty (committed 0.6645; fold penalties 0.316, 1, 0.316, 1, 0.316). Largest difference from the paper's code path: 6.0e-13 label sd. The linear part's in-sample R² is 0.6747; the twins' noise sd is 0.569 to 0.575 of the label's sd, and their out-of-fold R² at the tuned penalty is 0.6645 to 0.6645.

**Fixed penalty.** Capture by view:

| patterns | label | twin, draws pooled | label − twin | one twin draw − the others, range | noise-free linear part | label: alignment / size | twin: alignment / size | denominator, lower bound / value: label / twin |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.267 [0.226, 0.310] | 0.395 [0.361, 0.434] | -0.128 [-0.166, -0.092] | -0.031 to +0.036 | 0.381 | 0.586 / 2.200 | 0.841 / 2.129 | 0.67 / 0.67 |
| 2-4 | 0.279 [0.256, 0.307] | 0.395 [0.376, 0.417] | -0.116 [-0.139, -0.094] | -0.029 to +0.024 | 0.389 | 0.644 / 2.313 | 0.822 / 2.083 | 0.69 / 0.71 |
| 5-8 | 0.252 [0.215, 0.297] | 0.346 [0.318, 0.380] | -0.094 [-0.120, -0.067] | -0.016 to +0.021 | 0.357 | 0.588 / 2.335 | 0.731 / 2.113 | 0.65 / 0.68 |
| 9-16 | 0.238 [0.216, 0.260] | 0.334 [0.314, 0.355] | -0.096 [-0.116, -0.076] | -0.015 to +0.022 | 0.342 | 0.519 / 2.179 | 0.674 / 2.019 | 0.69 / 0.71 |
| 17-32 | 0.197 [0.181, 0.214] | 0.311 [0.296, 0.324] | -0.114 [-0.134, -0.093] | -0.026 to +0.030 | 0.316 | 0.402 / 2.042 | 0.647 / 2.080 | 0.71 / 0.72 |
| 33-64 | 0.152 [0.139, 0.169] | 0.273 [0.253, 0.293] | -0.120 [-0.139, -0.101] | -0.033 to +0.045 | 0.276 | 0.337 / 2.212 | 0.562 / 2.060 | 0.70 / 0.74 |
| 65-100 | 0.142 [0.131, 0.154] | 0.276 [0.259, 0.296] | -0.134 [-0.157, -0.115] | -0.025 to +0.042 | 0.271 | 0.315 / 2.222 | 0.556 / 2.017 | 0.73 / 0.73 |
| 101-136 | 0.134 [0.115, 0.159] | 0.269 [0.246, 0.292] | -0.136 [-0.159, -0.109] | -0.029 to +0.032 | 0.268 | 0.283 / 2.114 | 0.521 / 1.935 | 0.70 / 0.75 |
| strong | 0.258 [0.234, 0.283] | 0.364 [0.349, 0.382] | -0.106 [-0.125, -0.090] | -0.010 to +0.019 | 0.366 | 0.584 / 2.263 | 0.757 / 2.080 | 0.70 / 0.72 |
| weak | 0.134 [0.115, 0.159] | 0.269 [0.246, 0.292] | -0.136 [-0.159, -0.109] | -0.029 to +0.032 | 0.268 | 0.283 / 2.114 | 0.521 / 1.935 | 0.70 / 0.75 |
| all | 0.201 [0.188, 0.215] | 0.323 [0.313, 0.333] | -0.122 [-0.134, -0.109] | -0.011 to +0.017 | 0.324 | 0.443 / 2.208 | 0.665 / 2.062 | 0.71 / 0.73 |

Strong band minus weak band: label 0.124 [0.102, 0.149], twin 0.095 [0.071, 0.120], label − twin (the contrast T) 0.029 [0.003, 0.054]; T for one twin draw against the others, range -0.036 to +0.037.

Curvature energy per pattern, in units of the label's energy per pattern over all patterns. "Not in the probe" is the cross-fit energy of label minus probe, HH − 2N + KK:

| patterns | label | its probe | not in the probe | twin | twin, not in its probe |
|---|---|---|---|---|---|
| 1 | 8.58 | 1.04 | 5.05 | 5.58 | 2.21 |
| 2-4 | 5.83 | 0.70 | 3.29 | 3.70 | 1.48 |
| 5-8 | 3.76 | 0.41 | 2.28 | 2.46 | 1.16 |
| 9-16 | 2.11 | 0.23 | 1.33 | 1.38 | 0.69 |
| 17-32 | 1.22 | 0.12 | 0.86 | 0.78 | 0.41 |
| 33-64 | 0.85 | 0.06 | 0.65 | 0.44 | 0.26 |
| 65-100 | 0.53 | 0.03 | 0.41 | 0.25 | 0.14 |
| 101-136 | 0.34 | 0.02 | 0.27 | 0.15 | 0.09 |
| strong | 3.62 | 0.41 | 2.17 | 2.35 | 1.05 |
| weak | 0.34 | 0.02 | 0.27 | 0.15 | 0.09 |
| all | 1.00 | 0.09 | 0.69 | 0.58 | 0.30 |

**Tuned penalty.** Capture by view:

| patterns | label | twin, draws pooled | label − twin | one twin draw − the others, range | noise-free linear part | label: alignment / size | twin: alignment / size | denominator, lower bound / value: label / twin |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.717 [0.643, 0.801] | 0.972 [0.932, 1.021] | -0.255 [-0.334, -0.176] | -0.117 to +0.065 | 0.955 | 0.828 / 1.154 | 1.024 / 1.053 | 0.67 / 0.67 |
| 2-4 | 0.744 [0.697, 0.787] | 0.982 [0.956, 1.011] | -0.237 [-0.289, -0.185] | -0.067 to +0.066 | 0.967 | 0.896 / 1.204 | 1.006 / 1.025 | 0.69 / 0.71 |
| 5-8 | 0.709 [0.620, 0.794] | 0.937 [0.911, 0.967] | -0.228 [-0.309, -0.150] | -0.058 to +0.048 | 0.962 | 0.838 / 1.182 | 0.977 / 1.043 | 0.65 / 0.68 |
| 9-16 | 0.686 [0.618, 0.736] | 0.949 [0.925, 0.974] | -0.262 [-0.328, -0.206] | -0.051 to +0.070 | 0.961 | 0.769 / 1.121 | 0.994 / 1.047 | 0.69 / 0.71 |
| 17-32 | 0.656 [0.620, 0.694] | 0.958 [0.933, 0.984] | -0.302 [-0.355, -0.248] | -0.083 to +0.119 | 0.956 | 0.713 / 1.087 | 1.007 / 1.051 | 0.71 / 0.72 |
| 33-64 | 0.576 [0.532, 0.625] | 0.938 [0.905, 0.973] | -0.362 [-0.430, -0.296] | -0.060 to +0.117 | 0.949 | 0.686 / 1.190 | 0.973 / 1.037 | 0.70 / 0.74 |
| 65-100 | 0.533 [0.500, 0.571] | 0.961 [0.912, 1.012] | -0.427 [-0.489, -0.375] | -0.072 to +0.115 | 0.939 | 0.640 / 1.200 | 1.008 / 1.049 | 0.73 / 0.73 |
| 101-136 | 0.483 [0.419, 0.561] | 0.946 [0.887, 1.014] | -0.463 [-0.543, -0.371] | -0.076 to +0.070 | 0.938 | 0.562 / 1.163 | 1.013 / 1.071 | 0.70 / 0.75 |
| strong | 0.714 [0.653, 0.759] | 0.959 [0.944, 0.976] | -0.244 [-0.297, -0.200] | -0.034 to +0.053 | 0.962 | 0.833 / 1.167 | 0.997 / 1.040 | 0.70 / 0.72 |
| weak | 0.483 [0.419, 0.561] | 0.946 [0.887, 1.014] | -0.463 [-0.543, -0.371] | -0.076 to +0.070 | 0.938 | 0.562 / 1.163 | 1.013 / 1.071 | 0.70 / 0.75 |
| all | 0.632 [0.588, 0.670] | 0.954 [0.940, 0.968] | -0.322 [-0.362, -0.284] | -0.030 to +0.039 | 0.954 | 0.734 / 1.162 | 0.997 / 1.045 | 0.71 / 0.73 |

Strong band minus weak band: label 0.231 [0.187, 0.268], twin 0.013 [-0.061, 0.081], label − twin (the contrast T) 0.218 [0.133, 0.310]; T for one twin draw against the others, range -0.078 to +0.100.

Curvature energy per pattern, in units of the label's energy per pattern over all patterns. "Not in the probe" is the cross-fit energy of label minus probe, HH − 2N + KK:

| patterns | label | its probe | not in the probe | twin | twin, not in its probe |
|---|---|---|---|---|---|
| 1 | 8.58 | 5.33 | 1.61 | 5.58 | -0.12 |
| 2-4 | 5.83 | 3.61 | 0.75 | 3.70 | -0.02 |
| 5-8 | 3.76 | 2.26 | 0.69 | 2.46 | 0.06 |
| 9-16 | 2.11 | 1.29 | 0.50 | 1.38 | 0.01 |
| 17-32 | 1.22 | 0.73 | 0.35 | 0.78 | -0.00 |
| 33-64 | 0.85 | 0.41 | 0.28 | 0.44 | 0.01 |
| 65-100 | 0.53 | 0.24 | 0.20 | 0.25 | -0.00 |
| 101-136 | 0.34 | 0.14 | 0.15 | 0.15 | -0.00 |
| strong | 3.62 | 2.22 | 0.67 | 2.35 | 0.01 |
| weak | 0.34 | 0.14 | 0.15 | 0.15 | -0.00 |
| all | 1.00 | 0.54 | 0.28 | 0.58 | 0.00 |

### photo_z

80035 finite rows; 509 anchors entered. Out-of-fold R²: 0.5082 at the fixed penalty, 0.6666 at the tuned penalty (committed 0.6666; fold penalties 0.316, 0.316, 0.316, 0.316, 0.316). Largest difference from the paper's code path: 8.3e-13 label sd. The linear part's in-sample R² is 0.6742; the twins' noise sd is 0.567 to 0.573 of the label's sd, and their out-of-fold R² at the tuned penalty is 0.6666 to 0.6666.

**Fixed penalty.** Capture by view:

| patterns | label | twin, draws pooled | label − twin | one twin draw − the others, range | noise-free linear part | label: alignment / size | twin: alignment / size | denominator, lower bound / value: label / twin |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.291 [0.250, 0.346] | 0.462 [0.412, 0.513] | -0.171 [-0.206, -0.135] | -0.039 to +0.069 | 0.455 | 0.606 / 2.082 | 0.779 / 1.686 | 0.63 / 0.72 |
| 2-4 | 0.231 [0.197, 0.275] | 0.369 [0.344, 0.397] | -0.139 [-0.162, -0.111] | -0.039 to +0.041 | 0.374 | 0.480 / 2.080 | 0.688 / 1.863 | 0.61 / 0.67 |
| 5-8 | 0.161 [0.141, 0.191] | 0.315 [0.283, 0.344] | -0.153 [-0.182, -0.122] | -0.026 to +0.025 | 0.314 | 0.335 / 2.077 | 0.572 / 1.819 | 0.58 / 0.72 |
| 9-16 | 0.169 [0.148, 0.193] | 0.306 [0.283, 0.330] | -0.137 [-0.155, -0.117] | -0.013 to +0.020 | 0.308 | 0.328 / 1.943 | 0.585 / 1.911 | 0.66 / 0.71 |
| 17-32 | 0.137 [0.120, 0.168] | 0.279 [0.263, 0.300] | -0.142 [-0.154, -0.123] | -0.020 to +0.042 | 0.281 | 0.308 / 2.243 | 0.594 / 2.126 | 0.57 / 0.68 |
| 33-64 | 0.129 [0.119, 0.145] | 0.259 [0.244, 0.277] | -0.130 [-0.143, -0.115] | -0.035 to +0.037 | 0.264 | 0.326 / 2.525 | 0.541 / 2.086 | 0.61 / 0.72 |
| 65-100 | 0.134 [0.116, 0.158] | 0.298 [0.272, 0.331] | -0.164 [-0.205, -0.127] | -0.035 to +0.023 | 0.286 | 0.350 / 2.610 | 0.616 / 2.063 | 0.63 / 0.73 |
| 101-136 | 0.139 [0.115, 0.175] | 0.301 [0.276, 0.332] | -0.162 [-0.194, -0.126] | -0.056 to +0.090 | 0.294 | 0.346 / 2.491 | 0.630 / 2.092 | 0.62 / 0.73 |
| strong | 0.212 [0.190, 0.240] | 0.361 [0.341, 0.381] | -0.149 [-0.167, -0.129] | -0.017 to +0.011 | 0.361 | 0.433 / 2.048 | 0.654 / 1.815 | 0.64 / 0.72 |
| weak | 0.139 [0.115, 0.175] | 0.301 [0.276, 0.332] | -0.162 [-0.194, -0.126] | -0.056 to +0.090 | 0.294 | 0.346 / 2.491 | 0.630 / 2.092 | 0.62 / 0.73 |
| all | 0.162 [0.145, 0.186] | 0.314 [0.299, 0.330] | -0.151 [-0.167, -0.133] | -0.015 to +0.019 | 0.313 | 0.363 / 2.241 | 0.611 / 1.949 | 0.63 / 0.72 |

Strong band minus weak band: label 0.073 [0.046, 0.093], twin 0.060 [0.028, 0.085], label − twin (the contrast T) 0.013 [-0.013, 0.040]; T for one twin draw against the others, range -0.079 to +0.061.

Curvature energy per pattern, in units of the label's energy per pattern over all patterns. "Not in the probe" is the cross-fit energy of label minus probe, HH − 2N + KK:

| patterns | label | its probe | not in the probe | twin | twin, not in its probe |
|---|---|---|---|---|---|
| 1 | 10.85 | 1.52 | 6.05 | 5.55 | 1.94 |
| 2-4 | 4.69 | 0.52 | 3.04 | 2.61 | 1.20 |
| 5-8 | 2.66 | 0.21 | 2.01 | 1.19 | 0.65 |
| 9-16 | 1.74 | 0.15 | 1.31 | 0.95 | 0.52 |
| 17-32 | 1.53 | 0.09 | 1.20 | 0.71 | 0.41 |
| 33-64 | 0.91 | 0.05 | 0.73 | 0.38 | 0.23 |
| 65-100 | 0.57 | 0.03 | 0.45 | 0.20 | 0.11 |
| 101-136 | 0.34 | 0.02 | 0.27 | 0.13 | 0.07 |
| strong | 3.09 | 0.32 | 2.10 | 1.61 | 0.77 |
| weak | 0.34 | 0.02 | 0.27 | 0.13 | 0.07 |
| all | 1.00 | 0.07 | 0.75 | 0.45 | 0.24 |

**Tuned penalty.** Capture by view:

| patterns | label | twin, draws pooled | label − twin | one twin draw − the others, range | noise-free linear part | label: alignment / size | twin: alignment / size | denominator, lower bound / value: label / twin |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.694 [0.647, 0.760] | 1.002 [0.971, 1.030] | -0.308 [-0.373, -0.232] | -0.074 to +0.176 | 0.975 | 0.905 / 1.305 | 1.001 / 0.999 | 0.63 / 0.72 |
| 2-4 | 0.687 [0.627, 0.765] | 0.974 [0.949, 1.002] | -0.288 [-0.343, -0.218] | -0.095 to +0.069 | 0.976 | 0.868 / 1.264 | 1.004 / 1.030 | 0.61 / 0.67 |
| 5-8 | 0.576 [0.502, 0.674] | 0.990 [0.960, 1.015] | -0.414 [-0.495, -0.306] | -0.048 to +0.054 | 0.974 | 0.734 / 1.274 | 0.994 / 1.005 | 0.58 / 0.72 |
| 9-16 | 0.635 [0.592, 0.690] | 0.985 [0.959, 1.011] | -0.350 [-0.402, -0.292] | -0.076 to +0.110 | 0.974 | 0.749 / 1.179 | 0.999 / 1.014 | 0.66 / 0.71 |
| 17-32 | 0.577 [0.512, 0.673] | 0.974 [0.947, 1.008] | -0.397 [-0.453, -0.312] | -0.063 to +0.123 | 0.968 | 0.727 / 1.260 | 0.995 / 1.021 | 0.57 / 0.68 |
| 33-64 | 0.535 [0.499, 0.585] | 0.958 [0.927, 0.990] | -0.423 [-0.472, -0.369] | -0.126 to +0.087 | 0.961 | 0.721 / 1.349 | 0.989 / 1.033 | 0.61 / 0.72 |
| 65-100 | 0.502 [0.446, 0.565] | 1.023 [0.961, 1.106] | -0.522 [-0.659, -0.405] | -0.096 to +0.113 | 0.960 | 0.675 / 1.346 | 1.043 / 1.019 | 0.63 / 0.73 |
| 101-136 | 0.491 [0.435, 0.569] | 0.994 [0.928, 1.072] | -0.503 [-0.598, -0.402] | -0.170 to +0.235 | 0.959 | 0.615 / 1.251 | 1.017 / 1.023 | 0.62 / 0.73 |
| strong | 0.650 [0.597, 0.709] | 0.986 [0.968, 1.002] | -0.336 [-0.394, -0.274] | -0.036 to +0.028 | 0.975 | 0.813 / 1.250 | 1.000 / 1.014 | 0.64 / 0.72 |
| weak | 0.491 [0.435, 0.569] | 0.994 [0.928, 1.072] | -0.503 [-0.598, -0.402] | -0.170 to +0.235 | 0.959 | 0.615 / 1.251 | 1.017 / 1.023 | 0.62 / 0.73 |
| all | 0.575 [0.524, 0.634] | 0.984 [0.962, 1.004] | -0.408 [-0.471, -0.347] | -0.052 to +0.031 | 0.968 | 0.738 / 1.283 | 1.003 / 1.020 | 0.63 / 0.72 |

Strong band minus weak band: label 0.159 [0.116, 0.197], twin -0.008 [-0.086, 0.055], label − twin (the contrast T) 0.167 [0.093, 0.237]; T for one twin draw against the others, range -0.241 to +0.189.

Curvature energy per pattern, in units of the label's energy per pattern over all patterns. "Not in the probe" is the cross-fit energy of label minus probe, HH − 2N + KK:

| patterns | label | its probe | not in the probe | twin | twin, not in its probe |
|---|---|---|---|---|---|
| 1 | 10.85 | 5.76 | 1.56 | 5.55 | -0.00 |
| 2-4 | 4.69 | 2.55 | 0.80 | 2.61 | -0.01 |
| 5-8 | 2.66 | 1.20 | 0.80 | 1.19 | 0.01 |
| 9-16 | 1.74 | 0.94 | 0.47 | 0.95 | 0.00 |
| 17-32 | 1.53 | 0.70 | 0.46 | 0.71 | 0.00 |
| 33-64 | 0.91 | 0.36 | 0.30 | 0.38 | 0.00 |
| 65-100 | 0.57 | 0.21 | 0.21 | 0.20 | -0.01 |
| 101-136 | 0.34 | 0.13 | 0.14 | 0.13 | -0.00 |
| strong | 3.09 | 1.61 | 0.68 | 1.61 | 0.00 |
| weak | 0.34 | 0.13 | 0.14 | 0.13 | -0.00 |
| all | 1.00 | 0.45 | 0.30 | 0.45 | -0.00 |

### smooth_fraction

86471 finite rows; 512 anchors entered. Out-of-fold R²: 0.5340 at the fixed penalty, 0.6746 at the tuned penalty (committed 0.6746; fold penalties 0.316, 0.316, 0.316, 0.316, 0.316). Largest difference from the paper's code path: 8.2e-13 label sd. The linear part's in-sample R² is 0.6821; the twins' noise sd is 0.560 to 0.565 of the label's sd, and their out-of-fold R² at the tuned penalty is 0.6746 to 0.6746.

**Fixed penalty.** Capture by view:

| patterns | label | twin, draws pooled | label − twin | one twin draw − the others, range | noise-free linear part | label: alignment / size | twin: alignment / size | denominator, lower bound / value: label / twin |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.387 [0.337, 0.452] | 0.518 [0.468, 0.580] | -0.131 [-0.182, -0.083] | -0.053 to +0.090 | 0.509 | 0.699 / 1.808 | 0.909 / 1.755 | 0.66 / 0.71 |
| 2-4 | 0.238 [0.213, 0.266] | 0.384 [0.361, 0.411] | -0.147 [-0.176, -0.115] | -0.029 to +0.056 | 0.383 | 0.530 / 2.230 | 0.722 / 1.879 | 0.60 / 0.66 |
| 5-8 | 0.192 [0.171, 0.216] | 0.343 [0.312, 0.385] | -0.151 [-0.188, -0.121] | -0.033 to +0.019 | 0.333 | 0.448 / 2.338 | 0.644 / 1.879 | 0.65 / 0.71 |
| 9-16 | 0.191 [0.170, 0.211] | 0.320 [0.293, 0.350] | -0.129 [-0.150, -0.110] | -0.033 to +0.042 | 0.327 | 0.465 / 2.435 | 0.641 / 2.000 | 0.67 / 0.71 |
| 17-32 | 0.156 [0.137, 0.173] | 0.295 [0.276, 0.314] | -0.139 [-0.156, -0.119] | -0.023 to +0.019 | 0.293 | 0.404 / 2.590 | 0.604 / 2.047 | 0.66 / 0.72 |
| 33-64 | 0.141 [0.125, 0.159] | 0.295 [0.268, 0.325] | -0.154 [-0.180, -0.127] | -0.039 to +0.063 | 0.277 | 0.324 / 2.292 | 0.553 / 1.874 | 0.68 / 0.76 |
| 65-100 | 0.125 [0.105, 0.151] | 0.269 [0.251, 0.292] | -0.143 [-0.166, -0.123] | -0.025 to +0.030 | 0.267 | 0.238 / 1.896 | 0.451 / 1.680 | 0.69 / 0.72 |
| 101-136 | 0.130 [0.108, 0.155] | 0.274 [0.236, 0.309] | -0.144 [-0.175, -0.114] | -0.044 to +0.057 | 0.285 | 0.249 / 1.909 | 0.446 / 1.628 | 0.71 / 0.72 |
| strong | 0.250 [0.229, 0.278] | 0.403 [0.377, 0.434] | -0.153 [-0.171, -0.135] | -0.021 to +0.011 | 0.401 | 0.526 / 2.104 | 0.745 / 1.850 | 0.66 / 0.72 |
| weak | 0.130 [0.108, 0.155] | 0.274 [0.236, 0.309] | -0.144 [-0.175, -0.114] | -0.044 to +0.057 | 0.285 | 0.249 / 1.909 | 0.446 / 1.628 | 0.71 / 0.72 |
| all | 0.188 [0.169, 0.206] | 0.345 [0.326, 0.366] | -0.157 [-0.174, -0.141] | -0.020 to +0.015 | 0.340 | 0.406 / 2.167 | 0.638 / 1.852 | 0.68 / 0.74 |

Strong band minus weak band: label 0.120 [0.103, 0.144], twin 0.129 [0.091, 0.168], label − twin (the contrast T) -0.009 [-0.041, 0.027]; T for one twin draw against the others, range -0.055 to +0.055.

Curvature energy per pattern, in units of the label's energy per pattern over all patterns. "Not in the probe" is the cross-fit energy of label minus probe, HH − 2N + KK:

| patterns | label | its probe | not in the probe | twin | twin, not in its probe |
|---|---|---|---|---|---|
| 1 | 13.78 | 2.95 | 6.07 | 9.97 | 2.58 |
| 2-4 | 4.95 | 0.53 | 3.12 | 2.59 | 1.13 |
| 5-8 | 2.84 | 0.23 | 1.98 | 1.27 | 0.63 |
| 9-16 | 2.19 | 0.17 | 1.53 | 1.07 | 0.56 |
| 17-32 | 1.67 | 0.10 | 1.25 | 0.70 | 0.39 |
| 33-64 | 0.81 | 0.05 | 0.63 | 0.32 | 0.18 |
| 65-100 | 0.44 | 0.03 | 0.36 | 0.18 | 0.11 |
| 101-136 | 0.28 | 0.02 | 0.23 | 0.11 | 0.07 |
| strong | 3.60 | 0.43 | 2.23 | 1.96 | 0.81 |
| weak | 0.28 | 0.02 | 0.23 | 0.11 | 0.07 |
| all | 1.00 | 0.09 | 0.71 | 0.46 | 0.23 |

**Tuned penalty.** Capture by view:

| patterns | label | twin, draws pooled | label − twin | one twin draw − the others, range | noise-free linear part | label: alignment / size | twin: alignment / size | denominator, lower bound / value: label / twin |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.806 [0.742, 0.884] | 0.990 [0.945, 1.044] | -0.184 [-0.278, -0.084] | -0.111 to +0.208 | 0.974 | 0.896 / 1.112 | 1.014 / 1.024 | 0.66 / 0.71 |
| 2-4 | 0.671 [0.627, 0.732] | 0.985 [0.966, 1.007] | -0.313 [-0.366, -0.249] | -0.106 to +0.137 | 0.970 | 0.873 / 1.300 | 1.017 / 1.032 | 0.60 / 0.66 |
| 5-8 | 0.614 [0.568, 0.665] | 0.999 [0.962, 1.043] | -0.385 [-0.468, -0.306] | -0.098 to +0.045 | 0.962 | 0.824 / 1.344 | 1.036 / 1.037 | 0.65 / 0.71 |
| 9-16 | 0.608 [0.571, 0.644] | 0.956 [0.923, 0.992] | -0.349 [-0.395, -0.301] | -0.081 to +0.126 | 0.963 | 0.802 / 1.319 | 1.019 / 1.065 | 0.67 / 0.71 |
| 17-32 | 0.547 [0.490, 0.601] | 0.979 [0.949, 1.008] | -0.432 [-0.494, -0.369] | -0.078 to +0.089 | 0.965 | 0.715 / 1.307 | 1.002 / 1.024 | 0.66 / 0.72 |
| 33-64 | 0.505 [0.464, 0.555] | 1.037 [0.996, 1.082] | -0.532 [-0.598, -0.458] | -0.137 to +0.214 | 0.964 | 0.621 / 1.228 | 1.067 / 1.029 | 0.68 / 0.76 |
| 65-100 | 0.479 [0.443, 0.525] | 0.972 [0.923, 1.031] | -0.493 [-0.566, -0.430] | -0.091 to +0.087 | 0.954 | 0.556 / 1.162 | 1.006 / 1.034 | 0.69 / 0.72 |
| 101-136 | 0.473 [0.438, 0.511] | 0.948 [0.864, 1.043] | -0.475 [-0.574, -0.390] | -0.136 to +0.191 | 0.956 | 0.557 / 1.177 | 0.966 / 1.019 | 0.71 / 0.72 |
| strong | 0.673 [0.648, 0.707] | 0.981 [0.958, 1.006] | -0.308 [-0.347, -0.260] | -0.043 to +0.034 | 0.968 | 0.842 / 1.252 | 1.019 / 1.039 | 0.66 / 0.72 |
| weak | 0.473 [0.438, 0.511] | 0.948 [0.864, 1.043] | -0.475 [-0.574, -0.390] | -0.136 to +0.191 | 0.956 | 0.557 / 1.177 | 0.966 / 1.019 | 0.71 / 0.72 |
| all | 0.579 [0.551, 0.612] | 0.987 [0.966, 1.009] | -0.408 [-0.445, -0.364] | -0.042 to +0.059 | 0.965 | 0.720 / 1.243 | 1.019 / 1.033 | 0.68 / 0.74 |

Strong band minus weak band: label 0.200 [0.163, 0.248], twin 0.033 [-0.071, 0.124], label − twin (the contrast T) 0.167 [0.075, 0.280]; T for one twin draw against the others, range -0.157 to +0.152.

Curvature energy per pattern, in units of the label's energy per pattern over all patterns. "Not in the probe" is the cross-fit energy of label minus probe, HH − 2N + KK:

| patterns | label | its probe | not in the probe | twin | twin, not in its probe |
|---|---|---|---|---|---|
| 1 | 13.78 | 9.99 | 1.55 | 9.97 | -0.13 |
| 2-4 | 4.95 | 2.56 | 0.86 | 2.59 | -0.04 |
| 5-8 | 2.84 | 1.30 | 0.65 | 1.27 | -0.04 |
| 9-16 | 2.19 | 1.01 | 0.54 | 1.07 | -0.02 |
| 17-32 | 1.67 | 0.70 | 0.54 | 0.70 | -0.00 |
| 33-64 | 0.81 | 0.33 | 0.33 | 0.32 | -0.02 |
| 65-100 | 0.44 | 0.18 | 0.20 | 0.18 | -0.00 |
| 101-136 | 0.28 | 0.11 | 0.13 | 0.11 | 0.00 |
| strong | 3.60 | 1.93 | 0.69 | 1.96 | -0.03 |
| weak | 0.28 | 0.11 | 0.13 | 0.11 | 0.00 |
| all | 1.00 | 0.47 | 0.31 | 0.46 | -0.01 |

### stellar_mass

79490 finite rows; 509 anchors entered. Out-of-fold R²: 0.4775 at the fixed penalty, 0.6397 at the tuned penalty (committed 0.6397; fold penalties 0.316, 0.316, 0.316, 0.316, 0.316). Largest difference from the paper's code path: 8.3e-13 label sd. The linear part's in-sample R² is 0.6482; the twins' noise sd is 0.589 to 0.595 of the label's sd, and their out-of-fold R² at the tuned penalty is 0.6397 to 0.6397.

**Fixed penalty.** Capture by view:

| patterns | label | twin, draws pooled | label − twin | one twin draw − the others, range | noise-free linear part | label: alignment / size | twin: alignment / size | denominator, lower bound / value: label / twin |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.336 [0.279, 0.424] | 0.472 [0.428, 0.529] | -0.136 [-0.171, -0.083] | -0.088 to +0.079 | 0.479 | 0.637 / 1.893 | 0.828 / 1.753 | 0.58 / 0.70 |
| 2-4 | 0.200 [0.164, 0.248] | 0.316 [0.282, 0.352] | -0.116 [-0.143, -0.086] | -0.019 to +0.026 | 0.318 | 0.368 / 1.842 | 0.591 / 1.871 | 0.63 / 0.70 |
| 5-8 | 0.189 [0.167, 0.219] | 0.284 [0.263, 0.313] | -0.095 [-0.117, -0.074] | -0.023 to +0.022 | 0.282 | 0.447 / 2.361 | 0.639 / 2.249 | 0.63 / 0.68 |
| 9-16 | 0.191 [0.167, 0.216] | 0.297 [0.279, 0.316] | -0.106 [-0.123, -0.088] | -0.027 to +0.028 | 0.305 | 0.412 / 2.157 | 0.639 / 2.150 | 0.69 / 0.72 |
| 17-32 | 0.151 [0.126, 0.187] | 0.275 [0.260, 0.292] | -0.124 [-0.141, -0.099] | -0.027 to +0.025 | 0.283 | 0.315 / 2.091 | 0.605 / 2.199 | 0.62 / 0.72 |
| 33-64 | 0.144 [0.129, 0.162] | 0.268 [0.253, 0.286] | -0.125 [-0.135, -0.112] | -0.022 to +0.021 | 0.263 | 0.345 / 2.401 | 0.587 / 2.188 | 0.62 / 0.71 |
| 65-100 | 0.159 [0.141, 0.183] | 0.280 [0.255, 0.309] | -0.121 [-0.143, -0.098] | -0.029 to +0.029 | 0.283 | 0.384 / 2.406 | 0.591 / 2.111 | 0.68 / 0.72 |
| 101-136 | 0.150 [0.126, 0.180] | 0.305 [0.274, 0.344] | -0.155 [-0.184, -0.127] | -0.037 to +0.095 | 0.296 | 0.326 / 2.174 | 0.600 / 1.969 | 0.67 / 0.72 |
| strong | 0.227 [0.200, 0.263] | 0.341 [0.318, 0.367] | -0.114 [-0.129, -0.094] | -0.021 to +0.025 | 0.345 | 0.459 / 2.024 | 0.667 / 1.957 | 0.65 / 0.72 |
| weak | 0.150 [0.126, 0.180] | 0.305 [0.274, 0.344] | -0.155 [-0.184, -0.127] | -0.037 to +0.095 | 0.296 | 0.326 / 2.174 | 0.600 / 1.969 | 0.67 / 0.72 |
| all | 0.181 [0.160, 0.208] | 0.306 [0.289, 0.327] | -0.126 [-0.139, -0.109] | -0.011 to +0.017 | 0.308 | 0.387 / 2.143 | 0.626 / 2.043 | 0.66 / 0.72 |

Strong band minus weak band: label 0.077 [0.051, 0.104], twin 0.036 [0.002, 0.071], label − twin (the contrast T) 0.041 [0.016, 0.071]; T for one twin draw against the others, range -0.075 to +0.040.

Curvature energy per pattern, in units of the label's energy per pattern over all patterns. "Not in the probe" is the cross-fit energy of label minus probe, HH − 2N + KK:

| patterns | label | its probe | not in the probe | twin | twin, not in its probe |
|---|---|---|---|---|---|
| 1 | 12.71 | 2.26 | 6.42 | 8.34 | 2.71 |
| 2-4 | 4.14 | 0.45 | 2.93 | 2.63 | 1.41 |
| 5-8 | 3.22 | 0.26 | 2.26 | 2.03 | 1.13 |
| 9-16 | 2.02 | 0.18 | 1.43 | 1.28 | 0.70 |
| 17-32 | 1.36 | 0.10 | 1.05 | 0.78 | 0.45 |
| 33-64 | 0.91 | 0.05 | 0.71 | 0.44 | 0.26 |
| 65-100 | 0.52 | 0.03 | 0.39 | 0.26 | 0.15 |
| 101-136 | 0.33 | 0.02 | 0.26 | 0.15 | 0.08 |
| strong | 3.39 | 0.38 | 2.23 | 2.16 | 1.07 |
| weak | 0.33 | 0.02 | 0.26 | 0.15 | 0.08 |
| all | 1.00 | 0.08 | 0.72 | 0.56 | 0.30 |

**Tuned penalty.** Capture by view:

| patterns | label | twin, draws pooled | label − twin | one twin draw − the others, range | noise-free linear part | label: alignment / size | twin: alignment / size | denominator, lower bound / value: label / twin |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.763 [0.697, 0.872] | 0.968 [0.937, 1.004] | -0.206 [-0.276, -0.095] | -0.203 to +0.178 | 0.980 | 0.926 / 1.214 | 0.999 / 1.032 | 0.58 / 0.70 |
| 2-4 | 0.710 [0.640, 0.793] | 0.957 [0.925, 0.984] | -0.247 [-0.320, -0.156] | -0.049 to +0.117 | 0.971 | 0.822 / 1.158 | 0.989 / 1.034 | 0.63 / 0.70 |
| 5-8 | 0.721 [0.658, 0.796] | 0.960 [0.927, 1.001] | -0.239 [-0.290, -0.177] | -0.073 to +0.062 | 0.969 | 0.846 / 1.174 | 0.986 / 1.027 | 0.63 / 0.68 |
| 9-16 | 0.691 [0.647, 0.743] | 0.938 [0.902, 0.975] | -0.247 [-0.282, -0.208] | -0.056 to +0.067 | 0.976 | 0.795 / 1.149 | 0.957 / 1.020 | 0.69 / 0.72 |
| 17-32 | 0.607 [0.544, 0.694] | 0.942 [0.921, 0.964] | -0.336 [-0.402, -0.243] | -0.074 to +0.054 | 0.972 | 0.683 / 1.125 | 0.975 / 1.035 | 0.62 / 0.72 |
| 33-64 | 0.595 [0.554, 0.650] | 0.979 [0.943, 1.018] | -0.383 [-0.432, -0.329] | -0.085 to +0.096 | 0.964 | 0.733 / 1.231 | 1.006 / 1.028 | 0.62 / 0.71 |
| 65-100 | 0.596 [0.562, 0.648] | 0.956 [0.908, 1.006] | -0.360 [-0.422, -0.297] | -0.106 to +0.086 | 0.963 | 0.730 / 1.224 | 0.980 / 1.026 | 0.68 / 0.72 |
| 101-136 | 0.518 [0.466, 0.580] | 0.984 [0.931, 1.050] | -0.465 [-0.537, -0.391] | -0.125 to +0.309 | 0.961 | 0.594 / 1.145 | 1.002 / 1.018 | 0.67 / 0.72 |
| strong | 0.719 [0.668, 0.783] | 0.955 [0.933, 0.977] | -0.235 [-0.278, -0.180] | -0.079 to +0.071 | 0.974 | 0.844 / 1.173 | 0.981 / 1.028 | 0.65 / 0.72 |
| weak | 0.518 [0.466, 0.580] | 0.984 [0.931, 1.050] | -0.465 [-0.537, -0.391] | -0.125 to +0.309 | 0.961 | 0.594 / 1.145 | 1.002 / 1.018 | 0.67 / 0.72 |
| all | 0.640 [0.594, 0.697] | 0.959 [0.939, 0.980] | -0.319 [-0.360, -0.266] | -0.048 to +0.061 | 0.969 | 0.756 / 1.181 | 0.986 / 1.028 | 0.66 / 0.72 |

Strong band minus weak band: label 0.201 [0.168, 0.235], twin -0.029 [-0.090, 0.022], label − twin (the contrast T) 0.230 [0.175, 0.301]; T for one twin draw against the others, range -0.253 to +0.080.

Curvature energy per pattern, in units of the label's energy per pattern over all patterns. "Not in the probe" is the cross-fit energy of label minus probe, HH − 2N + KK:

| patterns | label | its probe | not in the probe | twin | twin, not in its probe |
|---|---|---|---|---|---|
| 1 | 12.71 | 7.99 | 1.31 | 8.34 | 0.01 |
| 2-4 | 4.14 | 2.54 | 0.80 | 2.63 | 0.03 |
| 5-8 | 3.22 | 1.98 | 0.55 | 2.03 | 0.03 |
| 9-16 | 2.02 | 1.22 | 0.44 | 1.28 | 0.06 |
| 17-32 | 1.36 | 0.73 | 0.44 | 0.78 | 0.02 |
| 33-64 | 0.91 | 0.44 | 0.27 | 0.44 | -0.00 |
| 65-100 | 0.52 | 0.25 | 0.15 | 0.26 | 0.01 |
| 101-136 | 0.33 | 0.15 | 0.14 | 0.15 | -0.00 |
| strong | 3.39 | 2.08 | 0.59 | 2.16 | 0.04 |
| weak | 0.33 | 0.15 | 0.14 | 0.15 | -0.00 |
| all | 1.00 | 0.54 | 0.26 | 0.56 | 0.01 |
