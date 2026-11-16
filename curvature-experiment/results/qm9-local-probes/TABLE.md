# Stage R1 and the local probes on QM9 (MoLFormer-XL, d = 16): table

Written by `make_table.py` from `records/`. Terms and the statements' exact wording: `PREREGISTRATION.md` and the ViT-B stages' pre-registrations it points to. Intervals: 2.5 to 97.5 percentiles of the 32-block bootstrap over anchors. Gains, R² and curvature in variance units are in units of the held-out label variance.

## QM9 against ViT-B

| quantity, tuned penalty | gap | mu | alpha | cv | ViT-B, four labels |
|---|---|---|---|---|---|
| α\* | 0.100 | 0.316 | 0.032 | 0.100 | 0.316 to 0.316 |
| out-of-fold R² at α\* | 0.827 | 0.510 | 0.808 | 0.871 | 0.640 to 0.675 |
| optimal probe's local R² | 0.737 | 0.354 | 0.777 | 0.796 | 0.502 to 0.614 |
| stage R1 capture, label | 0.598 | 0.402 | 0.650 | 0.688 | 0.575 to 0.640 |
| stage R1 capture, twin | 0.988 | 0.986 | 0.993 | 0.995 | 0.954 to 0.987 |
| curved share of held-out variance | 0.1528 | 0.1525 | 0.1231 | 0.1320 | 0.0614 to 0.0850 |
| unread curvature, variance units | 0.0463 | 0.0797 | 0.0309 | 0.0248 | 0.0059 to 0.0162 |
| ceiling gain | 0.0349 | 0.0413 | 0.0258 | 0.0230 | 0.0015 to 0.0039 |
| sheet refit gain | 0.0302 | 0.0310 | 0.0221 | 0.0199 | 0.0012 to 0.0036 |
| bend refit gain | 0.0468 | 0.0486 | 0.0482 | 0.0441 | 0.0059 to 0.0095 |
| bend refit gain, curved part | 0.0266 | 0.0286 | 0.0221 | 0.0200 | 0.0022 to 0.0039 |
| bend refit gain, off-chart part | 0.0197 | 0.0194 | 0.0255 | 0.0236 | 0.0037 to 0.0062 |
| ceiling gain, curved part | 0.0345 | 0.0408 | 0.0255 | 0.0228 | 0.0014 to 0.0038 |
| sheet refit gain, curved part | 0.0298 | 0.0306 | 0.0218 | 0.0197 | 0.0012 to 0.0036 |
| ceiling gain on the twins | -0.0003 | -0.0006 | -0.0003 | -0.0002 | -0.0006 to -0.0005 |
| bend refit gain on the twins | -0.0003 | -0.0006 | -0.0003 | -0.0002 | -0.0006 to -0.0005 |

### Pre-registered statements Q1 to Q8

| id | statement | value | result |
|---|---|---|---|
| Q1 | the label's curved share of held-out variance exceeds 0.085 for most labels | 0.153, 0.153, 0.123, 0.132 | held |
| Q2 | unread curvature in variance units exceeds 0.0083 for most labels | 0.046, 0.080, 0.031, 0.025 | held |
| Q3 | the ceiling's gain exceeds 0.0039 for most labels | 0.035, 0.041, 0.026, 0.023 | held |
| Q4 | the ceiling's gain is below 0.03 of local R^2 for every label | 0.035, 0.041, 0.026, 0.023 | failed |
| Q5 | the bend refit's total gain exceeds 0.0095 for most labels | 0.047, 0.049, 0.048, 0.044 | held |
| Q6 | the sheet refit's curved gain is below half the ceiling's for most labels | 0.864, 0.749, 0.856, 0.862 | failed |
| Q7 | stage R1's capture of the label at the tuned penalty exceeds 0.64 for most labels | 0.598, 0.402, 0.650, 0.688 | failed |
| Q8 | the out-of-fold R^2 at alpha* is below 0.64 for mu and above 0.68 for gap, alpha and cv | 0.827, 0.510, 0.808, 0.871 | held |


## `real_r1_molformer_xl_d16.jsonl`

| encoder | anchors | code commit | geometry | spectra check: median, 95th percentile | pre-registration sha256 | threads | wall |
|---|---|---|---|---|---|---|---|
| `molformer_xl` (d = 16) | 512 (all) | `3b0cb8d` | stored geometry, sha256 `24b75914…05b455ae` | 2.1e-08, 4.8e-08 | `f706911c…7945ba0e` | 8 | 12.3 min |

### Pre-registered statements

| id | statement | value | result |
|---|---|---|---|
| G | near least squares, a noise-free linear target reads 1 within 0.01 in every view, and a noisy one reads 1 within 0.05 over all patterns and within 0.1 in the strong and the weak band | 3.35e-05, 1.001, 1.003, 1.001 | **held** |
| P1:gap | the twin's capture in the strong band minus the weak band at the fixed penalty has an interval above zero | 0.045, 0.032, 0.060 | **held** |
| F3:gap | the interval of the twin's strong-minus-weak capture at the fixed penalty includes zero or lies below it | 0.032, 0.060 | **not met** |
| P2:gap | the twin's capture at the tuned penalty is in [0.9, 1.1] over all patterns and its strong and weak bands differ by at most 0.1 | 0.988, -0.00132 | **held** |
| F4:gap | at the tuned penalty the interval of label minus twin includes zero over all patterns, in the strong band and in the weak band | -0.429, -0.355, -0.364, -0.272, -0.481, -0.406 | **not met** |
| O1:gap | ours: at the tuned penalty the interval of label minus twin over all patterns lies below zero | -0.390, -0.429, -0.355 | **held** |
| O2:gap | ours: at the tuned penalty the contrast of label minus twin, strong band minus weak band, has an interval above zero | 0.128, 0.096, 0.158 | **held** |
| P1:mu | the twin's capture in the strong band minus the weak band at the fixed penalty has an interval above zero | 0.053, 0.038, 0.069 | **held** |
| F3:mu | the interval of the twin's strong-minus-weak capture at the fixed penalty includes zero or lies below it | 0.038, 0.069 | **not met** |
| P2:mu | the twin's capture at the tuned penalty is in [0.9, 1.1] over all patterns and its strong and weak bands differ by at most 0.1 | 0.986, 0.00288 | **held** |
| F4:mu | at the tuned penalty the interval of label minus twin includes zero over all patterns, in the strong band and in the weak band | -0.622, -0.539, -0.549, -0.457, -0.677, -0.596 | **not met** |
| O1:mu | ours: at the tuned penalty the interval of label minus twin over all patterns lies below zero | -0.584, -0.622, -0.539 | **held** |
| O2:mu | ours: at the tuned penalty the contrast of label minus twin, strong band minus weak band, has an interval above zero | 0.133, 0.100, 0.167 | **held** |
| P1:alpha | the twin's capture in the strong band minus the weak band at the fixed penalty has an interval above zero | 0.065, 0.044, 0.086 | **held** |
| F3:alpha | the interval of the twin's strong-minus-weak capture at the fixed penalty includes zero or lies below it | 0.044, 0.086 | **not met** |
| P2:alpha | the twin's capture at the tuned penalty is in [0.9, 1.1] over all patterns and its strong and weak bands differ by at most 0.1 | 0.993, -0.00348 | **held** |
| F4:alpha | at the tuned penalty the interval of label minus twin includes zero over all patterns, in the strong band and in the weak band | -0.374, -0.311, -0.348, -0.256, -0.408, -0.356 | **not met** |
| O1:alpha | ours: at the tuned penalty the interval of label minus twin over all patterns lies below zero | -0.344, -0.374, -0.311 | **held** |
| O2:alpha | ours: at the tuned penalty the contrast of label minus twin, strong band minus weak band, has an interval above zero | 0.077, 0.050, 0.112 | **held** |
| P1:cv | the twin's capture in the strong band minus the weak band at the fixed penalty has an interval above zero | 0.070, 0.054, 0.087 | **held** |
| F3:cv | the interval of the twin's strong-minus-weak capture at the fixed penalty includes zero or lies below it | 0.054, 0.087 | **not met** |
| P2:cv | the twin's capture at the tuned penalty is in [0.9, 1.1] over all patterns and its strong and weak bands differ by at most 0.1 | 0.995, 0.000647 | **held** |
| F4:cv | at the tuned penalty the interval of label minus twin includes zero over all patterns, in the strong band and in the weak band | -0.344, -0.269, -0.314, -0.217, -0.370, -0.302 | **not met** |
| O1:cv | ours: at the tuned penalty the interval of label minus twin over all patterns lies below zero | -0.306, -0.344, -0.269 | **held** |
| O2:cv | ours: at the tuned penalty the contrast of label minus twin, strong band minus weak band, has an interval above zero | 0.069, 0.041, 0.104 | **held** |

### The gate

16 linear functions of the embedding, 4 noisy copies each, noise set so that the out-of-fold R² at the tuned penalty (0.1) is 0.8178. Capture pooled over anchors, with its interval.

| probe | targets | directions | all | strong | weak |
|---|---|---|---|---|---|
| fixed penalty | noise-free | principal | 0.548 [0.540, 0.556] | 0.574 [0.564, 0.586] | 0.535 [0.529, 0.541] |
| fixed penalty | noise-free | random | 0.506 [0.499, 0.514] | 0.542 [0.532, 0.552] | 0.484 [0.478, 0.491] |
| fixed penalty | noise-free | pooled | 0.526 [0.519, 0.534] | 0.557 [0.548, 0.568] | 0.508 [0.503, 0.514] |
| fixed penalty | noisy | principal | 0.547 [0.540, 0.556] | 0.575 [0.565, 0.587] | 0.534 [0.528, 0.539] |
| fixed penalty | noisy | random | 0.506 [0.499, 0.513] | 0.543 [0.534, 0.553] | 0.484 [0.477, 0.491] |
| fixed penalty | noisy | pooled | 0.525 [0.519, 0.533] | 0.559 [0.549, 0.569] | 0.507 [0.502, 0.514] |
| tuned penalty | noise-free | principal | 0.999 [0.999, 0.999] | 0.999 [0.999, 0.999] | 0.999 [0.999, 0.999] |
| tuned penalty | noise-free | random | 0.996 [0.996, 0.996] | 0.996 [0.996, 0.997] | 0.995 [0.995, 0.995] |
| tuned penalty | noise-free | pooled | 0.997 [0.997, 0.997] | 0.998 [0.997, 0.998] | 0.997 [0.997, 0.997] |
| tuned penalty | noisy | principal | 1.000 [0.997, 1.003] | 1.002 [0.999, 1.005] | 1.001 [0.997, 1.004] |
| tuned penalty | noisy | random | 0.997 [0.995, 0.999] | 1.000 [0.997, 1.004] | 0.996 [0.992, 0.999] |
| tuned penalty | noisy | pooled | 0.998 [0.997, 1.000] | 1.001 [0.999, 1.004] | 0.998 [0.996, 1.000] |
| near least squares | noise-free | principal | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| near least squares | noise-free | random | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| near least squares | noise-free | pooled | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| near least squares | noisy | principal | 1.001 [0.999, 1.004] | 1.003 [1.000, 1.006] | 1.002 [0.999, 1.005] |
| near least squares | noisy | random | 1.001 [1.000, 1.003] | 1.004 [1.001, 1.007] | 1.001 [0.997, 1.004] |
| near least squares | noisy | pooled | 1.001 [0.999, 1.003] | 1.003 [1.001, 1.006] | 1.001 [0.999, 1.003] |

Pooled over the directions, by band of decoder strength (ranks of the patterns):

| probe | targets | 1 | 2-4 | 5-8 | 9-16 | 17-32 | 33-64 | 65-100 | 101-136 |
|---|---|---|---|---|---|---|---|---|---|
| fixed penalty | noise-free | 0.590 | 0.578 | 0.554 | 0.538 | 0.523 | 0.514 | 0.510 | 0.508 |
| fixed penalty | noisy | 0.593 | 0.583 | 0.555 | 0.538 | 0.523 | 0.512 | 0.509 | 0.507 |
| tuned penalty | noise-free | 0.998 | 0.998 | 0.998 | 0.997 | 0.997 | 0.997 | 0.997 | 0.997 |
| tuned penalty | noisy | 1.004 | 1.005 | 1.000 | 0.998 | 0.999 | 0.996 | 0.997 | 0.998 |
| near least squares | noise-free | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| near least squares | noisy | 1.007 | 1.007 | 1.003 | 1.001 | 1.001 | 1.000 | 1.000 | 1.001 |

### gap

130744 finite rows; 512 anchors entered. Out-of-fold R²: 0.7300 at the fixed penalty, 0.8273 at the tuned penalty (committed 0.8273; fold penalties 0.1, 0.1, 0.1, 0.316, 0.1). Largest difference from the paper's code path: 1.4e-12 label sd. The linear part's in-sample R² is 0.8299; the twins' noise sd is 0.412 to 0.414 of the label's sd, and their out-of-fold R² at the tuned penalty is 0.8273 to 0.8273.

**Fixed penalty.** Capture by view:

| patterns | label | twin, draws pooled | label − twin | one twin draw − the others, range | noise-free linear part | label: alignment / size | twin: alignment / size | denominator, lower bound / value: label / twin |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.377 [0.326, 0.430] | 0.536 [0.506, 0.567] | -0.159 [-0.189, -0.121] | -0.013 to +0.012 | 0.535 | 0.640 / 1.699 | 0.814 / 1.519 | 0.61 / 0.66 |
| 2-4 | 0.390 [0.349, 0.432] | 0.570 [0.547, 0.593] | -0.180 [-0.208, -0.151] | -0.019 to +0.018 | 0.569 | 0.603 / 1.545 | 0.832 / 1.460 | 0.69 / 0.71 |
| 5-8 | 0.359 [0.311, 0.408] | 0.546 [0.525, 0.566] | -0.186 [-0.222, -0.149] | -0.025 to +0.025 | 0.553 | 0.552 / 1.535 | 0.792 / 1.451 | 0.72 / 0.75 |
| 9-16 | 0.327 [0.296, 0.358] | 0.537 [0.518, 0.554] | -0.210 [-0.232, -0.188] | -0.012 to +0.010 | 0.537 | 0.481 / 1.474 | 0.761 / 1.418 | 0.71 / 0.75 |
| 17-32 | 0.314 [0.283, 0.341] | 0.534 [0.519, 0.548] | -0.220 [-0.241, -0.199] | -0.012 to +0.011 | 0.532 | 0.463 / 1.477 | 0.748 / 1.402 | 0.71 / 0.75 |
| 33-64 | 0.298 [0.272, 0.322] | 0.521 [0.502, 0.536] | -0.223 [-0.239, -0.208] | -0.014 to +0.008 | 0.525 | 0.441 / 1.480 | 0.729 / 1.398 | 0.69 / 0.72 |
| 65-100 | 0.279 [0.254, 0.304] | 0.512 [0.496, 0.524] | -0.232 [-0.251, -0.215] | -0.011 to +0.011 | 0.513 | 0.417 / 1.493 | 0.720 / 1.407 | 0.71 / 0.74 |
| 101-136 | 0.267 [0.241, 0.295] | 0.503 [0.483, 0.521] | -0.235 [-0.250, -0.218] | -0.016 to +0.011 | 0.503 | 0.395 / 1.477 | 0.715 / 1.424 | 0.72 / 0.75 |
| strong | 0.358 [0.319, 0.395] | 0.548 [0.529, 0.566] | -0.190 [-0.214, -0.164] | -0.012 to +0.014 | 0.549 | 0.551 / 1.539 | 0.795 / 1.452 | 0.71 / 0.73 |
| weak | 0.267 [0.241, 0.295] | 0.503 [0.483, 0.521] | -0.235 [-0.250, -0.218] | -0.016 to +0.011 | 0.503 | 0.395 / 1.477 | 0.715 / 1.424 | 0.72 / 0.75 |
| all | 0.308 [0.280, 0.336] | 0.527 [0.511, 0.540] | -0.219 [-0.236, -0.202] | -0.008 to +0.006 | 0.528 | 0.462 / 1.499 | 0.748 / 1.420 | 0.70 / 0.75 |

Strong band minus weak band: label 0.090 [0.069, 0.114], twin 0.045 [0.032, 0.060], label − twin (the contrast T) 0.046 [0.026, 0.065]; T for one twin draw against the others, range -0.023 to +0.024.

Curvature energy per pattern, in units of the label's energy per pattern over all patterns. "Not in the probe" is the cross-fit energy of label minus probe, HH − 2N + KK:

| patterns | label | its probe | not in the probe | twin | twin, not in its probe |
|---|---|---|---|---|---|
| 1 | 5.33 | 1.18 | 2.50 | 3.34 | 0.94 |
| 2-4 | 3.06 | 0.77 | 1.45 | 1.98 | 0.50 |
| 5-8 | 2.11 | 0.49 | 1.09 | 1.31 | 0.37 |
| 9-16 | 1.66 | 0.37 | 0.94 | 0.97 | 0.30 |
| 17-32 | 1.33 | 0.28 | 0.78 | 0.74 | 0.23 |
| 33-64 | 1.01 | 0.20 | 0.61 | 0.54 | 0.18 |
| 65-100 | 0.74 | 0.14 | 0.46 | 0.38 | 0.13 |
| 101-136 | 0.55 | 0.10 | 0.35 | 0.28 | 0.10 |
| strong | 2.26 | 0.53 | 1.17 | 1.39 | 0.39 |
| weak | 0.55 | 0.10 | 0.35 | 0.28 | 0.10 |
| all | 1.00 | 0.21 | 0.59 | 0.55 | 0.18 |

**Tuned penalty.** Capture by view:

| patterns | label | twin, draws pooled | label − twin | one twin draw − the others, range | noise-free linear part | label: alignment / size | twin: alignment / size | denominator, lower bound / value: label / twin |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.727 [0.684, 0.776] | 0.990 [0.975, 1.007] | -0.263 [-0.319, -0.204] | -0.021 to +0.030 | 0.990 | 0.852 / 1.171 | 1.003 / 1.013 | 0.61 / 0.66 |
| 2-4 | 0.707 [0.665, 0.750] | 0.995 [0.985, 1.005] | -0.288 [-0.333, -0.240] | -0.031 to +0.026 | 0.991 | 0.781 / 1.104 | 1.007 / 1.012 | 0.69 / 0.71 |
| 5-8 | 0.660 [0.593, 0.725] | 0.980 [0.966, 0.994] | -0.320 [-0.389, -0.254] | -0.041 to +0.047 | 0.991 | 0.726 / 1.099 | 1.001 / 1.021 | 0.72 / 0.75 |
| 9-16 | 0.632 [0.589, 0.673] | 0.990 [0.981, 0.998] | -0.358 [-0.403, -0.317] | -0.016 to +0.016 | 0.990 | 0.689 / 1.090 | 0.996 / 1.007 | 0.71 / 0.75 |
| 17-32 | 0.607 [0.569, 0.644] | 0.992 [0.980, 1.005] | -0.385 [-0.434, -0.342] | -0.021 to +0.020 | 0.989 | 0.667 / 1.099 | 1.001 / 1.010 | 0.71 / 0.75 |
| 33-64 | 0.577 [0.544, 0.610] | 0.985 [0.978, 0.992] | -0.408 [-0.442, -0.374] | -0.022 to +0.018 | 0.989 | 0.630 / 1.092 | 1.000 / 1.015 | 0.69 / 0.72 |
| 65-100 | 0.553 [0.518, 0.584] | 0.985 [0.977, 0.994] | -0.432 [-0.473, -0.397] | -0.020 to +0.013 | 0.987 | 0.607 / 1.098 | 1.003 / 1.018 | 0.71 / 0.74 |
| 101-136 | 0.546 [0.510, 0.583] | 0.990 [0.984, 0.998] | -0.445 [-0.481, -0.406] | -0.024 to +0.016 | 0.987 | 0.588 / 1.078 | 1.004 / 1.014 | 0.72 / 0.75 |
| strong | 0.672 [0.628, 0.716] | 0.989 [0.983, 0.995] | -0.317 [-0.364, -0.272] | -0.020 to +0.028 | 0.990 | 0.744 / 1.108 | 1.001 / 1.012 | 0.71 / 0.73 |
| weak | 0.546 [0.510, 0.583] | 0.990 [0.984, 0.998] | -0.445 [-0.481, -0.406] | -0.024 to +0.016 | 0.987 | 0.588 / 1.078 | 1.004 / 1.014 | 0.72 / 0.75 |
| all | 0.598 [0.563, 0.632] | 0.988 [0.983, 0.993] | -0.390 [-0.429, -0.355] | -0.012 to +0.009 | 0.989 | 0.656 / 1.097 | 1.001 / 1.014 | 0.70 / 0.75 |

Strong band minus weak band: label 0.126 [0.099, 0.151], twin -0.001 [-0.011, 0.007], label − twin (the contrast T) 0.128 [0.096, 0.158]; T for one twin draw against the others, range -0.031 to +0.037.

Curvature energy per pattern, in units of the label's energy per pattern over all patterns. "Not in the probe" is the cross-fit energy of label minus probe, HH − 2N + KK:

| patterns | label | its probe | not in the probe | twin | twin, not in its probe |
|---|---|---|---|---|---|
| 1 | 5.33 | 3.31 | 0.89 | 3.34 | -0.01 |
| 2-4 | 3.06 | 1.96 | 0.69 | 1.98 | -0.01 |
| 5-8 | 2.11 | 1.27 | 0.59 | 1.31 | -0.00 |
| 9-16 | 1.66 | 0.96 | 0.52 | 0.97 | 0.00 |
| 17-32 | 1.33 | 0.73 | 0.45 | 0.74 | -0.00 |
| 33-64 | 1.01 | 0.53 | 0.38 | 0.54 | 0.00 |
| 65-100 | 0.74 | 0.37 | 0.29 | 0.38 | -0.00 |
| 101-136 | 0.55 | 0.28 | 0.23 | 0.28 | -0.00 |
| strong | 2.26 | 1.37 | 0.59 | 1.39 | -0.00 |
| weak | 0.55 | 0.28 | 0.23 | 0.28 | -0.00 |
| all | 1.00 | 0.54 | 0.35 | 0.55 | -0.00 |

### mu

130744 finite rows; 512 anchors entered. Out-of-fold R²: 0.3919 at the fixed penalty, 0.5096 at the tuned penalty (committed 0.5096; fold penalties 0.316, 0.1, 0.316, 0.316, 0.316). Largest difference from the paper's code path: 7.1e-13 label sd. The linear part's in-sample R² is 0.5161; the twins' noise sd is 0.685 to 0.692 of the label's sd, and their out-of-fold R² at the tuned penalty is 0.5096 to 0.5096.

**Fixed penalty.** Capture by view:

| patterns | label | twin, draws pooled | label − twin | one twin draw − the others, range | noise-free linear part | label: alignment / size | twin: alignment / size | denominator, lower bound / value: label / twin |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.273 [0.241, 0.312] | 0.503 [0.459, 0.554] | -0.230 [-0.280, -0.186] | -0.059 to +0.053 | 0.508 | 0.497 / 1.818 | 0.810 / 1.609 | 0.56 / 0.62 |
| 2-4 | 0.269 [0.231, 0.312] | 0.516 [0.483, 0.550] | -0.247 [-0.283, -0.211] | -0.059 to +0.055 | 0.502 | 0.400 / 1.489 | 0.753 / 1.460 | 0.75 / 0.74 |
| 5-8 | 0.201 [0.171, 0.234] | 0.476 [0.448, 0.508] | -0.276 [-0.306, -0.242] | -0.023 to +0.042 | 0.471 | 0.276 / 1.376 | 0.677 / 1.422 | 0.71 / 0.74 |
| 9-16 | 0.202 [0.169, 0.239] | 0.472 [0.442, 0.505] | -0.270 [-0.293, -0.241] | -0.032 to +0.031 | 0.470 | 0.289 / 1.434 | 0.691 / 1.466 | 0.70 / 0.74 |
| 17-32 | 0.195 [0.170, 0.224] | 0.458 [0.433, 0.483] | -0.263 [-0.283, -0.241] | -0.023 to +0.027 | 0.456 | 0.284 / 1.456 | 0.671 / 1.467 | 0.73 / 0.75 |
| 33-64 | 0.170 [0.144, 0.201] | 0.459 [0.436, 0.483] | -0.289 [-0.307, -0.266] | -0.015 to +0.025 | 0.450 | 0.240 / 1.413 | 0.676 / 1.473 | 0.72 / 0.75 |
| 65-100 | 0.152 [0.127, 0.182] | 0.440 [0.416, 0.462] | -0.288 [-0.306, -0.264] | -0.019 to +0.031 | 0.439 | 0.223 / 1.464 | 0.649 / 1.475 | 0.71 / 0.75 |
| 101-136 | 0.148 [0.126, 0.174] | 0.435 [0.414, 0.457] | -0.286 [-0.302, -0.266] | -0.039 to +0.038 | 0.432 | 0.225 / 1.514 | 0.647 / 1.487 | 0.71 / 0.74 |
| strong | 0.226 [0.198, 0.259] | 0.488 [0.462, 0.514] | -0.262 [-0.283, -0.238] | -0.023 to +0.016 | 0.484 | 0.338 / 1.491 | 0.720 / 1.475 | 0.72 / 0.75 |
| weak | 0.148 [0.126, 0.174] | 0.435 [0.414, 0.457] | -0.286 [-0.302, -0.266] | -0.039 to +0.038 | 0.432 | 0.225 / 1.514 | 0.647 / 1.487 | 0.71 / 0.74 |
| all | 0.180 [0.154, 0.210] | 0.460 [0.438, 0.482] | -0.280 [-0.297, -0.259] | -0.019 to +0.017 | 0.456 | 0.263 / 1.466 | 0.678 / 1.475 | 0.72 / 0.75 |

Strong band minus weak band: label 0.078 [0.065, 0.093], twin 0.053 [0.038, 0.069], label − twin (the contrast T) 0.025 [0.011, 0.038]; T for one twin draw against the others, range -0.038 to +0.039.

Curvature energy per pattern, in units of the label's energy per pattern over all patterns. "Not in the probe" is the cross-fit energy of label minus probe, HH − 2N + KK:

| patterns | label | its probe | not in the probe | twin | twin, not in its probe |
|---|---|---|---|---|---|
| 1 | 4.77 | 0.72 | 2.88 | 2.28 | 0.70 |
| 2-4 | 2.32 | 0.42 | 1.49 | 1.18 | 0.38 |
| 5-8 | 1.90 | 0.28 | 1.41 | 0.82 | 0.31 |
| 9-16 | 1.62 | 0.23 | 1.19 | 0.71 | 0.27 |
| 17-32 | 1.27 | 0.17 | 0.94 | 0.54 | 0.22 |
| 33-64 | 1.01 | 0.12 | 0.79 | 0.39 | 0.15 |
| 65-100 | 0.81 | 0.08 | 0.65 | 0.28 | 0.12 |
| 101-136 | 0.62 | 0.06 | 0.49 | 0.21 | 0.09 |
| strong | 2.02 | 0.31 | 1.41 | 0.92 | 0.33 |
| weak | 0.62 | 0.06 | 0.49 | 0.21 | 0.09 |
| all | 1.00 | 0.12 | 0.76 | 0.39 | 0.15 |

**Tuned penalty.** Capture by view:

| patterns | label | twin, draws pooled | label − twin | one twin draw − the others, range | noise-free linear part | label: alignment / size | twin: alignment / size | denominator, lower bound / value: label / twin |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.556 [0.485, 0.634] | 0.973 [0.943, 1.012] | -0.417 [-0.506, -0.332] | -0.105 to +0.092 | 0.982 | 0.671 / 1.208 | 1.014 / 1.042 | 0.56 / 0.62 |
| 2-4 | 0.547 [0.497, 0.606] | 1.012 [0.979, 1.049] | -0.465 [-0.530, -0.398] | -0.134 to +0.071 | 0.980 | 0.572 / 1.047 | 1.030 / 1.018 | 0.75 / 0.74 |
| 5-8 | 0.446 [0.402, 0.502] | 0.991 [0.963, 1.022] | -0.546 [-0.603, -0.475] | -0.074 to +0.070 | 0.978 | 0.456 / 1.024 | 1.014 / 1.023 | 0.71 / 0.74 |
| 9-16 | 0.440 [0.402, 0.488] | 0.977 [0.950, 1.003] | -0.537 [-0.586, -0.482] | -0.035 to +0.046 | 0.976 | 0.453 / 1.031 | 1.012 / 1.036 | 0.70 / 0.74 |
| 17-32 | 0.430 [0.397, 0.471] | 0.978 [0.951, 1.002] | -0.548 [-0.588, -0.501] | -0.054 to +0.059 | 0.976 | 0.433 / 1.007 | 0.993 / 1.016 | 0.73 / 0.75 |
| 33-64 | 0.386 [0.351, 0.431] | 0.993 [0.978, 1.006] | -0.607 [-0.646, -0.559] | -0.030 to +0.052 | 0.976 | 0.383 / 0.994 | 1.013 / 1.020 | 0.72 / 0.75 |
| 65-100 | 0.355 [0.317, 0.404] | 0.980 [0.962, 0.996] | -0.625 [-0.669, -0.570] | -0.049 to +0.067 | 0.973 | 0.364 / 1.026 | 1.002 / 1.022 | 0.71 / 0.75 |
| 101-136 | 0.346 [0.313, 0.385] | 0.985 [0.966, 1.007] | -0.639 [-0.677, -0.596] | -0.077 to +0.089 | 0.973 | 0.356 / 1.029 | 1.006 / 1.021 | 0.71 / 0.74 |
| strong | 0.481 [0.445, 0.526] | 0.988 [0.972, 1.002] | -0.506 [-0.549, -0.457] | -0.065 to +0.027 | 0.978 | 0.510 / 1.060 | 1.017 / 1.030 | 0.72 / 0.75 |
| weak | 0.346 [0.313, 0.385] | 0.985 [0.966, 1.007] | -0.639 [-0.677, -0.596] | -0.077 to +0.089 | 0.973 | 0.356 / 1.029 | 1.006 / 1.021 | 0.71 / 0.74 |
| all | 0.402 [0.367, 0.445] | 0.986 [0.974, 0.996] | -0.584 [-0.622, -0.539] | -0.027 to +0.026 | 0.976 | 0.412 / 1.025 | 1.008 / 1.023 | 0.72 / 0.75 |

Strong band minus weak band: label 0.135 [0.114, 0.157], twin 0.003 [-0.020, 0.022], label − twin (the contrast T) 0.133 [0.100, 0.167]; T for one twin draw against the others, range -0.088 to +0.077.

Curvature energy per pattern, in units of the label's energy per pattern over all patterns. "Not in the probe" is the cross-fit energy of label minus probe, HH − 2N + KK:

| patterns | label | its probe | not in the probe | twin | twin, not in its probe |
|---|---|---|---|---|---|
| 1 | 4.77 | 2.19 | 1.66 | 2.28 | -0.03 |
| 2-4 | 2.32 | 1.21 | 1.00 | 1.18 | -0.03 |
| 5-8 | 1.90 | 0.83 | 1.03 | 0.82 | -0.01 |
| 9-16 | 1.62 | 0.69 | 0.89 | 0.71 | -0.01 |
| 17-32 | 1.27 | 0.54 | 0.72 | 0.54 | 0.00 |
| 33-64 | 1.01 | 0.39 | 0.62 | 0.39 | -0.00 |
| 65-100 | 0.81 | 0.28 | 0.51 | 0.28 | -0.00 |
| 101-136 | 0.62 | 0.21 | 0.40 | 0.21 | -0.00 |
| strong | 2.02 | 0.92 | 0.99 | 0.92 | -0.01 |
| weak | 0.62 | 0.21 | 0.40 | 0.21 | -0.00 |
| all | 1.00 | 0.39 | 0.59 | 0.39 | -0.00 |

### alpha

130744 finite rows; 512 anchors entered. Out-of-fold R²: 0.6463 at the fixed penalty, 0.8082 at the tuned penalty (committed 0.8082; fold penalties 0.1, 0.0316, 0.000316, 0.1, 3.16e-05). Largest difference from the paper's code path: 4.3e-10 label sd. The linear part's in-sample R² is 0.8112; the twins' noise sd is 0.435 to 0.437 of the label's sd, and their out-of-fold R² at the tuned penalty is 0.8082 to 0.8082.

**Fixed penalty.** Capture by view:

| patterns | label | twin, draws pooled | label − twin | one twin draw − the others, range | noise-free linear part | label: alignment / size | twin: alignment / size | denominator, lower bound / value: label / twin |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.336 [0.265, 0.416] | 0.512 [0.462, 0.566] | -0.176 [-0.221, -0.128] | -0.021 to +0.023 | 0.514 | 0.446 / 1.329 | 0.708 / 1.382 | 0.70 / 0.72 |
| 2-4 | 0.326 [0.274, 0.398] | 0.494 [0.461, 0.533] | -0.168 [-0.198, -0.124] | -0.015 to +0.012 | 0.498 | 0.450 / 1.379 | 0.695 / 1.406 | 0.65 / 0.74 |
| 5-8 | 0.329 [0.294, 0.374] | 0.477 [0.452, 0.504] | -0.148 [-0.175, -0.117] | -0.007 to +0.005 | 0.477 | 0.491 / 1.493 | 0.698 / 1.465 | 0.69 / 0.71 |
| 9-16 | 0.293 [0.263, 0.333] | 0.442 [0.416, 0.471] | -0.148 [-0.168, -0.126] | -0.022 to +0.023 | 0.439 | 0.449 / 1.530 | 0.672 / 1.520 | 0.67 / 0.70 |
| 17-32 | 0.271 [0.245, 0.309] | 0.422 [0.400, 0.449] | -0.151 [-0.164, -0.137] | -0.009 to +0.010 | 0.422 | 0.406 / 1.497 | 0.623 / 1.474 | 0.68 / 0.71 |
| 33-64 | 0.263 [0.238, 0.293] | 0.419 [0.400, 0.439] | -0.157 [-0.169, -0.142] | -0.008 to +0.011 | 0.419 | 0.373 / 1.422 | 0.618 / 1.475 | 0.70 / 0.72 |
| 65-100 | 0.258 [0.235, 0.287] | 0.416 [0.395, 0.441] | -0.159 [-0.170, -0.147] | -0.009 to +0.006 | 0.418 | 0.361 / 1.400 | 0.613 / 1.472 | 0.70 / 0.73 |
| 101-136 | 0.248 [0.222, 0.280] | 0.405 [0.378, 0.436] | -0.157 [-0.168, -0.146] | -0.004 to +0.003 | 0.403 | 0.355 / 1.429 | 0.594 / 1.466 | 0.69 / 0.71 |
| strong | 0.314 [0.278, 0.358] | 0.470 [0.444, 0.499] | -0.156 [-0.176, -0.131] | -0.010 to +0.011 | 0.470 | 0.458 / 1.458 | 0.687 / 1.461 | 0.69 / 0.73 |
| weak | 0.248 [0.222, 0.280] | 0.405 [0.378, 0.436] | -0.157 [-0.168, -0.146] | -0.004 to +0.003 | 0.403 | 0.355 / 1.429 | 0.594 / 1.466 | 0.69 / 0.71 |
| all | 0.274 [0.248, 0.307] | 0.431 [0.410, 0.455] | -0.156 [-0.167, -0.144] | -0.005 to +0.007 | 0.431 | 0.395 / 1.441 | 0.633 / 1.469 | 0.70 / 0.72 |

Strong band minus weak band: label 0.066 [0.045, 0.091], twin 0.065 [0.044, 0.086], label − twin (the contrast T) 0.001 [-0.014, 0.022]; T for one twin draw against the others, range -0.011 to +0.008.

Curvature energy per pattern, in units of the label's energy per pattern over all patterns. "Not in the probe" is the cross-fit energy of label minus probe, HH − 2N + KK:

| patterns | label | its probe | not in the probe | twin | twin, not in its probe |
|---|---|---|---|---|---|
| 1 | 3.54 | 0.89 | 2.06 | 2.41 | 0.84 |
| 2-4 | 2.75 | 0.65 | 1.60 | 1.85 | 0.67 |
| 5-8 | 2.16 | 0.48 | 1.22 | 1.47 | 0.55 |
| 9-16 | 1.85 | 0.35 | 1.12 | 1.22 | 0.50 |
| 17-32 | 1.44 | 0.26 | 0.92 | 0.91 | 0.40 |
| 33-64 | 1.00 | 0.19 | 0.66 | 0.65 | 0.29 |
| 65-100 | 0.73 | 0.13 | 0.48 | 0.47 | 0.21 |
| 101-136 | 0.54 | 0.09 | 0.37 | 0.34 | 0.16 |
| strong | 2.20 | 0.47 | 1.29 | 1.47 | 0.56 |
| weak | 0.54 | 0.09 | 0.37 | 0.34 | 0.16 |
| all | 1.00 | 0.19 | 0.64 | 0.65 | 0.28 |

**Tuned penalty.** Capture by view:

| patterns | label | twin, draws pooled | label − twin | one twin draw − the others, range | noise-free linear part | label: alignment / size | twin: alignment / size | denominator, lower bound / value: label / twin |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.704 [0.627, 0.788] | 0.990 [0.975, 1.006] | -0.286 [-0.367, -0.202] | -0.055 to +0.043 | 0.996 | 0.741 / 1.051 | 0.999 / 1.009 | 0.70 / 0.72 |
| 2-4 | 0.695 [0.622, 0.779] | 0.993 [0.981, 1.004] | -0.297 [-0.372, -0.211] | -0.019 to +0.016 | 0.995 | 0.727 / 1.045 | 1.000 / 1.008 | 0.65 / 0.74 |
| 5-8 | 0.695 [0.643, 0.750] | 0.990 [0.976, 1.000] | -0.295 [-0.342, -0.238] | -0.013 to +0.012 | 0.994 | 0.720 / 1.036 | 0.998 / 1.009 | 0.69 / 0.71 |
| 9-16 | 0.680 [0.647, 0.720] | 1.001 [0.992, 1.010] | -0.320 [-0.358, -0.278] | -0.040 to +0.030 | 0.994 | 0.699 / 1.027 | 1.004 / 1.003 | 0.67 / 0.70 |
| 17-32 | 0.652 [0.618, 0.691] | 0.994 [0.986, 1.002] | -0.342 [-0.377, -0.301] | -0.020 to +0.014 | 0.994 | 0.677 / 1.039 | 1.000 / 1.007 | 0.68 / 0.71 |
| 33-64 | 0.642 [0.610, 0.677] | 0.992 [0.984, 0.999] | -0.350 [-0.381, -0.316] | -0.018 to +0.031 | 0.994 | 0.640 / 0.997 | 1.000 / 1.008 | 0.70 / 0.72 |
| 65-100 | 0.628 [0.597, 0.658] | 0.989 [0.980, 0.997] | -0.361 [-0.389, -0.334] | -0.021 to +0.017 | 0.993 | 0.616 / 0.981 | 1.001 / 1.012 | 0.70 / 0.73 |
| 101-136 | 0.616 [0.588, 0.645] | 0.999 [0.990, 1.006] | -0.382 [-0.408, -0.356] | -0.015 to +0.011 | 0.993 | 0.603 / 0.978 | 1.003 / 1.004 | 0.69 / 0.71 |
| strong | 0.690 [0.647, 0.737] | 0.995 [0.988, 1.001] | -0.305 [-0.348, -0.256] | -0.013 to +0.013 | 0.994 | 0.715 / 1.036 | 1.001 / 1.006 | 0.69 / 0.73 |
| weak | 0.616 [0.588, 0.645] | 0.999 [0.990, 1.006] | -0.382 [-0.408, -0.356] | -0.015 to +0.011 | 0.993 | 0.603 / 0.978 | 1.003 / 1.004 | 0.69 / 0.71 |
| all | 0.650 [0.619, 0.683] | 0.993 [0.988, 0.998] | -0.344 [-0.374, -0.311] | -0.008 to +0.017 | 0.994 | 0.655 / 1.009 | 1.001 / 1.008 | 0.70 / 0.72 |

Strong band minus weak band: label 0.074 [0.047, 0.104], twin -0.003 [-0.014, 0.007], label − twin (the contrast T) 0.077 [0.050, 0.112]; T for one twin draw against the others, range -0.015 to +0.026.

Curvature energy per pattern, in units of the label's energy per pattern over all patterns. "Not in the probe" is the cross-fit energy of label minus probe, HH − 2N + KK:

| patterns | label | its probe | not in the probe | twin | twin, not in its probe |
|---|---|---|---|---|---|
| 1 | 3.54 | 2.37 | 0.92 | 2.41 | 0.00 |
| 2-4 | 2.75 | 1.83 | 0.75 | 1.85 | -0.00 |
| 5-8 | 2.16 | 1.45 | 0.61 | 1.47 | 0.00 |
| 9-16 | 1.85 | 1.22 | 0.56 | 1.22 | -0.00 |
| 17-32 | 1.44 | 0.90 | 0.47 | 0.91 | -0.00 |
| 33-64 | 1.00 | 0.65 | 0.36 | 0.65 | 0.00 |
| 65-100 | 0.73 | 0.46 | 0.28 | 0.47 | -0.00 |
| 101-136 | 0.54 | 0.34 | 0.21 | 0.34 | -0.00 |
| strong | 2.20 | 1.47 | 0.63 | 1.47 | -0.00 |
| weak | 0.54 | 0.34 | 0.21 | 0.34 | -0.00 |
| all | 1.00 | 0.64 | 0.34 | 0.65 | -0.00 |

### cv

130744 finite rows; 512 anchors entered. Out-of-fold R²: 0.7576 at the fixed penalty, 0.8706 at the tuned penalty (committed 0.8706; fold penalties 0.1, 0.0316, 0.1, 0.1, 0.1). Largest difference from the paper's code path: 1.3e-12 label sd. The linear part's in-sample R² is 0.8727; the twins' noise sd is 0.356 to 0.358 of the label's sd, and their out-of-fold R² at the tuned penalty is 0.8706 to 0.8706.

**Fixed penalty.** Capture by view:

| patterns | label | twin, draws pooled | label − twin | one twin draw − the others, range | noise-free linear part | label: alignment / size | twin: alignment / size | denominator, lower bound / value: label / twin |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.438 [0.363, 0.508] | 0.622 [0.583, 0.667] | -0.184 [-0.253, -0.124] | -0.028 to +0.029 | 0.624 | 0.523 / 1.194 | 0.782 / 1.257 | 0.68 / 0.71 |
| 2-4 | 0.399 [0.332, 0.472] | 0.584 [0.540, 0.625] | -0.185 [-0.222, -0.140] | -0.015 to +0.020 | 0.581 | 0.524 / 1.315 | 0.779 / 1.333 | 0.69 / 0.76 |
| 5-8 | 0.372 [0.327, 0.415] | 0.546 [0.526, 0.567] | -0.174 [-0.216, -0.137] | -0.010 to +0.013 | 0.544 | 0.501 / 1.347 | 0.740 / 1.355 | 0.71 / 0.72 |
| 9-16 | 0.372 [0.341, 0.406] | 0.514 [0.494, 0.533] | -0.141 [-0.172, -0.113] | -0.009 to +0.019 | 0.513 | 0.517 / 1.390 | 0.725 / 1.413 | 0.71 / 0.71 |
| 17-32 | 0.346 [0.310, 0.383] | 0.511 [0.485, 0.535] | -0.165 [-0.187, -0.144] | -0.009 to +0.008 | 0.508 | 0.484 / 1.399 | 0.700 / 1.370 | 0.70 / 0.71 |
| 33-64 | 0.335 [0.307, 0.366] | 0.501 [0.483, 0.518] | -0.166 [-0.183, -0.147] | -0.014 to +0.011 | 0.499 | 0.466 / 1.391 | 0.698 / 1.392 | 0.72 / 0.73 |
| 65-100 | 0.329 [0.299, 0.362] | 0.499 [0.479, 0.519] | -0.170 [-0.188, -0.152] | -0.013 to +0.016 | 0.497 | 0.451 / 1.372 | 0.694 / 1.390 | 0.72 / 0.73 |
| 101-136 | 0.315 [0.285, 0.348] | 0.480 [0.456, 0.503] | -0.165 [-0.182, -0.148] | -0.008 to +0.010 | 0.479 | 0.435 / 1.379 | 0.667 / 1.389 | 0.71 / 0.73 |
| strong | 0.386 [0.344, 0.429] | 0.550 [0.528, 0.571] | -0.164 [-0.198, -0.132] | -0.007 to +0.009 | 0.549 | 0.514 / 1.334 | 0.747 / 1.358 | 0.72 / 0.74 |
| weak | 0.315 [0.285, 0.348] | 0.480 [0.456, 0.503] | -0.165 [-0.182, -0.148] | -0.008 to +0.010 | 0.479 | 0.435 / 1.379 | 0.667 / 1.389 | 0.71 / 0.73 |
| all | 0.346 [0.314, 0.380] | 0.513 [0.493, 0.531] | -0.167 [-0.187, -0.147] | -0.010 to +0.006 | 0.511 | 0.474 / 1.371 | 0.706 / 1.378 | 0.72 / 0.73 |

Strong band minus weak band: label 0.070 [0.048, 0.093], twin 0.070 [0.054, 0.087], label − twin (the contrast T) 0.001 [-0.023, 0.026]; T for one twin draw against the others, range -0.009 to +0.015.

Curvature energy per pattern, in units of the label's energy per pattern over all patterns. "Not in the probe" is the cross-fit energy of label minus probe, HH − 2N + KK:

| patterns | label | its probe | not in the probe | twin | twin, not in its probe |
|---|---|---|---|---|---|
| 1 | 3.62 | 1.33 | 1.78 | 2.68 | 0.67 |
| 2-4 | 2.86 | 0.87 | 1.44 | 1.97 | 0.53 |
| 5-8 | 2.12 | 0.59 | 1.13 | 1.45 | 0.45 |
| 9-16 | 1.75 | 0.47 | 0.92 | 1.29 | 0.43 |
| 17-32 | 1.43 | 0.35 | 0.80 | 0.95 | 0.33 |
| 33-64 | 1.02 | 0.25 | 0.58 | 0.68 | 0.24 |
| 65-100 | 0.74 | 0.18 | 0.43 | 0.49 | 0.18 |
| 101-136 | 0.53 | 0.12 | 0.32 | 0.35 | 0.14 |
| strong | 2.17 | 0.63 | 1.12 | 1.54 | 0.47 |
| weak | 0.53 | 0.12 | 0.32 | 0.35 | 0.14 |
| all | 1.00 | 0.25 | 0.56 | 0.68 | 0.23 |

**Tuned penalty.** Capture by view:

| patterns | label | twin, draws pooled | label − twin | one twin draw − the others, range | noise-free linear part | label: alignment / size | twin: alignment / size | denominator, lower bound / value: label / twin |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.748 [0.663, 0.824] | 0.987 [0.970, 1.003] | -0.238 [-0.321, -0.165] | -0.035 to +0.034 | 0.993 | 0.767 / 1.024 | 1.000 / 1.013 | 0.68 / 0.71 |
| 2-4 | 0.724 [0.655, 0.802] | 0.997 [0.986, 1.007] | -0.273 [-0.336, -0.199] | -0.020 to +0.030 | 0.994 | 0.756 / 1.044 | 1.004 / 1.006 | 0.69 / 0.76 |
| 5-8 | 0.710 [0.649, 0.770] | 0.998 [0.986, 1.008] | -0.288 [-0.346, -0.228] | -0.014 to +0.022 | 0.992 | 0.730 / 1.028 | 1.002 / 1.005 | 0.71 / 0.72 |
| 9-16 | 0.734 [0.694, 0.773] | 0.990 [0.983, 0.998] | -0.256 [-0.298, -0.216] | -0.014 to +0.029 | 0.991 | 0.736 / 1.003 | 1.003 / 1.013 | 0.71 / 0.71 |
| 17-32 | 0.691 [0.650, 0.729] | 0.996 [0.991, 1.002] | -0.305 [-0.349, -0.266] | -0.010 to +0.017 | 0.991 | 0.717 / 1.038 | 1.003 / 1.007 | 0.70 / 0.71 |
| 33-64 | 0.680 [0.644, 0.717] | 0.997 [0.991, 1.004] | -0.317 [-0.355, -0.279] | -0.022 to +0.016 | 0.991 | 0.687 / 1.011 | 1.006 / 1.009 | 0.72 / 0.73 |
| 65-100 | 0.668 [0.631, 0.705] | 0.994 [0.990, 0.999] | -0.326 [-0.362, -0.290] | -0.025 to +0.029 | 0.991 | 0.668 / 1.000 | 1.003 / 1.009 | 0.72 / 0.73 |
| 101-136 | 0.657 [0.623, 0.692] | 0.992 [0.987, 0.999] | -0.335 [-0.370, -0.302] | -0.015 to +0.021 | 0.990 | 0.655 / 0.996 | 1.004 / 1.012 | 0.71 / 0.73 |
| strong | 0.727 [0.676, 0.778] | 0.993 [0.987, 0.998] | -0.266 [-0.314, -0.217] | -0.010 to +0.015 | 0.992 | 0.742 / 1.021 | 1.003 / 1.009 | 0.72 / 0.74 |
| weak | 0.657 [0.623, 0.692] | 0.992 [0.987, 0.999] | -0.335 [-0.370, -0.302] | -0.015 to +0.021 | 0.990 | 0.655 / 0.996 | 1.004 / 1.012 | 0.71 / 0.73 |
| all | 0.688 [0.650, 0.726] | 0.995 [0.992, 0.998] | -0.306 [-0.344, -0.269] | -0.015 to +0.011 | 0.991 | 0.698 / 1.014 | 1.004 / 1.009 | 0.72 / 0.73 |

Strong band minus weak band: label 0.070 [0.040, 0.104], twin 0.001 [-0.008, 0.007], label − twin (the contrast T) 0.069 [0.041, 0.104]; T for one twin draw against the others, range -0.016 to +0.015.

Curvature energy per pattern, in units of the label's energy per pattern over all patterns. "Not in the probe" is the cross-fit energy of label minus probe, HH − 2N + KK:

| patterns | label | its probe | not in the probe | twin | twin, not in its probe |
|---|---|---|---|---|---|
| 1 | 3.62 | 2.65 | 0.85 | 2.68 | 0.00 |
| 2-4 | 2.86 | 1.98 | 0.70 | 1.97 | -0.01 |
| 5-8 | 2.12 | 1.47 | 0.57 | 1.45 | -0.00 |
| 9-16 | 1.75 | 1.28 | 0.46 | 1.29 | -0.00 |
| 17-32 | 1.43 | 0.95 | 0.41 | 0.95 | -0.00 |
| 33-64 | 1.02 | 0.68 | 0.32 | 0.68 | -0.00 |
| 65-100 | 0.74 | 0.49 | 0.25 | 0.49 | -0.00 |
| 101-136 | 0.53 | 0.35 | 0.18 | 0.35 | -0.00 |
| strong | 2.17 | 1.54 | 0.56 | 1.54 | -0.00 |
| weak | 0.53 | 0.35 | 0.18 | 0.35 | -0.00 |
| all | 1.00 | 0.68 | 0.30 | 0.68 | -0.00 |

## `real_r1_molformer_xl_d16_gate.jsonl`

| encoder | anchors | code commit | geometry | spectra check: median, 95th percentile | pre-registration sha256 | threads | wall |
|---|---|---|---|---|---|---|---|
| `molformer_xl` (d = 16) | 512 (all) | `0154880` | stored geometry, sha256 `24b75914…05b455ae` | 2.1e-08, 4.8e-08 | none | 8 | 4.5 min |

### Pre-registered statements

| id | statement | value | result |
|---|---|---|---|
| G | near least squares, a noise-free linear target reads 1 within 0.01 in every view, and a noisy one reads 1 within 0.05 over all patterns and within 0.1 in the strong and the weak band | 3.35e-05, 1.003, 1.006, 1.004 | **held** |

### The gate

16 linear functions of the embedding, 4 noisy copies each, noise set so that the out-of-fold R² at the tuned penalty (0.316) is 0.6900. Capture pooled over anchors, with its interval.

| probe | targets | directions | all | strong | weak |
|---|---|---|---|---|---|
| fixed penalty | noise-free | principal | 0.548 [0.540, 0.556] | 0.574 [0.564, 0.586] | 0.535 [0.529, 0.541] |
| fixed penalty | noise-free | random | 0.506 [0.499, 0.514] | 0.542 [0.532, 0.552] | 0.484 [0.478, 0.491] |
| fixed penalty | noise-free | pooled | 0.526 [0.519, 0.534] | 0.557 [0.548, 0.568] | 0.508 [0.503, 0.514] |
| fixed penalty | noisy | principal | 0.546 [0.539, 0.555] | 0.576 [0.565, 0.587] | 0.534 [0.528, 0.539] |
| fixed penalty | noisy | random | 0.506 [0.499, 0.513] | 0.544 [0.535, 0.554] | 0.483 [0.476, 0.491] |
| fixed penalty | noisy | pooled | 0.525 [0.518, 0.533] | 0.559 [0.550, 0.570] | 0.507 [0.502, 0.513] |
| tuned penalty | noise-free | principal | 0.996 [0.996, 0.996] | 0.996 [0.996, 0.997] | 0.996 [0.996, 0.996] |
| tuned penalty | noise-free | random | 0.987 [0.987, 0.988] | 0.989 [0.989, 0.990] | 0.986 [0.985, 0.986] |
| tuned penalty | noise-free | pooled | 0.992 [0.991, 0.992] | 0.993 [0.993, 0.993] | 0.990 [0.990, 0.991] |
| tuned penalty | noisy | principal | 0.998 [0.994, 1.003] | 1.001 [0.996, 1.006] | 1.001 [0.995, 1.006] |
| tuned penalty | noisy | random | 0.991 [0.988, 0.994] | 0.996 [0.991, 1.003] | 0.987 [0.981, 0.992] |
| tuned penalty | noisy | pooled | 0.994 [0.991, 0.998] | 0.999 [0.995, 1.003] | 0.994 [0.989, 0.997] |
| near least squares | noise-free | principal | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| near least squares | noise-free | random | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| near least squares | noise-free | pooled | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| near least squares | noisy | principal | 1.003 [0.998, 1.007] | 1.005 [1.000, 1.010] | 1.006 [1.000, 1.011] |
| near least squares | noisy | random | 1.004 [1.001, 1.007] | 1.007 [1.002, 1.014] | 1.002 [0.997, 1.007] |
| near least squares | noisy | pooled | 1.003 [1.000, 1.007] | 1.006 [1.002, 1.011] | 1.004 [1.000, 1.007] |

Pooled over the directions, by band of decoder strength (ranks of the patterns):

| probe | targets | 1 | 2-4 | 5-8 | 9-16 | 17-32 | 33-64 | 65-100 | 101-136 |
|---|---|---|---|---|---|---|---|---|---|
| fixed penalty | noise-free | 0.590 | 0.578 | 0.554 | 0.538 | 0.523 | 0.514 | 0.510 | 0.508 |
| fixed penalty | noisy | 0.595 | 0.584 | 0.556 | 0.538 | 0.523 | 0.511 | 0.508 | 0.507 |
| tuned penalty | noise-free | 0.994 | 0.994 | 0.993 | 0.992 | 0.992 | 0.991 | 0.991 | 0.990 |
| tuned penalty | noisy | 1.005 | 1.004 | 0.998 | 0.994 | 0.995 | 0.991 | 0.992 | 0.994 |
| near least squares | noise-free | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| near least squares | noisy | 1.011 | 1.011 | 1.006 | 1.003 | 1.004 | 1.001 | 1.002 | 1.004 |
## The local probes

| stage | anchors | code commit | geometry | spectra check: median, 95th pct | pre-registration sha256 | wall |
|---|---|---|---|---|---|---|
| all | 512 (all) | `3b0cb8d` | stored geometry `24b75914…` | 2.1e-08, 4.8e-08 | `f706911c…7945ba0e` | 45.4 min |

### The gate, rerun in the label run

| id | statement | value | result |
|---|---|---|---|
| G1 | on the linear targets no refit gains more than 0.002 of local R^2 over level at the tuned penalty | 1.29e-05 | held |
| G2 | after residualization the straight-line part of every refit's gain on the planted quadratics is at most 0.1 of its curved part or 0.0005 of local R^2, at both penalties | -0.000928 | held |
| G3 | the sheet and quadratic refits remove at least 0.9 of the unread curvature of the noise-free planted quadratics; with noise, the quadratic refit at least 0.3 of curvature planted in every pattern and the sheet refit at least 0.3 of curvature planted in the strong band | 1.054, 0.666, 1.255 | held |
| G4 | on the planted quadratics the realised curved gain of the sheet and quadratic refits is the predicted gain within a factor 1 +- 0.15 | 0.908, 1.024 | held |
| G5 | the gain split returns the planted curved part within 0.1 at both penalties, and the planted straight-line part at the fixed penalty | 1.002, 0.996, 0.997 | held |
| D1 | held out, the decoder's height explains at least as much of a normal coordinate as a least-squares chart quadratic, in each of the eight bands | -0.224, -0.195, -0.190, -0.185, -0.190, -0.187, -0.189, -0.185 | failed |
| D2 | held out, a ridge chart quadratic explains at most 0.05 more of a normal coordinate than the decoder's height, in the strong band | 0.215 | failed |

Shares of each normal coordinate n_k·(x − x0) on the patch, medians over anchors and the band's patterns. In sample on all rows; held out: fitted on one half, scored on the other (stage R1's halves, both ways).

| band | decoder height | any chart quadratic | slope on the decoder height | held out: decoder height | held out: chart quadratic, least squares | held out: chart quadratic, ridge |
|---|---|---|---|---|---|---|
| 1 | 0.139 | 0.494 | 0.537 | 0.136 | 0.360 | 0.384 |
| 2-4 | 0.160 | 0.489 | 0.737 | 0.156 | 0.351 | 0.376 |
| 5-8 | 0.140 | 0.469 | 0.811 | 0.138 | 0.328 | 0.355 |
| 9-16 | 0.113 | 0.444 | 0.832 | 0.112 | 0.297 | 0.326 |
| 17-32 | 0.085 | 0.423 | 0.844 | 0.082 | 0.272 | 0.302 |
| 33-64 | 0.054 | 0.396 | 0.872 | 0.050 | 0.237 | 0.272 |
| 65-100 | 0.026 | 0.374 | 0.933 | 0.023 | 0.211 | 0.248 |
| 101-136 | 0.009 | 0.359 | 1.015 | 0.005 | 0.191 | 0.230 |
| strong | 0.132 | 0.459 | 0.820 | 0.129 | 0.318 | 0.344 |
| weak | 0.009 | 0.359 | 1.015 | 0.005 | 0.191 | 0.230 |
| all | 0.036 | 0.382 | 0.909 | 0.033 | 0.221 | 0.255 |

**Gate targets: linear noise free, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 1.000 [1.000, 1.000] | 0.997 [0.997, 0.997] | 1.000 | 1.003 | -0.123 [-0.133, -0.114] |  |  |  |  |  |  |
| optimal + level | 1.000 [1.000, 1.000] | 0.997 [0.997, 0.997] | 1.000 | 1.003 | -0.123 [-0.133, -0.114] |  |  |  |  |  |  |
| bend refit | 1.000 [1.000, 1.000] | 0.999 [0.999, 0.999] | 1.000 | 1.001 | -0.123 [-0.133, -0.114] | 0.0000 [0.0000, 0.0000] | 0.0000 | 0.0000 | 0.0000 | -0.0000 | 0.01 |
| sheet refit | 1.000 [1.000, 1.000] | 0.999 [0.999, 0.999] | 1.000 | 1.001 | -0.122 [-0.133, -0.114] | 0.0000 [0.0000, 0.0000] | 0.0000 | 0.0000 | -0.0000 | -0.0001 | 0.18 |
| ceiling | 1.000 [1.000, 1.000] | 0.998 [0.998, 0.998] | 1.000 | 1.002 | -0.122 [-0.133, -0.114] | 0.0000 [0.0000, 0.0000] | 0.0000 | 0.0000 | 0.0000 | -0.0001 | 0.24 |

**Gate targets: linear noisy, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.713 [0.694, 0.732] | 0.998 [0.997, 1.000] | 1.002 | 1.004 | -0.124 [-0.134, -0.115] |  |  |  |  |  |  |
| optimal + level | 0.713 [0.694, 0.732] | 0.998 [0.997, 1.000] | 1.002 | 1.004 | -0.124 [-0.134, -0.115] |  |  |  |  |  |  |
| bend refit | 0.713 [0.693, 0.732] | 0.998 [0.997, 1.000] | 1.002 | 1.004 | -0.122 [-0.133, -0.114] | -0.0003 [-0.0003, -0.0003] | -0.0000 | -0.0001 | -0.0001 | -0.0001 | 0.79 |
| sheet refit | 0.713 [0.693, 0.732] | 0.998 [0.997, 1.000] | 1.002 | 1.004 | -0.121 [-0.131, -0.113] | -0.0003 [-0.0003, -0.0003] | -0.0000 | -0.0003 | -0.0000 | -0.0003 | 0.79 |
| ceiling | 0.713 [0.693, 0.732] | 0.998 [0.997, 1.000] | 1.002 | 1.004 | -0.121 [-0.131, -0.113] | -0.0003 [-0.0003, -0.0003] | -0.0000 | -0.0003 | 0.0000 | -0.0003 | 0.75 |

**Gate targets: planted noisy all, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.569 [0.554, 0.584] | 0.496 [0.458, 0.540] | 0.500 | 1.008 | 0.602 [0.549, 0.648] |  |  |  |  |  |  |
| optimal + level | 0.569 [0.553, 0.583] | 0.496 [0.458, 0.540] | 0.500 | 1.008 | 0.602 [0.549, 0.648] |  |  |  |  |  |  |
| bend refit | 0.573 [0.558, 0.588] | 0.539 [0.503, 0.582] | 0.568 | 1.054 | 0.485 [0.438, 0.526] | 0.0048 [0.0044, 0.0052] | 0.0001 | 0.0098 | -0.0051 | 0.0105 | 0.08 |
| sheet refit | 0.592 [0.576, 0.607] | 0.710 [0.680, 0.741] | 0.727 | 1.024 | 0.314 [0.282, 0.343] | 0.0236 [0.0230, 0.0243] | 0.0002 | 0.0234 | 0.0000 | 0.0257 | 0.00 |
| ceiling | 0.603 [0.588, 0.618] | 0.693 [0.665, 0.724] | 0.808 | 1.165 | 0.201 [0.180, 0.221] | 0.0346 [0.0341, 0.0351] | 0.0004 | 0.0342 | -0.0000 | 0.0358 | 0.00 |

**Gate targets: planted noisy strong, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.723 [0.705, 0.740] | 0.731 [0.720, 0.742] | 0.737 | 1.008 | 0.204 [0.195, 0.213] |  |  |  |  |  |  |
| optimal + level | 0.723 [0.705, 0.740] | 0.731 [0.720, 0.742] | 0.737 | 1.008 | 0.204 [0.195, 0.213] |  |  |  |  |  |  |
| bend refit | 0.736 [0.717, 0.754] | 0.782 [0.772, 0.793] | 0.818 | 1.046 | 0.091 [0.084, 0.099] | 0.0132 [0.0121, 0.0142] | 0.0001 | 0.0211 | -0.0080 | 0.0219 | 0.00 |
| sheet refit | 0.772 [0.754, 0.790] | 0.933 [0.928, 0.937] | 0.983 | 1.054 | -0.052 [-0.057, -0.048] | 0.0492 [0.0488, 0.0497] | 0.0005 | 0.0487 | -0.0000 | 0.0497 | 0.00 |
| ceiling | 0.759 [0.740, 0.777] | 0.851 [0.841, 0.861] | 0.910 | 1.070 | 0.010 [0.004, 0.017] | 0.0361 [0.0350, 0.0373] | 0.0004 | 0.0357 | 0.0000 | 0.0376 | 0.00 |

**Gate targets: planted noise free all, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.910 [0.907, 0.912] | 0.491 [0.456, 0.533] | 0.492 | 1.003 | 0.606 [0.556, 0.649] |  |  |  |  |  |  |
| optimal + level | 0.909 [0.907, 0.912] | 0.491 [0.456, 0.533] | 0.492 | 1.003 | 0.606 [0.556, 0.649] |  |  |  |  |  |  |
| bend refit | 0.937 [0.935, 0.938] | 0.629 [0.603, 0.660] | 0.690 | 1.096 | 0.279 [0.253, 0.303] | 0.0272 [0.0260, 0.0284] | 0.0003 | 0.0441 | -0.0172 | 0.0462 | 0.00 |
| sheet refit | 0.999 [0.999, 0.999] | 0.999 [0.999, 0.999] | 1.000 | 1.001 | -0.033 [-0.035, -0.031] | 0.0897 [0.0876, 0.0918] | 0.0009 | 0.0887 | -0.0000 | 0.0904 | 0.00 |
| ceiling | 0.999 [0.999, 0.999] | 0.996 [0.995, 0.996] | 1.000 | 1.004 | -0.033 [-0.035, -0.031] | 0.0897 [0.0876, 0.0919] | 0.0009 | 0.0887 | -0.0000 | 0.0904 | 0.00 |

**Gate targets: planted noise free strong, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.927 [0.926, 0.929] | 0.731 [0.721, 0.742] | 0.734 | 1.004 | 0.205 [0.197, 0.214] |  |  |  |  |  |  |
| optimal + level | 0.927 [0.926, 0.929] | 0.731 [0.721, 0.742] | 0.734 | 1.004 | 0.205 [0.197, 0.214] |  |  |  |  |  |  |
| bend refit | 0.957 [0.955, 0.959] | 0.825 [0.817, 0.833] | 0.871 | 1.056 | 0.024 [0.022, 0.027] | 0.0293 [0.0283, 0.0303] | 0.0003 | 0.0433 | -0.0143 | 0.0449 | 0.00 |
| sheet refit | 0.999 [0.999, 0.999] | 0.994 [0.993, 0.994] | 1.000 | 1.006 | -0.087 [-0.093, -0.081] | 0.0719 [0.0704, 0.0736] | 0.0008 | 0.0712 | 0.0000 | 0.0725 | 0.00 |
| ceiling | 0.999 [0.999, 0.999] | 0.999 [0.999, 0.999] | 1.000 | 1.001 | -0.087 [-0.093, -0.081] | 0.0719 [0.0704, 0.0736] | 0.0008 | 0.0712 | 0.0000 | 0.0725 | 0.00 |

**Gate targets: linear noise free, fixed penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.798 [0.789, 0.807] | 0.526 [0.519, 0.534] | 0.806 | 1.533 | 0.212 [0.197, 0.225] |  |  |  |  |  |  |
| optimal + level | 0.811 [0.801, 0.819] | 0.526 [0.519, 0.534] | 0.806 | 1.533 | 0.212 [0.197, 0.225] |  |  |  |  |  |  |
| bend refit | 0.903 [0.898, 0.909] | 0.903 [0.900, 0.906] | 0.960 | 1.063 | -0.062 [-0.070, -0.054] | 0.0924 [0.0887, 0.0964] | 0.0009 | 0.0396 | 0.0518 | 0.0409 | 0.01 |
| sheet refit | 0.838 [0.832, 0.845] | 0.739 [0.730, 0.748] | 0.902 | 1.220 | 0.037 [0.032, 0.042] | 0.0274 [0.0249, 0.0301] | 0.0003 | 0.0271 | 0.0000 | 0.0261 | 0.18 |
| ceiling | 0.841 [0.834, 0.847] | 0.687 [0.678, 0.696] | 0.924 | 1.344 | 0.025 [0.020, 0.029] | 0.0297 [0.0271, 0.0325] | 0.0004 | 0.0294 | 0.0000 | 0.0280 | 0.24 |

**Gate targets: linear noisy, fixed penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.570 [0.558, 0.581] | 0.525 [0.519, 0.533] | 0.807 | 1.535 | 0.212 [0.198, 0.225] |  |  |  |  |  |  |
| optimal + level | 0.579 [0.567, 0.590] | 0.525 [0.519, 0.533] | 0.807 | 1.535 | 0.212 [0.198, 0.225] |  |  |  |  |  |  |
| bend refit | 0.631 [0.615, 0.645] | 0.839 [0.832, 0.845] | 0.944 | 1.126 | -0.010 [-0.016, -0.006] | 0.0516 [0.0473, 0.0565] | 0.0005 | 0.0230 | 0.0281 | 0.0238 | 0.19 |
| sheet refit | 0.591 [0.577, 0.604] | 0.646 [0.637, 0.655] | 0.867 | 1.341 | 0.103 [0.099, 0.107] | 0.0119 [0.0099, 0.0142] | 0.0001 | 0.0117 | 0.0000 | 0.0117 | 0.27 |
| ceiling | 0.593 [0.579, 0.606] | 0.613 [0.604, 0.621] | 0.886 | 1.446 | 0.088 [0.084, 0.093] | 0.0137 [0.0115, 0.0163] | 0.0002 | 0.0136 | 0.0000 | 0.0133 | 0.25 |

**Gate targets: planted noisy all, fixed penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.566 [0.551, 0.580] | 0.456 [0.422, 0.498] | 0.494 | 1.082 | 0.606 [0.554, 0.652] |  |  |  |  |  |  |
| optimal + level | 0.568 [0.553, 0.582] | 0.456 [0.422, 0.498] | 0.494 | 1.082 | 0.606 [0.554, 0.652] |  |  |  |  |  |  |
| bend refit | 0.573 [0.558, 0.588] | 0.524 [0.488, 0.566] | 0.567 | 1.082 | 0.484 [0.437, 0.525] | 0.0054 [0.0050, 0.0059] | 0.0001 | 0.0103 | -0.0049 | 0.0109 | 0.07 |
| sheet refit | 0.592 [0.576, 0.607] | 0.689 [0.660, 0.719] | 0.722 | 1.048 | 0.315 [0.284, 0.345] | 0.0241 [0.0234, 0.0248] | 0.0003 | 0.0238 | -0.0000 | 0.0260 | 0.00 |
| ceiling | 0.603 [0.587, 0.618] | 0.665 [0.637, 0.694] | 0.812 | 1.222 | 0.203 [0.182, 0.223] | 0.0351 [0.0345, 0.0356] | 0.0004 | 0.0347 | 0.0000 | 0.0360 | 0.00 |

**Gate targets: planted noisy strong, fixed penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.536 [0.524, 0.546] | 0.365 [0.358, 0.373] | 0.636 | 1.740 | 0.445 [0.435, 0.454] |  |  |  |  |  |  |
| optimal + level | 0.548 [0.537, 0.558] | 0.365 [0.358, 0.373] | 0.636 | 1.740 | 0.445 [0.435, 0.454] |  |  |  |  |  |  |
| bend refit | 0.653 [0.638, 0.667] | 0.717 [0.707, 0.727] | 0.830 | 1.158 | 0.105 [0.099, 0.113] | 0.1050 [0.0996, 0.1109] | 0.0011 | 0.0640 | 0.0399 | 0.0660 | 0.00 |
| sheet refit | 0.622 [0.608, 0.634] | 0.711 [0.705, 0.718] | 0.919 | 1.292 | 0.069 [0.066, 0.072] | 0.0736 [0.0707, 0.0769] | 0.0008 | 0.0728 | 0.0000 | 0.0731 | 0.00 |
| ceiling | 0.614 [0.600, 0.627] | 0.616 [0.604, 0.626] | 0.885 | 1.437 | 0.112 [0.105, 0.119] | 0.0659 [0.0620, 0.0702] | 0.0008 | 0.0651 | 0.0000 | 0.0648 | 0.00 |

**Gate targets: planted noise free all, fixed penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.901 [0.899, 0.903] | 0.457 [0.425, 0.496] | 0.492 | 1.076 | 0.608 [0.559, 0.651] |  |  |  |  |  |  |
| optimal + level | 0.905 [0.903, 0.907] | 0.457 [0.425, 0.496] | 0.492 | 1.076 | 0.608 [0.559, 0.651] |  |  |  |  |  |  |
| bend refit | 0.933 [0.931, 0.935] | 0.626 [0.599, 0.657] | 0.687 | 1.098 | 0.283 [0.256, 0.307] | 0.0278 [0.0266, 0.0290] | 0.0003 | 0.0439 | -0.0164 | 0.0461 | 0.00 |
| sheet refit | 0.995 [0.995, 0.995] | 0.996 [0.996, 0.997] | 1.000 | 1.003 | -0.028 [-0.030, -0.026] | 0.0899 [0.0877, 0.0920] | 0.0009 | 0.0889 | 0.0000 | 0.0901 | 0.00 |
| ceiling | 0.995 [0.995, 0.995] | 0.978 [0.976, 0.980] | 0.998 | 1.020 | -0.028 [-0.030, -0.026] | 0.0898 [0.0877, 0.0920] | 0.0009 | 0.0889 | 0.0000 | 0.0900 | 0.00 |

**Gate targets: planted noise free strong, fixed penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.687 [0.680, 0.694] | 0.366 [0.360, 0.373] | 0.634 | 1.731 | 0.444 [0.435, 0.453] |  |  |  |  |  |  |
| optimal + level | 0.702 [0.695, 0.710] | 0.366 [0.360, 0.373] | 0.634 | 1.731 | 0.444 [0.435, 0.453] |  |  |  |  |  |  |
| bend refit | 0.857 [0.853, 0.863] | 0.769 [0.762, 0.776] | 0.854 | 1.111 | 0.054 [0.051, 0.057] | 0.1551 [0.1510, 0.1590] | 0.0016 | 0.0939 | 0.0597 | 0.0969 | 0.00 |
| sheet refit | 0.808 [0.803, 0.815] | 0.783 [0.774, 0.792] | 0.934 | 1.193 | 0.024 [0.020, 0.029] | 0.1061 [0.1040, 0.1080] | 0.0012 | 0.1049 | 0.0000 | 0.1043 | 0.00 |
| ceiling | 0.809 [0.804, 0.816] | 0.745 [0.733, 0.757] | 0.934 | 1.254 | 0.029 [0.026, 0.032] | 0.1069 [0.1045, 0.1090] | 0.0012 | 0.1057 | -0.0000 | 0.1031 | 0.00 |

### gap

130744 finite rows; α\* 0.1; out-of-fold R² at the tuned penalty 0.8273 (alpha-select record 0.8273).

**label, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.737 [0.702, 0.766] | 0.598 [0.563, 0.632] | 0.656 | 1.097 | 0.303 [0.263, 0.344] |  |  |  |  |  |  |
| optimal + level | 0.739 [0.705, 0.768] | 0.598 [0.563, 0.632] | 0.656 | 1.097 | 0.303 [0.263, 0.344] |  |  |  |  |  |  |
| bend refit | 0.786 [0.760, 0.808] | 0.775 [0.755, 0.795] | 0.828 | 1.069 | 0.115 [0.097, 0.132] | 0.0468 [0.0391, 0.0562] | 0.0005 | 0.0266 | 0.0197 | 0.0287 | 0.00 |
| sheet refit | 0.770 [0.740, 0.794] | 0.806 [0.782, 0.829] | 0.876 | 1.088 | 0.085 [0.072, 0.097] | 0.0302 [0.0252, 0.0363] | 0.0004 | 0.0298 | 0.0000 | 0.0333 | 0.00 |
| ceiling | 0.774 [0.745, 0.798] | 0.758 [0.733, 0.782] | 0.874 | 1.153 | 0.058 [0.048, 0.070] | 0.0349 [0.0296, 0.0416] | 0.0004 | 0.0345 | -0.0000 | 0.0373 | 0.00 |

**linear part, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.999 [0.999, 0.999] | 0.989 [0.988, 0.990] | 0.999 | 1.011 | -0.108 [-0.114, -0.104] |  |  |  |  |  |  |
| optimal + level | 0.999 [0.999, 0.999] | 0.989 [0.988, 0.990] | 0.999 | 1.011 | -0.108 [-0.114, -0.104] |  |  |  |  |  |  |
| bend refit | 0.999 [0.999, 1.000] | 0.994 [0.994, 0.995] | 1.000 | 1.005 | -0.109 [-0.114, -0.104] | 0.0001 [0.0001, 0.0001] | 0.0000 | 0.0001 | 0.0000 | 0.0000 | 0.00 |
| sheet refit | 0.999 [0.999, 1.000] | 0.994 [0.994, 0.995] | 1.000 | 1.006 | -0.108 [-0.113, -0.103] | 0.0001 [0.0000, 0.0001] | 0.0000 | 0.0001 | 0.0000 | -0.0001 | 0.00 |
| ceiling | 0.999 [0.999, 1.000] | 0.993 [0.992, 0.993] | 1.000 | 1.007 | -0.108 [-0.113, -0.103] | 0.0001 [0.0001, 0.0001] | 0.0000 | 0.0001 | 0.0000 | -0.0001 | 0.00 |

**label, fixed penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.576 [0.534, 0.610] | 0.308 [0.280, 0.336] | 0.462 | 1.499 | 0.569 [0.531, 0.605] |  |  |  |  |  |  |
| optimal + level | 0.592 [0.552, 0.625] | 0.308 [0.280, 0.336] | 0.462 | 1.499 | 0.569 [0.531, 0.605] |  |  |  |  |  |  |
| bend refit | 0.699 [0.671, 0.723] | 0.687 [0.661, 0.712] | 0.787 | 1.146 | 0.177 [0.158, 0.195] | 0.1070 [0.0960, 0.1209] | 0.0011 | 0.0571 | 0.0489 | 0.0600 | 0.00 |
| sheet refit | 0.649 [0.615, 0.677] | 0.648 [0.617, 0.678] | 0.780 | 1.204 | 0.185 [0.171, 0.199] | 0.0565 [0.0508, 0.0646] | 0.0008 | 0.0557 | -0.0000 | 0.0588 | 0.00 |
| ceiling | 0.655 [0.621, 0.683] | 0.573 [0.541, 0.601] | 0.821 | 1.434 | 0.149 [0.137, 0.162] | 0.0627 [0.0566, 0.0715] | 0.0008 | 0.0620 | -0.0000 | 0.0642 | 0.00 |

**linear part, fixed penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.801 [0.774, 0.820] | 0.528 [0.511, 0.542] | 0.746 | 1.413 | 0.278 [0.246, 0.309] |  |  |  |  |  |  |
| optimal + level | 0.814 [0.788, 0.833] | 0.528 [0.511, 0.542] | 0.746 | 1.413 | 0.278 [0.246, 0.309] |  |  |  |  |  |  |
| bend refit | 0.880 [0.866, 0.890] | 0.856 [0.842, 0.869] | 0.923 | 1.078 | 0.004 [-0.007, 0.014] | 0.0652 [0.0564, 0.0780] | 0.0006 | 0.0325 | 0.0320 | 0.0340 | 0.00 |
| sheet refit | 0.841 [0.821, 0.856] | 0.742 [0.721, 0.759] | 0.872 | 1.176 | 0.065 [0.056, 0.076] | 0.0264 [0.0222, 0.0328] | 0.0004 | 0.0260 | -0.0000 | 0.0263 | 0.00 |
| ceiling | 0.843 [0.824, 0.858] | 0.686 [0.664, 0.705] | 0.889 | 1.296 | 0.049 [0.041, 0.058] | 0.0288 [0.0243, 0.0356] | 0.0004 | 0.0284 | 0.0000 | 0.0284 | 0.00 |

**Gain over level, label minus its eight twins pooled, tuned penalty.**

| refit | twins pooled | label minus twins | one draw against the others |
|---|---|---|---|
| bend | -0.0003 | 0.0470 [0.0394, 0.0565] | -0.0000 to 0.0000 |
| sheet | -0.0003 | 0.0305 [0.0255, 0.0367] | -0.0000 to 0.0000 |
| quad | -0.0003 | 0.0352 [0.0299, 0.0419] | -0.0000 to 0.0000 |

| id | statement | value | result |
|---|---|---|---|
| T1:gap | on the twins no refit gains more than 0.002 of local R^2 over level | -0.000276 | held |
| T2:gap | the optimal probe's capture equals stage R1's within 0.001, label and twins | 7.77e-16 | held |
| N1:gap | the ceiling's gain, label minus twin, has an interval above zero and lies above the twin range | 0.035, 0.030, 0.042, 1.67e-05 | held |
| N2:gap | the ceiling's gain on the label is between 0.002 and 0.03 of local R^2 | 0.035 | failed |
| N3:gap | the bend refit's curved gain is less than 0.5 of the ceiling's | 0.770 | failed |
| N4:gap | the bend refit's total gain on the label is below 0.01 | 0.047 | failed |
| N5:gap | the bend ratio is below 0.3 | 0.050 | held |
| N6:gap | the ceiling's realised curved gain is between 0.6 and 1.2 of its predicted gain | 0.923 | held |
| F1:gap | falsifier: the ceiling gains more than 0.03 of local R^2 on the label | 0.035 | met |
| F2:gap | falsifier: the bend refit's curved gain is at least the ceiling's | 0.770 | not met |
| W1:gap | the bend refit's reach rises with the decoder height's share of the normal coordinate across the bands read (Spearman above zero, at least 4 bands) | -0.690, 8.000 | failed |

### mu

130744 finite rows; α\* 0.3162; out-of-fold R² at the tuned penalty 0.5096 (alpha-select record 0.5096).

**label, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.354 [0.306, 0.418] | 0.402 [0.367, 0.445] | 0.412 | 1.025 | 0.523 [0.463, 0.569] |  |  |  |  |  |  |
| optimal + level | 0.356 [0.308, 0.420] | 0.402 [0.367, 0.445] | 0.412 | 1.025 | 0.523 [0.463, 0.569] |  |  |  |  |  |  |
| bend refit | 0.405 [0.360, 0.465] | 0.574 [0.535, 0.618] | 0.642 | 1.118 | 0.318 [0.273, 0.353] | 0.0486 [0.0409, 0.0558] | 0.0006 | 0.0286 | 0.0194 | 0.0312 | 0.00 |
| sheet refit | 0.387 [0.341, 0.448] | 0.617 [0.586, 0.649] | 0.690 | 1.118 | 0.291 [0.256, 0.321] | 0.0310 [0.0238, 0.0390] | 0.0004 | 0.0306 | 0.0000 | 0.0353 | 0.01 |
| ceiling | 0.398 [0.352, 0.457] | 0.576 [0.551, 0.605] | 0.699 | 1.212 | 0.228 [0.201, 0.250] | 0.0413 [0.0328, 0.0497] | 0.0004 | 0.0408 | -0.0000 | 0.0449 | 0.00 |

**linear part, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.997 [0.997, 0.998] | 0.976 [0.973, 0.978] | 0.997 | 1.022 | -0.115 [-0.122, -0.108] |  |  |  |  |  |  |
| optimal + level | 0.997 [0.997, 0.998] | 0.976 [0.973, 0.978] | 0.997 | 1.022 | -0.115 [-0.122, -0.108] |  |  |  |  |  |  |
| bend refit | 0.998 [0.998, 0.998] | 0.987 [0.985, 0.988] | 0.998 | 1.012 | -0.116 [-0.123, -0.110] | 0.0005 [0.0004, 0.0006] | 0.0000 | 0.0003 | 0.0002 | 0.0002 | 0.00 |
| sheet refit | 0.998 [0.997, 0.998] | 0.988 [0.987, 0.989] | 0.999 | 1.010 | -0.114 [-0.120, -0.107] | 0.0003 [0.0003, 0.0004] | 0.0000 | 0.0003 | 0.0000 | -0.0002 | 0.00 |
| ceiling | 0.998 [0.997, 0.998] | 0.985 [0.984, 0.987] | 0.999 | 1.014 | -0.114 [-0.121, -0.108] | 0.0004 [0.0003, 0.0004] | 0.0000 | 0.0004 | 0.0000 | -0.0002 | 0.00 |

**label, fixed penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.245 [0.202, 0.299] | 0.180 [0.154, 0.210] | 0.263 | 1.466 | 0.739 [0.684, 0.785] |  |  |  |  |  |  |
| optimal + level | 0.257 [0.213, 0.312] | 0.180 [0.154, 0.210] | 0.263 | 1.466 | 0.739 [0.684, 0.785] |  |  |  |  |  |  |
| bend refit | 0.344 [0.303, 0.396] | 0.492 [0.452, 0.537] | 0.621 | 1.261 | 0.379 [0.330, 0.417] | 0.0873 [0.0748, 0.0986] | 0.0010 | 0.0520 | 0.0342 | 0.0550 | 0.00 |
| sheet refit | 0.310 [0.269, 0.362] | 0.507 [0.478, 0.538] | 0.646 | 1.276 | 0.369 [0.333, 0.401] | 0.0529 [0.0428, 0.0638] | 0.0007 | 0.0522 | 0.0000 | 0.0565 | 0.00 |
| ceiling | 0.321 [0.281, 0.371] | 0.439 [0.418, 0.460] | 0.708 | 1.614 | 0.300 [0.274, 0.323] | 0.0645 [0.0531, 0.0759] | 0.0008 | 0.0637 | 0.0000 | 0.0671 | 0.00 |

**linear part, fixed penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.697 [0.665, 0.726] | 0.456 [0.434, 0.476] | 0.667 | 1.464 | 0.354 [0.322, 0.384] |  |  |  |  |  |  |
| optimal + level | 0.714 [0.682, 0.744] | 0.456 [0.434, 0.476] | 0.667 | 1.464 | 0.354 [0.322, 0.384] |  |  |  |  |  |  |
| bend refit | 0.813 [0.794, 0.831] | 0.821 [0.805, 0.834] | 0.894 | 1.090 | 0.035 [0.024, 0.045] | 0.0993 [0.0844, 0.1142] | 0.0011 | 0.0503 | 0.0479 | 0.0520 | 0.00 |
| sheet refit | 0.757 [0.731, 0.782] | 0.726 [0.712, 0.739] | 0.855 | 1.178 | 0.094 [0.082, 0.105] | 0.0428 [0.0358, 0.0497] | 0.0006 | 0.0422 | -0.0000 | 0.0425 | 0.00 |
| ceiling | 0.760 [0.734, 0.785] | 0.662 [0.646, 0.676] | 0.874 | 1.322 | 0.074 [0.063, 0.085] | 0.0464 [0.0388, 0.0537] | 0.0006 | 0.0458 | 0.0000 | 0.0456 | 0.00 |

**Gain over level, label minus its eight twins pooled, tuned penalty.**

| refit | twins pooled | label minus twins | one draw against the others |
|---|---|---|---|
| bend | -0.0006 | 0.0493 [0.0415, 0.0564] | -0.0000 to 0.0000 |
| sheet | -0.0007 | 0.0317 [0.0244, 0.0397] | -0.0000 to 0.0001 |
| quad | -0.0006 | 0.0419 [0.0334, 0.0504] | -0.0000 to 0.0000 |

| id | statement | value | result |
|---|---|---|---|
| T1:mu | on the twins no refit gains more than 0.002 of local R^2 over level | -0.000634 | held |
| T2:mu | the optimal probe's capture equals stage R1's within 0.001, label and twins | 1.11e-15 | held |
| N1:mu | the ceiling's gain, label minus twin, has an interval above zero and lies above the twin range | 0.042, 0.033, 0.050, 4.79e-05 | held |
| N2:mu | the ceiling's gain on the label is between 0.002 and 0.03 of local R^2 | 0.041 | failed |
| N3:mu | the bend refit's curved gain is less than 0.5 of the ceiling's | 0.701 | failed |
| N4:mu | the bend refit's total gain on the label is below 0.01 | 0.049 | failed |
| N5:mu | the bend ratio is below 0.3 | 0.035 | held |
| N6:mu | the ceiling's realised curved gain is between 0.6 and 1.2 of its predicted gain | 0.909 | held |
| F1:mu | falsifier: the ceiling gains more than 0.03 of local R^2 on the label | 0.041 | met |
| F2:mu | falsifier: the bend refit's curved gain is at least the ceiling's | 0.701 | not met |
| W1:mu | the bend refit's reach rises with the decoder height's share of the normal coordinate across the bands read (Spearman above zero, at least 4 bands) | -0.738, 8.000 | failed |

### alpha

130744 finite rows; α\* 0.03162; out-of-fold R² at the tuned penalty 0.8082 (alpha-select record 0.8082).

**label, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.777 [0.763, 0.792] | 0.650 [0.619, 0.683] | 0.655 | 1.009 | 0.251 [0.227, 0.279] |  |  |  |  |  |  |
| optimal + level | 0.778 [0.764, 0.793] | 0.650 [0.619, 0.683] | 0.655 | 1.009 | 0.251 [0.227, 0.279] |  |  |  |  |  |  |
| bend refit | 0.826 [0.813, 0.839] | 0.813 [0.795, 0.830] | 0.841 | 1.035 | 0.057 [0.050, 0.066] | 0.0482 [0.0426, 0.0530] | 0.0005 | 0.0221 | 0.0255 | 0.0238 | 0.00 |
| sheet refit | 0.800 [0.786, 0.814] | 0.819 [0.798, 0.836] | 0.868 | 1.060 | 0.053 [0.043, 0.065] | 0.0221 [0.0180, 0.0263] | 0.0002 | 0.0218 | 0.0000 | 0.0243 | 0.00 |
| ceiling | 0.804 [0.790, 0.817] | 0.775 [0.749, 0.798] | 0.857 | 1.106 | 0.027 [0.019, 0.037] | 0.0258 [0.0215, 0.0301] | 0.0003 | 0.0255 | -0.0000 | 0.0275 | 0.00 |

**linear part, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 1.000 [1.000, 1.000] | 0.994 [0.993, 0.994] | 1.000 | 1.006 | -0.149 [-0.164, -0.136] |  |  |  |  |  |  |
| optimal + level | 1.000 [1.000, 1.000] | 0.994 [0.993, 0.994] | 1.000 | 1.006 | -0.149 [-0.164, -0.136] |  |  |  |  |  |  |
| bend refit | 1.000 [1.000, 1.000] | 0.996 [0.996, 0.996] | 1.000 | 1.004 | -0.148 [-0.164, -0.136] | 0.0000 [0.0000, 0.0000] | 0.0000 | 0.0000 | 0.0000 | -0.0000 | 0.00 |
| sheet refit | 1.000 [1.000, 1.000] | 0.996 [0.995, 0.996] | 1.000 | 1.004 | -0.148 [-0.163, -0.135] | 0.0000 [0.0000, 0.0000] | 0.0000 | 0.0000 | 0.0000 | -0.0001 | 0.01 |
| ceiling | 1.000 [1.000, 1.000] | 0.995 [0.995, 0.995] | 1.000 | 1.005 | -0.148 [-0.163, -0.135] | 0.0000 [0.0000, 0.0000] | 0.0000 | 0.0000 | 0.0000 | -0.0001 | 0.00 |

**label, fixed penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.596 [0.563, 0.636] | 0.274 [0.248, 0.307] | 0.395 | 1.441 | 0.578 [0.520, 0.621] |  |  |  |  |  |  |
| optimal + level | 0.605 [0.572, 0.646] | 0.274 [0.248, 0.307] | 0.395 | 1.441 | 0.578 [0.520, 0.621] |  |  |  |  |  |  |
| bend refit | 0.734 [0.713, 0.760] | 0.695 [0.672, 0.714] | 0.789 | 1.135 | 0.149 [0.136, 0.165] | 0.1289 [0.1109, 0.1439] | 0.0014 | 0.0503 | 0.0772 | 0.0528 | 0.00 |
| sheet refit | 0.647 [0.620, 0.679] | 0.593 [0.566, 0.616] | 0.749 | 1.264 | 0.231 [0.212, 0.256] | 0.0413 [0.0307, 0.0524] | 0.0004 | 0.0408 | 0.0000 | 0.0427 | 0.00 |
| ceiling | 0.652 [0.627, 0.684] | 0.520 [0.492, 0.544] | 0.778 | 1.497 | 0.192 [0.175, 0.213] | 0.0466 [0.0350, 0.0585] | 0.0005 | 0.0462 | -0.0000 | 0.0475 | 0.00 |

**linear part, fixed penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.761 [0.736, 0.787] | 0.431 [0.409, 0.455] | 0.631 | 1.465 | 0.364 [0.318, 0.405] |  |  |  |  |  |  |
| optimal + level | 0.770 [0.744, 0.796] | 0.431 [0.409, 0.455] | 0.631 | 1.465 | 0.364 [0.318, 0.405] |  |  |  |  |  |  |
| bend refit | 0.853 [0.838, 0.869] | 0.796 [0.783, 0.810] | 0.877 | 1.101 | 0.037 [0.024, 0.049] | 0.0829 [0.0721, 0.0934] | 0.0009 | 0.0362 | 0.0459 | 0.0375 | 0.00 |
| sheet refit | 0.799 [0.779, 0.820] | 0.692 [0.676, 0.707] | 0.839 | 1.212 | 0.112 [0.097, 0.124] | 0.0293 [0.0234, 0.0357] | 0.0004 | 0.0290 | 0.0000 | 0.0290 | 0.00 |
| ceiling | 0.803 [0.783, 0.823] | 0.629 [0.614, 0.643] | 0.857 | 1.364 | 0.086 [0.075, 0.095] | 0.0327 [0.0261, 0.0396] | 0.0004 | 0.0323 | 0.0000 | 0.0319 | 0.00 |

**Gain over level, label minus its eight twins pooled, tuned penalty.**

| refit | twins pooled | label minus twins | one draw against the others |
|---|---|---|---|
| bend | -0.0003 | 0.0484 [0.0429, 0.0533] | -0.0000 to 0.0000 |
| sheet | -0.0003 | 0.0224 [0.0183, 0.0266] | -0.0000 to 0.0000 |
| quad | -0.0003 | 0.0260 [0.0217, 0.0303] | -0.0000 to 0.0000 |

| id | statement | value | result |
|---|---|---|---|
| T1:alpha | on the twins no refit gains more than 0.002 of local R^2 over level | -0.000259 | held |
| T2:alpha | the optimal probe's capture equals stage R1's within 0.001, label and twins | 1.11e-15 | held |
| N1:alpha | the ceiling's gain, label minus twin, has an interval above zero and lies above the twin range | 0.026, 0.022, 0.030, 2.41e-05 | held |
| N2:alpha | the ceiling's gain on the label is between 0.002 and 0.03 of local R^2 | 0.026 | held |
| N3:alpha | the bend refit's curved gain is less than 0.5 of the ceiling's | 0.866 | failed |
| N4:alpha | the bend refit's total gain on the label is below 0.01 | 0.048 | failed |
| N5:alpha | the bend ratio is below 0.3 | 0.049 | held |
| N6:alpha | the ceiling's realised curved gain is between 0.6 and 1.2 of its predicted gain | 0.927 | held |
| F1:alpha | falsifier: the ceiling gains more than 0.03 of local R^2 on the label | 0.026 | not met |
| F2:alpha | falsifier: the bend refit's curved gain is at least the ceiling's | 0.866 | not met |
| W1:alpha | the bend refit's reach rises with the decoder height's share of the normal coordinate across the bands read (Spearman above zero, at least 4 bands) | -0.714, 8.000 | failed |

### cv

130744 finite rows; α\* 0.1; out-of-fold R² at the tuned penalty 0.8706 (alpha-select record 0.8706).

**label, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.796 [0.783, 0.808] | 0.688 [0.650, 0.726] | 0.698 | 1.014 | 0.188 [0.168, 0.212] |  |  |  |  |  |  |
| optimal + level | 0.798 [0.785, 0.810] | 0.688 [0.650, 0.726] | 0.698 | 1.014 | 0.188 [0.168, 0.212] |  |  |  |  |  |  |
| bend refit | 0.842 [0.831, 0.852] | 0.833 [0.814, 0.851] | 0.864 | 1.037 | 0.026 [0.019, 0.032] | 0.0441 [0.0394, 0.0490] | 0.0005 | 0.0200 | 0.0236 | 0.0214 | 0.00 |
| sheet refit | 0.818 [0.805, 0.830] | 0.835 [0.808, 0.858] | 0.884 | 1.060 | 0.023 [0.013, 0.036] | 0.0199 [0.0171, 0.0226] | 0.0002 | 0.0197 | 0.0000 | 0.0218 | 0.00 |
| ceiling | 0.821 [0.808, 0.833] | 0.798 [0.767, 0.825] | 0.873 | 1.093 | 0.003 [-0.007, 0.015] | 0.0230 [0.0202, 0.0257] | 0.0002 | 0.0228 | 0.0000 | 0.0245 | 0.00 |

**linear part, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 1.000 [1.000, 1.000] | 0.991 [0.990, 0.992] | 0.999 | 1.008 | -0.143 [-0.154, -0.133] |  |  |  |  |  |  |
| optimal + level | 1.000 [1.000, 1.000] | 0.991 [0.990, 0.992] | 0.999 | 1.008 | -0.143 [-0.154, -0.133] |  |  |  |  |  |  |
| bend refit | 1.000 [1.000, 1.000] | 0.995 [0.995, 0.996] | 1.000 | 1.005 | -0.143 [-0.153, -0.133] | 0.0001 [0.0001, 0.0001] | 0.0000 | 0.0000 | 0.0000 | -0.0000 | 0.00 |
| sheet refit | 1.000 [1.000, 1.000] | 0.995 [0.995, 0.996] | 1.000 | 1.004 | -0.142 [-0.152, -0.132] | 0.0000 [0.0000, 0.0000] | 0.0000 | 0.0000 | 0.0000 | -0.0002 | 0.00 |
| ceiling | 1.000 [1.000, 1.000] | 0.994 [0.994, 0.995] | 1.000 | 1.006 | -0.142 [-0.152, -0.132] | 0.0000 [0.0000, 0.0001] | 0.0000 | 0.0000 | 0.0000 | -0.0002 | 0.00 |

**label, fixed penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.624 [0.603, 0.644] | 0.346 [0.314, 0.380] | 0.474 | 1.371 | 0.454 [0.419, 0.483] |  |  |  |  |  |  |
| optimal + level | 0.635 [0.614, 0.655] | 0.346 [0.314, 0.380] | 0.474 | 1.371 | 0.454 [0.419, 0.483] |  |  |  |  |  |  |
| bend refit | 0.751 [0.736, 0.765] | 0.730 [0.710, 0.749] | 0.811 | 1.111 | 0.108 [0.095, 0.124] | 0.1164 [0.1069, 0.1253] | 0.0013 | 0.0434 | 0.0717 | 0.0456 | 0.00 |
| sheet refit | 0.670 [0.651, 0.688] | 0.621 [0.593, 0.646] | 0.774 | 1.247 | 0.183 [0.166, 0.203] | 0.0349 [0.0292, 0.0403] | 0.0004 | 0.0345 | 0.0000 | 0.0357 | 0.00 |
| ceiling | 0.674 [0.655, 0.692] | 0.557 [0.525, 0.584] | 0.787 | 1.414 | 0.153 [0.137, 0.172] | 0.0394 [0.0334, 0.0448] | 0.0004 | 0.0390 | -0.0000 | 0.0397 | 0.00 |

**linear part, fixed penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.780 [0.765, 0.795] | 0.511 [0.491, 0.529] | 0.703 | 1.376 | 0.257 [0.230, 0.281] |  |  |  |  |  |  |
| optimal + level | 0.789 [0.776, 0.804] | 0.511 [0.491, 0.529] | 0.703 | 1.376 | 0.257 [0.230, 0.281] |  |  |  |  |  |  |
| bend refit | 0.867 [0.858, 0.876] | 0.844 [0.835, 0.852] | 0.904 | 1.071 | 0.000 [-0.009, 0.008] | 0.0779 [0.0715, 0.0836] | 0.0008 | 0.0321 | 0.0450 | 0.0334 | 0.00 |
| sheet refit | 0.814 [0.803, 0.826] | 0.725 [0.707, 0.740] | 0.862 | 1.190 | 0.071 [0.062, 0.078] | 0.0250 [0.0213, 0.0286] | 0.0003 | 0.0247 | -0.0000 | 0.0242 | 0.00 |
| ceiling | 0.817 [0.806, 0.828] | 0.673 [0.657, 0.687] | 0.875 | 1.301 | 0.052 [0.044, 0.057] | 0.0279 [0.0239, 0.0318] | 0.0003 | 0.0275 | 0.0000 | 0.0267 | 0.00 |

**Gain over level, label minus its eight twins pooled, tuned penalty.**

| refit | twins pooled | label minus twins | one draw against the others |
|---|---|---|---|
| bend | -0.0002 | 0.0443 [0.0396, 0.0492] | -0.0000 to 0.0000 |
| sheet | -0.0003 | 0.0201 [0.0173, 0.0229] | -0.0000 to 0.0000 |
| quad | -0.0002 | 0.0233 [0.0205, 0.0259] | -0.0000 to 0.0000 |

| id | statement | value | result |
|---|---|---|---|
| T1:cv | on the twins no refit gains more than 0.002 of local R^2 over level | -0.000237 | held |
| T2:cv | the optimal probe's capture equals stage R1's within 0.001, label and twins | 5.55e-16 | held |
| N1:cv | the ceiling's gain, label minus twin, has an interval above zero and lies above the twin range | 0.023, 0.020, 0.026, 1.17e-05 | held |
| N2:cv | the ceiling's gain on the label is between 0.002 and 0.03 of local R^2 | 0.023 | held |
| N3:cv | the bend refit's curved gain is less than 0.5 of the ceiling's | 0.876 | failed |
| N4:cv | the bend refit's total gain on the label is below 0.01 | 0.044 | failed |
| N5:cv | the bend ratio is below 0.3 | 0.045 | held |
| N6:cv | the ceiling's realised curved gain is between 0.6 and 1.2 of its predicted gain | 0.932 | held |
| F1:cv | falsifier: the ceiling gains more than 0.03 of local R^2 on the label | 0.023 | not met |
| F2:cv | falsifier: the bend refit's curved gain is at least the ceiling's | 0.876 | not met |
| W1:cv | the bend refit's reach rises with the decoder height's share of the normal coordinate across the bands read (Spearman above zero, at least 4 bands) | -0.857, 8.000 | failed |

### The owner's test

Partial Spearman on ranks under the paper's controls; p by Freedman–Lane (10000 permutations); the twins' range is the null.

**gap**

| association | anchors | raw ρ | partial ρ | p | interval | twins' range |
|---|---|---|---|---|---|---|
| shape_gap:all | 512 | -0.394 | -0.369 | 0.0001 | [-0.529, -0.145] | -0.066 to 0.074 |
| length_error:all | 512 | -0.164 | -0.174 | 0.0003 | [-0.256, 0.012] | -0.096 to 0.052 |
| shape_gap:strong | 512 | -0.257 | -0.242 | 0.0001 | [-0.380, -0.064] | -0.078 to 0.099 |
| length_error:strong | 512 | -0.166 | -0.171 | 0.0001 | [-0.231, -0.049] | -0.065 to 0.060 |
| shape_gap:weak | 512 | -0.285 | -0.263 | 0.0001 | [-0.388, -0.096] | -0.063 to 0.049 |
| length_error:weak | 512 | -0.165 | -0.167 | 0.0003 | [-0.249, -0.037] | -0.098 to 0.069 |
| bend_curved_gain:alignment | 512 | -0.441 | -0.393 | 0.0001 | [-0.502, -0.265] | -0.115 to -0.022 |
| bend_gain:unread | 512 | 0.772 | 0.652 | 0.0001 | [0.483, 0.753] | -0.079 to 0.044 |
| sheet_gain:unread | 512 | 0.926 | 0.907 | 0.0001 | [0.869, 0.928] | -0.083 to 0.038 |
| quad_gain:unread | 512 | 0.959 | 0.945 | 0.0001 | [0.922, 0.955] | -0.025 to 0.066 |

**mu**

| association | anchors | raw ρ | partial ρ | p | interval | twins' range |
|---|---|---|---|---|---|---|
| shape_gap:all | 512 | -0.574 | -0.507 | 0.0001 | [-0.587, -0.417] | -0.113 to 0.064 |
| length_error:all | 512 | -0.164 | -0.162 | 0.0002 | [-0.252, -0.058] | -0.083 to 0.078 |
| shape_gap:strong | 500 | -0.307 | -0.216 | 0.0001 | [-0.290, -0.138] | -0.048 to 0.054 |
| length_error:strong | 500 | -0.153 | -0.105 | 0.0193 | [-0.208, 0.007] | -0.071 to 0.021 |
| shape_gap:weak | 510 | -0.262 | -0.218 | 0.0001 | [-0.303, -0.116] | -0.124 to 0.100 |
| length_error:weak | 510 | -0.070 | -0.063 | 0.1539 | [-0.152, 0.021] | -0.067 to 0.034 |
| bend_curved_gain:alignment | 512 | -0.297 | -0.241 | 0.0001 | [-0.351, -0.151] | -0.121 to 0.019 |
| bend_gain:unread | 512 | 0.678 | 0.655 | 0.0001 | [0.586, 0.703] | -0.050 to 0.090 |
| sheet_gain:unread | 512 | 0.803 | 0.795 | 0.0001 | [0.740, 0.845] | -0.084 to 0.076 |
| quad_gain:unread | 512 | 0.896 | 0.887 | 0.0001 | [0.850, 0.917] | -0.078 to 0.098 |

**alpha**

| association | anchors | raw ρ | partial ρ | p | interval | twins' range |
|---|---|---|---|---|---|---|
| shape_gap:all | 512 | -0.309 | -0.301 | 0.0001 | [-0.416, -0.171] | -0.023 to 0.067 |
| length_error:all | 512 | -0.217 | -0.163 | 0.0002 | [-0.268, -0.059] | -0.090 to -0.002 |
| shape_gap:strong | 512 | -0.114 | -0.143 | 0.0016 | [-0.265, -0.023] | -0.069 to 0.051 |
| length_error:strong | 512 | -0.099 | -0.108 | 0.0153 | [-0.194, -0.044] | -0.119 to 0.031 |
| shape_gap:weak | 511 | -0.152 | -0.144 | 0.0010 | [-0.260, -0.019] | -0.031 to 0.013 |
| length_error:weak | 511 | -0.043 | -0.039 | 0.3921 | [-0.148, 0.056] | -0.123 to 0.022 |
| bend_curved_gain:alignment | 512 | -0.294 | -0.335 | 0.0001 | [-0.447, -0.210] | -0.165 to 0.017 |
| bend_gain:unread | 512 | 0.755 | 0.742 | 0.0001 | [0.604, 0.806] | -0.043 to 0.120 |
| sheet_gain:unread | 512 | 0.904 | 0.890 | 0.0001 | [0.837, 0.921] | -0.126 to 0.051 |
| quad_gain:unread | 512 | 0.943 | 0.934 | 0.0001 | [0.902, 0.949] | -0.087 to 0.125 |

**cv**

| association | anchors | raw ρ | partial ρ | p | interval | twins' range |
|---|---|---|---|---|---|---|
| shape_gap:all | 512 | -0.315 | -0.289 | 0.0001 | [-0.423, -0.153] | -0.095 to 0.024 |
| length_error:all | 512 | -0.123 | -0.114 | 0.0092 | [-0.196, 0.001] | -0.044 to 0.054 |
| shape_gap:strong | 512 | -0.148 | -0.143 | 0.0016 | [-0.294, 0.020] | -0.059 to 0.055 |
| length_error:strong | 512 | -0.067 | -0.088 | 0.0476 | [-0.168, 0.019] | -0.164 to 0.071 |
| shape_gap:weak | 512 | -0.170 | -0.124 | 0.0048 | [-0.258, -0.003] | -0.073 to 0.075 |
| length_error:weak | 512 | -0.006 | -0.012 | 0.7920 | [-0.120, 0.091] | -0.069 to 0.050 |
| bend_curved_gain:alignment | 512 | -0.298 | -0.264 | 0.0001 | [-0.405, -0.129] | -0.122 to 0.025 |
| bend_gain:unread | 512 | 0.781 | 0.757 | 0.0001 | [0.622, 0.826] | -0.037 to 0.079 |
| sheet_gain:unread | 512 | 0.899 | 0.885 | 0.0001 | [0.825, 0.921] | -0.082 to 0.048 |
| quad_gain:unread | 512 | 0.917 | 0.907 | 0.0001 | [0.864, 0.932] | -0.013 to 0.075 |

| id | statement | value | result |
|---|---|---|---|
| H1:gap | the shape gap over all patterns is negatively associated with the optimal probe's local R^2, established | -0.369, 0.0001, -0.529, -0.145, -0.066, 0.074 | held |
| H2:gap | the length error over all patterns is negatively associated with the optimal probe's local R^2, established | -0.174, 0.0003, -0.256, 0.012, -0.096, 0.052 | failed |
| H3:gap | the bend refit's curved gain is negatively associated with the alignment, established | -0.393, 0.0001, -0.502, -0.265, -0.115, -0.022 | held |
| H4:gap | the ceiling's gain is positively associated with the optimal probe's unread curvature, established | 0.945, 0.0001, 0.922, 0.955, -0.025, 0.066 | held |
| H1:mu | the shape gap over all patterns is negatively associated with the optimal probe's local R^2, established | -0.507, 0.0001, -0.587, -0.417, -0.113, 0.064 | held |
| H2:mu | the length error over all patterns is negatively associated with the optimal probe's local R^2, established | -0.162, 0.0002, -0.252, -0.058, -0.083, 0.078 | held |
| H3:mu | the bend refit's curved gain is negatively associated with the alignment, established | -0.241, 0.0001, -0.351, -0.151, -0.121, 0.019 | held |
| H4:mu | the ceiling's gain is positively associated with the optimal probe's unread curvature, established | 0.887, 0.0001, 0.850, 0.917, -0.078, 0.098 | held |
| H1:alpha | the shape gap over all patterns is negatively associated with the optimal probe's local R^2, established | -0.301, 0.0001, -0.416, -0.171, -0.023, 0.067 | held |
| H2:alpha | the length error over all patterns is negatively associated with the optimal probe's local R^2, established | -0.163, 0.0002, -0.268, -0.059, -0.090, -0.00205 | held |
| H3:alpha | the bend refit's curved gain is negatively associated with the alignment, established | -0.335, 0.0001, -0.447, -0.210, -0.165, 0.017 | held |
| H4:alpha | the ceiling's gain is positively associated with the optimal probe's unread curvature, established | 0.934, 0.0001, 0.902, 0.949, -0.087, 0.125 | held |
| H1:cv | the shape gap over all patterns is negatively associated with the optimal probe's local R^2, established | -0.289, 0.0001, -0.423, -0.153, -0.095, 0.024 | held |
| H2:cv | the length error over all patterns is negatively associated with the optimal probe's local R^2, established | -0.114, 0.0092, -0.196, 0.00102, -0.044, 0.054 | failed |
| H3:cv | the bend refit's curved gain is negatively associated with the alignment, established | -0.264, 0.0001, -0.405, -0.129, -0.122, 0.025 | held |
| H4:cv | the ceiling's gain is positively associated with the optimal probe's unread curvature, established | 0.907, 0.0001, 0.864, 0.932, -0.013, 0.075 | held |
