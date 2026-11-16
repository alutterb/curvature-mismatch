# Local probes on the real labels: every statistic of the run

Written by `make_table.py` from `records/`. Intervals: 2.5 to 97.5 percentiles of the 32-block bootstrap over anchors. Gains, R² and predicted gains are in units of the held-out label variance.

## The run

| stage | anchors | code commit | geometry | spectra check: median, 95th pct | pre-registration sha256 | wall |
|---|---|---|---|---|---|---|
| all | 512 (all) | `98de45d` | stored geometry `e0e8eca8…` | 2.1e-08, 4.5e-08 | `ecd9a592…3d44493f` | 44.6 min |

### The gate

| id | statement | value | result |
|---|---|---|---|
| G1 | on the linear targets no refit gains more than 0.002 of local R^2 over level at the tuned penalty | 0.000175 | held |
| G2 | after residualization the straight-line part of every refit's gain on the planted quadratics is at most 0.1 of its curved part or 0.0005 of local R^2, at both penalties | -0.000534 | held |
| G3 | the sheet and quadratic refits remove at least 0.9 of the unread curvature of the noise-free planted quadratics; with noise, the quadratic refit at least 0.3 of curvature planted in every pattern and the sheet refit at least 0.3 of curvature planted in the strong band | 1.012, 0.534, 1.100 | held |
| G4 | on the planted quadratics the realised curved gain of the sheet and quadratic refits is the predicted gain within a factor 1 +- 0.15 | 0.894, 1.000 | held |
| G5 | the gain split returns the planted curved part within 0.1 at both penalties, and the planted straight-line part at the fixed penalty | 0.998, 0.996, 0.996 | held |
| D1 | held out, the decoder's height explains at least as much of a normal coordinate as a least-squares chart quadratic, in each of the eight bands | 0.039, 0.058, 0.057, 0.055, 0.049, 0.044, 0.047, 0.046 | held |
| D2 | held out, a ridge chart quadratic explains at most 0.05 more of a normal coordinate than the decoder's height, in the strong band | -0.00383 | held |

Shares of each normal coordinate n_k·(x − x0) on the patch, medians over anchors and the band's patterns. In sample on all rows; held out: fitted on one half, scored on the other (stage R1's halves, both ways).

| band | decoder height | any chart quadratic | slope on the decoder height | held out: decoder height | held out: chart quadratic, least squares | held out: chart quadratic, ridge |
|---|---|---|---|---|---|---|
| 1 | 0.123 | 0.274 | 0.667 | 0.121 | 0.082 | 0.134 |
| 2-4 | 0.163 | 0.292 | 0.862 | 0.161 | 0.103 | 0.154 |
| 5-8 | 0.195 | 0.318 | 0.975 | 0.193 | 0.136 | 0.187 |
| 9-16 | 0.195 | 0.322 | 1.011 | 0.192 | 0.138 | 0.191 |
| 17-32 | 0.182 | 0.316 | 1.042 | 0.179 | 0.130 | 0.187 |
| 33-64 | 0.147 | 0.293 | 1.070 | 0.144 | 0.099 | 0.165 |
| 65-100 | 0.098 | 0.254 | 1.124 | 0.096 | 0.049 | 0.123 |
| 101-136 | 0.049 | 0.215 | 1.197 | 0.046 | -0.000 | 0.085 |
| strong | 0.194 | 0.319 | 0.988 | 0.192 | 0.136 | 0.188 |
| weak | 0.049 | 0.215 | 1.197 | 0.046 | -0.000 | 0.085 |
| all | 0.119 | 0.271 | 1.099 | 0.116 | 0.071 | 0.140 |

**Gate targets: linear noise free, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.999 [0.999, 0.999] | 0.979 [0.978, 0.980] | 0.998 | 1.020 | -0.261 [-0.283, -0.243] |  |  |  |  |  |  |
| optimal + level | 0.999 [0.999, 0.999] | 0.979 [0.978, 0.980] | 0.998 | 1.020 | -0.261 [-0.283, -0.243] |  |  |  |  |  |  |
| bend refit | 0.999 [0.999, 0.999] | 0.991 [0.990, 0.992] | 0.999 | 1.008 | -0.260 [-0.283, -0.242] | 0.0002 [0.0002, 0.0002] | 0.0000 | 0.0001 | 0.0001 | -0.0000 | 0.21 |
| sheet refit | 0.999 [0.999, 0.999] | 0.986 [0.985, 0.987] | 0.999 | 1.013 | -0.258 [-0.280, -0.240] | 0.0000 [0.0000, 0.0001] | 0.0000 | 0.0000 | 0.0000 | -0.0002 | 0.28 |
| ceiling | 0.999 [0.999, 0.999] | 0.984 [0.983, 0.985] | 0.999 | 1.016 | -0.257 [-0.279, -0.240] | 0.0001 [0.0000, 0.0001] | 0.0000 | 0.0001 | -0.0000 | -0.0003 | 0.31 |

**Gate targets: linear noisy, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.465 [0.436, 0.497] | 0.988 [0.980, 0.998] | 1.007 | 1.019 | -0.262 [-0.283, -0.246] |  |  |  |  |  |  |
| optimal + level | 0.464 [0.435, 0.496] | 0.988 [0.980, 0.998] | 1.007 | 1.019 | -0.262 [-0.283, -0.246] |  |  |  |  |  |  |
| bend refit | 0.463 [0.435, 0.496] | 0.989 [0.981, 0.998] | 1.007 | 1.018 | -0.258 [-0.278, -0.241] | -0.0005 [-0.0006, -0.0005] | -0.0000 | -0.0002 | -0.0004 | -0.0002 | 0.77 |
| sheet refit | 0.463 [0.435, 0.496] | 0.989 [0.981, 0.998] | 1.007 | 1.018 | -0.247 [-0.265, -0.232] | -0.0006 [-0.0006, -0.0005] | -0.0000 | -0.0006 | -0.0000 | -0.0006 | 0.78 |
| ceiling | 0.463 [0.435, 0.496] | 0.989 [0.980, 0.998] | 1.007 | 1.019 | -0.247 [-0.266, -0.232] | -0.0005 [-0.0006, -0.0005] | -0.0000 | -0.0005 | -0.0000 | -0.0005 | 0.74 |

**Gate targets: planted noisy all, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.351 [0.333, 0.368] | 0.091 [0.073, 0.114] | 0.090 | 0.986 | 0.914 [0.888, 0.934] |  |  |  |  |  |  |
| optimal + level | 0.350 [0.332, 0.368] | 0.091 [0.073, 0.114] | 0.090 | 0.986 | 0.914 [0.888, 0.934] |  |  |  |  |  |  |
| bend refit | 0.351 [0.333, 0.370] | 0.125 [0.106, 0.151] | 0.161 | 1.284 | 0.816 [0.783, 0.846] | 0.0015 [0.0009, 0.0021] | 0.0000 | 0.0056 | -0.0041 | 0.0060 | 0.27 |
| sheet refit | 0.368 [0.349, 0.387] | 0.368 [0.349, 0.391] | 0.458 | 1.244 | 0.587 [0.557, 0.615] | 0.0181 [0.0169, 0.0193] | 0.0002 | 0.0179 | -0.0000 | 0.0201 | 0.01 |
| ceiling | 0.379 [0.360, 0.397] | 0.383 [0.368, 0.402] | 0.668 | 1.743 | 0.426 [0.405, 0.447] | 0.0287 [0.0278, 0.0295] | 0.0003 | 0.0284 | 0.0000 | 0.0299 | 0.00 |

**Gate targets: planted noisy strong, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.528 [0.494, 0.566] | 0.454 [0.432, 0.479] | 0.460 | 1.014 | 0.342 [0.315, 0.370] |  |  |  |  |  |  |
| optimal + level | 0.528 [0.493, 0.566] | 0.454 [0.432, 0.479] | 0.460 | 1.014 | 0.342 [0.315, 0.370] |  |  |  |  |  |  |
| bend refit | 0.537 [0.502, 0.576] | 0.523 [0.501, 0.549] | 0.586 | 1.120 | 0.198 [0.172, 0.228] | 0.0092 [0.0081, 0.0103] | 0.0001 | 0.0165 | -0.0074 | 0.0171 | 0.02 |
| sheet refit | 0.572 [0.537, 0.610] | 0.826 [0.816, 0.837] | 0.954 | 1.155 | -0.034 [-0.046, -0.022] | 0.0440 [0.0432, 0.0447] | 0.0005 | 0.0435 | -0.0000 | 0.0446 | 0.00 |
| ceiling | 0.555 [0.519, 0.594] | 0.613 [0.593, 0.636] | 0.727 | 1.187 | 0.099 [0.076, 0.126] | 0.0272 [0.0254, 0.0288] | 0.0003 | 0.0269 | 0.0000 | 0.0287 | 0.00 |

**Gate targets: planted noise free all, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.863 [0.856, 0.868] | 0.084 [0.069, 0.105] | 0.084 | 0.998 | 0.913 [0.886, 0.933] |  |  |  |  |  |  |
| optimal + level | 0.862 [0.856, 0.868] | 0.084 [0.069, 0.105] | 0.084 | 0.998 | 0.913 [0.886, 0.933] |  |  |  |  |  |  |
| bend refit | 0.899 [0.892, 0.904] | 0.299 [0.285, 0.317] | 0.501 | 1.676 | 0.469 [0.446, 0.491] | 0.0363 [0.0343, 0.0385] | 0.0004 | 0.0629 | -0.0270 | 0.0661 | 0.00 |
| sheet refit | 0.999 [0.999, 0.999] | 0.998 [0.997, 0.998] | 1.000 | 1.002 | -0.011 [-0.013, -0.009] | 0.1363 [0.1307, 0.1425] | 0.0015 | 0.1348 | 0.0000 | 0.1374 | 0.00 |
| ceiling | 0.999 [0.999, 0.999] | 0.992 [0.990, 0.994] | 1.000 | 1.007 | -0.011 [-0.013, -0.009] | 0.1363 [0.1307, 0.1425] | 0.0015 | 0.1348 | 0.0000 | 0.1374 | 0.00 |

**Gate targets: planted noise free strong, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.904 [0.898, 0.909] | 0.453 [0.432, 0.477] | 0.461 | 1.017 | 0.341 [0.315, 0.368] |  |  |  |  |  |  |
| optimal + level | 0.904 [0.898, 0.909] | 0.453 [0.432, 0.477] | 0.461 | 1.017 | 0.341 [0.315, 0.368] |  |  |  |  |  |  |
| bend refit | 0.939 [0.935, 0.943] | 0.625 [0.609, 0.643] | 0.741 | 1.185 | 0.057 [0.046, 0.070] | 0.0358 [0.0335, 0.0381] | 0.0004 | 0.0556 | -0.0201 | 0.0574 | 0.00 |
| sheet refit | 0.999 [0.999, 0.999] | 0.985 [0.984, 0.986] | 1.000 | 1.014 | -0.131 [-0.137, -0.124] | 0.0953 [0.0896, 0.1010] | 0.0010 | 0.0942 | 0.0000 | 0.0955 | 0.00 |
| ceiling | 0.999 [0.999, 0.999] | 0.997 [0.995, 0.998] | 1.000 | 1.003 | -0.129 [-0.136, -0.123] | 0.0953 [0.0895, 0.1010] | 0.0010 | 0.0942 | 0.0000 | 0.0953 | 0.00 |

**Gate targets: linear noise free, fixed penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.662 [0.646, 0.679] | 0.294 [0.286, 0.300] | 0.625 | 2.130 | 0.432 [0.408, 0.452] |  |  |  |  |  |  |
| optimal + level | 0.685 [0.669, 0.701] | 0.294 [0.286, 0.300] | 0.625 | 2.130 | 0.432 [0.408, 0.452] |  |  |  |  |  |  |
| bend refit | 0.832 [0.819, 0.847] | 0.855 [0.842, 0.866] | 0.923 | 1.080 | -0.119 [-0.139, -0.103] | 0.1471 [0.1405, 0.1538] | 0.0015 | 0.0414 | 0.1043 | 0.0425 | 0.21 |
| sheet refit | 0.707 [0.693, 0.721] | 0.546 [0.528, 0.561] | 0.788 | 1.443 | 0.151 [0.144, 0.157] | 0.0221 [0.0196, 0.0245] | 0.0003 | 0.0218 | -0.0000 | 0.0217 | 0.28 |
| ceiling | 0.705 [0.692, 0.719] | 0.436 [0.421, 0.451] | 0.806 | 1.849 | 0.174 [0.167, 0.180] | 0.0205 [0.0179, 0.0230] | 0.0002 | 0.0203 | -0.0000 | 0.0199 | 0.32 |

**Gate targets: linear noisy, fixed penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.310 [0.294, 0.328] | 0.294 [0.286, 0.303] | 0.626 | 2.126 | 0.431 [0.407, 0.450] |  |  |  |  |  |  |
| optimal + level | 0.320 [0.304, 0.337] | 0.294 [0.286, 0.303] | 0.626 | 2.126 | 0.431 [0.407, 0.450] |  |  |  |  |  |  |
| bend refit | 0.369 [0.347, 0.393] | 0.718 [0.706, 0.730] | 0.881 | 1.228 | 0.030 [0.019, 0.042] | 0.0490 [0.0429, 0.0563] | 0.0005 | 0.0140 | 0.0345 | 0.0144 | 0.20 |
| sheet refit | 0.325 [0.308, 0.344] | 0.436 [0.426, 0.448] | 0.742 | 1.701 | 0.276 [0.262, 0.291] | 0.0056 [0.0040, 0.0073] | 0.0001 | 0.0055 | 0.0000 | 0.0056 | 0.43 |
| ceiling | 0.325 [0.307, 0.344] | 0.361 [0.349, 0.373] | 0.736 | 2.042 | 0.298 [0.282, 0.315] | 0.0048 [0.0033, 0.0065] | 0.0001 | 0.0048 | 0.0000 | 0.0048 | 0.45 |

**Gate targets: planted noisy all, fixed penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.344 [0.327, 0.362] | 0.073 [0.058, 0.093] | 0.080 | 1.101 | 0.915 [0.891, 0.935] |  |  |  |  |  |  |
| optimal + level | 0.347 [0.329, 0.365] | 0.073 [0.058, 0.093] | 0.080 | 1.101 | 0.915 [0.891, 0.935] |  |  |  |  |  |  |
| bend refit | 0.349 [0.331, 0.367] | 0.112 [0.095, 0.136] | 0.158 | 1.408 | 0.816 [0.782, 0.846] | 0.0019 [0.0012, 0.0026] | 0.0000 | 0.0057 | -0.0038 | 0.0061 | 0.26 |
| sheet refit | 0.366 [0.347, 0.384] | 0.352 [0.334, 0.372] | 0.448 | 1.274 | 0.586 [0.557, 0.615] | 0.0185 [0.0172, 0.0197] | 0.0002 | 0.0183 | -0.0000 | 0.0202 | 0.01 |
| ceiling | 0.376 [0.358, 0.395] | 0.366 [0.353, 0.383] | 0.683 | 1.865 | 0.426 [0.404, 0.447] | 0.0289 [0.0280, 0.0298] | 0.0003 | 0.0286 | 0.0000 | 0.0300 | 0.00 |

**Gate targets: planted noisy strong, fixed penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.258 [0.242, 0.274] | 0.121 [0.116, 0.126] | 0.328 | 2.711 | 0.719 [0.706, 0.730] |  |  |  |  |  |  |
| optimal + level | 0.274 [0.259, 0.289] | 0.121 [0.116, 0.126] | 0.328 | 2.711 | 0.719 [0.706, 0.730] |  |  |  |  |  |  |
| bend refit | 0.405 [0.379, 0.432] | 0.491 [0.474, 0.509] | 0.667 | 1.360 | 0.219 [0.197, 0.244] | 0.1305 [0.1190, 0.1429] | 0.0014 | 0.0575 | 0.0717 | 0.0592 | 0.00 |
| sheet refit | 0.339 [0.320, 0.357] | 0.610 [0.599, 0.620] | 0.886 | 1.451 | 0.171 [0.164, 0.180] | 0.0648 [0.0610, 0.0686] | 0.0007 | 0.0641 | 0.0000 | 0.0649 | 0.00 |
| ceiling | 0.321 [0.302, 0.341] | 0.345 [0.334, 0.358] | 0.725 | 2.101 | 0.316 [0.296, 0.340] | 0.0473 [0.0425, 0.0518] | 0.0005 | 0.0467 | -0.0000 | 0.0477 | 0.00 |

**Gate targets: planted noise free all, fixed penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.839 [0.833, 0.845] | 0.074 [0.060, 0.092] | 0.083 | 1.133 | 0.914 [0.889, 0.935] |  |  |  |  |  |  |
| optimal + level | 0.849 [0.842, 0.854] | 0.074 [0.060, 0.092] | 0.083 | 1.133 | 0.914 [0.889, 0.935] |  |  |  |  |  |  |
| bend refit | 0.885 [0.879, 0.891] | 0.287 [0.274, 0.305] | 0.488 | 1.701 | 0.485 [0.462, 0.507] | 0.0367 [0.0347, 0.0388] | 0.0004 | 0.0608 | -0.0245 | 0.0639 | 0.00 |
| sheet refit | 0.985 [0.984, 0.985] | 0.980 [0.977, 0.983] | 0.994 | 1.014 | -0.006 [-0.007, -0.004] | 0.1361 [0.1305, 0.1423] | 0.0015 | 0.1347 | 0.0000 | 0.1370 | 0.00 |
| ceiling | 0.984 [0.984, 0.985] | 0.937 [0.928, 0.943] | 0.987 | 1.054 | -0.004 [-0.006, -0.002] | 0.1359 [0.1303, 0.1421] | 0.0015 | 0.1344 | 0.0000 | 0.1367 | 0.00 |

**Gate targets: planted noise free strong, fixed penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.440 [0.433, 0.450] | 0.121 [0.116, 0.126] | 0.329 | 2.719 | 0.719 [0.706, 0.731] |  |  |  |  |  |  |
| optimal + level | 0.469 [0.462, 0.476] | 0.121 [0.116, 0.126] | 0.329 | 2.719 | 0.719 [0.706, 0.731] |  |  |  |  |  |  |
| bend refit | 0.734 [0.724, 0.746] | 0.563 [0.551, 0.576] | 0.706 | 1.254 | 0.128 [0.116, 0.140] | 0.2657 [0.2571, 0.2753] | 0.0027 | 0.1163 | 0.1467 | 0.1196 | 0.00 |
| sheet refit | 0.598 [0.589, 0.607] | 0.698 [0.680, 0.712] | 0.907 | 1.299 | 0.083 [0.077, 0.088] | 0.1294 [0.1259, 0.1329] | 0.0015 | 0.1280 | 0.0000 | 0.1287 | 0.00 |
| ceiling | 0.586 [0.578, 0.595] | 0.531 [0.502, 0.552] | 0.842 | 1.586 | 0.145 [0.141, 0.150] | 0.1174 [0.1143, 0.1205] | 0.0014 | 0.1161 | -0.0000 | 0.1160 | 0.00 |

### mag_r

86471 finite rows; out-of-fold R² at the tuned penalty 0.6645 (committed 0.6645). The label's curved part is 0.0614 of the held-out variance; level leaves 0.0059 of the held-out variance unread at the tuned penalty (the curved part times level's unread share; biased low, README, "Limitations").

**label, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.614 [0.516, 0.703] | 0.632 [0.588, 0.670] | 0.734 | 1.162 | 0.096 [0.051, 0.149] |  |  |  |  |  |  |
| optimal + level | 0.615 [0.516, 0.704] | 0.632 [0.588, 0.670] | 0.734 | 1.162 | 0.096 [0.051, 0.149] |  |  |  |  |  |  |
| bend refit | 0.624 [0.524, 0.715] | 0.705 [0.650, 0.750] | 0.794 | 1.126 | 0.049 [0.002, 0.105] | 0.0088 [0.0064, 0.0122] | 0.0001 | 0.0025 | 0.0062 | 0.0029 | 0.05 |
| sheet refit | 0.616 [0.517, 0.705] | 0.689 [0.638, 0.730] | 0.787 | 1.142 | 0.071 [0.023, 0.131] | 0.0012 [0.0006, 0.0021] | 0.0000 | 0.0012 | -0.0000 | 0.0015 | 0.21 |
| ceiling | 0.616 [0.517, 0.706] | 0.664 [0.616, 0.704] | 0.778 | 1.171 | 0.064 [0.016, 0.124] | 0.0017 [0.0010, 0.0025] | 0.0000 | 0.0017 | 0.0000 | 0.0019 | 0.18 |

**linear part, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.996 [0.995, 0.997] | 0.954 [0.952, 0.957] | 0.995 | 1.043 | -0.221 [-0.246, -0.201] |  |  |  |  |  |  |
| optimal + level | 0.996 [0.996, 0.997] | 0.954 [0.952, 0.957] | 0.995 | 1.043 | -0.221 [-0.246, -0.201] |  |  |  |  |  |  |
| bend refit | 0.997 [0.996, 0.997] | 0.977 [0.975, 0.978] | 0.997 | 1.021 | -0.223 [-0.247, -0.203] | 0.0006 [0.0005, 0.0007] | 0.0000 | 0.0002 | 0.0004 | 0.0001 | 0.00 |
| sheet refit | 0.996 [0.996, 0.997] | 0.971 [0.970, 0.973] | 0.997 | 1.026 | -0.218 [-0.243, -0.199] | 0.0001 [0.0001, 0.0002] | 0.0000 | 0.0001 | 0.0000 | -0.0002 | 0.02 |
| ceiling | 0.996 [0.996, 0.997] | 0.964 [0.962, 0.966] | 0.997 | 1.034 | -0.218 [-0.242, -0.198] | 0.0002 [0.0001, 0.0002] | 0.0000 | 0.0002 | -0.0000 | -0.0003 | 0.01 |

**label, fixed penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.418 [0.348, 0.483] | 0.201 [0.188, 0.215] | 0.443 | 2.208 | 0.591 [0.567, 0.613] |  |  |  |  |  |  |
| optimal + level | 0.438 [0.368, 0.502] | 0.201 [0.188, 0.215] | 0.443 | 2.208 | 0.591 [0.567, 0.613] |  |  |  |  |  |  |
| bend refit | 0.510 [0.426, 0.591] | 0.562 [0.507, 0.613] | 0.721 | 1.282 | 0.208 [0.159, 0.260] | 0.0723 [0.0563, 0.0919] | 0.0008 | 0.0226 | 0.0489 | 0.0236 | 0.00 |
| sheet refit | 0.451 [0.380, 0.518] | 0.415 [0.373, 0.457] | 0.630 | 1.517 | 0.364 [0.320, 0.410] | 0.0136 [0.0106, 0.0173] | 0.0002 | 0.0134 | 0.0000 | 0.0139 | 0.08 |
| ceiling | 0.449 [0.378, 0.515] | 0.306 [0.274, 0.339] | 0.622 | 2.034 | 0.399 [0.352, 0.443] | 0.0115 [0.0088, 0.0153] | 0.0001 | 0.0114 | -0.0000 | 0.0118 | 0.11 |

**linear part, fixed penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.707 [0.689, 0.723] | 0.324 [0.316, 0.333] | 0.667 | 2.056 | 0.399 [0.380, 0.414] |  |  |  |  |  |  |
| optimal + level | 0.735 [0.721, 0.747] | 0.324 [0.316, 0.333] | 0.667 | 2.056 | 0.399 [0.380, 0.414] |  |  |  |  |  |  |
| bend refit | 0.834 [0.826, 0.843] | 0.800 [0.785, 0.815] | 0.914 | 1.143 | -0.060 [-0.076, -0.046] | 0.0988 [0.0881, 0.1116] | 0.0011 | 0.0297 | 0.0680 | 0.0306 | 0.00 |
| sheet refit | 0.752 [0.740, 0.762] | 0.568 [0.544, 0.591] | 0.793 | 1.397 | 0.148 [0.138, 0.161] | 0.0169 [0.0139, 0.0199] | 0.0002 | 0.0167 | 0.0000 | 0.0167 | 0.02 |
| ceiling | 0.749 [0.738, 0.759] | 0.436 [0.414, 0.458] | 0.779 | 1.786 | 0.195 [0.176, 0.218] | 0.0139 [0.0106, 0.0171] | 0.0002 | 0.0137 | -0.0000 | 0.0136 | 0.09 |

**Gain over level, label minus its eight twins pooled, tuned penalty.**

| refit | twins pooled | label minus twins | one draw against the others |
|---|---|---|---|
| bend | -0.0005 | 0.0092 [0.0069, 0.0126] | -0.0000 to 0.0000 |
| sheet | -0.0005 | 0.0018 [0.0011, 0.0026] | -0.0000 to 0.0001 |
| quad | -0.0005 | 0.0021 [0.0015, 0.0030] | -0.0000 to 0.0000 |

**The wall: the bend refit's reach by band, tuned penalty** (Spearman with the height share over the bands read: -0.500).

| band | height share | sheet refit's added capture | reach | read |
|---|---|---|---|---|
| 1 | 0.123 | 0.157 [0.121, 0.189] | 0.636 [0.454, 0.787] | yes |
| 2-4 | 0.163 | 0.101 [0.083, 0.119] | 0.692 [0.550, 0.838] | yes |
| 5-8 | 0.195 | 0.088 [0.072, 0.105] | 0.856 [0.672, 1.000] | yes |
| 9-16 | 0.195 | 0.064 [0.050, 0.078] | 1.009 [0.823, 1.240] | yes |
| 17-32 | 0.182 | 0.050 [0.036, 0.062] | 1.475 [1.257, 1.881] | yes |
| 33-64 | 0.147 | 0.034 [0.025, 0.041] | 2.274 [1.903, 2.679] | yes |
| 65-100 | 0.098 | 0.014 [0.011, 0.017] | 4.664 [3.900, 5.681] | yes |
| 101-136 | 0.049 | 0.006 [0.004, 0.008] | 11.866 [9.279, 15.059] | yes |

| id | statement | value | result |
|---|---|---|---|
| T1:mag_r | on the twins no refit gains more than 0.002 of local R^2 over level | -0.000455 | held |
| T2:mag_r | the optimal probe's capture equals stage R1's within 0.001, label and twins | 7.77e-16 | held |
| N1:mag_r | the ceiling's gain, label minus twin, has an interval above zero and lies above the twin range | 0.00215, 0.0015, 0.00301, 3.95e-05 | held |
| N2:mag_r | the ceiling's gain on the label is between 0.002 and 0.03 of local R^2 | 0.00168 | failed |
| N3:mag_r | the bend refit's curved gain is less than 0.5 of the ceiling's | 1.505 | failed |
| N4:mag_r | the bend refit's total gain on the label is below 0.01 | 0.00878 | held |
| N5:mag_r | the bend ratio is below 0.3 | 0.065 | held |
| N6:mag_r | the ceiling's realised curved gain is between 0.6 and 1.2 of its predicted gain | 0.853 | held |
| F1:mag_r | falsifier: the ceiling gains more than 0.03 of local R^2 on the label | 0.00168 | not met |
| F2:mag_r | falsifier: the bend refit's curved gain is at least the ceiling's | 1.505 | met |
| W1:mag_r | the bend refit's reach rises with the decoder height's share of the normal coordinate across the bands read (Spearman above zero, at least 4 bands) | -0.500, 8.000 | failed |

### photo_z

80035 finite rows; out-of-fold R² at the tuned penalty 0.6666 (committed 0.6666). The label's curved part is 0.0657 of the held-out variance; level leaves 0.0092 of the held-out variance unread at the tuned penalty (the curved part times level's unread share; biased low, README, "Limitations").

**label, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.581 [0.523, 0.630] | 0.575 [0.524, 0.634] | 0.738 | 1.283 | 0.139 [0.091, 0.186] |  |  |  |  |  |  |
| optimal + level | 0.581 [0.523, 0.630] | 0.575 [0.524, 0.634] | 0.738 | 1.283 | 0.139 [0.091, 0.186] |  |  |  |  |  |  |
| bend refit | 0.588 [0.533, 0.635] | 0.645 [0.616, 0.685] | 0.800 | 1.241 | 0.087 [0.055, 0.112] | 0.0069 [0.0042, 0.0101] | 0.0001 | 0.0030 | 0.0037 | 0.0034 | 0.06 |
| sheet refit | 0.584 [0.526, 0.632] | 0.646 [0.595, 0.702] | 0.802 | 1.242 | 0.098 [0.059, 0.137] | 0.0023 [0.0014, 0.0031] | 0.0000 | 0.0023 | 0.0000 | 0.0027 | 0.19 |
| ceiling | 0.583 [0.526, 0.632] | 0.614 [0.562, 0.670] | 0.788 | 1.284 | 0.101 [0.062, 0.140] | 0.0021 [0.0014, 0.0029] | 0.0000 | 0.0021 | 0.0000 | 0.0025 | 0.16 |

**linear part, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.998 [0.998, 0.998] | 0.968 [0.965, 0.971] | 0.997 | 1.030 | -0.245 [-0.267, -0.225] |  |  |  |  |  |  |
| optimal + level | 0.998 [0.998, 0.998] | 0.968 [0.965, 0.971] | 0.997 | 1.030 | -0.245 [-0.267, -0.225] |  |  |  |  |  |  |
| bend refit | 0.998 [0.998, 0.999] | 0.982 [0.981, 0.984] | 0.998 | 1.016 | -0.245 [-0.267, -0.226] | 0.0003 [0.0002, 0.0004] | 0.0000 | 0.0001 | 0.0002 | 0.0000 | 0.00 |
| sheet refit | 0.998 [0.998, 0.998] | 0.981 [0.978, 0.983] | 0.998 | 1.018 | -0.242 [-0.264, -0.223] | 0.0001 [0.0001, 0.0001] | 0.0000 | 0.0001 | -0.0000 | -0.0002 | 0.01 |
| ceiling | 0.998 [0.998, 0.998] | 0.976 [0.973, 0.978] | 0.998 | 1.023 | -0.241 [-0.263, -0.222] | 0.0001 [0.0001, 0.0001] | 0.0000 | 0.0001 | -0.0000 | -0.0003 | 0.01 |

**label, fixed penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.366 [0.308, 0.419] | 0.162 [0.145, 0.186] | 0.363 | 2.241 | 0.686 [0.645, 0.717] |  |  |  |  |  |  |
| optimal + level | 0.383 [0.325, 0.435] | 0.162 [0.145, 0.186] | 0.363 | 2.241 | 0.686 [0.645, 0.717] |  |  |  |  |  |  |
| bend refit | 0.452 [0.398, 0.499] | 0.494 [0.474, 0.519] | 0.704 | 1.424 | 0.284 [0.261, 0.307] | 0.0688 [0.0616, 0.0749] | 0.0008 | 0.0252 | 0.0429 | 0.0264 | 0.00 |
| sheet refit | 0.401 [0.343, 0.451] | 0.384 [0.342, 0.434] | 0.616 | 1.604 | 0.410 [0.372, 0.442] | 0.0178 [0.0145, 0.0212] | 0.0003 | 0.0174 | 0.0000 | 0.0183 | 0.04 |
| ceiling | 0.398 [0.341, 0.448] | 0.273 [0.244, 0.308] | 0.607 | 2.221 | 0.453 [0.416, 0.485] | 0.0150 [0.0120, 0.0183] | 0.0003 | 0.0147 | 0.0000 | 0.0155 | 0.07 |

**linear part, fixed penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.675 [0.645, 0.701] | 0.313 [0.301, 0.328] | 0.620 | 1.980 | 0.441 [0.416, 0.459] |  |  |  |  |  |  |
| optimal + level | 0.702 [0.675, 0.723] | 0.313 [0.301, 0.328] | 0.620 | 1.980 | 0.441 [0.416, 0.459] |  |  |  |  |  |  |
| bend refit | 0.805 [0.780, 0.825] | 0.784 [0.771, 0.797] | 0.903 | 1.152 | -0.059 [-0.077, -0.042] | 0.1030 [0.0974, 0.1086] | 0.0010 | 0.0312 | 0.0707 | 0.0323 | 0.00 |
| sheet refit | 0.719 [0.693, 0.740] | 0.526 [0.497, 0.558] | 0.760 | 1.446 | 0.178 [0.161, 0.193] | 0.0174 [0.0150, 0.0194] | 0.0003 | 0.0171 | -0.0000 | 0.0171 | 0.04 |
| ceiling | 0.716 [0.690, 0.737] | 0.407 [0.388, 0.429] | 0.743 | 1.825 | 0.232 [0.212, 0.251] | 0.0139 [0.0115, 0.0160] | 0.0003 | 0.0137 | 0.0000 | 0.0136 | 0.13 |

**Gain over level, label minus its eight twins pooled, tuned penalty.**

| refit | twins pooled | label minus twins | one draw against the others |
|---|---|---|---|
| bend | -0.0005 | 0.0073 [0.0046, 0.0105] | -0.0000 to 0.0000 |
| sheet | -0.0005 | 0.0028 [0.0019, 0.0036] | -0.0001 to 0.0001 |
| quad | -0.0005 | 0.0026 [0.0018, 0.0034] | -0.0000 to 0.0000 |

**The wall: the bend refit's reach by band, tuned penalty** (Spearman with the height share over the bands read: -0.524).

| band | height share | sheet refit's added capture | reach | read |
|---|---|---|---|---|
| 1 | 0.123 | 0.139 [0.091, 0.189] | 0.580 [0.326, 0.791] | yes |
| 2-4 | 0.163 | 0.130 [0.098, 0.163] | 0.685 [0.452, 1.054] | yes |
| 5-8 | 0.195 | 0.120 [0.102, 0.146] | 0.768 [0.424, 1.130] | yes |
| 9-16 | 0.195 | 0.097 [0.075, 0.121] | 0.616 [0.419, 0.889] | yes |
| 17-32 | 0.182 | 0.071 [0.056, 0.082] | 0.922 [0.596, 1.211] | yes |
| 33-64 | 0.147 | 0.049 [0.038, 0.057] | 1.347 [0.857, 1.801] | yes |
| 65-100 | 0.098 | 0.019 [0.015, 0.023] | 3.003 [1.725, 4.215] | yes |
| 101-136 | 0.049 | 0.005 [0.004, 0.005] | 12.964 [7.616, 18.077] | yes |

| id | statement | value | result |
|---|---|---|---|
| T1:photo_z | on the twins no refit gains more than 0.002 of local R^2 over level | -0.000459 | held |
| T2:photo_z | the optimal probe's capture equals stage R1's within 0.001, label and twins | 6.66e-16 | held |
| N1:photo_z | the ceiling's gain, label minus twin, has an interval above zero and lies above the twin range | 0.00261, 0.00181, 0.00337, 3.36e-05 | held |
| N2:photo_z | the ceiling's gain on the label is between 0.002 and 0.03 of local R^2 | 0.00215 | held |
| N3:photo_z | the bend refit's curved gain is less than 0.5 of the ceiling's | 1.439 | failed |
| N4:photo_z | the bend refit's total gain on the label is below 0.01 | 0.00687 | held |
| N5:photo_z | the bend ratio is below 0.3 | 0.056 | held |
| N6:photo_z | the ceiling's realised curved gain is between 0.6 and 1.2 of its predicted gain | 0.829 | held |
| F1:photo_z | falsifier: the ceiling gains more than 0.03 of local R^2 on the label | 0.00215 | not met |
| F2:photo_z | falsifier: the bend refit's curved gain is at least the ceiling's | 1.439 | met |
| W1:photo_z | the bend refit's reach rises with the decoder height's share of the normal coordinate across the bands read (Spearman above zero, at least 4 bands) | -0.524, 8.000 | failed |

### smooth_fraction

86471 finite rows; out-of-fold R² at the tuned penalty 0.6746 (committed 0.6746). The label's curved part is 0.0850 of the held-out variance; level leaves 0.0162 of the held-out variance unread at the tuned penalty (the curved part times level's unread share; biased low, README, "Limitations").

**label, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.502 [0.426, 0.567] | 0.579 [0.551, 0.612] | 0.720 | 1.243 | 0.191 [0.162, 0.229] |  |  |  |  |  |  |
| optimal + level | 0.503 [0.426, 0.568] | 0.579 [0.551, 0.612] | 0.720 | 1.243 | 0.191 [0.162, 0.229] |  |  |  |  |  |  |
| bend refit | 0.512 [0.436, 0.577] | 0.640 [0.619, 0.665] | 0.797 | 1.245 | 0.137 [0.118, 0.164] | 0.0095 [0.0076, 0.0125] | 0.0001 | 0.0039 | 0.0055 | 0.0045 | 0.03 |
| sheet refit | 0.506 [0.429, 0.572] | 0.674 [0.638, 0.709] | 0.801 | 1.188 | 0.138 [0.114, 0.172] | 0.0036 [0.0028, 0.0049] | 0.0000 | 0.0036 | -0.0000 | 0.0045 | 0.18 |
| ceiling | 0.506 [0.430, 0.572] | 0.630 [0.600, 0.663] | 0.788 | 1.251 | 0.135 [0.110, 0.171] | 0.0039 [0.0029, 0.0051] | 0.0000 | 0.0038 | -0.0000 | 0.0047 | 0.14 |

**linear part, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.997 [0.997, 0.998] | 0.965 [0.961, 0.968] | 0.997 | 1.034 | -0.214 [-0.237, -0.196] |  |  |  |  |  |  |
| optimal + level | 0.997 [0.997, 0.998] | 0.965 [0.961, 0.968] | 0.997 | 1.034 | -0.214 [-0.237, -0.196] |  |  |  |  |  |  |
| bend refit | 0.998 [0.997, 0.998] | 0.979 [0.977, 0.981] | 0.998 | 1.019 | -0.215 [-0.237, -0.197] | 0.0004 [0.0003, 0.0005] | 0.0000 | 0.0001 | 0.0002 | 0.0000 | 0.00 |
| sheet refit | 0.997 [0.997, 0.998] | 0.980 [0.978, 0.982] | 0.998 | 1.019 | -0.211 [-0.234, -0.194] | 0.0001 [0.0001, 0.0002] | 0.0000 | 0.0001 | 0.0000 | -0.0003 | 0.01 |
| ceiling | 0.997 [0.997, 0.998] | 0.973 [0.970, 0.976] | 0.998 | 1.026 | -0.211 [-0.234, -0.193] | 0.0001 [0.0001, 0.0002] | 0.0000 | 0.0001 | 0.0000 | -0.0003 | 0.01 |

**label, fixed penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.316 [0.268, 0.366] | 0.188 [0.169, 0.206] | 0.406 | 2.167 | 0.670 [0.645, 0.694] |  |  |  |  |  |  |
| optimal + level | 0.342 [0.293, 0.395] | 0.188 [0.169, 0.206] | 0.406 | 2.167 | 0.670 [0.645, 0.694] |  |  |  |  |  |  |
| bend refit | 0.409 [0.350, 0.464] | 0.499 [0.481, 0.516] | 0.755 | 1.514 | 0.298 [0.280, 0.318] | 0.0666 [0.0517, 0.0822] | 0.0007 | 0.0302 | 0.0358 | 0.0316 | 0.00 |
| sheet refit | 0.368 [0.312, 0.423] | 0.492 [0.445, 0.534] | 0.712 | 1.446 | 0.357 [0.331, 0.390] | 0.0254 [0.0183, 0.0320] | 0.0003 | 0.0251 | 0.0000 | 0.0266 | 0.05 |
| ceiling | 0.364 [0.310, 0.420] | 0.350 [0.324, 0.379] | 0.713 | 2.035 | 0.395 [0.363, 0.431] | 0.0222 [0.0156, 0.0290] | 0.0002 | 0.0219 | -0.0000 | 0.0233 | 0.08 |

**linear part, fixed penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.665 [0.637, 0.691] | 0.340 [0.321, 0.362] | 0.634 | 1.864 | 0.440 [0.410, 0.466] |  |  |  |  |  |  |
| optimal + level | 0.705 [0.677, 0.732] | 0.340 [0.321, 0.362] | 0.634 | 1.864 | 0.440 [0.410, 0.466] |  |  |  |  |  |  |
| bend refit | 0.821 [0.804, 0.837] | 0.786 [0.776, 0.796] | 0.912 | 1.159 | -0.031 [-0.045, -0.019] | 0.1157 [0.1004, 0.1306] | 0.0012 | 0.0394 | 0.0751 | 0.0406 | 0.00 |
| sheet refit | 0.731 [0.705, 0.755] | 0.636 [0.615, 0.659] | 0.836 | 1.314 | 0.142 [0.133, 0.153] | 0.0258 [0.0210, 0.0310] | 0.0003 | 0.0255 | -0.0000 | 0.0257 | 0.01 |
| ceiling | 0.729 [0.704, 0.753] | 0.494 [0.475, 0.516] | 0.821 | 1.661 | 0.171 [0.158, 0.187] | 0.0235 [0.0186, 0.0292] | 0.0003 | 0.0232 | -0.0000 | 0.0232 | 0.03 |

**Gain over level, label minus its eight twins pooled, tuned penalty.**

| refit | twins pooled | label minus twins | one draw against the others |
|---|---|---|---|
| bend | -0.0006 | 0.0101 [0.0082, 0.0131] | -0.0000 to 0.0001 |
| sheet | -0.0006 | 0.0042 [0.0033, 0.0055] | -0.0001 to 0.0001 |
| quad | -0.0006 | 0.0044 [0.0035, 0.0057] | -0.0001 to 0.0001 |

**The wall: the bend refit's reach by band, tuned penalty** (Spearman with the height share over the bands read: -0.476).

| band | height share | sheet refit's added capture | reach | read |
|---|---|---|---|---|
| 1 | 0.123 | 0.138 [0.082, 0.182] | 0.212 [0.054, 0.316] | yes |
| 2-4 | 0.163 | 0.160 [0.121, 0.193] | 0.460 [0.381, 0.540] | yes |
| 5-8 | 0.195 | 0.129 [0.105, 0.151] | 0.574 [0.468, 0.651] | yes |
| 9-16 | 0.195 | 0.123 [0.102, 0.143] | 0.549 [0.441, 0.678] | yes |
| 17-32 | 0.182 | 0.103 [0.083, 0.122] | 0.634 [0.449, 0.876] | yes |
| 33-64 | 0.147 | 0.066 [0.051, 0.079] | 0.909 [0.723, 1.154] | yes |
| 65-100 | 0.098 | 0.029 [0.024, 0.033] | 2.114 [1.629, 2.717] | yes |
| 101-136 | 0.049 | 0.010 [0.008, 0.011] | 5.460 [4.333, 6.607] | yes |

| id | statement | value | result |
|---|---|---|---|
| T1:smooth_fraction | on the twins no refit gains more than 0.002 of local R^2 over level | -0.00055 | held |
| T2:smooth_fraction | the optimal probe's capture equals stage R1's within 0.001, label and twins | 3.33e-16 | held |
| N1:smooth_fraction | the ceiling's gain, label minus twin, has an interval above zero and lies above the twin range | 0.00444, 0.00351, 0.00568, 5.24e-05 | held |
| N2:smooth_fraction | the ceiling's gain on the label is between 0.002 and 0.03 of local R^2 | 0.00387 | held |
| N3:smooth_fraction | the bend refit's curved gain is less than 0.5 of the ceiling's | 1.028 | failed |
| N4:smooth_fraction | the bend refit's total gain on the label is below 0.01 | 0.00954 | held |
| N5:smooth_fraction | the bend ratio is below 0.3 | 0.058 | held |
| N6:smooth_fraction | the ceiling's realised curved gain is between 0.6 and 1.2 of its predicted gain | 0.810 | held |
| F1:smooth_fraction | falsifier: the ceiling gains more than 0.03 of local R^2 on the label | 0.00387 | not met |
| F2:smooth_fraction | falsifier: the bend refit's curved gain is at least the ceiling's | 1.028 | met |
| W1:smooth_fraction | the bend refit's reach rises with the decoder height's share of the normal coordinate across the bands read (Spearman above zero, at least 4 bands) | -0.476, 8.000 | failed |

### stellar_mass

79490 finite rows; out-of-fold R² at the tuned penalty 0.6397 (committed 0.6397). The label's curved part is 0.0643 of the held-out variance; level leaves 0.0074 of the held-out variance unread at the tuned penalty (the curved part times level's unread share; biased low, README, "Limitations").

**label, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.542 [0.463, 0.606] | 0.640 [0.594, 0.697] | 0.756 | 1.181 | 0.115 [0.062, 0.174] |  |  |  |  |  |  |
| optimal + level | 0.543 [0.463, 0.606] | 0.640 [0.594, 0.697] | 0.756 | 1.181 | 0.115 [0.062, 0.174] |  |  |  |  |  |  |
| bend refit | 0.549 [0.472, 0.610] | 0.690 [0.663, 0.728] | 0.809 | 1.172 | 0.074 [0.035, 0.113] | 0.0059 [0.0035, 0.0090] | 0.0001 | 0.0022 | 0.0037 | 0.0026 | 0.08 |
| sheet refit | 0.544 [0.465, 0.608] | 0.695 [0.656, 0.743] | 0.816 | 1.174 | 0.084 [0.039, 0.133] | 0.0015 [0.0009, 0.0021] | 0.0000 | 0.0015 | -0.0000 | 0.0020 | 0.28 |
| ceiling | 0.544 [0.465, 0.607] | 0.667 [0.624, 0.720] | 0.794 | 1.192 | 0.085 [0.041, 0.134] | 0.0015 [0.0008, 0.0021] | 0.0000 | 0.0014 | -0.0000 | 0.0019 | 0.25 |

**linear part, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.998 [0.997, 0.998] | 0.969 [0.966, 0.973] | 0.997 | 1.029 | -0.265 [-0.285, -0.248] |  |  |  |  |  |  |
| optimal + level | 0.998 [0.997, 0.998] | 0.969 [0.966, 0.973] | 0.997 | 1.029 | -0.265 [-0.285, -0.248] |  |  |  |  |  |  |
| bend refit | 0.998 [0.998, 0.998] | 0.983 [0.982, 0.985] | 0.998 | 1.015 | -0.265 [-0.285, -0.248] | 0.0003 [0.0002, 0.0004] | 0.0000 | 0.0001 | 0.0002 | 0.0000 | 0.00 |
| sheet refit | 0.998 [0.998, 0.998] | 0.982 [0.980, 0.984] | 0.998 | 1.017 | -0.262 [-0.281, -0.245] | 0.0001 [0.0001, 0.0001] | 0.0000 | 0.0001 | -0.0000 | -0.0002 | 0.01 |
| ceiling | 0.998 [0.998, 0.998] | 0.977 [0.974, 0.979] | 0.998 | 1.022 | -0.261 [-0.281, -0.244] | 0.0001 [0.0001, 0.0002] | 0.0000 | 0.0001 | -0.0000 | -0.0003 | 0.01 |

**label, fixed penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.347 [0.280, 0.405] | 0.181 [0.160, 0.208] | 0.387 | 2.143 | 0.671 [0.626, 0.710] |  |  |  |  |  |  |
| optimal + level | 0.361 [0.291, 0.422] | 0.181 [0.160, 0.208] | 0.387 | 2.143 | 0.671 [0.626, 0.710] |  |  |  |  |  |  |
| bend refit | 0.426 [0.358, 0.482] | 0.517 [0.493, 0.541] | 0.718 | 1.390 | 0.287 [0.259, 0.308] | 0.0647 [0.0601, 0.0684] | 0.0006 | 0.0235 | 0.0405 | 0.0246 | 0.00 |
| sheet refit | 0.377 [0.305, 0.439] | 0.401 [0.358, 0.440] | 0.657 | 1.640 | 0.421 [0.375, 0.471] | 0.0158 [0.0141, 0.0177] | 0.0003 | 0.0155 | -0.0000 | 0.0162 | 0.05 |
| ceiling | 0.374 [0.302, 0.435] | 0.276 [0.246, 0.311] | 0.612 | 2.213 | 0.471 [0.426, 0.516] | 0.0124 [0.0110, 0.0142] | 0.0002 | 0.0123 | -0.0000 | 0.0130 | 0.08 |

**linear part, fixed penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.662 [0.631, 0.687] | 0.308 [0.294, 0.325] | 0.621 | 2.017 | 0.444 [0.414, 0.467] |  |  |  |  |  |  |
| optimal + level | 0.684 [0.653, 0.710] | 0.308 [0.294, 0.325] | 0.621 | 2.017 | 0.444 [0.414, 0.467] |  |  |  |  |  |  |
| bend refit | 0.802 [0.781, 0.819] | 0.803 [0.794, 0.812] | 0.914 | 1.139 | -0.080 [-0.096, -0.065] | 0.1179 [0.1059, 0.1296] | 0.0012 | 0.0366 | 0.0800 | 0.0379 | 0.00 |
| sheet refit | 0.704 [0.674, 0.729] | 0.540 [0.511, 0.565] | 0.779 | 1.443 | 0.169 [0.154, 0.182] | 0.0204 [0.0183, 0.0226] | 0.0004 | 0.0201 | -0.0000 | 0.0200 | 0.02 |
| ceiling | 0.700 [0.670, 0.725] | 0.409 [0.390, 0.429] | 0.760 | 1.858 | 0.228 [0.208, 0.248] | 0.0161 [0.0137, 0.0188] | 0.0002 | 0.0158 | 0.0000 | 0.0157 | 0.09 |

**Gain over level, label minus its eight twins pooled, tuned penalty.**

| refit | twins pooled | label minus twins | one draw against the others |
|---|---|---|---|
| bend | -0.0005 | 0.0065 [0.0040, 0.0095] | -0.0000 to 0.0000 |
| sheet | -0.0006 | 0.0021 [0.0015, 0.0027] | -0.0000 to 0.0000 |
| quad | -0.0005 | 0.0020 [0.0013, 0.0026] | -0.0000 to 0.0000 |

**The wall: the bend refit's reach by band, tuned penalty** (Spearman with the height share over the bands read: -0.857).

| band | height share | sheet refit's added capture | reach | read |
|---|---|---|---|---|
| 1 | 0.123 | 0.089 [0.026, 0.138] | 0.752 [0.443, 1.756] | yes |
| 2-4 | 0.163 | 0.113 [0.084, 0.141] | 0.531 [0.249, 0.891] | yes |
| 5-8 | 0.195 | 0.084 [0.067, 0.102] | 0.601 [0.293, 1.166] | yes |
| 9-16 | 0.195 | 0.076 [0.060, 0.090] | 0.527 [0.368, 0.678] | yes |
| 17-32 | 0.182 | 0.061 [0.044, 0.078] | 0.729 [0.482, 0.858] | yes |
| 33-64 | 0.147 | 0.036 [0.025, 0.046] | 1.490 [0.835, 1.972] | yes |
| 65-100 | 0.098 | 0.012 [0.009, 0.016] | 3.716 [1.833, 5.175] | yes |
| 101-136 | 0.049 | 0.004 [0.003, 0.006] | 11.461 [4.703, 18.079] | yes |

| id | statement | value | result |
|---|---|---|---|
| T1:stellar_mass | on the twins no refit gains more than 0.002 of local R^2 over level | -0.000526 | held |
| T2:stellar_mass | the optimal probe's capture equals stage R1's within 0.001, label and twins | 7.77e-16 | held |
| N1:stellar_mass | the ceiling's gain, label minus twin, has an interval above zero and lies above the twin range | 0.00199, 0.00132, 0.00265, 4.36e-05 | held |
| N2:stellar_mass | the ceiling's gain on the label is between 0.002 and 0.03 of local R^2 | 0.00146 | failed |
| N3:stellar_mass | the bend refit's curved gain is less than 0.5 of the ceiling's | 1.532 | failed |
| N4:stellar_mass | the bend refit's total gain on the label is below 0.01 | 0.00593 | held |
| N5:stellar_mass | the bend ratio is below 0.3 | 0.040 | held |
| N6:stellar_mass | the ceiling's realised curved gain is between 0.6 and 1.2 of its predicted gain | 0.748 | held |
| F1:stellar_mass | falsifier: the ceiling gains more than 0.03 of local R^2 on the label | 0.00146 | not met |
| F2:stellar_mass | falsifier: the bend refit's curved gain is at least the ceiling's | 1.532 | met |
| W1:stellar_mass | the bend refit's reach rises with the decoder height's share of the normal coordinate across the bands read (Spearman above zero, at least 4 bands) | -0.857, 8.000 | failed |

## Stage K's planted labels (label-free)

| stage | anchors | code commit | geometry | spectra check: median, 95th pct | pre-registration sha256 | wall |
|---|---|---|---|---|---|---|
| planted | 512 (all) | `18ffd58` | decoder `593274be…` | 4.6e-05, 0.00016 | none | 30.4 min |

**even_0, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.512 [0.454, 0.557] | 0.271 [0.254, 0.292] | 0.364 | 1.346 | 0.504 [0.471, 0.539] |  |  |  |  |  |  |
| optimal + level | 0.516 [0.459, 0.560] | 0.271 [0.254, 0.292] | 0.364 | 1.346 | 0.504 [0.471, 0.539] |  |  |  |  |  |  |
| bend refit | 0.562 [0.510, 0.603] | 0.319 [0.302, 0.341] | 0.527 | 1.650 | 0.416 [0.382, 0.449] | 0.0463 [0.0387, 0.0542] | 0.0005 | 0.0218 | 0.0240 | 0.0280 | 0.00 |
| sheet refit | 0.614 [0.568, 0.648] | 0.774 [0.746, 0.803] | 0.897 | 1.159 | 0.115 [0.104, 0.128] | 0.0981 [0.0836, 0.1134] | 0.0012 | 0.0968 | 0.0000 | 0.1229 | 0.00 |
| ceiling | 0.621 [0.576, 0.655] | 0.671 [0.649, 0.694] | 0.882 | 1.315 | 0.103 [0.095, 0.113] | 0.1055 [0.0912, 0.1207] | 0.0012 | 0.1042 | 0.0000 | 0.1266 | 0.00 |

**even_1, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.521 [0.355, 0.625] | 0.296 [0.281, 0.312] | 0.394 | 1.332 | 0.501 [0.442, 0.567] |  |  |  |  |  |  |
| optimal + level | 0.525 [0.360, 0.627] | 0.296 [0.281, 0.312] | 0.394 | 1.332 | 0.501 [0.442, 0.567] |  |  |  |  |  |  |
| bend refit | 0.579 [0.433, 0.668] | 0.348 [0.335, 0.364] | 0.567 | 1.628 | 0.390 [0.341, 0.447] | 0.0539 [0.0400, 0.0741] | 0.0006 | 0.0266 | 0.0267 | 0.0338 | 0.00 |
| sheet refit | 0.611 [0.477, 0.693] | 0.735 [0.709, 0.759] | 0.860 | 1.170 | 0.137 [0.128, 0.146] | 0.0862 [0.0663, 0.1174] | 0.0012 | 0.0850 | 0.0000 | 0.1109 | 0.00 |
| ceiling | 0.619 [0.485, 0.702] | 0.648 [0.627, 0.670] | 0.852 | 1.316 | 0.119 [0.113, 0.126] | 0.0937 [0.0737, 0.1249] | 0.0015 | 0.0922 | -0.0000 | 0.1163 | 0.00 |

**even_2, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.475 [0.361, 0.554] | 0.249 [0.232, 0.271] | 0.328 | 1.317 | 0.535 [0.469, 0.597] |  |  |  |  |  |  |
| optimal + level | 0.479 [0.367, 0.557] | 0.249 [0.232, 0.271] | 0.328 | 1.317 | 0.535 [0.469, 0.597] |  |  |  |  |  |  |
| bend refit | 0.541 [0.437, 0.611] | 0.308 [0.291, 0.330] | 0.524 | 1.704 | 0.420 [0.360, 0.481] | 0.0621 [0.0503, 0.0759] | 0.0006 | 0.0305 | 0.0310 | 0.0376 | 0.00 |
| sheet refit | 0.589 [0.500, 0.653] | 0.773 [0.736, 0.804] | 0.907 | 1.173 | 0.116 [0.101, 0.134] | 0.1101 [0.0936, 0.1335] | 0.0014 | 0.1087 | -0.0000 | 0.1368 | 0.00 |
| ceiling | 0.595 [0.507, 0.658] | 0.673 [0.638, 0.704] | 0.888 | 1.320 | 0.106 [0.092, 0.123] | 0.1157 [0.0987, 0.1400] | 0.0015 | 0.1142 | 0.0000 | 0.1400 | 0.00 |

**even_3, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.487 [0.417, 0.546] | 0.337 [0.315, 0.357] | 0.510 | 1.513 | 0.463 [0.414, 0.504] |  |  |  |  |  |  |
| optimal + level | 0.490 [0.422, 0.548] | 0.337 [0.315, 0.357] | 0.510 | 1.513 | 0.463 [0.414, 0.504] |  |  |  |  |  |  |
| bend refit | 0.547 [0.487, 0.597] | 0.387 [0.366, 0.412] | 0.661 | 1.709 | 0.366 [0.320, 0.400] | 0.0570 [0.0472, 0.0691] | 0.0006 | 0.0264 | 0.0300 | 0.0334 | 0.00 |
| sheet refit | 0.586 [0.532, 0.630] | 0.779 [0.755, 0.801] | 0.903 | 1.159 | 0.112 [0.104, 0.122] | 0.0957 [0.0815, 0.1123] | 0.0012 | 0.0945 | 0.0000 | 0.1211 | 0.00 |
| ceiling | 0.592 [0.538, 0.637] | 0.696 [0.667, 0.719] | 0.903 | 1.298 | 0.100 [0.092, 0.108] | 0.1019 [0.0879, 0.1180] | 0.0013 | 0.1006 | 0.0000 | 0.1255 | 0.00 |

**even_4, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.494 [0.365, 0.575] | 0.288 [0.274, 0.304] | 0.384 | 1.330 | 0.538 [0.490, 0.579] |  |  |  |  |  |  |
| optimal + level | 0.501 [0.374, 0.581] | 0.288 [0.274, 0.304] | 0.384 | 1.330 | 0.538 [0.490, 0.579] |  |  |  |  |  |  |
| bend refit | 0.565 [0.449, 0.639] | 0.348 [0.333, 0.366] | 0.576 | 1.659 | 0.415 [0.363, 0.458] | 0.0639 [0.0574, 0.0750] | 0.0008 | 0.0299 | 0.0333 | 0.0364 | 0.00 |
| sheet refit | 0.601 [0.504, 0.662] | 0.738 [0.702, 0.768] | 0.868 | 1.176 | 0.126 [0.116, 0.137] | 0.0997 [0.0789, 0.1333] | 0.0014 | 0.0984 | 0.0000 | 0.1216 | 0.00 |
| ceiling | 0.605 [0.509, 0.666] | 0.663 [0.630, 0.691] | 0.861 | 1.298 | 0.115 [0.105, 0.125] | 0.1045 [0.0830, 0.1383] | 0.0014 | 0.1031 | 0.0000 | 0.1249 | 0.00 |

**even_5, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.552 [0.448, 0.631] | 0.333 [0.316, 0.351] | 0.468 | 1.404 | 0.479 [0.423, 0.531] |  |  |  |  |  |  |
| optimal + level | 0.557 [0.454, 0.634] | 0.333 [0.316, 0.351] | 0.468 | 1.404 | 0.479 [0.423, 0.531] |  |  |  |  |  |  |
| bend refit | 0.608 [0.517, 0.675] | 0.370 [0.358, 0.385] | 0.626 | 1.691 | 0.373 [0.328, 0.416] | 0.0510 [0.0403, 0.0653] | 0.0005 | 0.0236 | 0.0269 | 0.0302 | 0.00 |
| sheet refit | 0.631 [0.545, 0.695] | 0.753 [0.727, 0.778] | 0.887 | 1.178 | 0.131 [0.118, 0.146] | 0.0747 [0.0608, 0.0921] | 0.0008 | 0.0739 | 0.0000 | 0.0993 | 0.00 |
| ceiling | 0.637 [0.551, 0.700] | 0.655 [0.628, 0.684] | 0.872 | 1.330 | 0.117 [0.108, 0.128] | 0.0805 [0.0658, 0.0983] | 0.0009 | 0.0796 | 0.0000 | 0.1033 | 0.00 |

**even_6, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.612 [0.384, 0.736] | 0.334 [0.307, 0.371] | 0.376 | 1.126 | 0.443 [0.334, 0.559] |  |  |  |  |  |  |
| optimal + level | 0.617 [0.392, 0.739] | 0.334 [0.307, 0.371] | 0.376 | 1.126 | 0.443 [0.334, 0.559] |  |  |  |  |  |  |
| bend refit | 0.667 [0.471, 0.772] | 0.382 [0.353, 0.427] | 0.562 | 1.470 | 0.323 [0.236, 0.419] | 0.0497 [0.0324, 0.0794] | 0.0006 | 0.0241 | 0.0250 | 0.0302 | 0.00 |
| sheet refit | 0.677 [0.486, 0.778] | 0.709 [0.687, 0.733] | 0.836 | 1.180 | 0.125 [0.098, 0.157] | 0.0591 [0.0384, 0.0949] | 0.0007 | 0.0584 | -0.0000 | 0.0800 | 0.00 |
| ceiling | 0.683 [0.495, 0.783] | 0.633 [0.612, 0.653] | 0.821 | 1.298 | 0.109 [0.082, 0.137] | 0.0652 [0.0431, 0.1031] | 0.0007 | 0.0645 | -0.0000 | 0.0838 | 0.00 |

**even_7, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.453 [0.385, 0.511] | 0.280 [0.267, 0.297] | 0.431 | 1.538 | 0.512 [0.479, 0.537] |  |  |  |  |  |  |
| optimal + level | 0.459 [0.391, 0.516] | 0.280 [0.267, 0.297] | 0.431 | 1.538 | 0.512 [0.479, 0.537] |  |  |  |  |  |  |
| bend refit | 0.514 [0.449, 0.569] | 0.325 [0.312, 0.347] | 0.587 | 1.805 | 0.414 [0.383, 0.442] | 0.0554 [0.0484, 0.0628] | 0.0005 | 0.0273 | 0.0277 | 0.0349 | 0.00 |
| sheet refit | 0.574 [0.524, 0.616] | 0.766 [0.727, 0.797] | 0.898 | 1.173 | 0.114 [0.104, 0.124] | 0.1149 [0.0978, 0.1344] | 0.0015 | 0.1134 | -0.0000 | 0.1424 | 0.00 |
| ceiling | 0.579 [0.529, 0.622] | 0.679 [0.643, 0.708] | 0.888 | 1.309 | 0.103 [0.096, 0.111] | 0.1204 [0.1036, 0.1393] | 0.0015 | 0.1189 | 0.0000 | 0.1461 | 0.00 |

**flip_0, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.208 [0.122, 0.287] | 0.083 [0.057, 0.116] | 0.069 | 0.833 | 0.771 [0.712, 0.842] |  |  |  |  |  |  |
| optimal + level | 0.218 [0.136, 0.295] | 0.083 [0.057, 0.116] | 0.069 | 0.833 | 0.771 [0.712, 0.842] |  |  |  |  |  |  |
| bend refit | 0.262 [0.182, 0.336] | 0.192 [0.166, 0.225] | 0.316 | 1.642 | 0.591 [0.542, 0.652] | 0.0442 [0.0373, 0.0515] | 0.0006 | 0.0444 | -0.0008 | 0.0501 | 0.01 |
| sheet refit | 0.344 [0.268, 0.410] | 0.627 [0.598, 0.652] | 0.772 | 1.230 | 0.254 [0.228, 0.290] | 0.1258 [0.1074, 0.1417] | 0.0018 | 0.1240 | -0.0000 | 0.1435 | 0.00 |
| ceiling | 0.357 [0.284, 0.422] | 0.524 [0.506, 0.546] | 0.799 | 1.525 | 0.215 [0.193, 0.246] | 0.1396 [0.1204, 0.1565] | 0.0019 | 0.1377 | 0.0000 | 0.1543 | 0.00 |

**flip_1, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.273 [0.054, 0.427] | 0.095 [0.059, 0.137] | 0.060 | 0.633 | 0.723 [0.592, 0.892] |  |  |  |  |  |  |
| optimal + level | 0.280 [0.064, 0.431] | 0.095 [0.059, 0.137] | 0.060 | 0.633 | 0.723 [0.592, 0.892] |  |  |  |  |  |  |
| bend refit | 0.323 [0.121, 0.463] | 0.205 [0.167, 0.247] | 0.266 | 1.296 | 0.545 [0.443, 0.686] | 0.0433 [0.0302, 0.0589] | 0.0006 | 0.0402 | 0.0025 | 0.0461 | 0.00 |
| sheet refit | 0.381 [0.200, 0.503] | 0.631 [0.600, 0.663] | 0.752 | 1.192 | 0.258 [0.225, 0.316] | 0.1018 [0.0698, 0.1422] | 0.0013 | 0.1005 | -0.0000 | 0.1205 | 0.00 |
| ceiling | 0.394 [0.217, 0.515] | 0.517 [0.489, 0.546] | 0.739 | 1.431 | 0.220 [0.195, 0.264] | 0.1146 [0.0814, 0.1580] | 0.0016 | 0.1130 | -0.0000 | 0.1304 | 0.00 |

**flip_2, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.186 [0.025, 0.333] | 0.092 [0.065, 0.128] | 0.078 | 0.852 | 0.761 [0.647, 0.882] |  |  |  |  |  |  |
| optimal + level | 0.192 [0.032, 0.338] | 0.092 [0.065, 0.128] | 0.078 | 0.852 | 0.761 [0.647, 0.882] |  |  |  |  |  |  |
| bend refit | 0.242 [0.090, 0.381] | 0.195 [0.166, 0.232] | 0.311 | 1.592 | 0.573 [0.479, 0.672] | 0.0504 [0.0426, 0.0595] | 0.0007 | 0.0481 | 0.0016 | 0.0543 | 0.00 |
| sheet refit | 0.319 [0.176, 0.446] | 0.632 [0.603, 0.660] | 0.785 | 1.242 | 0.253 [0.209, 0.306] | 0.1276 [0.1037, 0.1527] | 0.0018 | 0.1258 | 0.0000 | 0.1470 | 0.00 |
| ceiling | 0.333 [0.192, 0.457] | 0.521 [0.499, 0.546] | 0.785 | 1.506 | 0.216 [0.179, 0.260] | 0.1411 [0.1147, 0.1688] | 0.0019 | 0.1392 | -0.0000 | 0.1578 | 0.00 |

**flip_3, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.215 [0.093, 0.321] | 0.101 [0.075, 0.135] | 0.090 | 0.890 | 0.755 [0.651, 0.853] |  |  |  |  |  |  |
| optimal + level | 0.220 [0.099, 0.325] | 0.101 [0.075, 0.135] | 0.090 | 0.890 | 0.755 [0.651, 0.853] |  |  |  |  |  |  |
| bend refit | 0.266 [0.150, 0.367] | 0.224 [0.196, 0.262] | 0.342 | 1.522 | 0.566 [0.483, 0.644] | 0.0458 [0.0398, 0.0532] | 0.0006 | 0.0485 | -0.0033 | 0.0537 | 0.00 |
| sheet refit | 0.346 [0.242, 0.435] | 0.668 [0.641, 0.693] | 0.794 | 1.189 | 0.251 [0.221, 0.286] | 0.1265 [0.1050, 0.1497] | 0.0017 | 0.1249 | -0.0000 | 0.1431 | 0.00 |
| ceiling | 0.358 [0.257, 0.445] | 0.561 [0.536, 0.586] | 0.812 | 1.447 | 0.216 [0.193, 0.246] | 0.1386 [0.1150, 0.1640] | 0.0018 | 0.1369 | -0.0000 | 0.1530 | 0.00 |

**flip_4, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.224 [0.099, 0.307] | 0.096 [0.076, 0.124] | 0.086 | 0.896 | 0.784 [0.702, 0.866] |  |  |  |  |  |  |
| optimal + level | 0.233 [0.110, 0.314] | 0.096 [0.076, 0.124] | 0.086 | 0.896 | 0.784 [0.702, 0.866] |  |  |  |  |  |  |
| bend refit | 0.278 [0.161, 0.358] | 0.206 [0.181, 0.241] | 0.320 | 1.557 | 0.595 [0.518, 0.668] | 0.0451 [0.0387, 0.0533] | 0.0008 | 0.0453 | -0.0009 | 0.0502 | 0.00 |
| sheet refit | 0.359 [0.241, 0.433] | 0.634 [0.610, 0.660] | 0.765 | 1.207 | 0.249 [0.219, 0.295] | 0.1264 [0.1091, 0.1433] | 0.0018 | 0.1246 | 0.0000 | 0.1417 | 0.00 |
| ceiling | 0.370 [0.255, 0.443] | 0.529 [0.506, 0.557] | 0.788 | 1.489 | 0.216 [0.192, 0.255] | 0.1375 [0.1182, 0.1559] | 0.0019 | 0.1357 | 0.0000 | 0.1507 | 0.00 |

**flip_5, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.227 [0.052, 0.377] | 0.091 [0.058, 0.131] | 0.064 | 0.702 | 0.764 [0.655, 0.882] |  |  |  |  |  |  |
| optimal + level | 0.234 [0.062, 0.382] | 0.091 [0.058, 0.131] | 0.064 | 0.702 | 0.764 [0.655, 0.882] |  |  |  |  |  |  |
| bend refit | 0.286 [0.122, 0.426] | 0.210 [0.180, 0.246] | 0.316 | 1.506 | 0.562 [0.481, 0.656] | 0.0522 [0.0425, 0.0625] | 0.0008 | 0.0479 | 0.0035 | 0.0540 | 0.00 |
| sheet refit | 0.346 [0.195, 0.469] | 0.610 [0.585, 0.635] | 0.747 | 1.224 | 0.274 [0.244, 0.317] | 0.1120 [0.0859, 0.1374] | 0.0017 | 0.1103 | -0.0000 | 0.1308 | 0.00 |
| ceiling | 0.360 [0.213, 0.482] | 0.502 [0.475, 0.528] | 0.748 | 1.492 | 0.230 [0.206, 0.266] | 0.1262 [0.0980, 0.1537] | 0.0019 | 0.1243 | 0.0000 | 0.1425 | 0.00 |

**flip_6, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.310 [-0.028, 0.518] | 0.125 [0.082, 0.187] | 0.078 | 0.621 | 0.695 [0.505, 0.909] |  |  |  |  |  |  |
| optimal + level | 0.317 [-0.017, 0.522] | 0.125 [0.082, 0.187] | 0.078 | 0.621 | 0.695 [0.505, 0.909] |  |  |  |  |  |  |
| bend refit | 0.363 [0.051, 0.554] | 0.237 [0.189, 0.307] | 0.267 | 1.128 | 0.508 [0.371, 0.675] | 0.0461 [0.0290, 0.0715] | 0.0008 | 0.0398 | 0.0055 | 0.0453 | 0.00 |
| sheet refit | 0.401 [0.119, 0.569] | 0.587 [0.558, 0.615] | 0.680 | 1.158 | 0.275 [0.237, 0.332] | 0.0839 [0.0448, 0.1397] | 0.0012 | 0.0827 | -0.0000 | 0.1020 | 0.00 |
| ceiling | 0.415 [0.140, 0.580] | 0.498 [0.474, 0.528] | 0.681 | 1.368 | 0.228 [0.199, 0.269] | 0.0985 [0.0560, 0.1593] | 0.0015 | 0.0970 | -0.0000 | 0.1135 | 0.00 |

**flip_7, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.148 [0.072, 0.212] | 0.073 [0.051, 0.105] | 0.056 | 0.764 | 0.801 [0.734, 0.871] |  |  |  |  |  |  |
| optimal + level | 0.153 [0.079, 0.216] | 0.073 [0.051, 0.105] | 0.056 | 0.764 | 0.801 [0.734, 0.871] |  |  |  |  |  |  |
| bend refit | 0.198 [0.124, 0.261] | 0.178 [0.154, 0.210] | 0.279 | 1.573 | 0.620 [0.564, 0.684] | 0.0448 [0.0407, 0.0494] | 0.0007 | 0.0474 | -0.0033 | 0.0534 | 0.01 |
| sheet refit | 0.290 [0.213, 0.352] | 0.631 [0.594, 0.671] | 0.781 | 1.238 | 0.268 [0.236, 0.310] | 0.1374 [0.1160, 0.1564] | 0.0019 | 0.1356 | 0.0000 | 0.1565 | 0.00 |
| ceiling | 0.304 [0.228, 0.364] | 0.520 [0.484, 0.558] | 0.785 | 1.508 | 0.230 [0.205, 0.266] | 0.1510 [0.1300, 0.1690] | 0.0019 | 0.1491 | -0.0000 | 0.1676 | 0.00 |

**linear_0, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.998 [0.998, 0.998] | 0.968 [0.965, 0.971] | 0.997 | 1.030 | -0.273 [-0.297, -0.251] |  |  |  |  |  |  |
| optimal + level | 0.998 [0.998, 0.998] | 0.968 [0.965, 0.971] | 0.997 | 1.030 | -0.273 [-0.297, -0.251] |  |  |  |  |  |  |
| bend refit | 0.998 [0.998, 0.998] | 0.980 [0.978, 0.981] | 0.998 | 1.019 | -0.272 [-0.296, -0.251] | 0.0002 [0.0002, 0.0003] | 0.0000 | 0.0001 | 0.0001 | -0.0001 | 0.00 |
| sheet refit | 0.998 [0.998, 0.998] | 0.978 [0.976, 0.981] | 0.998 | 1.020 | -0.268 [-0.292, -0.247] | 0.0001 [0.0000, 0.0001] | 0.0000 | 0.0001 | -0.0000 | -0.0003 | 0.01 |
| ceiling | 0.998 [0.998, 0.998] | 0.975 [0.973, 0.978] | 0.998 | 1.023 | -0.267 [-0.292, -0.247] | 0.0001 [0.0001, 0.0001] | 0.0000 | 0.0001 | 0.0000 | -0.0003 | 0.00 |

**linear_1, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.997 [0.997, 0.997] | 0.964 [0.963, 0.966] | 0.996 | 1.033 | -0.286 [-0.306, -0.267] |  |  |  |  |  |  |
| optimal + level | 0.997 [0.997, 0.997] | 0.964 [0.963, 0.966] | 0.996 | 1.033 | -0.286 [-0.306, -0.267] |  |  |  |  |  |  |
| bend refit | 0.997 [0.997, 0.998] | 0.978 [0.977, 0.980] | 0.997 | 1.020 | -0.285 [-0.305, -0.266] | 0.0003 [0.0003, 0.0004] | 0.0000 | 0.0001 | 0.0002 | -0.0001 | 0.00 |
| sheet refit | 0.997 [0.997, 0.997] | 0.975 [0.974, 0.976] | 0.997 | 1.023 | -0.280 [-0.300, -0.262] | 0.0001 [0.0001, 0.0001] | 0.0000 | 0.0001 | -0.0000 | -0.0004 | 0.02 |
| ceiling | 0.997 [0.997, 0.997] | 0.973 [0.972, 0.974] | 0.997 | 1.025 | -0.280 [-0.300, -0.261] | 0.0001 [0.0001, 0.0002] | 0.0000 | 0.0001 | -0.0000 | -0.0005 | 0.00 |

**linear_2, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.998 [0.998, 0.998] | 0.968 [0.967, 0.971] | 0.997 | 1.029 | -0.288 [-0.327, -0.258] |  |  |  |  |  |  |
| optimal + level | 0.998 [0.998, 0.998] | 0.968 [0.967, 0.971] | 0.997 | 1.029 | -0.288 [-0.327, -0.258] |  |  |  |  |  |  |
| bend refit | 0.998 [0.998, 0.999] | 0.981 [0.979, 0.983] | 0.998 | 1.017 | -0.286 [-0.326, -0.257] | 0.0002 [0.0002, 0.0003] | 0.0000 | 0.0001 | 0.0001 | -0.0001 | 0.00 |
| sheet refit | 0.998 [0.998, 0.998] | 0.978 [0.976, 0.980] | 0.998 | 1.020 | -0.283 [-0.322, -0.254] | 0.0001 [0.0001, 0.0001] | 0.0000 | 0.0001 | 0.0000 | -0.0003 | 0.02 |
| ceiling | 0.998 [0.998, 0.998] | 0.975 [0.974, 0.977] | 0.998 | 1.023 | -0.282 [-0.321, -0.253] | 0.0001 [0.0001, 0.0001] | 0.0000 | 0.0001 | -0.0000 | -0.0003 | 0.01 |

**linear_3, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.998 [0.997, 0.998] | 0.965 [0.963, 0.968] | 0.997 | 1.032 | -0.335 [-0.369, -0.311] |  |  |  |  |  |  |
| optimal + level | 0.998 [0.997, 0.998] | 0.965 [0.963, 0.968] | 0.997 | 1.032 | -0.335 [-0.369, -0.311] |  |  |  |  |  |  |
| bend refit | 0.998 [0.998, 0.998] | 0.981 [0.979, 0.983] | 0.998 | 1.017 | -0.334 [-0.367, -0.310] | 0.0003 [0.0003, 0.0004] | 0.0000 | 0.0001 | 0.0002 | -0.0001 | 0.00 |
| sheet refit | 0.998 [0.998, 0.998] | 0.976 [0.975, 0.978] | 0.998 | 1.022 | -0.329 [-0.362, -0.305] | 0.0001 [0.0001, 0.0001] | 0.0000 | 0.0001 | -0.0000 | -0.0004 | 0.01 |
| ceiling | 0.998 [0.998, 0.998] | 0.973 [0.972, 0.975] | 0.998 | 1.025 | -0.328 [-0.361, -0.305] | 0.0001 [0.0001, 0.0001] | 0.0000 | 0.0001 | -0.0000 | -0.0004 | 0.00 |

**linear_4, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.997 [0.997, 0.997] | 0.962 [0.960, 0.964] | 0.996 | 1.036 | -0.290 [-0.324, -0.265] |  |  |  |  |  |  |
| optimal + level | 0.997 [0.997, 0.997] | 0.962 [0.960, 0.964] | 0.996 | 1.036 | -0.290 [-0.324, -0.265] |  |  |  |  |  |  |
| bend refit | 0.998 [0.997, 0.998] | 0.976 [0.974, 0.978] | 0.998 | 1.022 | -0.288 [-0.322, -0.265] | 0.0004 [0.0003, 0.0004] | 0.0000 | 0.0001 | 0.0002 | -0.0001 | 0.00 |
| sheet refit | 0.997 [0.997, 0.997] | 0.973 [0.970, 0.975] | 0.998 | 1.026 | -0.284 [-0.318, -0.260] | 0.0001 [0.0001, 0.0001] | 0.0000 | 0.0001 | -0.0000 | -0.0004 | 0.01 |
| ceiling | 0.997 [0.997, 0.998] | 0.970 [0.967, 0.972] | 0.998 | 1.029 | -0.283 [-0.317, -0.259] | 0.0001 [0.0001, 0.0001] | 0.0000 | 0.0001 | 0.0000 | -0.0005 | 0.01 |

**linear_5, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.998 [0.998, 0.998] | 0.969 [0.965, 0.973] | 0.997 | 1.028 | -0.302 [-0.332, -0.280] |  |  |  |  |  |  |
| optimal + level | 0.998 [0.998, 0.998] | 0.969 [0.965, 0.973] | 0.997 | 1.028 | -0.302 [-0.332, -0.280] |  |  |  |  |  |  |
| bend refit | 0.998 [0.998, 0.998] | 0.984 [0.982, 0.986] | 0.998 | 1.014 | -0.301 [-0.330, -0.279] | 0.0002 [0.0002, 0.0003] | 0.0000 | 0.0001 | 0.0001 | -0.0001 | 0.00 |
| sheet refit | 0.998 [0.998, 0.998] | 0.978 [0.976, 0.981] | 0.998 | 1.020 | -0.297 [-0.326, -0.275] | 0.0001 [0.0000, 0.0001] | 0.0000 | 0.0001 | 0.0000 | -0.0003 | 0.03 |
| ceiling | 0.998 [0.998, 0.998] | 0.976 [0.972, 0.979] | 0.998 | 1.023 | -0.296 [-0.326, -0.274] | 0.0001 [0.0001, 0.0001] | 0.0000 | 0.0001 | 0.0000 | -0.0003 | 0.01 |

**linear_6, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.997 [0.997, 0.997] | 0.966 [0.962, 0.970] | 0.996 | 1.031 | -0.303 [-0.323, -0.283] |  |  |  |  |  |  |
| optimal + level | 0.997 [0.997, 0.997] | 0.966 [0.962, 0.970] | 0.996 | 1.031 | -0.303 [-0.323, -0.283] |  |  |  |  |  |  |
| bend refit | 0.997 [0.997, 0.997] | 0.978 [0.976, 0.980] | 0.997 | 1.020 | -0.302 [-0.322, -0.282] | 0.0003 [0.0003, 0.0004] | 0.0000 | 0.0001 | 0.0002 | -0.0001 | 0.00 |
| sheet refit | 0.997 [0.997, 0.997] | 0.977 [0.973, 0.980] | 0.998 | 1.021 | -0.298 [-0.319, -0.278] | 0.0001 [0.0001, 0.0001] | 0.0000 | 0.0001 | 0.0000 | -0.0005 | 0.02 |
| ceiling | 0.997 [0.997, 0.997] | 0.974 [0.971, 0.977] | 0.998 | 1.024 | -0.297 [-0.318, -0.278] | 0.0001 [0.0001, 0.0002] | 0.0000 | 0.0001 | -0.0000 | -0.0005 | 0.01 |

**linear_7, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.998 [0.998, 0.998] | 0.971 [0.968, 0.974] | 0.997 | 1.026 | -0.293 [-0.319, -0.268] |  |  |  |  |  |  |
| optimal + level | 0.998 [0.998, 0.998] | 0.971 [0.968, 0.974] | 0.997 | 1.026 | -0.293 [-0.319, -0.268] |  |  |  |  |  |  |
| bend refit | 0.998 [0.998, 0.998] | 0.982 [0.980, 0.985] | 0.998 | 1.016 | -0.292 [-0.318, -0.267] | 0.0002 [0.0002, 0.0003] | 0.0000 | 0.0001 | 0.0002 | -0.0001 | 0.00 |
| sheet refit | 0.998 [0.998, 0.998] | 0.980 [0.977, 0.982] | 0.998 | 1.019 | -0.288 [-0.314, -0.263] | 0.0001 [0.0001, 0.0001] | 0.0000 | 0.0001 | -0.0000 | -0.0003 | 0.01 |
| ceiling | 0.998 [0.998, 0.998] | 0.977 [0.974, 0.980] | 0.998 | 1.021 | -0.287 [-0.313, -0.263] | 0.0001 [0.0001, 0.0001] | 0.0000 | 0.0001 | -0.0000 | -0.0003 | 0.00 |

**even_0_noisy, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.328 [0.267, 0.384] | 0.276 [0.260, 0.296] | 0.372 | 1.346 | 0.500 [0.468, 0.534] |  |  |  |  |  |  |
| optimal + level | 0.331 [0.270, 0.385] | 0.276 [0.260, 0.296] | 0.372 | 1.346 | 0.500 [0.468, 0.534] |  |  |  |  |  |  |
| bend refit | 0.349 [0.285, 0.403] | 0.307 [0.288, 0.330] | 0.469 | 1.530 | 0.440 [0.403, 0.479] | 0.0182 [0.0147, 0.0212] | 0.0002 | 0.0095 | 0.0084 | 0.0122 | 0.03 |
| sheet refit | 0.360 [0.294, 0.417] | 0.481 [0.438, 0.527] | 0.651 | 1.354 | 0.301 [0.260, 0.351] | 0.0293 [0.0217, 0.0361] | 0.0004 | 0.0289 | -0.0000 | 0.0405 | 0.06 |
| ceiling | 0.373 [0.309, 0.430] | 0.481 [0.454, 0.512] | 0.700 | 1.455 | 0.238 [0.209, 0.275] | 0.0426 [0.0355, 0.0491] | 0.0005 | 0.0421 | 0.0000 | 0.0532 | 0.01 |

**even_1_noisy, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.364 [0.214, 0.486] | 0.297 [0.283, 0.313] | 0.396 | 1.334 | 0.508 [0.447, 0.574] |  |  |  |  |  |  |
| optimal + level | 0.366 [0.217, 0.488] | 0.297 [0.283, 0.313] | 0.396 | 1.334 | 0.508 [0.447, 0.574] |  |  |  |  |  |  |
| bend refit | 0.393 [0.246, 0.511] | 0.330 [0.316, 0.346] | 0.517 | 1.568 | 0.424 [0.368, 0.487] | 0.0262 [0.0215, 0.0316] | 0.0003 | 0.0142 | 0.0117 | 0.0182 | 0.01 |
| sheet refit | 0.405 [0.256, 0.524] | 0.524 [0.494, 0.557] | 0.686 | 1.309 | 0.268 [0.233, 0.318] | 0.0386 [0.0309, 0.0476] | 0.0006 | 0.0380 | -0.0000 | 0.0519 | 0.03 |
| ceiling | 0.414 [0.267, 0.533] | 0.490 [0.468, 0.511] | 0.704 | 1.436 | 0.226 [0.194, 0.271] | 0.0480 [0.0401, 0.0574] | 0.0008 | 0.0472 | -0.0000 | 0.0610 | 0.01 |

**even_2_noisy, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.326 [0.215, 0.417] | 0.254 [0.237, 0.276] | 0.334 | 1.316 | 0.533 [0.468, 0.595] |  |  |  |  |  |  |
| optimal + level | 0.328 [0.218, 0.420] | 0.254 [0.237, 0.276] | 0.334 | 1.316 | 0.533 [0.468, 0.595] |  |  |  |  |  |  |
| bend refit | 0.358 [0.246, 0.450] | 0.288 [0.268, 0.313] | 0.450 | 1.564 | 0.451 [0.387, 0.519] | 0.0301 [0.0242, 0.0357] | 0.0003 | 0.0149 | 0.0149 | 0.0185 | 0.01 |
| sheet refit | 0.372 [0.257, 0.466] | 0.515 [0.470, 0.563] | 0.693 | 1.344 | 0.275 [0.224, 0.340] | 0.0435 [0.0340, 0.0514] | 0.0006 | 0.0429 | -0.0000 | 0.0581 | 0.04 |
| ceiling | 0.382 [0.270, 0.475] | 0.486 [0.456, 0.520] | 0.724 | 1.490 | 0.231 [0.190, 0.281] | 0.0540 [0.0466, 0.0607] | 0.0007 | 0.0533 | 0.0000 | 0.0680 | 0.01 |

**even_3_noisy, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.333 [0.257, 0.404] | 0.343 [0.319, 0.364] | 0.513 | 1.496 | 0.460 [0.411, 0.502] |  |  |  |  |  |  |
| optimal + level | 0.335 [0.260, 0.406] | 0.343 [0.319, 0.364] | 0.513 | 1.496 | 0.460 [0.411, 0.502] |  |  |  |  |  |  |
| bend refit | 0.361 [0.284, 0.432] | 0.374 [0.351, 0.399] | 0.612 | 1.639 | 0.392 [0.342, 0.430] | 0.0257 [0.0221, 0.0293] | 0.0003 | 0.0127 | 0.0128 | 0.0162 | 0.01 |
| sheet refit | 0.374 [0.296, 0.448] | 0.577 [0.549, 0.608] | 0.756 | 1.310 | 0.238 [0.209, 0.270] | 0.0394 [0.0318, 0.0456] | 0.0005 | 0.0389 | 0.0000 | 0.0524 | 0.02 |
| ceiling | 0.382 [0.303, 0.455] | 0.531 [0.504, 0.558] | 0.773 | 1.457 | 0.208 [0.182, 0.236] | 0.0468 [0.0391, 0.0533] | 0.0006 | 0.0463 | -0.0000 | 0.0595 | 0.01 |

**even_4_noisy, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.333 [0.219, 0.425] | 0.292 [0.278, 0.307] | 0.391 | 1.339 | 0.538 [0.488, 0.579] |  |  |  |  |  |  |
| optimal + level | 0.338 [0.223, 0.430] | 0.292 [0.278, 0.307] | 0.391 | 1.339 | 0.538 [0.488, 0.579] |  |  |  |  |  |  |
| bend refit | 0.367 [0.251, 0.463] | 0.328 [0.313, 0.345] | 0.517 | 1.578 | 0.451 [0.395, 0.501] | 0.0296 [0.0249, 0.0334] | 0.0004 | 0.0140 | 0.0151 | 0.0173 | 0.01 |
| sheet refit | 0.379 [0.267, 0.469] | 0.528 [0.502, 0.561] | 0.698 | 1.321 | 0.274 [0.243, 0.314] | 0.0414 [0.0312, 0.0546] | 0.0006 | 0.0408 | 0.0000 | 0.0528 | 0.03 |
| ceiling | 0.387 [0.274, 0.476] | 0.487 [0.468, 0.510] | 0.704 | 1.447 | 0.241 [0.211, 0.276] | 0.0488 [0.0383, 0.0627] | 0.0007 | 0.0481 | -0.0000 | 0.0595 | 0.01 |

**even_5_noisy, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.398 [0.285, 0.492] | 0.329 [0.309, 0.350] | 0.457 | 1.388 | 0.484 [0.427, 0.538] |  |  |  |  |  |  |
| optimal + level | 0.401 [0.290, 0.495] | 0.329 [0.309, 0.350] | 0.457 | 1.388 | 0.484 [0.427, 0.538] |  |  |  |  |  |  |
| bend refit | 0.425 [0.315, 0.517] | 0.351 [0.337, 0.368] | 0.562 | 1.600 | 0.408 [0.355, 0.459] | 0.0247 [0.0215, 0.0280] | 0.0002 | 0.0123 | 0.0121 | 0.0159 | 0.00 |
| sheet refit | 0.434 [0.321, 0.527] | 0.539 [0.513, 0.570] | 0.717 | 1.331 | 0.261 [0.223, 0.306] | 0.0336 [0.0267, 0.0394] | 0.0003 | 0.0332 | -0.0000 | 0.0464 | 0.04 |
| ceiling | 0.441 [0.329, 0.533] | 0.491 [0.469, 0.517] | 0.719 | 1.465 | 0.228 [0.197, 0.267] | 0.0405 [0.0330, 0.0469] | 0.0005 | 0.0400 | -0.0000 | 0.0532 | 0.02 |

**even_6_noisy, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.448 [0.226, 0.606] | 0.328 [0.301, 0.365] | 0.370 | 1.130 | 0.446 [0.336, 0.564] |  |  |  |  |  |  |
| optimal + level | 0.452 [0.230, 0.607] | 0.328 [0.301, 0.365] | 0.370 | 1.130 | 0.446 [0.336, 0.564] |  |  |  |  |  |  |
| bend refit | 0.475 [0.259, 0.626] | 0.358 [0.326, 0.405] | 0.487 | 1.359 | 0.359 [0.260, 0.469] | 0.0229 [0.0170, 0.0303] | 0.0003 | 0.0130 | 0.0096 | 0.0162 | 0.01 |
| sheet refit | 0.477 [0.259, 0.630] | 0.498 [0.463, 0.537] | 0.625 | 1.254 | 0.252 [0.186, 0.340] | 0.0256 [0.0171, 0.0372] | 0.0003 | 0.0253 | -0.0000 | 0.0360 | 0.06 |
| ceiling | 0.485 [0.269, 0.636] | 0.483 [0.457, 0.515] | 0.641 | 1.327 | 0.212 [0.154, 0.287] | 0.0332 [0.0242, 0.0457] | 0.0004 | 0.0329 | -0.0000 | 0.0435 | 0.01 |

**even_7_noisy, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.308 [0.242, 0.369] | 0.284 [0.271, 0.302] | 0.434 | 1.525 | 0.509 [0.476, 0.534] |  |  |  |  |  |  |
| optimal + level | 0.311 [0.245, 0.373] | 0.284 [0.271, 0.302] | 0.434 | 1.525 | 0.509 [0.476, 0.534] |  |  |  |  |  |  |
| bend refit | 0.336 [0.268, 0.398] | 0.312 [0.298, 0.335] | 0.534 | 1.711 | 0.439 [0.404, 0.468] | 0.0247 [0.0208, 0.0279] | 0.0002 | 0.0131 | 0.0114 | 0.0169 | 0.01 |
| sheet refit | 0.361 [0.289, 0.421] | 0.563 [0.520, 0.611] | 0.747 | 1.327 | 0.242 [0.213, 0.278] | 0.0497 [0.0376, 0.0623] | 0.0006 | 0.0491 | 0.0000 | 0.0645 | 0.02 |
| ceiling | 0.368 [0.297, 0.428] | 0.498 [0.463, 0.538] | 0.741 | 1.487 | 0.217 [0.192, 0.249] | 0.0566 [0.0448, 0.0688] | 0.0007 | 0.0558 | -0.0000 | 0.0706 | 0.01 |

**flip_0_noisy, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.135 [0.072, 0.200] | 0.083 [0.056, 0.117] | 0.069 | 0.823 | 0.768 [0.709, 0.840] |  |  |  |  |  |  |
| optimal + level | 0.142 [0.080, 0.205] | 0.083 [0.056, 0.117] | 0.069 | 0.823 | 0.768 [0.709, 0.840] |  |  |  |  |  |  |
| bend refit | 0.161 [0.098, 0.225] | 0.157 [0.123, 0.197] | 0.222 | 1.412 | 0.637 [0.579, 0.712] | 0.0195 [0.0153, 0.0234] | 0.0003 | 0.0212 | -0.0020 | 0.0243 | 0.05 |
| sheet refit | 0.199 [0.132, 0.264] | 0.441 [0.397, 0.486] | 0.589 | 1.335 | 0.397 [0.346, 0.474] | 0.0579 [0.0463, 0.0675] | 0.0008 | 0.0571 | -0.0000 | 0.0684 | 0.01 |
| ceiling | 0.214 [0.148, 0.277] | 0.381 [0.347, 0.417] | 0.630 | 1.655 | 0.328 [0.289, 0.386] | 0.0722 [0.0614, 0.0811] | 0.0009 | 0.0712 | -0.0000 | 0.0811 | 0.00 |

**flip_1_noisy, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.192 [0.029, 0.333] | 0.096 [0.060, 0.138] | 0.060 | 0.628 | 0.726 [0.595, 0.894] |  |  |  |  |  |  |
| optimal + level | 0.196 [0.035, 0.336] | 0.096 [0.060, 0.138] | 0.060 | 0.628 | 0.726 [0.595, 0.894] |  |  |  |  |  |  |
| bend refit | 0.218 [0.059, 0.356] | 0.170 [0.128, 0.214] | 0.184 | 1.084 | 0.595 [0.481, 0.752] | 0.0215 [0.0153, 0.0273] | 0.0003 | 0.0210 | 0.0002 | 0.0243 | 0.03 |
| sheet refit | 0.248 [0.090, 0.383] | 0.446 [0.405, 0.486] | 0.554 | 1.241 | 0.386 [0.317, 0.503] | 0.0515 [0.0344, 0.0686] | 0.0006 | 0.0508 | 0.0000 | 0.0631 | 0.01 |
| ceiling | 0.262 [0.107, 0.394] | 0.383 [0.352, 0.414] | 0.563 | 1.470 | 0.319 [0.267, 0.405] | 0.0653 [0.0473, 0.0831] | 0.0009 | 0.0644 | -0.0000 | 0.0756 | 0.00 |

**flip_2_noisy, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.129 [0.014, 0.249] | 0.089 [0.061, 0.126] | 0.072 | 0.814 | 0.764 [0.649, 0.885] |  |  |  |  |  |  |
| optimal + level | 0.133 [0.018, 0.252] | 0.089 [0.061, 0.126] | 0.072 | 0.814 | 0.764 [0.649, 0.885] |  |  |  |  |  |  |
| bend refit | 0.159 [0.045, 0.278] | 0.163 [0.130, 0.203] | 0.225 | 1.381 | 0.619 [0.518, 0.727] | 0.0266 [0.0216, 0.0307] | 0.0003 | 0.0260 | 0.0002 | 0.0295 | 0.03 |
| sheet refit | 0.199 [0.082, 0.316] | 0.452 [0.402, 0.495] | 0.600 | 1.327 | 0.374 [0.305, 0.472] | 0.0667 [0.0498, 0.0835] | 0.0009 | 0.0658 | 0.0000 | 0.0790 | 0.01 |
| ceiling | 0.214 [0.099, 0.328] | 0.381 [0.344, 0.415] | 0.614 | 1.611 | 0.311 [0.255, 0.389] | 0.0812 [0.0640, 0.0990] | 0.0011 | 0.0801 | 0.0000 | 0.0919 | 0.00 |

**flip_3_noisy, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.149 [0.059, 0.239] | 0.100 [0.072, 0.133] | 0.089 | 0.896 | 0.757 [0.652, 0.855] |  |  |  |  |  |  |
| optimal + level | 0.152 [0.061, 0.242] | 0.100 [0.072, 0.133] | 0.089 | 0.896 | 0.757 [0.652, 0.855] |  |  |  |  |  |  |
| bend refit | 0.175 [0.084, 0.267] | 0.187 [0.152, 0.227] | 0.261 | 1.397 | 0.614 [0.523, 0.703] | 0.0233 [0.0190, 0.0266] | 0.0003 | 0.0256 | -0.0026 | 0.0284 | 0.04 |
| sheet refit | 0.218 [0.126, 0.306] | 0.503 [0.466, 0.536] | 0.635 | 1.263 | 0.369 [0.317, 0.438] | 0.0662 [0.0529, 0.0772] | 0.0008 | 0.0654 | -0.0000 | 0.0770 | 0.01 |
| ceiling | 0.230 [0.139, 0.316] | 0.422 [0.389, 0.452] | 0.671 | 1.591 | 0.316 [0.270, 0.376] | 0.0782 [0.0640, 0.0901] | 0.0009 | 0.0772 | -0.0000 | 0.0876 | 0.00 |

**flip_4_noisy, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.154 [0.059, 0.228] | 0.097 [0.077, 0.124] | 0.089 | 0.910 | 0.784 [0.702, 0.865] |  |  |  |  |  |  |
| optimal + level | 0.160 [0.064, 0.233] | 0.097 [0.077, 0.124] | 0.089 | 0.910 | 0.784 [0.702, 0.865] |  |  |  |  |  |  |
| bend refit | 0.182 [0.086, 0.256] | 0.172 [0.144, 0.207] | 0.240 | 1.394 | 0.641 [0.560, 0.725] | 0.0229 [0.0190, 0.0269] | 0.0004 | 0.0239 | -0.0015 | 0.0265 | 0.06 |
| sheet refit | 0.227 [0.122, 0.307] | 0.474 [0.429, 0.515] | 0.611 | 1.290 | 0.372 [0.315, 0.465] | 0.0670 [0.0486, 0.0796] | 0.0010 | 0.0660 | 0.0000 | 0.0766 | 0.01 |
| ceiling | 0.238 [0.135, 0.317] | 0.397 [0.359, 0.434] | 0.642 | 1.615 | 0.317 [0.270, 0.397] | 0.0785 [0.0594, 0.0913] | 0.0011 | 0.0774 | -0.0000 | 0.0868 | 0.00 |

**flip_5_noisy, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.164 [0.029, 0.296] | 0.084 [0.051, 0.126] | 0.054 | 0.643 | 0.768 [0.656, 0.888] |  |  |  |  |  |  |
| optimal + level | 0.169 [0.035, 0.299] | 0.084 [0.051, 0.126] | 0.054 | 0.643 | 0.768 [0.656, 0.888] |  |  |  |  |  |  |
| bend refit | 0.198 [0.064, 0.327] | 0.172 [0.137, 0.214] | 0.223 | 1.297 | 0.609 [0.515, 0.719] | 0.0290 [0.0238, 0.0342] | 0.0005 | 0.0276 | 0.0008 | 0.0313 | 0.02 |
| sheet refit | 0.234 [0.103, 0.356] | 0.450 [0.410, 0.492] | 0.576 | 1.278 | 0.377 [0.322, 0.465] | 0.0648 [0.0478, 0.0783] | 0.0009 | 0.0638 | 0.0000 | 0.0771 | 0.01 |
| ceiling | 0.247 [0.118, 0.368] | 0.366 [0.322, 0.413] | 0.555 | 1.519 | 0.319 [0.272, 0.393] | 0.0778 [0.0604, 0.0919] | 0.0012 | 0.0766 | 0.0000 | 0.0887 | 0.00 |

**flip_6_noisy, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.233 [-0.020, 0.433] | 0.124 [0.080, 0.186] | 0.076 | 0.609 | 0.695 [0.506, 0.912] |  |  |  |  |  |  |
| optimal + level | 0.237 [-0.013, 0.435] | 0.124 [0.080, 0.186] | 0.076 | 0.609 | 0.695 [0.506, 0.912] |  |  |  |  |  |  |
| bend refit | 0.263 [0.017, 0.453] | 0.207 [0.154, 0.281] | 0.203 | 0.980 | 0.550 [0.399, 0.738] | 0.0252 [0.0167, 0.0351] | 0.0004 | 0.0233 | 0.0015 | 0.0266 | 0.03 |
| sheet refit | 0.284 [0.049, 0.463] | 0.442 [0.387, 0.494] | 0.498 | 1.126 | 0.378 [0.307, 0.487] | 0.0464 [0.0245, 0.0718] | 0.0007 | 0.0458 | 0.0000 | 0.0580 | 0.01 |
| ceiling | 0.298 [0.067, 0.475] | 0.396 [0.356, 0.439] | 0.524 | 1.323 | 0.308 [0.253, 0.391] | 0.0608 [0.0364, 0.0890] | 0.0009 | 0.0599 | 0.0000 | 0.0707 | 0.00 |

**flip_7_noisy, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.101 [0.044, 0.154] | 0.073 [0.051, 0.105] | 0.055 | 0.751 | 0.801 [0.734, 0.870] |  |  |  |  |  |  |
| optimal + level | 0.104 [0.047, 0.157] | 0.073 [0.051, 0.105] | 0.055 | 0.751 | 0.801 [0.734, 0.870] |  |  |  |  |  |  |
| bend refit | 0.127 [0.067, 0.181] | 0.146 [0.118, 0.182] | 0.197 | 1.347 | 0.662 [0.598, 0.737] | 0.0225 [0.0191, 0.0257] | 0.0004 | 0.0248 | -0.0027 | 0.0281 | 0.05 |
| sheet refit | 0.177 [0.110, 0.235] | 0.477 [0.430, 0.527] | 0.625 | 1.311 | 0.384 [0.334, 0.459] | 0.0724 [0.0557, 0.0862] | 0.0010 | 0.0714 | 0.0000 | 0.0845 | 0.01 |
| ceiling | 0.189 [0.123, 0.246] | 0.384 [0.342, 0.429] | 0.622 | 1.619 | 0.329 [0.287, 0.395] | 0.0848 [0.0682, 0.0987] | 0.0010 | 0.0838 | -0.0000 | 0.0956 | 0.00 |

**linear_0_noisy, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.674 [0.637, 0.710] | 0.986 [0.957, 1.019] | 0.996 | 1.009 | -0.269 [-0.292, -0.252] |  |  |  |  |  |  |
| optimal + level | 0.673 [0.636, 0.709] | 0.986 [0.957, 1.019] | 0.996 | 1.009 | -0.269 [-0.292, -0.252] |  |  |  |  |  |  |
| bend refit | 0.673 [0.636, 0.709] | 0.987 [0.958, 1.020] | 0.996 | 1.009 | -0.267 [-0.289, -0.250] | -0.0003 [-0.0004, -0.0003] | -0.0000 | -0.0001 | -0.0002 | -0.0001 | 0.77 |
| sheet refit | 0.673 [0.636, 0.709] | 0.987 [0.959, 1.019] | 0.996 | 1.009 | -0.262 [-0.284, -0.245] | -0.0003 [-0.0004, -0.0003] | -0.0000 | -0.0003 | 0.0000 | -0.0003 | 0.77 |
| ceiling | 0.673 [0.636, 0.709] | 0.987 [0.958, 1.020] | 0.996 | 1.009 | -0.262 [-0.283, -0.245] | -0.0003 [-0.0004, -0.0003] | -0.0000 | -0.0003 | -0.0000 | -0.0003 | 0.72 |

**linear_1_noisy, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.715 [0.687, 0.742] | 0.978 [0.926, 1.032] | 1.000 | 1.023 | -0.293 [-0.319, -0.270] |  |  |  |  |  |  |
| optimal + level | 0.714 [0.687, 0.742] | 0.978 [0.926, 1.032] | 1.000 | 1.023 | -0.293 [-0.319, -0.270] |  |  |  |  |  |  |
| bend refit | 0.714 [0.687, 0.742] | 0.979 [0.926, 1.033] | 1.000 | 1.021 | -0.291 [-0.317, -0.269] | -0.0003 [-0.0004, -0.0003] | -0.0000 | -0.0001 | -0.0002 | -0.0001 | 0.72 |
| sheet refit | 0.714 [0.687, 0.742] | 0.978 [0.925, 1.031] | 0.999 | 1.021 | -0.287 [-0.312, -0.264] | -0.0003 [-0.0004, -0.0003] | -0.0000 | -0.0003 | -0.0000 | -0.0004 | 0.76 |
| ceiling | 0.714 [0.687, 0.742] | 0.978 [0.926, 1.032] | 1.000 | 1.022 | -0.287 [-0.313, -0.265] | -0.0003 [-0.0003, -0.0003] | -0.0000 | -0.0003 | 0.0000 | -0.0003 | 0.72 |

**linear_2_noisy, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.678 [0.645, 0.705] | 0.985 [0.939, 1.031] | 1.008 | 1.023 | -0.295 [-0.336, -0.265] |  |  |  |  |  |  |
| optimal + level | 0.677 [0.645, 0.705] | 0.985 [0.939, 1.031] | 1.008 | 1.023 | -0.295 [-0.336, -0.265] |  |  |  |  |  |  |
| bend refit | 0.677 [0.644, 0.704] | 0.985 [0.940, 1.030] | 1.007 | 1.022 | -0.292 [-0.333, -0.262] | -0.0003 [-0.0004, -0.0003] | -0.0000 | -0.0001 | -0.0002 | -0.0001 | 0.77 |
| sheet refit | 0.677 [0.644, 0.704] | 0.984 [0.939, 1.031] | 1.007 | 1.023 | -0.286 [-0.325, -0.257] | -0.0003 [-0.0004, -0.0003] | -0.0000 | -0.0003 | 0.0000 | -0.0004 | 0.76 |
| ceiling | 0.677 [0.644, 0.704] | 0.985 [0.940, 1.031] | 1.008 | 1.023 | -0.286 [-0.325, -0.258] | -0.0003 [-0.0004, -0.0003] | -0.0000 | -0.0003 | -0.0000 | -0.0003 | 0.73 |

**linear_3_noisy, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.741 [0.713, 0.767] | 0.992 [0.963, 1.025] | 1.005 | 1.013 | -0.351 [-0.396, -0.318] |  |  |  |  |  |  |
| optimal + level | 0.740 [0.712, 0.766] | 0.992 [0.963, 1.025] | 1.005 | 1.013 | -0.351 [-0.396, -0.318] |  |  |  |  |  |  |
| bend refit | 0.740 [0.712, 0.766] | 0.993 [0.964, 1.026] | 1.005 | 1.012 | -0.349 [-0.394, -0.316] | -0.0003 [-0.0003, -0.0002] | -0.0000 | -0.0001 | -0.0002 | -0.0001 | 0.73 |
| sheet refit | 0.740 [0.712, 0.766] | 0.992 [0.964, 1.025] | 1.004 | 1.012 | -0.345 [-0.389, -0.312] | -0.0003 [-0.0003, -0.0002] | -0.0000 | -0.0003 | -0.0000 | -0.0003 | 0.77 |
| ceiling | 0.740 [0.712, 0.766] | 0.992 [0.964, 1.025] | 1.005 | 1.013 | -0.345 [-0.389, -0.312] | -0.0003 [-0.0003, -0.0002] | -0.0000 | -0.0003 | -0.0000 | -0.0003 | 0.75 |

**linear_4_noisy, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.760 [0.718, 0.798] | 0.962 [0.937, 0.986] | 1.007 | 1.047 | -0.290 [-0.321, -0.267] |  |  |  |  |  |  |
| optimal + level | 0.760 [0.718, 0.798] | 0.962 [0.937, 0.986] | 1.007 | 1.047 | -0.290 [-0.321, -0.267] |  |  |  |  |  |  |
| bend refit | 0.759 [0.717, 0.798] | 0.963 [0.939, 0.987] | 1.007 | 1.046 | -0.289 [-0.319, -0.266] | -0.0003 [-0.0003, -0.0002] | -0.0000 | -0.0001 | -0.0002 | -0.0001 | 0.74 |
| sheet refit | 0.759 [0.717, 0.798] | 0.964 [0.939, 0.987] | 1.007 | 1.045 | -0.286 [-0.315, -0.263] | -0.0002 [-0.0003, -0.0002] | -0.0000 | -0.0002 | -0.0000 | -0.0003 | 0.76 |
| ceiling | 0.759 [0.717, 0.798] | 0.962 [0.938, 0.987] | 1.007 | 1.046 | -0.285 [-0.315, -0.263] | -0.0003 [-0.0003, -0.0002] | -0.0000 | -0.0003 | -0.0000 | -0.0003 | 0.72 |

**linear_5_noisy, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.662 [0.620, 0.702] | 1.016 [0.966, 1.069] | 1.012 | 0.996 | -0.312 [-0.357, -0.274] |  |  |  |  |  |  |
| optimal + level | 0.662 [0.619, 0.701] | 1.016 [0.966, 1.069] | 1.012 | 0.996 | -0.312 [-0.357, -0.274] |  |  |  |  |  |  |
| bend refit | 0.662 [0.619, 0.701] | 1.017 [0.967, 1.070] | 1.011 | 0.994 | -0.309 [-0.353, -0.271] | -0.0003 [-0.0004, -0.0003] | -0.0000 | -0.0001 | -0.0002 | -0.0001 | 0.75 |
| sheet refit | 0.661 [0.619, 0.701] | 1.016 [0.966, 1.066] | 1.011 | 0.996 | -0.301 [-0.345, -0.264] | -0.0004 [-0.0004, -0.0003] | -0.0000 | -0.0004 | 0.0000 | -0.0004 | 0.78 |
| ceiling | 0.662 [0.619, 0.701] | 1.016 [0.966, 1.068] | 1.011 | 0.995 | -0.301 [-0.346, -0.265] | -0.0003 [-0.0004, -0.0003] | -0.0000 | -0.0003 | 0.0000 | -0.0004 | 0.74 |

**linear_6_noisy, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.799 [0.774, 0.822] | 0.962 [0.944, 0.979] | 0.994 | 1.034 | -0.302 [-0.325, -0.280] |  |  |  |  |  |  |
| optimal + level | 0.798 [0.773, 0.822] | 0.962 [0.944, 0.979] | 0.994 | 1.034 | -0.302 [-0.325, -0.280] |  |  |  |  |  |  |
| bend refit | 0.798 [0.773, 0.822] | 0.963 [0.945, 0.980] | 0.995 | 1.033 | -0.301 [-0.324, -0.279] | -0.0002 [-0.0002, -0.0002] | -0.0000 | -0.0001 | -0.0001 | -0.0001 | 0.73 |
| sheet refit | 0.798 [0.773, 0.822] | 0.963 [0.946, 0.980] | 0.995 | 1.033 | -0.298 [-0.321, -0.277] | -0.0002 [-0.0002, -0.0002] | -0.0000 | -0.0002 | -0.0000 | -0.0003 | 0.75 |
| ceiling | 0.798 [0.773, 0.822] | 0.963 [0.945, 0.980] | 0.995 | 1.033 | -0.298 [-0.321, -0.277] | -0.0002 [-0.0002, -0.0002] | -0.0000 | -0.0002 | -0.0000 | -0.0003 | 0.70 |

**linear_7_noisy, tuned penalty.**

| arm | local R² | capture, all patterns | alignment | size | unread share | gain over level | straight | curved | off-chart | predicted gain | no-correction share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| optimal | 0.645 [0.620, 0.671] | 0.970 [0.943, 1.001] | 0.989 | 1.020 | -0.288 [-0.320, -0.260] |  |  |  |  |  |  |
| optimal + level | 0.645 [0.619, 0.671] | 0.970 [0.943, 1.001] | 0.989 | 1.020 | -0.288 [-0.320, -0.260] |  |  |  |  |  |  |
| bend refit | 0.645 [0.619, 0.670] | 0.971 [0.944, 1.003] | 0.990 | 1.020 | -0.285 [-0.316, -0.257] | -0.0003 [-0.0004, -0.0003] | -0.0000 | -0.0001 | -0.0002 | -0.0001 | 0.77 |
| sheet refit | 0.645 [0.619, 0.670] | 0.968 [0.941, 1.000] | 0.986 | 1.019 | -0.278 [-0.309, -0.251] | -0.0004 [-0.0004, -0.0003] | -0.0000 | -0.0004 | 0.0000 | -0.0004 | 0.77 |
| ceiling | 0.645 [0.619, 0.670] | 0.970 [0.944, 1.002] | 0.990 | 1.020 | -0.278 [-0.309, -0.251] | -0.0004 [-0.0004, -0.0003] | -0.0000 | -0.0004 | 0.0000 | -0.0004 | 0.74 |

## The owner's test

Partial Spearman on ranks under the paper's controls; p by Freedman–Lane (10000 permutations); the twins' range is the null.

**mag_r**

| association | anchors | raw ρ | partial ρ | p | interval | twins' range |
|---|---|---|---|---|---|---|
| shape_gap:all | 502 | -0.239 | -0.144 | 0.0018 | [-0.266, -0.011] | -0.077 to 0.078 |
| length_error:all | 502 | -0.066 | -0.083 | 0.0611 | [-0.220, 0.083] | -0.114 to 0.025 |
| shape_gap:strong | 492 | -0.166 | -0.101 | 0.0249 | [-0.205, 0.027] | -0.115 to 0.057 |
| length_error:strong | 492 | -0.173 | -0.128 | 0.0039 | [-0.223, -0.003] | -0.110 to 0.055 |
| shape_gap:weak | 444 | -0.096 | -0.042 | 0.3772 | [-0.166, 0.077] | -0.071 to 0.027 |
| length_error:weak | 444 | -0.124 | -0.133 | 0.0050 | [-0.221, -0.011] | -0.137 to 0.063 |
| bend_curved_gain:alignment | 502 | -0.179 | -0.169 | 0.0003 | [-0.269, -0.049] | -0.151 to -0.029 |
| bend_gain:unread | 512 | -0.008 | 0.135 | 0.0020 | [0.029, 0.238] | -0.020 to 0.073 |
| sheet_gain:unread | 512 | 0.261 | 0.395 | 0.0001 | [0.260, 0.511] | -0.038 to 0.086 |
| quad_gain:unread | 512 | 0.326 | 0.456 | 0.0001 | [0.346, 0.564] | 0.023 to 0.213 |

**photo_z**

| association | anchors | raw ρ | partial ρ | p | interval | twins' range |
|---|---|---|---|---|---|---|
| shape_gap:all | 508 | 0.012 | -0.008 | 0.8589 | [-0.179, 0.110] | -0.039 to 0.059 |
| length_error:all | 508 | -0.196 | -0.216 | 0.0001 | [-0.352, 0.028] | -0.057 to 0.042 |
| shape_gap:strong | 503 | 0.089 | 0.070 | 0.1261 | [-0.035, 0.168] | -0.075 to 0.046 |
| length_error:strong | 503 | -0.216 | -0.196 | 0.0001 | [-0.280, -0.081] | -0.060 to 0.077 |
| shape_gap:weak | 452 | 0.067 | 0.057 | 0.2262 | [-0.127, 0.141] | -0.103 to 0.136 |
| length_error:weak | 452 | -0.165 | -0.201 | 0.0001 | [-0.295, -0.001] | -0.082 to 0.027 |
| bend_curved_gain:alignment | 508 | -0.104 | -0.078 | 0.0835 | [-0.201, 0.043] | -0.169 to -0.018 |
| bend_gain:unread | 509 | 0.458 | 0.301 | 0.0001 | [0.136, 0.452] | -0.039 to 0.100 |
| sheet_gain:unread | 509 | 0.536 | 0.484 | 0.0001 | [0.359, 0.586] | -0.069 to 0.078 |
| quad_gain:unread | 509 | 0.651 | 0.604 | 0.0001 | [0.508, 0.690] | -0.066 to 0.146 |

**smooth_fraction**

| association | anchors | raw ρ | partial ρ | p | interval | twins' range |
|---|---|---|---|---|---|---|
| shape_gap:all | 508 | -0.191 | 0.011 | 0.8203 | [-0.082, 0.087] | -0.075 to 0.044 |
| length_error:all | 508 | -0.172 | -0.144 | 0.0031 | [-0.284, 0.005] | -0.141 to 0.047 |
| shape_gap:strong | 501 | -0.064 | 0.045 | 0.3272 | [-0.100, 0.108] | -0.070 to 0.043 |
| length_error:strong | 501 | -0.155 | -0.104 | 0.0205 | [-0.244, 0.025] | -0.128 to 0.060 |
| shape_gap:weak | 436 | -0.026 | -0.025 | 0.6210 | [-0.115, 0.062] | -0.166 to 0.127 |
| length_error:weak | 436 | -0.031 | 0.005 | 0.9087 | [-0.073, 0.155] | -0.086 to 0.049 |
| bend_curved_gain:alignment | 508 | -0.328 | -0.278 | 0.0001 | [-0.346, -0.186] | -0.173 to -0.006 |
| bend_gain:unread | 512 | 0.446 | 0.341 | 0.0001 | [0.197, 0.432] | 0.009 to 0.122 |
| sheet_gain:unread | 512 | 0.647 | 0.665 | 0.0001 | [0.570, 0.722] | -0.054 to 0.101 |
| quad_gain:unread | 512 | 0.685 | 0.707 | 0.0001 | [0.624, 0.754] | -0.034 to 0.161 |

**stellar_mass**

| association | anchors | raw ρ | partial ρ | p | interval | twins' range |
|---|---|---|---|---|---|---|
| shape_gap:all | 502 | -0.086 | -0.108 | 0.0162 | [-0.186, 0.013] | -0.113 to 0.070 |
| length_error:all | 502 | -0.148 | -0.090 | 0.0469 | [-0.240, 0.085] | -0.143 to 0.086 |
| shape_gap:strong | 497 | 0.047 | 0.048 | 0.2925 | [-0.025, 0.148] | -0.070 to 0.074 |
| length_error:strong | 497 | -0.162 | -0.090 | 0.0468 | [-0.203, 0.047] | -0.081 to 0.035 |
| shape_gap:weak | 438 | -0.110 | -0.083 | 0.0861 | [-0.161, 0.023] | -0.059 to 0.091 |
| length_error:weak | 438 | -0.043 | -0.011 | 0.8252 | [-0.113, 0.100] | -0.202 to 0.045 |
| bend_curved_gain:alignment | 502 | -0.175 | -0.198 | 0.0001 | [-0.287, -0.122] | -0.143 to -0.010 |
| bend_gain:unread | 509 | 0.331 | 0.287 | 0.0001 | [0.150, 0.445] | -0.051 to 0.142 |
| sheet_gain:unread | 509 | 0.512 | 0.516 | 0.0001 | [0.429, 0.595] | -0.026 to 0.114 |
| quad_gain:unread | 509 | 0.659 | 0.645 | 0.0001 | [0.536, 0.722] | -0.011 to 0.117 |

| id | statement | value | result |
|---|---|---|---|
| H1:mag_r | the shape gap over all patterns is negatively associated with the optimal probe's local R^2, established | -0.144, 0.0018, -0.266, -0.011, -0.077, 0.078 | held |
| H2:mag_r | the length error over all patterns is negatively associated with the optimal probe's local R^2, established | -0.083, 0.061, -0.220, 0.083, -0.114, 0.025 | failed |
| H3:mag_r | the bend refit's curved gain is negatively associated with the alignment, established | -0.169, 0.0003, -0.269, -0.049, -0.151, -0.029 | held |
| H4:mag_r | the ceiling's gain is positively associated with the optimal probe's unread curvature, established | 0.456, 0.0001, 0.346, 0.564, 0.023, 0.213 | held |
| H1:photo_z | the shape gap over all patterns is negatively associated with the optimal probe's local R^2, established | -0.00835, 0.859, -0.179, 0.110, -0.039, 0.059 | failed |
| H2:photo_z | the length error over all patterns is negatively associated with the optimal probe's local R^2, established | -0.216, 0.0001, -0.352, 0.028, -0.057, 0.042 | failed |
| H3:photo_z | the bend refit's curved gain is negatively associated with the alignment, established | -0.078, 0.083, -0.201, 0.043, -0.169, -0.018 | failed |
| H4:photo_z | the ceiling's gain is positively associated with the optimal probe's unread curvature, established | 0.604, 0.0001, 0.508, 0.690, -0.066, 0.146 | held |
| H1:smooth_fraction | the shape gap over all patterns is negatively associated with the optimal probe's local R^2, established | 0.011, 0.820, -0.082, 0.087, -0.075, 0.044 | failed |
| H2:smooth_fraction | the length error over all patterns is negatively associated with the optimal probe's local R^2, established | -0.144, 0.0031, -0.284, 0.00491, -0.141, 0.047 | failed |
| H3:smooth_fraction | the bend refit's curved gain is negatively associated with the alignment, established | -0.278, 0.0001, -0.346, -0.186, -0.173, -0.00624 | held |
| H4:smooth_fraction | the ceiling's gain is positively associated with the optimal probe's unread curvature, established | 0.707, 0.0001, 0.624, 0.754, -0.034, 0.161 | held |
| H1:stellar_mass | the shape gap over all patterns is negatively associated with the optimal probe's local R^2, established | -0.108, 0.016, -0.186, 0.013, -0.113, 0.070 | failed |
| H2:stellar_mass | the length error over all patterns is negatively associated with the optimal probe's local R^2, established | -0.090, 0.047, -0.240, 0.085, -0.143, 0.086 | failed |
| H3:stellar_mass | the bend refit's curved gain is negatively associated with the alignment, established | -0.198, 0.0001, -0.287, -0.122, -0.143, -0.010 | held |
| H4:stellar_mass | the ceiling's gain is positively associated with the optimal probe's unread curvature, established | 0.645, 0.0001, 0.536, 0.722, -0.011, 0.117 | held |
