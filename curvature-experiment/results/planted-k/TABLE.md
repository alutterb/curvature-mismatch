# Planted labels on the real embeddings (stage K): tables

Written by `make_table.py` from `records/`; see `README.md` for the reading and `PREREGISTRATION.md` for the design.

## vit_base: the run

| encoder | anchors | code commit | decoder | gate: median, 95th percentile | alpha* | noise target | threads | wall |
|---|---|---|---|---|---|---|---|---|
| `vit_base` (d = 16) | 512 (all) | `6d63562` | weights, sha256 `593274be…856c8163` | 4.6e-05, 0.00016 (limits 0.001, 0.01) | 0.316 | 0.4774 | 8 | 28.8 min |

## vit_base: pre-registered statements

| id | statement | value | result |
|---|---|---|---|
| K1-P1 | band gain of the 16 strongest at alpha = 0.01 is in [0.48, 0.58] | 0.529 | **held** |
| K1-P2 | band gain of the 36 weakest at alpha = 0.01 is in [0.33, 0.43] | 0.384 | **held** |
| K1-P3 | band gain of the 16 strongest at alpha = 0.316 is in [0.32, 0.42] | 0.351 | **held** |
| K1-P4 | band gain of the 36 weakest at alpha = 0.316 is in [0.13, 0.23] | 0.173 | **held** |
| K1-P5 | best-read tenth at alpha = 0.01 is above 0.6 | 0.719 | **held** |
| K1-P6 | worst-read tenth at alpha = 0.01 is below 0.05 | -0.00732 | **held** |
| F1 | the interval of the strength contrast (16 strongest minus 36 weakest) at alpha = 0.316 includes zero | +0.162, +0.189 | **not met** |
| K2-P1 | control: the global probe at alpha* captures more than 0.9 of a linear label's curved part | 0.966 | **held** |
| K2-P2 | for every kind the share at alpha = 100 is below 0.5 of the share at alpha* (even, flip, linear; value: the ratio) | +0.161, +0.135, +0.293 | **held** |
| K2-P3 | even labels, full patch: global alpha* over local is in [0.6, 0.85] | 0.805 | **held** |
| K2-P4 | clean labels, own side: global alpha* over local is lower for each flip label than for its even partner (flip minus even, per draw) | -0.507, -0.360, -0.381, -0.484, -0.436, -0.470, -0.351, -0.523 | **held** |
| K2-N2 | noisy labels, own side: global alpha* over local is lower for each flip label than for its even partner (flip minus even, per draw) | -0.743, -0.486, -0.535, -0.704, -0.639, -0.648, -0.454, -0.787 | **held** |
| K2-N1 | noise moves the global share at alpha* by at most 0.03 for every kind (even, flip, linear) | +0.001, +0.000, +0.002 | **held** |
| F2 | the interval of R(flip) minus R(even), own side, noise-free, includes zero or lies above it | -0.676, -0.302 | **not met** |
| K2-N3 | every noisy label selects a local penalty above 0.01, under both scorings (smallest selected) | 0.032 | **held** |

## vit_base: K1, which curvature a probe on one neighbourhood reads

512 anchors; 384 of them outside the pilot. Median over anchors, with the block-bootstrap interval; in round brackets the median on the anchors outside the pilot.

| penalty | 16 strongest | 36 weakest | strongest minus weakest | best-read tenth | worst-read tenth |
|---|---|---|---|---|---|
| 0.01 | 0.529 [0.514, 0.551] (0.526) | 0.384 [0.364, 0.423] (0.383) | 0.145 [0.123, 0.155] | 0.719 [0.704, 0.739] (0.718) | -0.007 [-0.019, 0.000] (-0.007) |
| 0.316 | 0.351 [0.325, 0.386] (0.348) | 0.173 [0.143, 0.220] (0.173) | 0.178 [0.162, 0.189] | 0.438 [0.396, 0.474] (0.435) | 0.014 [0.011, 0.017] (0.013) |

Gain by band of decoder strength (strongest first), median over anchors:

| patterns | sigma_k / sigma_1 | R2 of the flat readout | gain, alpha = 0.01 | gain, alpha = 0.316 |
|---|---|---|---|---|
| 1 | 1.000 | 0.386 | 0.467 | 0.320 |
| 2-4 | 0.655 | 0.405 | 0.510 | 0.345 |
| 5-8 | 0.493 | 0.431 | 0.541 | 0.369 |
| 9-16 | 0.375 | 0.449 | 0.541 | 0.352 |
| 17-32 | 0.261 | 0.470 | 0.525 | 0.318 |
| 33-64 | 0.158 | 0.474 | 0.489 | 0.265 |
| 65-100 | 0.086 | 0.496 | 0.439 | 0.214 |
| 101-136 | 0.040 | 0.520 | 0.384 | 0.173 |

Recorded without a prediction:

| penalty | 16 strongest, 36 weakest scored on folds 3 and 4 | anchors where strongest reads above weakest | energy in the 16 strongest patterns: best-read, worst-read tenth (chance 0.118) | height variance over s^4/2: best-read, worst-read tenth |
|---|---|---|---|---|
| 0.01 | 0.527, 0.383 | 0.986 | 0.306, 0.176 | 1.04, 0.17 |
| 0.316 | 0.350, 0.173 | 0.998 | 0.408, 0.159 | 0.80, 0.18 |

## vit_base: K2, one weight against a probe per neighbourhood

512 anchors, 501 scored on their own side (5 with the whole patch on one side; own-side neighbours, 5th / 50th / 95th percentile: 673 / 1608 / 2032). Captured share of the planted curved part, pooled over anchors: mean over the eight draws, with the block-bootstrap interval. alpha* = 0.316. R is the global probe's share at alpha* over the local probe's.

### noise-free, scored on full patch

| kind | global, alpha = 100 | global, alpha* = 0.316 | global, alpha = 0.001 | local, 0.01 | local, 0.316 | R at alpha* = 0.316, against local at 0.01 |
|---|---|---|---|---|---|---|
| even | 0.068 [0.064, 0.074] | 0.423 [0.400, 0.448] | 0.461 [0.435, 0.487] | 0.526 [0.464, 0.579] | 0.278 [0.195, 0.355] | 0.805 [0.762, 0.875] |
| flip | 0.027 [0.016, 0.037] | 0.204 [0.140, 0.264] | 0.228 [0.159, 0.293] | 0.513 [0.457, 0.560] | 0.263 [0.185, 0.338] | 0.398 [0.302, 0.475] |
| linear | 0.283 [0.273, 0.294] | 0.966 [0.964, 0.968] | 1.000 [1.000, 1.000] | 0.941 [0.933, 0.948] | 0.592 [0.560, 0.621] | 1.027 [1.018, 1.036] |

R(flip) minus R(even) at alpha* = 0.316: -0.407 [-0.557, -0.302].

### noise-free, scored on the anchor's own side

| kind | global, alpha = 100 | global, alpha* = 0.316 | global, alpha = 0.001 | local, 0.01 | local, 0.316 | R at alpha* = 0.316, against local at 0.01 |
|---|---|---|---|---|---|---|
| even | 0.068 [0.063, 0.074] | 0.427 [0.398, 0.454] | 0.465 [0.432, 0.495] | 0.519 [0.438, 0.584] | 0.278 [0.170, 0.369] | 0.824 [0.771, 0.917] |
| flip | 0.027 [0.012, 0.039] | 0.201 [0.103, 0.277] | 0.223 [0.116, 0.306] | 0.519 [0.438, 0.584] | 0.278 [0.170, 0.369] | 0.388 [0.235, 0.475] |
| linear | 0.279 [0.268, 0.291] | 0.965 [0.963, 0.967] | 1.000 [1.000, 1.000] | 0.919 [0.904, 0.932] | 0.540 [0.492, 0.585] | 1.050 [1.034, 1.068] |

R(flip) minus R(even) at alpha* = 0.316: -0.436 [-0.676, -0.302].

### with label noise at the real level, scored on full patch

| kind | global, alpha = 100 | global, alpha* = 0.316 | global, alpha = 0.001 | local, 0.01 | local, 0.316 | local, selected penalty | selected penalty per draw | R at alpha* = 0.316, against local at its selected penalty |
|---|---|---|---|---|---|---|---|---|
| even | 0.068 [0.064, 0.074] | 0.424 [0.401, 0.448] | 0.461 [0.435, 0.488] | 0.526 [0.465, 0.580] | 0.278 [0.196, 0.356] | 0.372 [0.293, 0.445] | 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1 | 1.139 [1.004, 1.384] |
| flip | 0.027 [0.016, 0.037] | 0.204 [0.140, 0.264] | 0.228 [0.158, 0.293] | 0.511 [0.455, 0.559] | 0.263 [0.184, 0.338] | 0.310 [0.233, 0.383] | 0.316, 0.316, 0.316, 0.1, 0.1, 0.1, 0.316, 0.1 | 0.658 [0.588, 0.701] |
| linear | 0.283 [0.273, 0.294] | 0.968 [0.966, 0.970] | 1.002 [1.002, 1.003] | 0.942 [0.935, 0.949] | 0.592 [0.561, 0.621] | 0.821 [0.803, 0.837] | 0.1, 0.0316, 0.1, 0.0316, 0.0316, 0.1, 0.0316, 0.1 | 1.179 [1.155, 1.207] |

R(flip) minus R(even) at alpha* = 0.316: -0.482 [-0.773, -0.317].

### with label noise at the real level, scored on the anchor's own side

| kind | global, alpha = 100 | global, alpha* = 0.316 | global, alpha = 0.001 | local, 0.01 | local, 0.316 | local, selected penalty | selected penalty per draw | R at alpha* = 0.316, against local at its selected penalty |
|---|---|---|---|---|---|---|---|---|
| even | 0.068 [0.063, 0.074] | 0.428 [0.398, 0.455] | 0.465 [0.433, 0.495] | 0.520 [0.439, 0.585] | 0.278 [0.170, 0.370] | 0.369 [0.264, 0.455] | 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1 | 1.160 [0.994, 1.519] |
| flip | 0.027 [0.012, 0.039] | 0.201 [0.102, 0.277] | 0.223 [0.115, 0.306] | 0.518 [0.438, 0.584] | 0.278 [0.169, 0.369] | 0.368 [0.263, 0.455] | 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1 | 0.547 [0.393, 0.617] |
| linear | 0.279 [0.268, 0.291] | 0.967 [0.965, 0.969] | 1.002 [1.002, 1.003] | 0.919 [0.905, 0.932] | 0.540 [0.492, 0.584] | 0.781 [0.751, 0.808] | 0.1, 0.0316, 0.1, 0.0316, 0.0316, 0.1, 0.0316, 0.1 | 1.239 [1.195, 1.288] |

R(flip) minus R(even) at alpha* = 0.316: -0.613 [-1.119, -0.387].

### per draw, scored on the anchor's own side

| labels | alpha* | draw | even: global alpha* | even: local | even: ratio | flip: global alpha* | flip: local | flip: ratio | flip ratio minus even ratio |
|---|---|---|---|---|---|---|---|---|---|
| clean | 0.316 | 0 | 0.408 | 0.488 | 0.837 | 0.161 | 0.488 | 0.329 | -0.507 |
| clean | 0.316 | 1 | 0.425 | 0.535 | 0.795 | 0.232 | 0.535 | 0.435 | -0.360 |
| clean | 0.316 | 2 | 0.406 | 0.505 | 0.804 | 0.213 | 0.505 | 0.423 | -0.381 |
| clean | 0.316 | 3 | 0.430 | 0.510 | 0.843 | 0.183 | 0.510 | 0.359 | -0.484 |
| clean | 0.316 | 4 | 0.385 | 0.500 | 0.770 | 0.167 | 0.500 | 0.334 | -0.436 |
| clean | 0.316 | 5 | 0.461 | 0.536 | 0.860 | 0.209 | 0.536 | 0.390 | -0.470 |
| clean | 0.316 | 6 | 0.514 | 0.600 | 0.858 | 0.304 | 0.600 | 0.506 | -0.351 |
| clean | 0.316 | 7 | 0.389 | 0.477 | 0.815 | 0.139 | 0.477 | 0.292 | -0.523 |
| noisy | 0.316 | 0 | 0.410 | 0.333 | 1.233 | 0.161 | 0.329 | 0.490 | -0.743 |
| noisy | 0.316 | 1 | 0.425 | 0.394 | 1.078 | 0.233 | 0.393 | 0.593 | -0.486 |
| noisy | 0.316 | 2 | 0.405 | 0.359 | 1.126 | 0.212 | 0.360 | 0.590 | -0.535 |
| noisy | 0.316 | 3 | 0.432 | 0.353 | 1.223 | 0.182 | 0.351 | 0.520 | -0.704 |
| noisy | 0.316 | 4 | 0.383 | 0.338 | 1.134 | 0.167 | 0.338 | 0.495 | -0.639 |
| noisy | 0.316 | 5 | 0.460 | 0.387 | 1.188 | 0.208 | 0.386 | 0.541 | -0.648 |
| noisy | 0.316 | 6 | 0.514 | 0.467 | 1.102 | 0.303 | 0.469 | 0.647 | -0.454 |
| noisy | 0.316 | 7 | 0.393 | 0.320 | 1.230 | 0.141 | 0.318 | 0.443 | -0.787 |

### noise

Target share of a patch's label variance left by the label's chart quadratic: 0.4774. Noise standard deviation per draw, in units of the label's standard deviation over all rows:

| kind | draw 0 | draw 1 | draw 2 | draw 3 | draw 4 | draw 5 | draw 6 | draw 7 |
|---|---|---|---|---|---|---|---|---|
| even | 0.455 | 0.342 | 0.392 | 0.388 | 0.416 | 0.331 | 0.292 | 0.415 |
| flip | 0.455 | 0.342 | 0.392 | 0.388 | 0.416 | 0.331 | 0.292 | 0.415 |
| linear | 0.434 | 0.453 | 0.422 | 0.433 | 0.336 | 0.400 | 0.298 | 0.476 |

### recorded without a prediction

Medians over anchors and draws, noise-free labels:

| scoring | kind | curved part's share of the patch variance | share the chart quadratic does not fit | local R2: flat readout | local R2: local probe at 0.01 | local R2: global probe at alpha = 100 | local R2: global probe at alpha* = 0.316 |
|---|---|---|---|---|---|---|---|
| full patch | even | 0.379 | 0.103 | 0.496 | 0.684 | 0.131 | 0.346 |
| full patch | flip | 0.322 | 0.415 | 0.234 | 0.311 | 0.045 | -0.017 |
| full patch | linear | 0.082 | 0.266 | 0.642 | 0.986 | 0.696 | 0.998 |
| the anchor's own side | even | 0.370 | 0.097 | 0.509 | 0.673 | 0.132 | 0.341 |
| the anchor's own side | flip | 0.370 | 0.097 | 0.509 | 0.673 | 0.052 | -0.032 |
| the anchor's own side | linear | 0.092 | 0.259 | 0.636 | 0.979 | 0.690 | 0.998 |
