# Does the probe fit better where it reads more of the label's curvature? Capture against local R² at both penalties, ViT-B

ViT-B, d = 16, seed-0 decoder, the 512 held-out anchors of stage R1, the four labels, at the paper's fixed penalty
α = 100 and at the tuned penalty α\* = 0.316. The forecast was committed before the run (`FORECAST.md`). Notebook
`curvature-experiment/notebooks/10.5_capture_r2_tuned_penalty_replication.ipynb` recomputes every number below from
the committed records and checks each one against this file.

## The answer

The owner asked (2026-11-13) whether the patches where the probe reads more of a label's curvature are the patches
where it fits the label better, and proposed why: where the label's curvature has the shape the probe can make, the
patch is "lucky"; elsewhere a shadow gap stays unread whatever the weight. A workstation investigation answered it at
α = 100 only. This run stores local R² at α\* as well, and for the twins.

- **Magnitude, yes, and more so at α\*, but not all of it is the curvature.** At α\* the rank-partial correlation of
  mag_r's capture with local R² is +0.286 [+0.087, +0.381], up from +0.163 at α = 100. Twins built from the label's
  linear fit show +0.143 against the label's R², so by the bars fixed beforehand it is only "suggestive". Against the
  twins' own R² (the new null) they show +0.044 and the label clears it by +0.242 [+0.052, +0.328]. The top quarter
  of patches by capture fits 9.0 points of local R² better than the bottom quarter, at equal radius, label variance,
  count and curvature energy. That is more than all the curvature the probe leaves unread at α\*, so capture marks
  patches where the label is easier in other ways too.
- **The other three labels: no relation beyond the nulls at α\*.** stellar_mass has an association (+0.129) that the
  twin draws also give; photo_z (+0.155) and smooth_fraction (+0.091) have intervals through zero.
- **The lucky-patch hypothesis at α\*.** For magnitude the patches where more of the label's curvature goes unread fit
  worse (−0.189 [−0.323, −0.029], beyond the nulls, worth 8.9 points of local R²), and stellar_mass is suggestive
  (−0.156). The shape gap alone carries magnitude's association (−0.144), but a linear function's own per-anchor shape
  gap goes with the label's R² at least as strongly (−0.203). So which patches are unlucky at α\* is, as at α = 100,
  something the patch does to any function, and the label-specific part is not separated by this run.

## Terms

- **Anchor, patch.** One of the 512 committed held-out ViT-B galaxies, and its 2,048 nearest neighbours in the 768-d
  embedding.
- **Cross-fit sums** (stage R1, `real_r1_fit.py`). At each anchor we split the patch five times into random halves A
  and B. On each half we fit the least-squares quadratic in the 16 chart coordinates to the label and to the probe's
  out-of-fold prediction, and write the two Hessians in the decoder's 136 bending patterns: h for the label, κ for the
  probe. The record keeps, per anchor, N = Σ (κ_A h_B + κ_B h_A)/2, HH = Σ h_A h_B and KK = Σ κ_A κ_B, summed over
  the 136 patterns and averaged over the splits. The two halves' fitting errors are independent, so none of the three
  is inflated by noise.
- **Capture** N/HH: the probe's curvature regressed on the label's. 1 means the probe reproduces it.
- **Shape gap** 1 − N²/(HH·KK): the share of the label's curvature energy of a shape the probe's curvature does not
  have, which no rescaling of the probe reaches. **Length error** (N − KK)²/(HH·KK): what rescaling would remove.
  **Unread share** (HH − 2N + KK)/HH = shape gap + length error, the cross-fit |H − K|²/|H|².
- **Local R².** The R² of the out-of-fold probe on the anchor's 2,048 neighbours, about their own mean
  (`local_r2_panel`), at the penalty being read. At α = 100 it is the reliability arrays' `full_r2`.
- **Linear part, twins.** Target 1 is the label's tuned ridge fit, linear in the embedding. Targets 2 to 9 are that fit
  plus Gaussian noise at the level where the twin's global out-of-fold R² at α\* equals the label's (eight draws). Their
  curvature in the chart is only the surface's bending. "Twins pooled" sums N, HH and KK over the eight draws.
- **Rank-partial Spearman.** We rank x, local R² and each control, regress the ranks of x and of R² on the control
  ranks, and correlate the residuals (`curvyprobes.stats.partial_spearman`). Controls: the log distance to the 16th,
  64th, 256th, 1,024th and 2,048th neighbour, local label variance and count, and for capture the series' own HH. At
  a fixed HH, ranking N ranks the capture without dividing by an HH that can be near zero.
- **Interval**: 2.5 to 97.5 percentiles over 1,000 resamples of the 32 anchor blocks, the same resamples for every
  statistic, so differences have paired intervals. **p**: Freedman–Lane, 2,000 permutations.
- **The bars** (fixed in the forecast, as in the investigation): (1) the label's interval excludes zero; (2) its value
  lies outside the range of the eight twin draws and the linear part; (3) the paired label − twins interval excludes
  zero. (1) alone is "an association", (1) and (2) "suggestive", all three "a relation beyond the nulls". The
  three-digit code in the tables gives the bars in order.

## What was run

We reran the stage R1 command on the pod, unchanged except that `run_label` now also stores each target's local R²
at both penalties (`<label>_local_r2`, shape (2, 10, 512): penalty, then label, linear part, eight twins) and its
local variance. The rerun is the committed experiment: its 25 marks equal the committed ones, its 30 committed arrays
are bit-identical (largest difference 0), and its stored local R² of the label at α = 100 equals `full_r2` to 3e-8.
So every α = 100 number below is the investigation's, recomputed from the new record.

## Local R² at the two penalties

| label | label, α = 100 | label, α\* | linear part, α\* | twins, α = 100 | twins, α\* | rank correlation of the label's local R² across penalties |
|---|---|---|---|---|---|---|
| mag_r | 0.455 | 0.691 | 0.996 | 0.343 | 0.481 | +0.920 |
| photo_z | 0.376 | 0.595 | 0.998 | 0.371 | 0.546 | +0.730 |
| smooth_fraction | 0.270 | 0.462 | 0.997 | 0.237 | 0.366 | +0.940 |
| stellar_mass | 0.381 | 0.586 | 0.998 | 0.323 | 0.482 | +0.693 |

Medians over anchors; for the twins, the median of the eight draws' medians. The tuned penalty raises the label's
median local R² by 0.19 to 0.24. A twin has the label's global R² but a lower local one: its noise is spread evenly,
while the label's error is not. The ranking of patches by fit changes most for photo_z and stellar_mass (+0.73 and
+0.69 across penalties).

## Result 1: capture against local R²

**What we measured.** For each label we ranked the 512 patches by the cross-fit numerator N (at fixed HH, the
capture) and by local R² at the same penalty, and asked whether the rankings agree once the patch's radius at five
scales, label variance, count and curvature energy are held fixed. The same for the linear part, each twin draw and
the pooled twins, against the label's R².

α = 100 (the investigation's numbers, recomputed):

| label | partial [interval] (p) | eight twin draws | linear part | twins pooled | label − twins [interval] | bars |
|---|---|---|---|---|---|---|
| mag_r | +0.163 [+0.055, +0.250] (0.0005) | −0.021 to +0.111 | −0.145 | −0.030 | +0.193 [+0.103, +0.259] | 111: a relation beyond the nulls |
| photo_z | +0.155 [−0.013, +0.267] (0.0005) | −0.077 to +0.039 | −0.103 | −0.030 | +0.185 [+0.049, +0.258] | 011: outside the nulls, but its own interval includes zero |
| smooth_fraction | −0.093 [−0.194, +0.119] (0.0835) | −0.074 to +0.081 | −0.130 | −0.048 | −0.045 [−0.125, +0.104] | 000: none |
| stellar_mass | +0.113 [−0.066, +0.251] (0.0080) | +0.026 to +0.151 | −0.035 | +0.021 | +0.092 [−0.003, +0.152] | 000: none |

α\*:

| label | partial [interval] (p) | eight twin draws | linear part | twins pooled | label − twins [interval] | bars |
|---|---|---|---|---|---|---|
| mag_r | +0.286 [+0.087, +0.381] (0.0005) | +0.139 to +0.265 | −0.137 | +0.143 | +0.143 [−0.021, +0.218] | 110: suggestive |
| photo_z | +0.155 [−0.004, +0.243] (0.0010) | −0.088 to +0.030 | +0.113 | +0.016 | +0.138 [−0.069, +0.251] | 010: none |
| smooth_fraction | +0.091 [−0.080, +0.225] (0.0470) | +0.069 to +0.203 | −0.139 | +0.087 | +0.004 [−0.093, +0.125] | 000: none |
| stellar_mass | +0.129 [+0.008, +0.217] (0.0045) | +0.116 to +0.208 | −0.052 | +0.101 | +0.029 [−0.095, +0.132] | 100: an association |

**Reading.** At α\* magnitude's relation grows to +0.286, and it lies above every twin draw. But the twins, which carry
no curvature of their own, now show a positive relation with the label's R² too (+0.139 to +0.265 per draw, +0.143
pooled), so the paired difference +0.143 has an interval reaching −0.021. By the bars fixed beforehand it is
suggestive, not established. stellar_mass's +0.129 is inside its twin draws. photo_z keeps its α = 100 size
(+0.155) but its interval still reaches zero, and smooth_fraction shows nothing at either penalty.

Why would a twin's capture track the label's local R²? The controls hold the label's local variance fixed, not the
linear part's. Where the label's linear part varies more within the patch, the label fits better there and the
twin's curvature is better measured against its noise. That is likely the shared factor; this run does not test it.
The next result removes it by construction.

## Result 2: the twins against their own R²

**What we measured.** Each twin draw's own N, given its own HH, against its own local R² at the same penalty, with
its own local variance among the controls; the same for the linear part. A twin has the label's global R² and no
curvature of its own, so this is what "capture goes with local R²" looks like when capture can only be the probe
reading the surface's bending. The mean over the eight draws has a paired interval, and so does the label's partial
minus that mean.

| label | penalty | eight twin draws, each on its own R² | their mean [interval] | linear part on its own R² [interval] (p) | label − twin mean [interval] |
|---|---|---|---|---|---|
| mag_r | α = 100 | −0.049 to +0.060 | −0.008 [−0.087, +0.061] | −0.040 [−0.146, +0.053] (0.4333) | +0.171 [+0.061, +0.267] |
| mag_r | α\* | −0.062 to +0.118 | +0.044 [+0.004, +0.086] | +0.006 [−0.133, +0.098] (0.9190) | +0.242 [+0.052, +0.328] |
| photo_z | α = 100 | +0.012 to +0.099 | +0.065 [−0.053, +0.169] | +0.128 [−0.001, +0.223] (0.0040) | +0.091 [−0.053, +0.193] |
| photo_z | α\* | −0.097 to +0.098 | +0.010 [−0.036, +0.047] | +0.018 [−0.076, +0.207] (0.8341) | +0.144 [−0.009, +0.231] |
| smooth_fraction | α = 100 | −0.064 to +0.037 | −0.014 [−0.102, +0.080] | −0.005 [−0.179, +0.106] (0.9185) | −0.079 [−0.162, +0.087] |
| smooth_fraction | α\* | −0.023 to +0.125 | +0.054 [+0.012, +0.092] | +0.197 [+0.018, +0.275] (0.0005) | +0.036 [−0.153, +0.179] |
| stellar_mass | α = 100 | −0.052 to +0.071 | +0.020 [−0.060, +0.102] | −0.090 [−0.225, +0.026] (0.1669) | +0.093 [−0.059, +0.189] |
| stellar_mass | α\* | −0.167 to +0.159 | +0.071 [+0.024, +0.118] | +0.003 [−0.086, +0.155] (0.9700) | +0.058 [−0.102, +0.170] |

**Reading.** Against their own R², the twins show little: means of −0.014 to +0.071, small but with intervals above
zero at α\* for three labels. So a target with no curvature of its own, at the label's global R², shows a weak
positive relation at the tuned penalty, a few hundredths. Magnitude's relation exceeds it at both penalties (+0.171 at
α = 100, +0.242 at α\*, both intervals clear of zero). For the other three labels the label is not distinguishable
from its twins. The linear part on its own R² is near zero except photo_z at α = 100 (+0.128) and smooth_fraction at
α\* (+0.197); at α\* its local R² is 0.996 or more, so there it ranks very small differences.

So the two nulls disagree for magnitude at α\*: its twins' capture goes with the label's R² (Result 1) but not much
with their own (Result 2). The second is the null the question asks for, a target's capture against that target's
fit. Under it, magnitude's relation clears the null at both penalties. Under the bar fixed beforehand it is suggestive at α\*.
We report both.

## Result 3: the lucky-patch hypothesis

**What we measured.** Per anchor, the unread share of the label's curvature energy split into the shape gap and the
length error, each against the label's local R² at the same penalty, under the five radii, label variance and count
(anchors with HH ≤ 0 or KK ≤ 0 left out: 502 to 508 enter). The hypothesis predicts negative partials: more of the
label's curvature of a shape the probe does not make, worse fit. The same nulls and bars as Result 1.

Unread share, α\*:

| label | partial [interval] (p) | eight twin draws | linear part | twins pooled | label − twins [interval] | bars |
|---|---|---|---|---|---|---|
| mag_r | −0.189 [−0.323, −0.029] (0.0010) | −0.119 to +0.095 | −0.133 | +0.020 | −0.208 [−0.341, −0.006] | 111: a relation beyond the nulls |
| photo_z | −0.139 [−0.234, +0.003] (0.0015) | −0.116 to +0.074 | −0.152 | −0.055 | −0.084 [−0.258, +0.148] | 000: none |
| smooth_fraction | −0.051 [−0.144, +0.019] (0.2759) | −0.076 to +0.070 | −0.077 | +0.092 | −0.143 [−0.264, −0.015] | 001: none |
| stellar_mass | −0.156 [−0.228, −0.013] (0.0015) | −0.074 to +0.081 | −0.087 | −0.026 | −0.130 [−0.262, +0.074] | 110: suggestive |

Shape gap, α\*:

| label | partial [interval] (p) | eight twin draws | linear part | twins pooled | label − twins [interval] | bars |
|---|---|---|---|---|---|---|
| mag_r | −0.144 [−0.275, −0.003] (0.0040) | −0.110 to +0.107 | −0.203 | +0.030 | −0.173 [−0.317, +0.022] | 100: an association |
| photo_z | −0.008 [−0.177, +0.110] (0.8581) | −0.107 to +0.080 | −0.140 | −0.050 | +0.041 [−0.161, +0.216] | 000: none |
| smooth_fraction | +0.011 [−0.076, +0.083] (0.8141) | −0.069 to +0.100 | −0.149 | +0.102 | −0.092 [−0.199, +0.029] | 000: none |
| stellar_mass | −0.108 [−0.184, +0.021] (0.0190) | −0.067 to +0.095 | −0.149 | −0.019 | −0.089 [−0.208, +0.090] | 000: none |

Shape gap given the length error, α\*:

| label | partial [interval] (p) | eight twin draws | linear part | twins pooled | label − twins [interval] | bars |
|---|---|---|---|---|---|---|
| mag_r | −0.155 [−0.280, −0.011] (0.0015) | −0.127 to +0.088 | −0.206 | +0.021 | −0.176 [−0.317, +0.019] | 100: an association |
| photo_z | −0.106 [−0.224, +0.020] (0.0135) | −0.109 to +0.075 | −0.122 | −0.065 | −0.041 [−0.228, +0.158] | 000: none |
| smooth_fraction | −0.018 [−0.097, +0.058] (0.7171) | −0.079 to +0.082 | −0.168 | +0.081 | −0.099 [−0.215, +0.024] | 000: none |
| stellar_mass | −0.117 [−0.187, +0.008] (0.0110) | −0.067 to +0.093 | −0.153 | −0.023 | −0.095 [−0.213, +0.088] | 000: none |

Length error, α\*:

| label | partial [interval] (p) | eight twin draws | linear part | twins pooled | label − twins [interval] | bars |
|---|---|---|---|---|---|---|
| mag_r | −0.083 [−0.209, +0.072] (0.0605) | −0.114 to −0.030 | +0.123 | −0.081 | −0.002 [−0.140, +0.144] | 000: none |
| photo_z | −0.216 [−0.355, +0.032] (0.0005) | −0.126 to +0.050 | −0.108 | −0.100 | −0.116 [−0.271, +0.099] | 010: none |
| smooth_fraction | −0.144 [−0.281, +0.011] (0.0020) | −0.163 to −0.026 | +0.159 | −0.142 | −0.002 [−0.158, +0.132] | 000: none |
| stellar_mass | −0.090 [−0.242, +0.088] (0.0435) | −0.109 to +0.008 | +0.063 | −0.115 | +0.026 [−0.130, +0.148] | 000: none |

For comparison, at α = 100 (the investigation): unread share −0.208, −0.216, +0.057, −0.146 and shape gap
−0.247, −0.161, +0.095, −0.143 (mag_r, photo_z, smooth_fraction, stellar_mass), with the linear part's shape gap at
−0.217 for mag_r.

Per anchor at α\*, the label's median shape gap is 0.208 to 0.240 of its curvature energy and its median length
error 0.023 to 0.048. Across anchors, the label's shape gap follows its linear part's far less than at α = 100: rank
correlation +0.28, +0.19, +0.28, +0.16 at α\*, against +0.72, +0.71, +0.54, +0.56 at α = 100.

**Reading.** The penalty no longer makes the shadow gap: at α\* the shape gap is almost all of the unread curvature
(median 0.21 to 0.24 against a length error of 0.02 to 0.05), and it is mostly the label's own, since it barely follows
the linear part's. For magnitude, patches with more unread curvature fit worse (−0.189, all three bars), and the shape
gap carries that, at equal length error too (−0.155). That is the owner's picture.

But it does not pass as the label's own. A linear function has almost no shape gap at α\*, yet its small per-anchor
shape gap goes with the label's R² at −0.14 to −0.20 for all four labels, at least as strongly as the label's own.
The twins, whose noise swamps that small gap, show nothing. So patches where the α\* probe misses even a linear
function's curvature shape are patches where the label fits worse, and the label's own shape gap adds nothing
measurable on top (label − linear part is +0.059 for mag_r). What a patch does to the probe, more than what the
label's curvature looks like there, still seems to set which patches are lucky. The length error goes with nothing
beyond the nulls at α\*.

## What it is worth in points of local R²

Top-minus-bottom quartile of local R² at equal controls: we rank x, free its rank and local R² (in R² units) of the
control ranks, cut quartiles on x's residual and compare the median R² residual of the top and bottom quarter.

| label | capture, α = 100 [interval] | capture, α\* [interval] | twins pooled, α = 100 / α\* | linear part, α = 100 / α\* | unread share, α = 100 / α\* | twins' unread share, α = 100 / α\* |
|---|---|---|---|---|---|---|
| mag_r | +0.056 [+0.004, +0.096] | +0.090 [+0.023, +0.143] | +0.002 / +0.017 | −0.016 / −0.058 | −0.084 / −0.089 | −0.003 / +0.014 |
| photo_z | +0.006 [−0.021, +0.062] | +0.025 [−0.006, +0.067] | +0.009 / +0.005 | −0.032 / +0.030 | −0.045 / −0.034 | −0.014 / −0.012 |
| smooth_fraction | +0.007 [−0.036, +0.062] | +0.012 [−0.012, +0.050] | +0.002 / +0.018 | −0.005 / −0.020 | −0.021 / −0.038 | +0.012 / +0.011 |
| stellar_mass | +0.015 [−0.015, +0.057] | +0.007 [−0.012, +0.049] | +0.009 / +0.016 | +0.008 / −0.004 | −0.033 / −0.028 | −0.014 / −0.013 |

**Reading.** For magnitude the top quarter of patches by capture fits 9.0 points of local R² better than the bottom
quarter at α\*, and the quarter with the least unread curvature 8.9 points better than the quarter with the most;
twins give under 2 points. At α\* the probe leaves 1 to 3% of a patch's label variance unread as curvature (the
cp-results-sanity estimate the investigation used). A 9-point gap cannot come from that curvature alone, even if
the probe read all of it in the top quarter and none in the bottom. So capture at α\* marks patches where magnitude is
easier to fit for reasons beyond the curvature the probe reads there. For the other labels the gaps at α\* are under 4 points,
with intervals through zero.

## What this means for the owner's hypothesis at α\*

The tuned penalty removes the penalty's own shadow gap, so the test is cleaner than at α = 100. For magnitude the
lucky patches exist: where the probe reads more of the label's curvature, and where less of it goes unread, it fits
better, by about 9 points of local R². That much holds against twins measured on their own fit. Two things stop it
being the hypothesis as stated. The size is several times what the unread curvature could cost. And the label's own
shape gap does not go with R² beyond what a linear function's shape gap does on the same patches. So at α\* a
"lucky" patch is one where the geometry lets the probe reproduce even a linear function's curvature well, and where
magnitude happens to be easier in other ways. We cannot yet say it is lucky because the label's curvature has the
probe's shape. For photo_z, smooth_fraction and stellar_mass no part of it clears the nulls at α\*.

Does it need the label's curvature at all? Probably partly, since for magnitude the capture's relation clears the
twin-on-twin null by +0.242. But this run cannot separate the label's curvature from other properties of a patch
that travel with it.

## The forecast against the outcome

Written in `FORECAST.md` before the run.

- α = 100 reproduced to three decimals, as forecast.
- Local R² rose by 0.19 to 0.24, against a forecast of 0.10 to 0.20: just above for three labels.
- (1) Capture: mag_r +0.286 against a forecast of +0.05 to +0.20, larger than expected. photo_z +0.155 failed, just
  outside 0 to +0.15; smooth_fraction +0.091 (±0.10) and stellar_mass +0.129 (−0.05 to +0.15) held. The forecast
  "twins and linear part within ±0.10" failed: twins pooled +0.143 and +0.101 for mag_r and stellar_mass, and the
  linear part −0.137, +0.113, −0.139. "Worth under 3 points" failed for mag_r (9.0).
- (2) Shape gap: mag_r −0.144 (forecast −0.05 to −0.20, weaker than −0.247) and smooth_fraction +0.011 held;
  stellar_mass −0.108 held; photo_z −0.008 against −0.05 to −0.20 failed. Unread share: mag_r −0.189, photo_z −0.139
  and smooth_fraction −0.051 held; stellar_mass −0.156 just outside 0 to −0.15. Length error within ±0.10 held for
  mag_r and stellar_mass and failed for photo_z (−0.216) and smooth_fraction (−0.144). The forecast that the linear
  part's shape gap would sit within ±0.10 at α\* failed for all four (−0.140 to −0.203). That is the main surprise.
  The same forecast for the twins pooled held for three labels and failed for smooth_fraction (+0.102), just outside.
- (3) Twins on their own R²: the means within ±0.10 held for all four; "every draw within ±0.15" failed for
  stellar_mass (−0.167 to +0.159). At α = 100 the forecast positive relation (0 to +0.20) held for photo_z (+0.065)
  and stellar_mass (+0.020), just below 0 for mag_r (−0.008) and smooth_fraction (−0.014); no interval excludes zero.
  The linear part within ±0.15 at α\* failed for smooth_fraction (+0.197).

## What it does not show

- **Cause.** These are rank associations across the patches of one encoder. A patch where the label is simpler in
  every respect would show all of them.
- **What makes a linear function's shape gap go with the label's fit.** The record has the sums, not the patterns
  per anchor, so we cannot see which patterns carry the linear part's small shape gap at α\*, or whether it is
  estimation noise that follows the linear part's local curvature energy. Adding the linear part's shape gap to the
  label's controls would say how much of the label's own is left; it was not in the forecast and was not run.
- **Curvature off the chart.** Dependence of the label on directions the 16-d chart does not have is in none of the
  sums.
- **Other encoders, decoder seeds, chart dimensions.** One of each.
- **Which null is right for Result 1.** The twins against the label's R² and the twins against their own R² disagree
  for magnitude at α\*. We give both, and the verdict by the bar fixed beforehand.

## What was fixed in advance, and in what order

A squash merge keeps the content of this branch and not its order. The annotated tag `capture-r2-run` on origin keeps
the order: the steps below are reachable from it (`git log capture-r2-run` lists them). They are not ancestors of
this branch, which was rebased onto a newer base.

| step | commit | time (−0500, 2026-11-14) |
|---|---|---|
| the forecast, `FORECAST.md` committed alone, no α\* local R² read | `ccc1adeff663cadd137807606697266eba84cbb1` | 01:02:17 |
| the rerun on the pod, from an archive of `ccc1ade` (the record's `repo_head`) | | 01:02:59 to 01:24:29 |
| the records, the log and the write-up | `aa982ed0168e4a300c4262f4a07739aa6d149c64` | 02:07:48 |

The forecast was committed 42 s before the run started.

## Reproducing

The label table is not in this repository. The run used a remote CPU server, inside tmux, from an archive of the
forecast's commit `ccc1ade`:

    git archive ccc1ade pyproject.toml src curvature-experiment/results/real-r1/PREREGISTRATION.md \
      curvature-experiment/results/ii-rank/ii_rank_vit_base_d16_spectra.npz \
      curvature-experiment/results/alpha-star/records/12_alpha_select_vit_base.jsonl \
      results/reliability/anchor_labels.npz \
      | ssh <server> tar -x -C <work>/repo
    # on the server
    tmux new -d -s capture-tuned "<work>/run.sh > <work>/run.log 2>&1"

`run.sh` runs `python -m curvyprobes real-r1 --encoder vit_base --stage all --commit <commit> --threads 8` with the
inputs of the stage R1 run (`../real-r1/README.md`, "Reproducing") and `--out <work>/out`.
`records/` holds what it wrote: `real_r1_vit_base_d16.jsonl` and `real_r1_vit_base_d16.npz`, per-anchor sums and per-anchor
local R² and variance, no label value and nothing per row.

Then, on a workstation, with the ViT-B embedding entry in `EFFDIM_CACHE_DIR` (top-level `README.md`), execute
notebook 10.5. It reads
the records, recomputes the five-scale radius control from the embeddings, recomputes every statistic here and
asserts that each number in this file is what it computed. It reads no label and writes nothing.

## Compute

| run | where | wall |
|---|---|---|
| the rerun: spectra check, gate, four labels, 512 anchors | pod CPU, 8 threads | 21.5 min, 11.9 of them imports and the parquet read |
| notebook 10.5 | workstation, four single-thread processes | about 10 min |

No GPU. On the server the run wrote only under `<work>/`: the deployed tree
(1.5 MB), the records (5.1 MB) and the log, about 7 MB. The volume had 14 GB free before and after. Another task's
jobs shared the server; the load average stayed at 11 to 16 throughout.
