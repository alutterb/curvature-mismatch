# Forecast: capture and local R² at the tuned penalty

Written 2026-11-14, before the pod run that stores per-anchor local R² at both penalties, and before any per-anchor
local R² at α\* has been seen. Committed on its own. Nothing below is edited after the run; the README reports how it
fared.

ViT-B, d = 16, seed-0 decoder, the 512 held-out anchors of stage R1, the four labels. α = 100 is the paper's fixed
penalty; α\* = 0.316 is the tuned one (every label's, from the committed alpha-select record).

## What the run adds

The stage R1 runner, rerun unchanged except that it now also keeps, for the label, its linear part and each of the
eight twin draws, the local R² of the out-of-fold probe at each anchor, at both penalties: an array of shape
(2, 10, 512) per label, plus each target's local variance. The cross-fit sums N, HH, KK at both penalties are already
in the committed record and the rerun should reproduce them.

## Starting point: α = 100, from the cp-capture-r2 investigation (2026-11-13)

Primary statistic, all 136 patterns, against the label's local R² at α = 100 (`full_r2`):

| label | partial [interval] | twins pooled | linear part | label − twins [interval] | verdict |
|---|---|---|---|---|---|
| mag_r | +0.163 [+0.055, +0.250] | −0.030 | −0.145 | +0.193 [+0.103, +0.259] | a relation beyond the nulls |
| photo_z | +0.155 [−0.013, +0.267] | −0.030 | −0.103 | +0.185 [+0.049, +0.258] | outside the nulls, but its own interval includes zero |
| smooth_fraction | −0.093 [−0.194, +0.119] | −0.048 | −0.130 | −0.045 [−0.125, +0.104] | none |
| stellar_mass | +0.113 [−0.066, +0.251] | +0.021 | −0.035 | +0.092 [−0.003, +0.152] | none |

Per anchor at α = 100, against local R²: shape gap −0.247, −0.161, +0.095, −0.143; unread share −0.208, −0.216,
+0.057, −0.146 (mag_r, photo_z, smooth_fraction, stellar_mass). For mag_r the linear part's shape gap gives −0.217.

Expected of the rerun at α = 100: the label's stored local R² equals the committed `full_r2` to float32 precision,
so every α = 100 number above comes out the same to three decimals. If it does not, the rerun is not the same
experiment and nothing at α\* is read until that is explained.

## The statistics, fixed now

- **Primary**: the rank-partial Spearman (`curvyprobes.stats.partial_spearman`) of the cross-fit numerator N with
  local R², all 136 patterns, controlling the series' own HH, the log distance to the 16th, 64th, 256th, 1,024th and
  2,048th neighbour, local label variance and count. The same form at both penalties: N and KK at the penalty read,
  local R² of the probe at that penalty. (The 2% rule of the investigation chose N given HH for all four labels; HH
  does not depend on the penalty, so the choice stands.)
- **Interval**: 2.5 to 97.5 percentiles over 1,000 resamples of the 32 anchor blocks, the same resamples for every
  series, form and penalty, so differences have paired intervals. **p**: Freedman–Lane, 2,000 permutations.
- **The bars**, as before: (1) the label's interval excludes zero; (2) its value lies outside the range of the eight
  twin draws and the linear part, each computed the same way against the label's local R²; (3) the paired label −
  twins (pooled) interval excludes zero. (1) alone is "an association", (1) and (2) "suggestive", all three "a
  relation beyond the nulls".
- **Shape gap, length error, unread share** per anchor, as before: 1 − N²/(HH·KK), (N − KK)²/(HH·KK),
  (HH − 2N + KK)/HH, on anchors with HH > 0 and KK > 0, each under the multi-scale controls, and the shape gap given
  the length error. Same bars.
- **New, the twin-on-twin null**: each twin draw's own N (given its own HH) against its own local R² at the same
  penalty, with its own local variance in the controls; the same for the linear part. Reported as the eight draws'
  range and their mean with a paired interval. This is a null about R² itself: a target with no curvature of its own,
  at the label's global R².
- **Worth in R² points**: top-minus-bottom quartile of local R² at equal controls, as before.

## Forecast for α\*

Confidence is low throughout: one encoder, per-anchor ratios, and the investigation's own α = 100 forecast missed the
size of the penalty's shape gap by a factor of two.

**Local R² itself.** Global out-of-fold R² rises from 0.48 to 0.53 at α = 100 to 0.64 to 0.67 at α\*. Median local
R² should rise by 0.10 to 0.20 for every label. Confidence medium.

**(1) Capture against local R², primary statistic.** At α\* the probe reads 0.58 to 0.64 of the label's curvature
and the twins read 0.95 to 0.99, so the penalty no longer sets most of a patch's capture. What is left is the label's
own curvature. Unread curvature at α\* is 1 to 3% of a patch's label variance (cp-results-sanity Q10), so a relation
that runs through the curvature alone is worth at most a point or two of local R².

| label | sign | rough size | confidence |
|---|---|---|---|
| mag_r | + | +0.05 to +0.20 | low |
| photo_z | + | 0 to +0.15 | low |
| smooth_fraction | none | −0.10 to +0.10 | low |
| stellar_mass | none or + | −0.05 to +0.15 | low |

Twins pooled and linear part against the label's R²: within ±0.10. The linear part's −0.10 to −0.15 at α = 100 came
from the penalty and should shrink toward zero. Worth: under 3 points of local R² for every label.

**(2) Shape gap and length error against local R².** At α\* the linear part has almost no shape gap (pooled 0.003 to
0.005), so the geometric part that carried most of mag_r's α = 100 association should go. What is left is the
label's own shape gap.

| label | shape gap: sign, size | unread share: sign, size | length error | confidence |
|---|---|---|---|---|
| mag_r | −, −0.05 to −0.20 (weaker than −0.247) | −, −0.05 to −0.20 | within ±0.10 | low |
| photo_z | −, −0.05 to −0.20 | −, −0.05 to −0.20 | within ±0.10 | low |
| smooth_fraction | none, ±0.10 | none, ±0.10 | within ±0.10 | low |
| stellar_mass | none or −, 0 to −0.15 | none or −, 0 to −0.15 | within ±0.10 | low |

The linear part's and the twins' shape gap against the label's R²: within ±0.10 at α\*. The length error forecast
failed for all four labels at α = 100; I keep it because at α\* the length error is a tenth of the shape gap and its
per-anchor ratio is mostly noise.

**(3) The twins' own capture against their own local R².** A twin has no curvature of its own; its capture is the
probe reading the surface's bending in a linear function, plus fitting noise. At α\* that is near 1 everywhere, and
the per-anchor variation is noise: the mean over draws within ±0.10, every draw within ±0.15. At α = 100 the penalty
shrinks the weight more in some patches than others, which could lower both the twin's capture and its own R² there,
so the twins may show a positive relation: 0 to +0.20, low confidence. The linear part against its own local R²
(which is near 1 at α\*): within ±0.15 at α\*, no forecast of sign at α = 100.

**What would change the reading.** If at α\* the twins' own relation (3) is as large as the label's (1), the label's
relation is something any function with that R² shows, not a property of the label's curvature. If the label clears
all three bars at α\* for mag_r, the α = 100 result was not made by the penalty.
