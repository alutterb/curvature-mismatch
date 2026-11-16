# Local probes on the real labels, ViT-B

Stage R1 found that the paper's tuned probe captures 0.58 to 0.64 of a real label's curvature, where it captures
0.95 to 0.99 of a linear twin's. This stage asks what the rest is worth. It is the paper owner's experiment: find
the optimal linear probe, estimate its "shadow", rank neighbourhoods by shadow against the probe's local R², and
build a probe that reduces the shadow and check its performance.

- Design, gate, predictions and falsifiers, fixed before any real label was read: `PREREGISTRATION.md`.
- Every number below: `TABLE.md`, written by `make_table.py` from `records/`. Figures: `figures/`, by
  `make_figures.py`. The owner's test: `owner_test.py`, from the committed per-anchor sums.
- A notebook that reruns the label-free gate on 16 anchors and recomputes every real-label number from the records:
  `curvature-experiment/notebooks/10.4_local_probes_replication.ipynb`.
- Code: `python -m curvyprobes local-probes` (`src/curvyprobes/experiments/local_probes.py`, `local_probes_fit.py`,
  `local_probes_summary.py`, `local_probes_hypothesis.py`).

**Result.** In each neighbourhood we let the tuned probe change on one half of the patch and scored it on the other
half. A free quadratic in the 16 chart coordinates, which can fit any chart curvature the label has there, raises
the local R² by 0.0015 to 0.0039. The probes' own local R² is 0.50 to 0.61. The owner's probe stays linear in the
embedding and moves its weight only along the decoder's 136 normal bending directions. It raises the local R² by
0.0059 to 0.0095, and its curved part alone matches or beats the free quadratic's. On the labels' linear twins every
new probe loses 0.0005 to 0.0006. So the curvature the tuned probe leaves unread is real. The free quadratic's
0.0015 to 0.0039 is what a refit on half a patch, 1,024 rows, realises of it, not what reading all of it is worth.
The tuned probe leaves 0.0059 of the held-out variance unread as chart curvature for mag_r, 0.0092 for photo_z,
0.0162 for smooth_fraction and 0.0074 for stellar_mass, and our estimator reads that amount low (section
"Limitations"). A local change of the linear weight reads as much of it as the free quadratic does. We had forecast
the opposite, and that forecast failed for all four labels. In the owner's test, a neighbourhood where the label's
curvature is of another kind than the probe's has a lower local R² for mag_r only. For every label, a free quadratic
refit gains most where the tuned probe left the most curvature unread.

## Terms

The full definitions are in `PREREGISTRATION.md`, section 2.

- **Anchor, patch, chart, bending pattern, band.** As in stage R1: 512 committed ViT-B anchors, each anchor's 2,048
  nearest neighbours, the 16 coordinates of the seed-0 decoder's tangent plane, the 136 patterns of its in-sphere
  second fundamental form strongest first, and stage K's eight bands of them.
- **Normal direction n_k.** The direction in the 768-dimensional embedding along which a probe's weight bends it in
  pattern k. A neighbour's **normal coordinate** is n_k·(x − x0).
- **Optimal probe.** The paper's ridge probe at the tuned penalty α\* = 0.316, out of fold. Stage R1's probe exactly.
- **Level.** The optimal probe plus the training half's mean residual. Every new probe is read against it.
- **The new probes (refits).** Level plus a ridge correction fitted to the optimal probe's residual on one half of
  the patch, on one block of 136 features. The block is first stripped of its straight-line part (1, u) on that half,
  so the correction changes the probe's curvature and not its slope. Its penalty is chosen by leave-one-out on that
  half, and "no correction" is one of the choices.
  - **Bend refit:** the 136 normal coordinates. It is linear in the embedding, the owner's probe.
  - **Sheet refit:** the decoder's own heights σ_k ½uᵀV_k u, which is what a normal coordinate is on the decoder's
    sheet. It is the bend refit without the scatter off the sheet.
  - **Ceiling:** the 136 chart monomials ½u_i u_j, any quadratic in the chart.
- **Gain.** The drop in held-out squared error from level to a refit, in units of the held-out variance about each
  half's mean: a gain in local R². We split it into the change's straight-line part, its curved part (a chart
  quadratic), and the rest, the **off-chart** part.
- **Capture.** Stage R1's: the regression coefficient of a probe's chart curvature on the label's, cross-fit on two
  halves, pooled over anchors and patterns. Here it is computed for every probe.
- **Linear twin.** Stage R1's: the label's tuned ridge fit plus Gaussian noise at the label's out-of-fold R², eight
  draws. It has nothing local to find.
- **Interval.** The 2.5 to 97.5 percentiles of the 32-block bootstrap over anchors.

## What was fixed in advance, and in what order

A squash merge keeps the content of this branch and not its order. The annotated tag `local-probes-run` keeps the
order. It points at the commit that holds the records, on the branch as it stood when the run was made, and the
steps below are its ancestors (`git log local-probes-run` lists them). They are not ancestors of this branch once
it is rebased onto a newer base.

| step | commit | time (−0500) |
|---|---|---|
| plan, pilot and the owner's choice of probes | `d3721f4`, `d1ea23f` | 2026-11-13 16:37 to 16:59 |
| code and unit tests, simplification, code review and its fix | `533113b` to `67751f1` | 17:10 to 18:13 |
| the gate, label-free, all 512 anchors, on the pod (commit `33b87bb`) | | 17:38 to 18:08 |
| stage K's planted labels, label-free, on the pod (commit `18ffd58`) | | 17:55 to 18:26 |
| code of the two additions the owner's delegate adopted (D1, D2, W1) | `4eabdbb` | 22:55 |
| pre-registration, committed alone, no real label read | `98de45da52bbae61eafc803da9e359632f0f5bb2` | 22:55 |
| the gate alone with D1 and D2, label-free, on the pod | from `98de45d` | 22:56 to 23:31 |
| the full run: gate, then the four labels | from `98de45d` | 23:31 to 2026-11-14 00:16 |
| the owner's test, on the workstation, from the records | records in `local-probes-run` | 2026-11-14 |

The record names the code commit it ran from (`98de45d`) and the sha256 of the pre-registration
(`ecd9a592…3d44493f`). The label table was opened once, inside the full run, after the gate had passed again. It
stayed on the pod. One departure from the pre-registration's section 12: the code was committed before the
pre-registration, not after. Nothing from a label had been read before either. We read stage K's planted record
while the full run was on its gate, before any label result.

## The pre-registered statements

Each is marked by code at the tuned penalty, once per label (T, N, F, W, H) or once (G, D): G, D, T, N, F and W by
the run, H by `owner_test.py` from the committed records. The values are in `TABLE.md`.

| id | statement | confidence | mag_r | photo_z | smooth_fraction | stellar_mass |
|---|---|---|---|---|---|---|
| G1–G5 | the gate (section "The gate") | check | held | | | |
| D1 | held out, the decoder's height explains at least as much of a normal coordinate as a least-squares chart quadratic, every band | 0.80 | held | | | |
| D2 | held out, a ridge chart quadratic explains at most 0.05 more than the decoder's height, strong band | 0.65 | held, −0.004 | | | |
| T1 | on the twins no refit gains more than 0.002 | check | held | held | held | held |
| T2 | the optimal probe's capture is stage R1's within 0.001 | check | held | held | held | held |
| N1 | the ceiling's gain, label minus twin, is above zero and above the twin range | 0.65 | held | held | held | held |
| N2 | the ceiling's gain is between 0.002 and 0.03 | 0.70 | failed, 0.0017 | held, 0.0021 | held, 0.0039 | failed, 0.0015 |
| N3 | the bend refit's curved gain is less than half the ceiling's | 0.75 | failed, 1.50 | failed, 1.44 | failed, 1.03 | failed, 1.53 |
| N4 | the bend refit's total gain is below 0.01 | 0.70 | held, 0.0088 | held, 0.0069 | held, 0.0095 | held, 0.0059 |
| N5 | the bend ratio is below 0.3 | 0.65 | held, 0.065 | held, 0.056 | held, 0.058 | held, 0.040 |
| N6 | the ceiling's realised curved gain is 0.6 to 1.2 of its predicted gain | 0.60 | held, 0.85 | held, 0.83 | held, 0.81 | held, 0.75 |
| W1 | the bend refit's reach rises with the height share across the bands | 0.60 | failed, −0.50 | failed, −0.52 | failed, −0.48 | failed, −0.86 |
| F1 | falsifier: the ceiling gains more than 0.03 | | not met | not met | not met | not met |
| F2 | falsifier: the bend refit's curved gain is at least the ceiling's | | met | met | met | met |
| F3 | falsifier: W1 fails for all four labels | | met | | | |
| F4 | falsifier: D2 fails | | not met | | | |
| H1 | the shape gap over all patterns is negatively associated with the optimal probe's local R², established | 0.30 | held, −0.144 | failed, −0.008 | failed, 0.011 | failed, −0.108 |
| H2 | the length error over all patterns is negatively associated with the optimal probe's local R², established | 0.25 | failed, −0.083 | failed, −0.216 | failed, −0.144 | failed, −0.090 |
| H3 | the bend refit's curved gain is negatively associated with the alignment, established | 0.25 | held, −0.169 | failed, −0.078 | held, −0.278 | held, −0.198 |
| H4 | the ceiling's gain is positively associated with the optimal probe's unread curvature, established | 0.65 | held, 0.456 | held, 0.604 | held, 0.707 | held, 0.645 |

N2 failed low for two labels: the ceiling gained less than the 0.002 we set as the lower bound. F2 and F3 were met:
the bend refit reached the label's curvature, against our reading of the gate, and its reach did not follow the
height share. The section "Why the bend refit reads the curvature" says what we make of that.

## The gate

**What we measured.** Before the label table is opened, every refit runs on label-free targets on all 512 anchors:
stage R1's linear functions of the embedding (16 directions, noise-free and with the labels' noise), and on each
patch a quadratic in the chart planted at 6% of the target's variance, with and without noise.

| id | statement | value | tolerance |
|---|---|---|---|
| G1 | largest gain of any refit on the linear targets | 0.00017 | at most 0.002 |
| G2 | straight-line part beyond max(0.10 × curved, 0.0005) | none | none |
| G3 | planted curvature removed: noise-free (sheet, ceiling); noisy, every pattern (ceiling); noisy, strong band (sheet) | 1.01; 0.53; 1.10 | 0.9; 0.3; 0.3 |
| G4 | realised over predicted curved gain, sheet and ceiling, both penalties | 0.89 to 1.00 | 1 ± 0.15 |
| G5 | the gain split returns the planted curved part, both penalties; straight-line part, fixed penalty | 0.998, 0.996; 0.996 | 1 ± 0.10 |

**Reading.** On linear targets no refit finds anything, and on planted quadratics the sheet refit and the ceiling
find them. The gain split puts the gain where it was planted, and a refit's curved gain is the unread curvature it
removes. The gate run from the pre-registered commit reproduced the earlier label-free gate exactly. The bend refit
was not required to recover planted quadratics. It removed 0.11 of them across all patterns and 0.42 in the strong
band, with noise.

**The data-side check (D1, D2).** How much of a normal coordinate is second order in the chart, held out (fitted on
one half, scored on the other), medians over anchors and the band's patterns:

| band | decoder's height | chart quadratic, least squares | chart quadratic, ridge |
|---|---|---|---|
| 1 | 0.121 | 0.082 | 0.134 |
| 2-4 | 0.161 | 0.103 | 0.154 |
| 5-8 | 0.193 | 0.136 | 0.187 |
| 9-16 | 0.192 | 0.138 | 0.191 |
| 17-32 | 0.179 | 0.130 | 0.187 |
| 33-64 | 0.144 | 0.099 | 0.165 |
| 65-100 | 0.096 | 0.049 | 0.123 |
| 101-136 | 0.046 | −0.000 | 0.085 |
| strong | 0.192 | 0.136 | 0.188 |
| weak | 0.046 | −0.000 | 0.085 |
| all | 0.116 | 0.071 | 0.140 |

The decoder's height, with one free coefficient, explains about a fifth of a normal coordinate in the strong band
and a twentieth in the weak band. A free chart quadratic with its penalty chosen by leave-one-out does no better in
the strong band (0.188 against 0.192). So D2 held: where the decoder bends most, it describes the second-order
structure along n_k as well as any chart quadratic that 1,024 rows can fit. In the single strongest pattern and
beyond rank 16 the ridge quadratic finds more than the decoder's height (0.085 against 0.046 in the weak band).
There the data hold second-order structure along n_k that the decoder's sheet does not have, but the excess is at
most 0.04 of the coordinate.
Either way about four fifths of every normal coordinate is not quadratic in the chart at all.

## The new probes on the real labels

**What we measured.** For each label, the held-out gain of each refit over level, pooled over anchors, with the
same for the eight linear twins pooled. Tuned penalty, in units of local R²:

| label | optimal probe's local R² | bend refit | sheet refit | ceiling | linear twins, every refit |
|---|---|---|---|---|---|
| mag_r | 0.614 | 0.0088 [0.0064, 0.0122] | 0.0012 [0.0006, 0.0021] | 0.0017 [0.0010, 0.0025] | −0.0005 to −0.0005 |
| photo_z | 0.581 | 0.0069 [0.0042, 0.0101] | 0.0023 [0.0014, 0.0031] | 0.0021 [0.0014, 0.0029] | −0.0005 to −0.0005 |
| smooth_fraction | 0.502 | 0.0095 [0.0076, 0.0125] | 0.0036 [0.0028, 0.0049] | 0.0039 [0.0029, 0.0051] | −0.0006 to −0.0006 |
| stellar_mass | 0.542 | 0.0059 [0.0035, 0.0090] | 0.0015 [0.0009, 0.0021] | 0.0015 [0.0008, 0.0021] | −0.0006 to −0.0005 |

![Held-out gain of each refit over level, split into its curved and off-chart parts, with the twins' gain](figures/gains.png)

Where the gain lies:

| label | bend: curved | bend: off-chart | sheet: curved | ceiling: curved | ceiling: realised over predicted |
|---|---|---|---|---|---|
| mag_r | 0.0025 | 0.0062 | 0.0012 | 0.0017 | 0.85 |
| photo_z | 0.0030 | 0.0037 | 0.0023 | 0.0021 | 0.83 |
| smooth_fraction | 0.0039 | 0.0055 | 0.0036 | 0.0038 | 0.81 |
| stellar_mass | 0.0022 | 0.0037 | 0.0015 | 0.0014 | 0.75 |

**Reading.** Every refit gains on every label and loses 0.0005 to 0.0006 on its twins, so what they find is local
structure that a linear label does not have. But it is small. The ceiling, which can read any chart quadratic,
gains 0.0015 to 0.0039: the curvature the tuned probe leaves unread is worth that much local R² to a refit on 1,024
rows. It realises 0.75 to 0.85 of the gain predicted from the unread curvature it removes, inside N6's range. The
rest is the cost of fitting 136 coefficients to a noisy label. The bend refit gains two to five times more. More than
half of its gain is off the chart: the label varies along the normal directions in a way no chart function
describes, and a local weight on them reads it. Its curved part alone is 0.0022 to 0.0039, at least the ceiling's.

**Capture.** The shadow after each refit, as stage R1's capture over all patterns:

| label | optimal probe | bend refit | sheet refit | ceiling | label's linear part, optimal probe |
|---|---|---|---|---|---|
| mag_r | 0.632 [0.588, 0.670] | 0.705 [0.650, 0.750] | 0.689 [0.638, 0.730] | 0.664 [0.616, 0.704] | 0.954 |
| photo_z | 0.575 [0.524, 0.634] | 0.645 [0.616, 0.685] | 0.646 [0.595, 0.702] | 0.614 [0.562, 0.670] | 0.968 |
| smooth_fraction | 0.579 [0.551, 0.612] | 0.640 [0.619, 0.665] | 0.674 [0.638, 0.709] | 0.630 [0.600, 0.663] | 0.965 |
| stellar_mass | 0.640 [0.594, 0.697] | 0.690 [0.663, 0.728] | 0.695 [0.656, 0.743] | 0.667 [0.624, 0.720] | 0.969 |

![Capture of the label's curvature by band, for the optimal probe and each refit](figures/capture_by_band.png)

Every refit closes a small part of the gap to the twins. By band, the bend refit raises the capture by 0.03 to 0.10
in every band, strong or weak. The sheet refit raises it most in the strongly bent patterns and by under 0.01 in the
weakest band, and the ceiling raises it by 0.01 to 0.09 throughout.

## Why the bend refit reads the curvature

This section is our reading after the fact. It was not pre-registered.

**The wall forecast (W1) failed for a reason in its own design.** Reach divides the bend refit's added capture by
the sheet refit's. The sheet refit's features are the decoder's heights, whose size scales with the pattern's
strength σ_k, which falls to 0.04 of the strongest pattern's in the weak band (median over anchors). We scale each
block as a whole, so a weak pattern's height needs a weight about 25 times larger, and the ridge penalty shrinks it
away. The bend refit's normal coordinates are about the same size in every pattern, because they are mostly scatter.
So the sheet refit cannot read the weak band and its added capture there falls to 0.004 to 0.010; the reach goes
above 1 and the rank correlation turns negative. W1 tested the sheet refit's penalty, not the wall.

**Why a linear probe can match the ceiling.** On stage K's planted labels, whose curvature is the decoder's by
construction and which depend on the embedding only through the decoder's latent code, the ceiling beats the bend
refit with noise (0.033 to 0.057 against 0.018 to 0.030). It raises the capture to 0.48 to 0.53 where the bend
refit leaves it at 0.29 to 0.37 (even labels). The real labels reverse this. Our reading: a real label depends on
the embedding off the decoder's sheet, along the normal directions, and the local weight it needs there changes from
neighbourhood to neighbourhood. A normal coordinate is a fifth quadratic in the chart, so that local dependence
shows up partly as chart curvature. The bend refit reads the dependence directly and gets its curved shadow with it,
with one coefficient per direction and the off-chart signal paying for the fit. That is why it chose "no correction"
at 3 to 8% of fits where the ceiling did at 14 to 25%. This is stage R1's cause (a), one shared weight: part of the
curvature the tuned probe leaves unread is what a neighbourhood-specific linear weight would read. We have not
tested this reading. The section "Limitations" says what would.

## The owner's test

**What we measured.** For each label, across the anchors where it is defined: the Spearman correlation of a shadow
quantity with the optimal probe's local R², partial on ranks under the paper's controls (log distance to the 16th,
64th, 256th, 1,024th and 2,048th neighbour, the label's local variance, the count of finite neighbours). The shadow
of a neighbourhood comes from stage R1's cross-fit sums at that anchor: the **shape gap**, 1 − alignment, is the
share of the label's curvature of another kind than the probe's; the **length error** is the part of the right kind
that the probe bends too little or too much. The p is Freedman–Lane with 10,000 permutations, the interval the
32-block bootstrap. The null is the same partial for each of the eight twins, with the twin's own shadow and local
R². A statement is **established** when the partial has the stated sign, p < 0.05, its interval excludes zero and it
lies beyond the twins' range. We also asked where the refits gain: is the bend refit's curved gain larger where the
alignment is lower (H3), and does the ceiling gain where the optimal probe left more unread curvature (H4)?

| statement | label | partial ρ | p | interval | twins' range |
|---|---|---|---|---|---|
| H1 | mag_r | −0.144 | 0.0018 | [−0.266, −0.011] | −0.077 to 0.078 |
| H1 | photo_z | −0.008 | 0.8589 | [−0.179, 0.110] | −0.039 to 0.059 |
| H1 | smooth_fraction | 0.011 | 0.8203 | [−0.082, 0.087] | −0.075 to 0.044 |
| H1 | stellar_mass | −0.108 | 0.0162 | [−0.186, 0.013] | −0.113 to 0.070 |
| H2 | mag_r | −0.083 | 0.0611 | [−0.220, 0.083] | −0.114 to 0.025 |
| H2 | photo_z | −0.216 | 0.0001 | [−0.352, 0.028] | −0.057 to 0.042 |
| H2 | smooth_fraction | −0.144 | 0.0031 | [−0.284, 0.005] | −0.141 to 0.047 |
| H2 | stellar_mass | −0.090 | 0.0469 | [−0.240, 0.085] | −0.143 to 0.086 |
| H3 | mag_r | −0.169 | 0.0003 | [−0.269, −0.049] | −0.151 to −0.029 |
| H3 | photo_z | −0.078 | 0.0835 | [−0.201, 0.043] | −0.169 to −0.018 |
| H3 | smooth_fraction | −0.278 | 0.0001 | [−0.346, −0.186] | −0.173 to −0.006 |
| H3 | stellar_mass | −0.198 | 0.0001 | [−0.287, −0.122] | −0.143 to −0.010 |
| H4 | mag_r | 0.456 | 0.0001 | [0.346, 0.564] | 0.023 to 0.213 |
| H4 | photo_z | 0.604 | 0.0001 | [0.508, 0.690] | −0.066 to 0.146 |
| H4 | smooth_fraction | 0.707 | 0.0001 | [0.624, 0.754] | −0.034 to 0.161 |
| H4 | stellar_mass | 0.645 | 0.0001 | [0.536, 0.722] | −0.011 to 0.117 |

![Each association's partial Spearman for the label, with its interval, against the eight twins' range](figures/owner_test.png)

The strong-band and weak-band versions are in the figure and in `TABLE.md`. They were recorded without a statement.

**Reading.** The owner's hypothesis in its direct form, that a neighbourhood where the label's curvature is of
another kind than the probe's is read worse, holds for mag_r and for no other label. There the partial is −0.144,
outside the twins' range, with an interval that clears zero by 0.011. We forecast this at 0.30 and it came in at one
label of four. The length error points the same way for every label, and for photo_z (−0.216, p = 0.0001) and
smooth_fraction (−0.144) it is beyond the twins' range. It is not established for either, because the bootstrap
interval reaches zero (to 0.028 and 0.005). The block bootstrap is the stricter of the two conditions here.

Where the refits gain is clearer. The ceiling gains where the optimal probe left the most unread curvature, at a
partial of 0.46 to 0.71 against twins at most 0.21 (H4, all four labels). So the per-anchor shadow, in variance
units, does locate the curvature a refit can read. The bend refit's curved gain is larger where the alignment is
lower for three labels (H3). Its twins show the same sign, −0.01 to −0.17, so part of that association comes from
the statistic and not from the label, and the label is read against that range.

Together: neighbourhoods differ in how much curvature the tuned probe leaves unread, and a refit gains where there is
more of it. But the shadow does not order neighbourhoods by the optimal probe's accuracy, except weakly for mag_r.
Section 10 of the pre-registration reads this outcome, "H1 fails, H4 holds", as the unread curvature being too small
a part of local R² to do so. These records give the amounts: the tuned probe leaves 0.0059 to 0.0162 of the
held-out variance unread as chart curvature, an amount our estimator reads low, and a ceiling refit on half a patch
realises 0.0015 to 0.0039 of local R² from it. The second is what 1,024 rows read, not what reading all of the
unread curvature is worth.

## Stage K's planted labels

**What we measured.** All refits on stage K2's planted labels (even, flip, linear; eight draws each; with and without
stage K's noise), label-free, on the pod from the decoder weights. Tuned penalty, ranges over the eight draws:

| labels | bend refit | sheet refit | ceiling | capture: optimal, bend, sheet, ceiling |
|---|---|---|---|---|
| even | 0.046 to 0.064 | 0.059 to 0.115 | 0.065 to 0.120 | 0.249 to 0.337 / 0.308 to 0.387 / 0.709 to 0.779 / 0.633 to 0.696 |
| even, with noise | 0.018 to 0.030 | 0.026 to 0.050 | 0.033 to 0.057 | 0.254 to 0.343 / 0.288 to 0.374 / 0.481 to 0.577 / 0.481 to 0.531 |
| flip | 0.043 to 0.052 | 0.084 to 0.137 | 0.098 to 0.151 | 0.073 to 0.125 / 0.178 to 0.237 / 0.587 to 0.668 / 0.498 to 0.561 |
| flip, with noise | 0.019 to 0.029 | 0.046 to 0.072 | 0.061 to 0.085 | 0.073 to 0.124 / 0.146 to 0.207 / 0.441 to 0.503 / 0.366 to 0.422 |
| linear | 0.000 to 0.000 | 0.000 to 0.000 | 0.000 to 0.000 | 0.962 to 0.971 / 0.976 to 0.984 / 0.973 to 0.980 / 0.970 to 0.977 |
| linear, with noise | −0.000 to −0.000 | −0.000 to −0.000 | −0.000 to −0.000 | 0.962 to 1.016 / 0.963 to 1.017 / 0.963 to 1.016 / 0.962 to 1.016 |

**Reading.** On labels whose curvature is the decoder's own, the sheet refit and the ceiling read most of what the
tuned probe misses, and the bend refit reads little of it. On linear labels nothing gains. The planted record ran
from commit `18ffd58`, which differs from the pre-registered one only in how records are stored and in the two
additions; the per-anchor numerics are the same code.

## Checks on the instrument

- **Spectra.** The stored geometry gives the committed ii-rank spectra to a median relative difference of
  2 × 10⁻⁸.
- **The probe is the paper's and stage R1's.** The out-of-fold R² at the tuned penalty equals the committed values,
  and the optimal probe's capture equals stage R1's committed capture to 10⁻¹⁵ for each label and its twins (T2).
- **Anchors.** All 512 entered for mag_r and smooth_fraction, 509 for photo_z and stellar_mass, as in stage R1.
- **Two runs of the gate.** The gate-only run and the full run of the same commit gave identical gate arrays, and
  both equal the earlier label-free gate run to the printed digits.
- **Known answers** (`tests/unit/experiments/test_local_probes*.py`). On a synthetic sheet: exact leave-one-out,
  a label the probe reads gains nothing, a planted quadratic the probe misses is recovered by every refit with the
  bend refit's fitted bends equal to the probe's unread amounts, a label with missing rows gives stage R1's sums, and
  the held-out shares of a scattered sheet equal its in-sample share.

## Limitations, sorted

**Wrong.**

- *W1 did not test the wall.* As built, the sheet refit's penalty grows with the weakness of a pattern (previous
  section), so the reach's denominator falls toward zero in the weak bands by construction. W1's failure and F3 say
  nothing about whether scatter off the sheet limits a linear probe. A reach against the ceiling, whose monomials are
  all one size, would have been the test; on these records it is above 1 in most bands and falls toward the weak
  band, but that comparison was not fixed in advance.

**Needs a qualification.**

- *The unread curvature's absolute level is biased low.* We take a label's curvature energy as the product of its
  chart quadratics fitted on two halves. For a function with structure off the chart, the two halves' fitting errors
  are not independent: they are complementary, and they cancel. On the noise-free linear part, which the probe reads
  almost exactly, the optimal probe's unread share comes out at −0.21 to −0.26 of the curvature instead of near 0.
  The differences between arms cancel this term exactly, so every gain, predicted gain, G4 and N6 stand. The share
  of planted curvature removed (G3) is a ratio with the biased level in its denominator, so its values are too high;
  G3's gains themselves, and G4, are unaffected.
- *H4 reads the per-anchor unread curvature, whose level carries that bias.* The bias changes from anchor to anchor
  with the label's off-chart structure, so part of the rank association could be that structure. The twins carry
  the same kind of term and read at most 0.21.
- *"Gain" is what a refit on 1,024 rows reads.* A refit on more rows would read more, the ceiling most, since it pays
  the largest fitting cost.
- *The off-chart part is defined by the chart.* "Off-chart" is everything a quadratic in 16 chart coordinates does
  not hold, measured over the whole patch.
- *One encoder, one decoder seed, one patch size, one chart dimension.*

**Wants more.**

- Planted labels that depend on the normal coordinates with a weight that varies by neighbourhood. They would test
  the reading that the bend refit reads a local weight and gets its curved shadow with it.
- A cross-fit of the curvature energy from disjoint thirds, or with the off-chart part removed first, to measure the
  bias of the absolute unread share. It may touch stage R1's capture as well. Stage R1's twins read 0.95 to 0.99
  instead of 1, which may be the same effect.
- The sheet refit with each pattern scaled to unit variance, and W1 re-read against it and against the ceiling.
- The other four encoders, and decoder seeds 1 and 2.

## Reproducing

    # label-free, on a machine with the embeddings and the decoder weights (about 5 minutes for 16 anchors)
    python -m curvyprobes local-probes --encoder vit_base --stage gate --anchors 0:16 \
      --embeddings <record store>/physics_embeddings_ecb80982ad81fd93.npz \
      --decoder-weights <decoder_d16_seed0.pt> --out <directory> --threads 8

    # on the pod (CPU, inside tmux), from an archive of the commit: the gate alone, then the full run
    python -m curvyprobes local-probes --encoder vit_base --stage gate --commit <commit> --threads 8 \
      --embeddings /path/to/data/EffDim/sweep-out/hf/physics/vit_base_test.parquet --embedding-column vit_base_galaxies \
      --geometry /path/to/data/EffDim/sweep-out/geometry/vit_base/09_probe_facing_geometry_d16_seed0.npz \
      --out <directory>
    python -m curvyprobes local-probes ... --stage all \
      --label-table /path/to/data/effdim/labels_Smith42_galaxies_v2.0_test.parquet --out <directory>
    # stage K's planted labels: --stage planted --decoder-weights <decoder_d16_seed0.pt> in place of --geometry

    python curvature-experiment/results/local-probes/owner_test.py
    python curvature-experiment/results/local-probes/make_table.py
    python curvature-experiment/results/local-probes/make_figures.py

Records (`records/`): `local_probes_vit_base_d16.jsonl` (environment, gate and its marks, data-side marks, a `label`
row and eleven marks per label, `done`) and `.npz` (per anchor: the gate's sums pooled by target group, and for each
label, its linear part and each twin the refits' held-out errors, gains by part, cross-fit sums by band, unread
curvature, penalty choices, local R², local variance and count; bootstrap counts). It holds no label value and
nothing per row. `local_probes_vit_base_d16_gate.jsonl` is the gate-only run; its arrays equal the gate arrays in
the full record and are not kept twice. `local_probes_vit_base_d16_planted.jsonl` is stage K's planted labels; its
per-anchor arrays (58 MB, per target) stay on the pod. `local_probes_owner_test_vit_base_d16.jsonl` is the owner's
test.

## Compute

| run | where | wall |
|---|---|---|
| the gate alone with the data-side check, 512 anchors | pod CPU, 8 threads | 35 min, 13 of them imports and the parquet read |
| the full run: spectra check, gate, four labels, 512 anchors | pod CPU, 8 threads | 44.6 min |
| the label-free gate before the pre-registration, 512 anchors | pod CPU, 8 threads | 30 min |
| stage K's planted labels, 512 anchors | pod CPU, 8 threads | 30.4 min |
| the owner's test, 10,000 permutations per association | workstation, 4 threads | about 28 min |
| pilots, scratch, 4 to 32 anchors | workstation, at most 8 threads | about 1 h in all |

No GPU. On the pod everything was written under `/path/to/data/effdim/cp-local-probes/`: three deployed trees (2.2
to 2.3 MB each), the decoder weights (5 MB), the gate records of the two label-free gate runs (37 MB and 4.8 MB), the
planted record (57 MB), the label record (21 MB) and the logs, 131 MB in all. The volume had 14 GB free before and
after. The label table never left the pod.
