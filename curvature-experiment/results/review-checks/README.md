# Review checks for the camera-ready, ViT-B

Where the label's curvature does not line up with the bending the probe inherits from the sheet, does removing that
bending fit better on rows the probe never saw? This is the owner's fifth experiment, the answer to a reviewer's
"Figure 1 is a parabola". The same run holds the split-half checks of Γ, the physics-by-neighbourhood check a second
reviewer asked for, and the shrinkage numbers behind "t\* > 1 at α = 100 is ridge shrinkage". The additive test, the
fourth check, has its own directory (`curvature-experiment/results/curv-additive/`).

**Result.** By the bars fixed in advance the owner's statement does not hold at either penalty. Misalignment measured
on one half of a patch does predict, weakly, where removing the bend wins on the other half: the most misaligned
fifth of anchors prefers removal more often than the best aligned fifth by 0.066 at α = 100 (interval −0.001 to
+0.122) and 0.038 at α\* (+0.010 to +0.070). But a linear twin of each label, which has no curvature beyond what a
linear readout makes on the sheet, shows part of the same contrast (0.009 and 0.030), and the label minus its twin is
not above zero at either penalty. What does hold is plainer. On held-out rows the per-neighbourhood exceptions are
real and are not the twins' exceptions: at α = 100 removing the bend wins at 0.8 to 10.5% of anchors, against 0.6 to
5.5% for the twins, and where Γ is negative on one half removal wins on the other more often (+0.118 pooled at
α = 100). And Γ, the tensor condition, reproduces across halves anchor by anchor, while a single negative Γ does not:
negatives in both halves are no more common than noise allows.

The forecast gave the first bar (the contrast above zero) 75% at α = 100 and 60% at α\*, and the twin bar 70% and
50%. The first held at α\* only; the twin bar failed at both.

- Design, statistics, bars, nulls and forecasts, fixed before any label was read: `PREREGISTRATION.md`.
- Every number below: `TABLE.md` and `summary.json`, written by
  `python -m curvyprobes review-checks-summary records --out .` from `records/`.
- Records: `records/review_checks_vit_base_d16.{jsonl,npz}` (per-anchor sums, 5.4 MB).
- Code: `python -m curvyprobes review-checks` (`src/curvyprobes/experiments/review_checks.py`, numerics in
  `review_checks_fit.py`, part 4 in `ridge_shrinkage.py`); statistics in `review_checks_summary.py` and
  `review_checks_table.py`.
- Notebook that reruns the label-free parts and recomputes every number here from the records:
  `curvature-experiment/notebooks/10.7_review_checks_replication.ipynb`.
- Where the probe fits worst, by neighbourhood type (the paper's "local R² is 0.14 to 0.22 lower in the faintest
  third", the noisier labels there, and the bending strength's +0.30 rank correlation with the smooth fraction):
  `neighbourhood_thirds.py`, output `neighbourhood_thirds.txt` (5 s on a CPU). It reads this directory's record, the
  capture-r2 per-anchor local R², the hess-denoise local-chart arrays and `results/reliability/`, and uses the
  bootstrap helpers of `review_checks_summary.py`.

## Terms

- **Anchor, patch.** The 512 committed ViT-B anchors and each one's 2,048 nearest neighbours.
- **Keep against remove.** The paper's intervention scores a patch with the probe's tangent and sphere readout plus
  t q, where q = ½⟨w_S, II^S⟩(u, u) is the bending the probe inherits from the decoder's sheet, with the local
  intercept refit. t = 1 keeps the bend, t = 0 removes it. On a set of rows SSE(0) − SSE(1) = 2⟨r0, q⟩ − ‖q‖², so
  **t = 0 wins** where that is negative.
- **Held out.** Each neighbour is scored with the fold fit (of the paper's five) that never saw it: its base, its q
  and its intercept come from that fit.
- **Halves.** hess-denoise's two random halves of each patch, A and B, 1,024 neighbours each.
- **Alignment.** On half A, the cosine between the label's curvature after the sphere term, R = Hess y − K_sph (the
  least-squares chart quadratic of y on A), and the probe's in-sphere bending K_S, with the noise floor of ‖R‖²
  removed (HC2). It is undefined at 14 to 29 of 512 anchors, where the denoised ‖R‖² on half A is not positive.
- **Γ.** 2⟨Hess y, K⟩ − ‖K‖², the whole-K condition of Section 3; Γ_S = 2⟨R, K_S⟩ − ‖K_S‖² the shape-term condition,
  which is the intervention's own. t̂ = ⟨R, K_S⟩ / ‖K_S‖² is the size-aware form (Γ_S = ‖K_S‖² (2t̂ − 1)).
- **Linear twin.** The label's tuned ridge fit plus its residuals in a random order, with its probes refit at the
  same penalties.
- **Interval.** 2.5 to 97.5 percentiles over 2,000 resamples of the 32 overlap blocks of the anchors. **Pooled** is
  the mean over the four labels (magnitude, redshift, smooth fraction, stellar mass, in that order wherever four
  numbers appear).

## What was fixed in advance, and in what order

A squash merge keeps the content of this branch and not its order. The annotated tag `review-checks-run` points at
the records commit; the steps below are its ancestors.

| step | commit | time (UTC, 2026-11-15) |
|---|---|---|
| plan | `65a3cd1` | 00:15 |
| pre-registration, committed alone, no label read | `fb1edb9` | 00:17 |
| runner, numerics and unit tests; a label-free smoke run on 16 anchors with synthetic labels | `c61740c` | 00:39 |
| the pod run from an archive of `c61740c`; the label table opened once, inside the run | records in `13f6a5b` | 00:41 to 01:02 |

The record carries the code commit (`repo_head`) and the pre-registration's sha256 (`0f42ed63…5e55993`). Before any
statistic was read the run passed its gate: the paper's out-of-fold R² reproduced to 5e-15, the committed geom-control
intervention sums (in sample and held out) to 8e-11 relative at every anchor, and hess-denoise's Γ > 0 share exactly.
The summary code was committed (`d00c7a6`) before the records came back. Two things were added to it after the run:
the full-patch rates of section 1 against the twins (descriptive, marked there), and the pooled held-out link of
section 2, which the forecast names but the first version of the code did not compute.

## 1. Removing the bend on rows the probe never saw (parts 2 and 5)

**What we measured.** On the full patch first: the share of anchors where t = 0 wins in sample (the paper's
weight, fitted on all rows) and held out. Added after the run, descriptive: the same held-out share for each label's
linear twin.

| penalty | label | t = 0 wins, in sample | held out | twin, held out | label minus twin, held out |
|---|---|---|---|---|---|
| α = 100 | magnitude | 0.025 | 0.025 | 0.008 | +0.018 [+0.002, +0.041] |
| α = 100 | redshift | 0.008 | 0.008 | 0.006 | +0.002 [+0.000, +0.006] |
| α = 100 | smooth fraction | 0.103 | 0.105 | 0.055 | +0.051 [+0.018, +0.091] |
| α = 100 | stellar mass | 0.037 | 0.037 | 0.019 | +0.018 [+0.000, +0.047] |
| α* | magnitude | 0.039 | 0.035 | 0.019 | +0.016 [+0.004, +0.029] |
| α* | redshift | 0.010 | 0.008 | 0.014 | -0.006 [-0.018, +0.005] |
| α* | smooth fraction | 0.018 | 0.018 | 0.006 | +0.012 [+0.000, +0.024] |
| α* | stellar mass | 0.039 | 0.037 | 0.035 | +0.002 [-0.013, +0.020] |

Held out and in sample differ by at most 0.4 points, so least squares on the fitted rows was never what made t = 1
win. A label that is linear in the embedding, for which ridge is the right model, prefers removal at a third to three
quarters of the real label's rate at α = 100.

**The owner's test.** At each anchor we measured the alignment on half A only, ranked the anchors by it, and on half
B only asked whether t = 0 wins, held out. The statistic Δ is the share of t = 0 wins among the fifth of anchors with
the lowest alignment minus that share among the fifth with the highest. Nulls: the same selection and test on the
linear twin, and the half-A alignment taken against a random in-sphere bend of the same size in place of the probe's.

| penalty | label | t = 0 wins on B | misaligned / aligned fifth | Δ | twin Δ | random Δ |
|---|---|---|---|---|---|---|
| α = 100 | magnitude | 0.029 | 0.070 / 0.000 | +0.070 [+0.000, +0.151] | +0.037 [-0.019, +0.099] | +0.010 [-0.036, +0.057] |
| α = 100 | redshift | 0.008 | 0.030 / 0.000 | +0.030 [+0.000, +0.061] | +0.012 [+0.000, +0.044] | +0.000 [+0.000, +0.000] |
| α = 100 | smooth fraction | 0.117 | 0.212 / 0.081 | +0.131 [-0.083, +0.319] | -0.013 [-0.106, +0.073] | -0.091 [-0.156, -0.031] |
| α = 100 | stellar mass | 0.037 | 0.041 / 0.010 | +0.031 [-0.025, +0.105] | +0.000 [-0.041, +0.025] | -0.021 [-0.045, +0.000] |
| α = 100 | pooled | | | +0.066 [-0.001, +0.122] | +0.009 [-0.027, +0.040] | -0.025 [-0.050, -0.004] |
| α* | magnitude | 0.049 | 0.110 / 0.010 | +0.100 [+0.036, +0.192] | +0.037 [-0.026, +0.090] | +0.000 [-0.062, +0.057] |
| α* | redshift | 0.012 | 0.020 / 0.000 | +0.020 [+0.000, +0.056] | +0.000 [-0.056, +0.051] | -0.020 [-0.053, +0.000] |
| α* | smooth fraction | 0.027 | 0.030 / 0.040 | -0.010 [-0.078, +0.060] | +0.000 [-0.041, +0.028] | -0.010 [-0.052, +0.026] |
| α* | stellar mass | 0.045 | 0.072 / 0.031 | +0.041 [-0.034, +0.104] | +0.083 [+0.003, +0.157] | +0.010 [-0.044, +0.064] |
| α* | pooled | | | +0.038 [+0.010, +0.070] | +0.030 [-0.006, +0.065] | -0.005 [-0.034, +0.021] |

| penalty | B1: pooled Δ | B2: Δ minus twin Δ | B3: Δ minus random Δ | the statement holds (B1, B2 and B3) |
|---|---|---|---|---|
| α = 100 | +0.066 [-0.001, +0.122], not held | +0.057 [-0.016, +0.132], not held | +0.091 [+0.018, +0.158], held | no |
| α* | +0.038 [+0.010, +0.070], held | +0.008 [-0.038, +0.062], not held | +0.043 [-0.004, +0.095], not held | no |

So the misaligned anchors do prefer removal more often, by a few points, and the size is about what we forecast
(+0.08 and +0.05). The test fails on the twin. At α\* the twin's contrast is 0.030 against the label's 0.038, and for
stellar mass the twin's is larger than the label's. A twin's curvature on the chart is the curvature a linear readout
has on the data, so where the twin is "misaligned" the decoder's bend disagrees with what the readout actually does
on those rows. That is a surrogate-fidelity effect, and the label carries it too. The real labels exceed their twins
by 0.057 at α = 100, with an interval that includes zero.

Two things about who is ranked. The fifths are cut among anchors whose half-A alignment is defined, so the 14 to 29
anchors per label where the denoised curvature on half A is below its floor sit outside the test, and some of them
are t = 0 wins (4 of 18 for smooth fraction and 6 of 29 for stellar mass at α = 100). And a twin's half-A curvature
falls below its floor far more often, at 92 to 114 anchors, so the twin's contrast is read on fewer anchors than the
label's. Neither changes a bar, but both make the twin comparison looser than its intervals suggest.

Reported, not bars. The size-aware statistic t̂ on half A in place of the alignment separates the anchors better:
pooled Δ +0.134 [+0.064, +0.183] at α = 100 and +0.051 [+0.022, +0.081] at α\*, and +0.388 for smooth fraction at
α = 100. At α\* the Spearman correlation of the half-A alignment with the half-B t\* is +0.19, +0.14, +0.14 and +0.14.
Selecting on B and testing on A gives +0.074 and +0.030 pooled. Selecting and testing on the same half, which is
circular, gives +0.096 and +0.068, larger than the honest version as expected.

**The probe-free version.** With the share of the label's denoised half-A curvature in the sheet's 36 most weakly
bent patterns in place of the alignment (no probe weight enters), the most weakly bent fifth minus the least gives
+0.025 [−0.012, +0.063] at α = 100 and +0.007 [−0.017, +0.035] at α\* (bar B4, not held at either). The
neighbourhoods where removal wins are not picked out by where the label's curvature lies on the sheet alone.

**Why it makes sense.** The tensor condition says removal wins where 2⟨R, K_S⟩ < ‖K_S‖², and that depends on the
size of the label's curvature relative to the bend as much as on its direction, which is why t̂ separates better than
the cosine. At 1,024 rows a half's label Hessian is about two-thirds noise, so either statistic sorts the anchors
loosely. And the outcome is not set by the label's curvature alone: the data-side criterion also counts how the
decoder's quadratic sits against the probe's own readout on the actual rows, which a linear twin shares.

**What it does not show.** That curvature misalignment, as distinct from the decoder's fidelity to the readout,
causes the exceptions; the twin null leaves that open at α\* and only suggests it at α = 100. Other encoders and
decoders. Independent anchors (neighbourhoods overlap; the block bootstrap handles that approximately).

**Reviewer point served.** The OLS concern. The held-out rates answer "least squares on the fitted rows": the
exceptions are there on rows the probe never saw, and the real labels have 1.3 to 3 times as many as linear labels at
α = 100. The owner's sharper claim, that misalignment located on independent rows predicts them beyond what a linear
label shows, did not clear its bar.

## 2. Are the Γ < 0 anchors real? (part 2)

**What we measured.** Γ and Γ_S on half A and on half B separately, with the full fit's weight. (i) The Spearman
correlation of t̂ on A with t̂ on B, against the same for the label permuted within the patch, which has no
curvature. (ii) The share of anchors where Γ is below minus one standard error (HC2) in both halves. If every
anchor's true Γ were non-negative, that share could be at most 0.159² = 0.025.

| penalty | label | Spearman(t̂ A, t̂ B) | permuted label | Γ < 0 on A / on B | both below −1 se: Γ | held-out link: Γ |
|---|---|---|---|---|---|---|
| α = 100 | magnitude | +0.50 [+0.40, +0.60] | -0.01 [-0.10, +0.08] | 0.117 / 0.102 | +0.006 [+0.000, +0.013] | +0.061 [-0.009, +0.139] |
| α = 100 | redshift | +0.39 [+0.27, +0.47] | +0.04 [-0.03, +0.13] | 0.155 / 0.149 | +0.006 [+0.000, +0.012] | +0.006 [-0.017, +0.045] |
| α = 100 | smooth fraction | +0.62 [+0.43, +0.74] | -0.03 [-0.13, +0.08] | 0.070 / 0.088 | +0.002 [+0.000, +0.006] | +0.352 [+0.021, +0.485] |
| α = 100 | stellar mass | +0.47 [+0.40, +0.54] | +0.01 [-0.07, +0.10] | 0.166 / 0.186 | +0.020 [+0.010, +0.031] | +0.054 [-0.010, +0.121] |
| α* | magnitude | +0.52 [+0.40, +0.63] | -0.04 [-0.14, +0.04] | 0.115 / 0.125 | +0.008 [+0.000, +0.017] | +0.098 [+0.036, +0.192] |
| α* | redshift | +0.33 [+0.22, +0.42] | +0.01 [-0.07, +0.10] | 0.074 / 0.074 | +0.002 [+0.000, +0.007] | +0.016 [-0.018, +0.098] |
| α* | smooth fraction | +0.56 [+0.32, +0.72] | -0.04 [-0.13, +0.09] | 0.057 / 0.066 | +0.000 [+0.000, +0.000] | +0.117 [+0.016, +0.347] |
| α* | stellar mass | +0.43 [+0.30, +0.55] | -0.02 [-0.09, +0.05] | 0.166 / 0.157 | +0.006 [+0.000, +0.014] | +0.073 [-0.019, +0.176] |

The held-out link is the share of anchors with t = 0 winning on half B among those with Γ < 0 on half A, minus that
share among the rest: pooled +0.118 [+0.027, +0.156] at α = 100 and +0.076 [+0.033, +0.151] at α\*. Pooled, the
Spearman correlation of the label minus that of the permutation is +0.492 [+0.421, +0.557] at α = 100 and
+0.479 [+0.388, +0.559] at α\* (bar B5, held at both). The share below one standard error in both halves is
+0.008 [+0.005, +0.011] and +0.004 [+0.002, +0.007] (bar B6, not held at either: it needed more than 0.025).

So Γ's variation from anchor to anchor is real and reproduces across independent halves (Spearman 0.33 to 0.62,
against −0.04 to +0.04 for the permuted label). A negative Γ at one anchor is not something the data can confirm. Γ is negative on a
half at 6 to 19% of anchors, but where it is negative on one half it is negative on the other only 17 to 46% of the
time, and strongly negative in both almost never. The draft's sentence "a single Γ < 0 proves nothing" is the right
one.

**Where Γ parts from t = 0 winning.** On the full patch with the full fit, the share of anchors negative for each link
of the chain from the whole-K condition to the exact data-side one:

| penalty | label | Γ (whole K) | Γ_S (shape term) | Γ_S weighted by the patch's spread | D (data side) | absorbed term / SST, median |
|---|---|---|---|---|---|---|
| α = 100 | magnitude | 0.078 | 0.086 | 0.090 | 0.025 | +0.00370 |
| α = 100 | redshift | 0.100 | 0.102 | 0.103 | 0.008 | +0.00930 |
| α = 100 | smooth fraction | 0.051 | 0.068 | 0.102 | 0.103 | -0.00589 |
| α = 100 | stellar mass | 0.127 | 0.133 | 0.148 | 0.037 | +0.01006 |
| α* | magnitude | 0.096 | 0.100 | 0.105 | 0.039 | -0.00190 |
| α* | redshift | 0.043 | 0.043 | 0.053 | 0.010 | +0.00173 |
| α* | smooth fraction | 0.031 | 0.047 | 0.084 | 0.018 | -0.00802 |
| α* | stellar mass | 0.131 | 0.133 | 0.109 | 0.039 | +0.00368 |

Each link changes one thing. Going from the whole K to the shape term changes the sign at 0.4 to 2.5% of anchors.
Weighting the same tensors by the patch's actual spread of chart coordinates, in place of equally, changes the
negative share by −2.4 to +3.7 points. The last step, from the tensors to the exact data-side sums, is where Γ and
"t = 0 wins" part: the data side also counts the part of the readout's error that the bend absorbs beyond the
label's chart curvature: the linear mismatch between the label and the base readout, which meets q through the
patch's third moments, and the base readout's own curvature on the data beyond the sphere term. That absorbed term is positive at the median for magnitude, redshift and stellar
mass at α = 100, where t = 0 wins three to twelve times less often than Γ is negative. For smooth fraction it is
negative and the two shares meet.

**What it does not show.** The HC2 standard error is an estimate; if it is too small the 0.025 bound is too loose,
not too tight, so the null on single anchors stands.

**Reviewer point served.** The OLS concern again, and the draft's limit on Γ: the anchor-level Γ is reproducible as a ranking and
not as a sign.

## 3. Physics by neighbourhood type (part 3)

**What we measured.** For each anchor the mean over its neighbours of the catalogue's r-band magnitude, photometric
redshift and smooth fraction: the neighbourhood's type, since single-galaxy curvature does not reproduce. Then the
top minus the bottom third of anchors by each of the three, for the floor-corrected mismatch, Γ, the capture
Γ / ‖Hess y‖² (denoised; scale-free) and the held-out share of t = 0 wins, on the full patch: 24 cells per quantity.
The neighbourhoods are mixed, so their means span little: the tercile cuts are 18.16 and 18.37 in magnitude, 0.180
and 0.206 in redshift, 0.724 and 0.786 in smooth fraction.

Intervals excluding zero, of 24: floor-corrected mismatch 13, Γ 9, capture 10, t = 0 share 4. The raw mismatch and Γ
move with the label's own spread in the patch, as forecast, and say little about geometry. Capture moves more than
we forecast, by up to a tenth:

- in fainter neighbourhoods the probe captures more of magnitude's curvature at α = 100 (+0.104 [+0.065, +0.151]),
  and in higher-redshift ones more of magnitude's and smooth fraction's (+0.050 and +0.074);
- in smoother neighbourhoods it captures more of magnitude, smooth fraction and stellar mass at α = 100 (+0.098,
  +0.072, +0.067) and of stellar mass at α\* (+0.091 [+0.018, +0.175]);
- in higher-redshift neighbourhoods it captures less of redshift (−0.036 [−0.058, −0.017] at α = 100,
  −0.057 [−0.092, −0.005] at α\*) and of stellar mass at α\* (−0.092 [−0.160, −0.034]).

Removal wins more often for smooth fraction at α = 100 in fainter, higher-redshift and smoother neighbourhoods
(+0.234, +0.135, +0.292), and the t = 0 share moves little elsewhere.

**What it does not show.** Which galaxies or image features carry the curvature; a cause (fainter and higher-redshift
neighbourhoods are also the noisier ones); other encoders. 24 cells per quantity means one or two intervals could
exclude zero by chance.

**Reviewer point served.** The second reviewer's physics question, at neighbourhood level: how well the probe follows a label's
curvature depends modestly on the kind of galaxies in the neighbourhood, by up to a tenth of the label's curvature,
best in smooth and faint neighbourhoods and worst for redshift at high redshift.

## 4. The shrinkage behind t\* > 1 at α = 100 (part 4)

**What we measured.** Theory report A's Proposition 6 numbers, recomputed and stored. The calibration slope is the
least-squares slope of y on the paper's out-of-fold prediction. w is the full ridge fit at α = 100 and at the median
fold penalty (0.316 for all four labels). At each anchor we split w into its part in the top 16 principal directions
of the patch and the rest, w_T and w_N, and took the median over anchors of the norm at α\* over the norm at
α = 100. The same in the decoder's tangent frame.

| label | calibration slope α = 100 / α* | ‖w_N‖ shrinks by (patch PCA / decoder) | ‖w_T‖ shrinks by (PCA / decoder) | sd of X w shrinks by | share of ‖w‖ normal to the chart, α = 100 / α* (PCA) |
|---|---|---|---|---|---|
| magnitude | 1.334 / 1.010 | 5.90 / 5.52 | 1.36 / 1.43 | 1.40 | 0.77 / 0.98 |
| redshift | 1.323 / 1.006 | 6.57 / 5.91 | 1.57 / 1.61 | 1.40 | 0.74 / 0.98 |
| smooth fraction | 1.280 / 1.007 | 5.91 / 5.78 | 1.17 / 1.28 | 1.34 | 0.85 / 0.99 |
| stellar mass | 1.323 / 1.006 | 6.52 / 5.99 | 1.54 / 1.65 | 1.42 | 0.78 / 0.98 |

Report A's slopes, its w_N and w_T shrinkage (5.9, 6.6, 5.9, 6.5 and 1.4, 1.6, 1.2, 1.5) and its normal shares (98%
at α\*, 74 to 85% at α = 100) come back to the digits it printed. Its "the predictions shrink by 1.3" does not: the
standard deviation of X w shrinks by 1.34 to 1.42. The 1.3 matches the calibration slopes, so report A probably meant
those; the definition is the suspect, not the run. The decoder's frame tells the same story, with w_N shrinking 5.5
to 6.0 times.

**Why it makes sense.** On a thin manifold the directions normal to the local chart carry the least variance, so
ridge shrinks w_N about six times as much as the tangent part. The probe's bending K is built from w_N alone, so at
α = 100 the bend is shrunk more than the readout, and the scale t\* that best fits the patch rises above one.

**What it does not show.** That shrinkage accounts for t\*'s exact level; t\* also carries how closely the decoder's
quadratic reproduces the probe's own normal readout.

**Reviewer point served.** The draft's Appendix C paragraph "Why t\* > 1 at α = 100", which states the argument and
can now cite these numbers. The eight weight vectors are in the record (`weights`), so the notebook recomputes the
table from the local embeddings.

## Forecasts against outcomes

| forecast (PREREGISTRATION.md) | outcome | verdict |
|---|---|---|
| base rate of t = 0 wins on B: 3 to 15% at α = 100, 2 to 8% at α* | 0.8 to 11.7%; 1.2 to 4.9% | redshift below the range at both |
| twins' base rate under the labels' in at least 3 of 4 | 4 of 4 at α = 100; 3 of 4 at α* | held |
| pooled Δ +0.08 (+0.03 to +0.14) at α = 100, +0.05 (+0.01 to +0.10) at α* | +0.066, +0.038 | held |
| B1 holds: 75% at α = 100, 60% at α* | not held at α = 100 (lower end −0.001), held at α* | half |
| B2 holds, twins' pooled Δ within ±0.04 of 0: 70%, 50% | twins +0.009, +0.030; B2 not held at either | failed |
| B3 holds, random pooled Δ within ±0.03 of 0: 70%, 55% | random −0.025, −0.005; B3 held at α = 100 only | half |
| per label, interval above zero: smooth fraction 85%, magnitude and stellar mass 50%, redshift 25% at α = 100; 30 to 45% each at α* | none of four at α = 100 (magnitude's and redshift's lower ends are +0.000); magnitude only at α* | failed for smooth fraction |
| same-half Δ larger than the honest one (80%) | +0.096 against +0.066, +0.068 against +0.038 | held |
| reverse split within 0.04 of the forward one (75%) | +0.074 against +0.066, +0.030 against +0.038 | held |
| B4, the probe-free version: 30%, 25% | not held at either | held as forecast |
| B5, Γ reproduces beyond the permutation (90%) | held at both | held |
| B6, Γ negative beyond noise (35%) | not held at either | held as forecast |
| held-out link +0.05 to +0.20 pooled, interval above zero: 70%, 55% | +0.118 [+0.027, +0.156], +0.076 [+0.033, +0.151] | held |
| chain: Γ_S within 0.05 of Γ in every cell | within 0.017 | held |
| chain: the spread-weighted share between Γ_S and D in at least 5 of 8 cells (50%) | in 2 of 8 | failed |
| physics: capture within ±0.05 in most cells, at most 6 of 24 intervals excluding zero (60%) | 10 of 24 | failed |
| physics: at most 4 of 24 t = 0 intervals excluding zero (65%) | 4 | held |

## Departures from the pre-registration

- The within-patch permutation draws from the stream [20261116, anchor position, label index], and the linear twins'
  residual order from [20261115, label index]. The pre-registration names [20261116, anchor position] and the seed
  20261115 only; the label index keeps each label's draw separate. No statistic's definition changes.
- After the run, the code review found two slips in the summary code, both fixed before this README was finished:
  the base rate of t = 0 wins on half B was first computed only over anchors with a defined half-A alignment (the
  pre-registration means all anchors with a defined outcome), and the weighted median returned the lower of the two
  middle values at even counts. The first moved the base-rate columns and two forecast verdicts above (both
  forecasts now hold); the second moved some medians of section 3 in the third decimal. No bar changed.

## Compute

The remote compute server ("the pod"), CPU only, 8 threads, `nice 5`, inside tmux, from a `git archive` of `c61740c` under
`/path/to/data/effdim/cp-review-exps/` (the only directory written). Inputs checked by sha256 against the
provenance values before the run. Wall time 21 minutes, of which 12 were the cold start: the CLI's
runner thread policy imported torch from the Ceph-backed venv (the process sat in IO wait, then went on; the commands
now take no thread policy and never import torch). The pod footprint is 38 MB (the 33 MB code archive, which holds
the committed geom-control arrays the gate reads, and the 5.4 MB records). `df -h /path/to/data` showed 14 GB free
before and after.
