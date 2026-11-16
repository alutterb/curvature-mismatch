# Denoising the label Hessian: does the H/K gap survive, and do the partials?

The label Hessian H = Hess_M y is a least-squares quadratic fitted to noisy labels, so its squared norm carries a noise
floor. This stage removes that floor three ways and asks whether the gap between H and the probe's curvature
K = pf_full = ⟨w_N, II⟩ survives, and whether the negative partials of ‖H‖ with local R² survive. The three ways:

- **cross-fit**: the product ⟨A,B⟩ = ⟨Hess_A y, Hess_B y⟩_g of quadratics fitted on two random halves of each patch,
  whose independent noise drops out in expectation;
- **φ**: a SiLU MLP of the label (trained on 80% of the rows with early stopping on the other 20%), whose Hessian
  replaces the label's;
- **analytic floor**: the floor tr(W Σ_qq) estimated from the single full fit's residuals, homoscedastic or HC2
  (Appendix B, Eq. `eq:floor`).

Five encoders x two probes (alpha = 100 and alpha*) x four labels, d = 16, the stored decoder geometry, 512 anchors,
2,048-neighbour patches. `python -m curvyprobes probe-facing-split --xfit-product --phi-hessian --floor-correction`
wrote the records in `records/` (code `0c319a9`). Every number below is in `TABLE.md`, whose header defines each
column; in this directory, run

    python -m curvyprobes hess-denoise-report records/*.jsonl --out TABLE.md

The paper reports these runs as additional analyses in Appendix B; `paper/generate/hess_floor_table_gen.py` writes its
Table `tab:floor` from `records/`. No table, claim bar, alpha rule or pre-committed choice was touched by these runs,
and the plain outputs of `probe-facing-split` are byte-identical with the new flags off.

## Result

About half of ‖H‖² is fitting noise. Removing it shrinks the H/K ratio by a third but does not close it.

The negative association between ‖H‖ and local R² is a noise artefact for smooth_fraction and stellar_mass by both
denoisers. For mag_r the two disagree. Cross-fit says noise artefact (0 of 5 encoders keep a †-negative partial at
either probe). φ keeps a †-negative partial on DINOv3 (−0.25) and ViT-L (−0.23) at alpha = 100 and on DINOv3 (−0.22)
at alpha*. For photo_z the negative partial survives denoising: by φ on 5 of 5 encoders at alpha = 100 and 3 of 5 at
alpha*, by cross-fit on 3 of 5 at alpha = 100 and 2 of 5 at alpha*. ViT-L photo_z at alpha* is a sign disagreement
with a † (φ −0.29 †, cross-fit +0.02).

The cross-fit nulls are not a power artefact (section 3b). The plain partials of the same 1,024-point half fits are
more negative than the full-patch ones in 38 of 40 cells, and keep every † of the full-patch column.

The analytic floor correction (section 5) reproduces the cross-fit from the single full fit. The HC2-corrected norm
agrees with ⟨A,B⟩ to within 5% in the median of every cell (ρ 0.79 to 0.93 per anchor). It gives the same H/K (4.5
and 1.9) and the same † count in 33 of 40 partial cells. The local noise variance σ_q² itself is negatively associated
with local R² with † in 40 of 40 cells, which is the mechanism of the artefact.

On the probe side, the gain Γ = 2⟨H,K⟩ − ‖K‖² is positive at 61 to 97% of anchors. But K at its best scale explains
only 6 to 45% of the denoised Hessian's squared norm (denoised cos 0.18 to 0.67). So the probe bends the right way
but far too little.

## 1. The noise floor

The halves are those of `--hessian-xfit`: one permutation per anchor from seed 20260913, half size 1,024 of the 2,048
neighbours (each record's environment row holds `xfit_seed` and `half`).

- Noise share, the median over anchors of 1 − ⟨A,B⟩/‖H_full‖²: 0.45 to 0.66 across the 20 encoder x label cells
  (median 0.51); share of the anchor sums 0.48 to 0.72.
- Negative products at 0 to 7% of anchors (median 3%), so the signal part is well above its own sampling noise.
- ‖H‖ does not depend on the probe, so the 40 cells in `TABLE.md` are 20 distinct Hessian cells seen against two K's.
- The half-patch norm (each 1,024-point half fitted alone, the two halves averaged per anchor) is 1.24 to 1.36 times
  the full-patch norm (median 1.27), close to the sqrt(1 + noise share) = 1.20 to 1.29 that a floor doubling when the
  points halve would give.

## 2. The H/K gap shrinks but stays

Ratio of medians, H over K:

| probe | half-patch (1,024 points) | plain (2,048) | cross-fit | φ |
|---|---|---|---|---|
| alpha = 100 | 5.8 to 14.0 (median 8.4) | 4.6 to 11.0 (median 6.6) | 3.2 to 7.5 (median 4.5) | 4.2 to 9.2 (median 5.6) |
| alpha* | 2.9 to 4.7 (median 3.8) | 2.3 to 3.7 (median 2.9) | 1.6 to 2.5 (median 1.9) | 1.9 to 3.1 (median 2.4) |

Cross-fit over plain is 0.59 to 0.73 (median 0.67) in every cell, that is sqrt(1 − noise share), as the floor model
predicts. On the ViT-B alpha = 100 anchors, ‖H‖ 111 against ‖K‖ 18.6 becomes 79 (cross-fit) or 91 (φ) against 18.6,
so the ratio goes from 6.0 to 4.2 or 4.9 (and 7.5 on the 1,024-point halves). Most of the gap is real curvature of
the label.

## 3. The negative partials with local R²

Density-controlled partial Spearman (multi-scale controls, Freedman-Lane p, 32-block cluster bootstrap, 2,000
resamples); "†" means the bootstrap interval excludes zero. Counts of encoders (of 5) whose partial is negative with †:

| probe | label | plain ‖H‖ (2,048) | plain ‖H‖ half-patch (1,024) | noise energy | cross-fit ⟨A,B⟩ | ‖Hess φ‖ |
|---|---|---|---|---|---|---|
| alpha = 100 | mag_r | 3 | 5 | 5 | 0 | 2 |
| alpha = 100 | photo_z | 5 | 5 | 5 | 3 | 5 |
| alpha = 100 | smooth_fraction | 0 | 0 | 0 | 0 | 0 |
| alpha = 100 | stellar_mass | 0 | 0 | 0 | 0 | 0 |
| alpha* | mag_r | 2 | 3 | 4 | 0 | 1 |
| alpha* | photo_z | 4 | 4 | 5 | 2 | 3 |
| alpha* | smooth_fraction | 1 | 1 | 1 | 0 | 0 |
| alpha* | stellar_mass | 1 | 1 | 1 | 0 | 0 |

The noise energy ‖H_full‖² − ⟨A,B⟩ carries the plain negative association in every cell where one exists (5 of 5 †
for mag_r and photo_z at alpha = 100). With it removed, the cross-fit product has no † negative for mag_r,
smooth_fraction or stellar_mass on any encoder or probe. At alpha = 100 the mag_r cross-fit partials are −0.08 to
+0.09; at alpha* they are positive with † on ViT-B, CLIP-B and ConvNeXt-B (+0.13 to +0.17).

φ does not clear mag_r. ‖Hess φ‖ keeps a † negative partial on DINOv3 (−0.25) and ViT-L (−0.23) at alpha = 100 and on
DINOv3 (−0.22) at alpha*, where cross-fit reads −0.06, −0.08 and +0.02. photo_z keeps a † negative partial on 3 of 5
encoders by cross-fit and 5 of 5 by φ at alpha = 100 (ViT-B −0.22 / −0.25, DINOv3 −0.27 / −0.44, ConvNeXt-B
−0.27 / −0.31), and on 2 of 5 by cross-fit and 3 of 5 by φ at alpha*.

The mismatch columns (Δ = Hess_M y − K) follow the Hessian columns in every cell (mismatch φ for mag_r: DINOv3
−0.30 † and ViT-L −0.20 † at alpha = 100, DINOv3 −0.33 † at alpha*). So the reading "the probe disagrees with the
label where the fit is poor" becomes "the label Hessian is noisier where the fit is poor" for smooth_fraction and
stellar_mass by both denoisers, and for mag_r by cross-fit.

### 3b. The halving control

The cross-fit product uses two 1,024-point fits, so its nulls could come from the smaller fits (more noise, less
power) instead of from the cancellation. The control computes the plain ‖Hess y‖_g and ‖Hess y − K‖_g of each half fit
on its own (half A, half B and their per-anchor mean) and runs the same partials on them (`‖H‖ half mean / A / B` and
`mismatch half mean` in `TABLE.md`).

Halving makes the association stronger. The half-mean partial is more negative than the full-patch partial in 38 of 40
cells (shift −0.11 to +0.02, median −0.04). It keeps every † of the full-patch column and adds three (mag_r on CLIP-B
and ConvNeXt-B at alpha = 100, on ViT-B at alpha*): 19 † negatives against 16 plain, 5 cross-fit and 11 φ. The two
halves share their mean's † status in 37 of 40 cells. The exceptions are CLIP-B mag_r alpha = 100, ViT-B mag_r alpha*
and CLIP-B stellar_mass alpha = 100, so two of the three † that halving adds rest on one half only. The mismatch
half-mean partial is likewise more negative than the full-patch mismatch in 38 of 40 cells.

So the cross-fit null for mag_r, smooth_fraction and stellar_mass comes from the cancellation of the floor, and the
floor's negative association with local R² grows as the floor does when the patch shrinks.

## 4. Where cross-fit and φ agree

- Spearman between ⟨A,B⟩ and ‖Hess φ‖² per anchor: 0.54 to 0.85 (median 0.72); cross-fit over φ medians 0.76 to 0.91.
- cos(Hess φ, Hess y) is 0.72 to 0.88. cos(Hess φ, Hess y fitted on the rows φ never saw) is 0.29 to 0.42, and the
  cosine of that held-out fit with the full-row fit is 0.41 to 0.49 (`cos_holdout_y_vs_full_p25_p50_p75` in the
  records). These two numbers do not settle whether φ memorises the label, since the full-row fit contains the
  held-out rows and is not an independent reference. By the rule used here (φ counts as a denoised label only if the
  first cosine is at least as high as the second), φ fails in all 40 cells.
- φ held-out R² 0.695 to 0.794 (train 0.737 to 0.868) against ridge OOF 0.477 to 0.588 (alpha = 100) or 0.640 to
  0.725 (alpha*).
- φ sits between plain and cross-fit on H/K in 40 of 40 cells: its Hessian keeps some of φ's own fitting residue,
  while cross-fit is the unbiased one for the squared norm. φ's partials are the more negative of the two in 49 of 80
  cells. The 31 exceptions are spread over the labels (stellar_mass 11, mag_r 10, smooth_fraction 6, photo_z 4). In 26
  of them φ is positive or zero, the mag_r ones all on CLIP-B, ViT-B and ConvNeXt-B. In the other 5 both methods are
  negative with φ the less negative (ViT-B photo_z alpha* −0.24 † against −0.26 †, the rest without †).
- Sign disagreements where one method has † (5 of 80 partial cells): CLIP-B mag_r (φ positive †, cross-fit −0.05 to
  −0.07; the Hessian and mismatch columns at alpha = 100 and the mismatch column at alpha*), DINOv3 mag_r alpha* and
  ViT-L photo_z alpha* (φ negative †, cross-fit +0.02). With the alpha = 100 mag_r cells of section 3, these are the
  cells where the two denoisers disagree on mag_r.

## 5. The analytic floor correction and the probe-side columns

E‖Ĥ‖²_W − ‖H̄‖²_W = tr(W Σ_qq), with W the Gram matrix of the g-norm in the packed quadratic coordinates
(`gnorm_gram`), so the floor can be subtracted from the one full fit instead of being cancelled by the split. Two
estimates per anchor: the homoscedastic σ_q²τ (σ_q² = RSS/(n − p) of the label's local quadratic,
τ = tr(W [(AᵀA)⁻¹]_qq) a design quantity) and the HC2 sandwich Σ_i r_i²/(1 − l_ii) m_iᵀW m_i. Over the 20 distinct
Hessian cells (`TABLE.md` section 4):

- Noise share (median over anchors of floor/‖H‖²): 0.39 to 0.60 (median 0.48) homoscedastic, 0.45 to 0.65 (median
  0.52) HC2, against 0.45 to 0.66 (median 0.51) by cross-fit. HC2 is above the homoscedastic floor by 0.00 to 0.08 of
  ‖H‖², because the label noise is heteroscedastic within a patch, and within −0.015 to +0.028 of the cross-fit share.
- The corrected squared norm is negative at 0 to 2% of anchors (homoscedastic) and 0 to 3% (HC2; the most, 2.7%, on
  DINOv3 stellar_mass), against 0 to 7% negative cross-fit products, so the analytic estimate is the less noisy one.
- The label's local quadratic residual is 38 to 61% of the local label variance (median over anchors of RSS/(n·lv),
  σ_q² normalised by n). The local quadratic explains about half of the label's variance in a 2,048-neighbour patch.
- The bound RSS/n ≤ (1 − R²)·lv (`TABLE.md`'s "P2 bound", σ_q² normalised by n) holds at 98 to 100% of anchors at
  alpha = 100. It needs the probe to be locally quadratic; section 5d shows why it fails at alpha*. With the n − p
  normalisation σ_q² = RSS/(n − p) the bound carries a factor (1 − p/n), 0.925 at p/n = 153/2048.

### 5a. The H/K ratio by every estimate

Ratio of medians, H over K (the plain, cross-fit and φ columns repeat section 2):

| probe | plain (2,048) | ‖H‖ − floor (homoscedastic) | ‖H‖ − floor (HC2) | cross-fit | φ |
|---|---|---|---|---|---|
| alpha = 100 | 4.6 to 11.0 (median 6.6) | 3.5 to 7.4 (median 4.8) | 3.3 to 7.4 (median 4.5) | 3.2 to 7.5 (median 4.5) | 4.2 to 9.2 (median 5.6) |
| alpha* | 2.3 to 3.7 (median 2.9) | 1.7 to 2.5 (median 2.0) | 1.6 to 2.5 (median 1.9) | 1.6 to 2.5 (median 1.9) | 1.9 to 3.1 (median 2.4) |

On the ViT-B alpha = 100 mag_r anchors of section 2, ‖H‖ 111 becomes 83 (homoscedastic) or 79 (HC2) against ‖K‖ 18.6,
with the cross-fit at 79 and φ at 91. The HC2 correction and the cross-fit product agree on the ratio in every cell,
so the surviving gap is the same by two estimators that fail in different ways (the cross-fit if the halves are not
independent, HC2 if the leverage formula is wrong).

### 5b. Agreement of the analytic correction with the cross-fit product

`TABLE.md` section 6, per anchor within each of the 20 cells:

- Spearman between ‖H‖² − floor and ⟨A,B⟩: 0.78 to 0.92 (median 0.84) homoscedastic, 0.79 to 0.93 (median 0.85) HC2.
- Ratio of medians, corrected over ⟨A,B⟩: 0.98 to 1.17 (median 1.10) homoscedastic, 0.95 to 1.04 (median 1.00) HC2.
  The homoscedastic floor is too small by about a tenth of the signal; HC2 removes that bias.
- Spearman between the analytic floor and the cross-fit noise energy ‖H_full‖² − ⟨A,B⟩: 0.83 to 0.94 (homoscedastic)
  and 0.85 to 0.94 (HC2); HC2 floor over noise energy medians 0.98 to 1.07 (median 1.04).
- The partials (section 5c): the HC2-corrected norm and ⟨A,B⟩ have the same sign in 36 of 40 cells (the four
  exceptions are all within ±0.04 of zero, none with †) and the same † status in 33 of 40; the shift HC2 − cross-fit
  is −0.09 to +0.08 (median −0.02). The seven † disagreements are same-sign partials of the same size whose
  intervals fall on either side of zero (CLIP-B photo_z alpha = 100: HC2 −0.20 †, cross-fit −0.14; ViT-B photo_z
  alpha = 100: −0.22 against −0.22 †; ViT-B stellar_mass alpha = 100: +0.13 against +0.14 †; CLIP-B mag_r and
  stellar_mass, ConvNeXt-B mag_r and ViT-B photo_z at alpha*: ±0.01 to 0.02 apart).

### 5c. Partials with local R² of the new columns

Same partial Spearman as section 3, on the floor-correction columns. `TABLE.md` section 5 gives every partial of all
18 columns, and its count table gives, per label and probe, how many of the five encoders are negative or positive
with †.

The corrected norm clears mag_r, smooth_fraction and stellar_mass of every † negative, as the cross-fit did. photo_z
keeps the negative association at alpha = 100 (HC2 on CLIP-B −0.20, ConvNeXt-B −0.29, DINOv3 −0.35; the homoscedastic
version adds ViT-B −0.24) and on DINOv3 alone at alpha* (−0.36).

σ_q² is negatively associated with local R² with † in 40 of 40 cells (−0.47 to −0.84), the floor σ_q²τ in only 24 of
40. The design factor τ varies within a cell: its own partial with local R² runs from −0.55 to +0.10, † negative in
three cells (`floor.partials.tau` in the records). So the floor's ranking across anchors is not σ_q²'s alone. The 40 of
40 states the artefact directly, conditional on the local-label-variance control that every partial here carries: the
label's residual after its local quadratic is larger where the probe fits worse.

Among the probe-side columns (⟨H,K⟩, Γ, Γ_S, denoised cos, capture) the only † negatives are single stellar_mass cells
of ⟨H,K⟩ (DINOv3 −0.14 at alpha = 100, CLIP-B −0.15 at alpha*) and of Γ and Γ_S (CLIP-B −0.20 at alpha*). The
best-scale residual 1 − cos² is one minus a squared alignment, so its 12 † negatives are the alignment's positives. For
mag_r, Γ is positive with † on 3 of 5 (alpha = 100) and 4 of 5 (alpha*) encoders and the denoised cos on 3 and 2: the
probe is better aligned with the denoised Hessian where it fits well. The quadratic-mismatch SSE share is positive with
† in 31 of 40 cells and the probe's off-quadratic share in 28 of 40: where the fit is good, more of what is left is
curvature mismatch, not label noise.

### 5d. Probe gain, scale-free comparisons and the SSE decomposition

Floor-free probe-side functionals, medians over anchors per cell:

| probe | Γ > 0 share of anchors | capture Γ/‖H‖²_HC2 | denoised cos ⟨H,K⟩/(‖H‖_HC2 ‖K‖) | best-scale residual 1 − cos² |
|---|---|---|---|---|
| alpha = 100 | 0.61 to 0.95 (median 0.91) | 0.03 to 0.19 (median 0.11) | 0.18 to 0.54 (median 0.40) | 0.71 to 0.94 (median 0.84) |
| alpha* | 0.66 to 0.97 (median 0.90) | 0.09 to 0.38 (median 0.28) | 0.39 to 0.67 (median 0.55) | 0.55 to 0.85 (median 0.70) |

Γ = 2⟨H,K⟩_g − ‖K‖²_g is positive exactly where adding the probe's bending lowers the quadratic part of the patch
error. It is positive at most anchors in every cell, so the probe bends in the right direction. Γ_S (with
K_S = pf_tan) is within 0.83 to 1.06 of Γ. But capture = 1 − ‖H − K‖²/‖H‖² on the corrected norm says K at its own
scale removes only 3 to 19% (alpha = 100) or 9 to 38% (alpha*) of the denoised Hessian's squared norm. Even at the
best scalar rescaling the probe leaves 55 to 94% of it (cos² 0.06 to 0.45). The highest captures are smooth_fraction
at alpha* (0.35 to 0.38 on ConvNeXt-B, ViT-L and ViT-B), the lowest stellar_mass at alpha* (0.09 to 0.10 on DINOv3 and
CLIP-B). These columns sit next to the primary mismatch ‖H − K‖_g and do not replace it. Read scale-free, the primary
mismatch is mostly a size gap, not a direction gap, and the size gap stays after the floor is removed.

The SSE decomposition (Appendix B) splits the probe's local out-of-fold SSE exactly into the label residual after its
best local quadratic (RSS = (n − p) σ_q²), the probe's off-quadratic part, their cross term and the projected mismatch
by block (constant, linear, quadratic); the shares sum to one. Medians over anchors across the 20 cells per probe:

| probe | label residual | probe off-quadratic | cross | constant | linear | quadratic mismatch | RSS/n ≤ (1 − R²) lv holds |
|---|---|---|---|---|---|---|---|
| alpha = 100 | 0.69 to 0.79 (median 0.76) | 0.01 to 0.04 | −0.14 to −0.04 | 0.01 to 0.05 | 0.09 to 0.22 | 0.10 to 0.15 (median 0.12) | 0.98 to 1.00 |
| alpha* | 0.96 to 1.55 (median 1.12) | 0.20 to 0.71 | −1.43 to −0.32 | 0.00 | 0.02 to 0.04 | 0.09 to 0.12 (median 0.11) | 0.04 to 0.63 (median 0.19) |

At alpha = 100 the probe is locally quadratic to within 1 to 4% of its SSE. Three quarters of its local error is
label noise the quadratic cannot fit, and at most about an eighth is quadratic (curvature) mismatch, with the constant
and linear blocks the rest. That eighth is an upper bound, because the fitted label quadratic carries noise. The
residual bound holds almost everywhere.

At alpha* the tuned ridge probe is far from locally quadratic. 20 to 71% of its SSE is off-quadratic and the cross
term with the label residual is large and negative, so the probe fits the label's non-quadratic residual inside the
patch and the label-residual share exceeds one. The residual bound assumes a locally quadratic ŷ and does not apply
there (it holds at 4 to 63% of anchors). The quadratic-mismatch share is at most about a tenth at both probes, with
the same upper-bound caveat.

## What this does not establish

- The cross-fit identity needs the two halves' noise to be independent. Neighbours shared through the common anchor and
  the 2,048-neighbour overlap between halves break that mildly, in the direction of overstating the signal.
- φ's held-out R² is an early-stopping choice on the same 20%, so it is optimistic by a few hundredths. The
  leakage-free comparator is the held-out-rows cosine, and that comparator does not settle memorisation (section 4).
- The analytic floor assumes the label's local residuals are uncorrelated across neighbours (HC2 allows their variance
  to change) and that the local quadratic is the right mean model. Agreement with the cross-fit to 5% in the median
  does not show the quadratic mean model is adequate, since both estimators count what the chart quadratic does not
  fit as floor.
- Γ, capture and the denoised cos use the HC2-corrected norm as the denominator, which is NaN at the 0 to 3% of
  anchors where the corrected squared norm is not positive. Those anchors are dropped from the medians and partials of
  the scale-free columns only.
- The SSE decomposition reads the probe as a local quadratic. At alpha* that reading fails (section 5d), so the
  label-residual and cross shares at alpha* describe how far the probe is from quadratic, not how much of its error is
  label noise.

## Code version and compute

The records carry `repo_head` `0c319a9`, a commit of the development branch before it was rebased. The branch head's
`src/` differed from it only in docstrings, the delimiter row and the "P2 bound" label (header and section text) of
`reports/hess_floor.py`, and the removal of the never-recorded `floor_hc3` key from `geometry/algebra.py`. None of these
changes a recorded number, so `TABLE.md` was regenerated with the branch head. An earlier run without the floor flag
gave byte-identical plain, cross-fit, half and φ values, except φ on CLIP-B mag_r alpha*, which differs at about 1e-7
relative from PyTorch's threaded reductions.

The ten runs ran on a remote CPU server, 8 threads each:

| run | wall | core-hours (upper bound = wall x threads) |
|---|---|---|
| ViT-B alpha = 100 then alpha* (first, alone) | 53.3 and 37.3 min | 7.1 and 5.0 |
| other eight (two tmux streams of 8) | 29.6 to 34.0 min each, except the first run of each stream (62.9 and 65.5 min, cold caches); 163 min total wall | 3.9 to 8.7 each, 42.5 total |

That is 54.5 core-hours as the upper bound for the ten runs. CPU time was not measured (the server has no
`/usr/bin/time`); the quadratic fits and permutation loops are largely single-threaded numpy, so the true CPU time is
well under the bound. The floor pass is one more least-squares solve per anchor with two right-hand sides; the 18
extra partials with 2,000 block-bootstrap resamples each take most of the time.
