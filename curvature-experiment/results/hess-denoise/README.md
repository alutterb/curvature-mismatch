# Denoising the label Hessian: does the H/K gap survive, and do the partials?

The label Hessian H is a least-squares quadratic fitted to noisy labels, so its squared norm carries a noise floor. This
stage removes the floor in three ways. It then asks two questions: whether the gap between H and the probe's curvature K
survives, and whether the negative partial correlations of ‖H‖ with local R² survive.

About half of ‖H‖² is fitting noise. Removing it shrinks the H/K ratio by a third, so most of the gap is real curvature
of the label. The negative association of ‖H‖ with local R² is a noise artefact for smooth_fraction and stellar_mass by
both denoisers, and for mag_r by cross-fit; φ keeps it for mag_r on two encoders. For photo_z it survives on 3 of 5
encoders by cross-fit and 5 of 5 by φ at alpha = 100. The label's own noise variance is lower where the probe fits well,
with the interval excluding zero in 40 of 40 cells, and that is the mechanism of the artefact. The analytic floor,
computed from the single full fit, reproduces the cross-fit to within 5% in the median of every cell. On the probe side,
the probe bends the right way at most anchors but far too little.

The paper reports these runs as additional analyses in Appendix B, and `paper/generate/hess_floor_table_gen.py` writes
its Table `tab:floor` from `records/`. No table, claim bar, alpha rule or pre-committed choice was touched by these
runs.

## Commands, inputs and run time

Five encoders x two probes (alpha = 100 and alpha*) x four labels, d = 16, the stored decoder geometry, 512 anchors,
2,048-neighbour patches. `python -m curvyprobes probe-facing-split --xfit-product --phi-hessian --floor-correction`
wrote the records in `records/` (code `0c319a9`). With the new flags off, the plain outputs of `probe-facing-split` are
byte-identical to before. Every number below is in `TABLE.md`, whose header defines each column; in this directory, run

    python -m curvyprobes hess-denoise-report records/*.jsonl --out TABLE.md

The ten runs used a remote CPU server, 8 threads each, 29.6 to 65.5 min of wall time per run, at most 54.5 core-hours in
all (wall time x threads; CPU time was not measured). The records carry `repo_head` `0c319a9`, a development commit from
before a rebase. `TABLE.md` was regenerated at the branch head, whose `src/` differed only in docstrings, report labels
and a never-recorded key, none of which changes a recorded number. An earlier run without the floor flag gave
byte-identical plain, cross-fit, half and φ values, except φ on CLIP-B mag_r alpha*, which differs at about 1e-7
relative because of PyTorch's threaded reductions.

## Terms

- **H and K.** H = Hess_M y is the Hessian of the label's local quadratic in the decoder chart, fitted on an anchor's
  2,048 neighbours. K = pf_full = ⟨w_N, II⟩ is the probe's curvature, the normal part of its weight contracted with the
  decoder's second fundamental form. Norms are in the metric g. The mismatch is Δ = Hess_M y − K.
- **Noise floor and noise share.** Fitting noise adds a positive amount to ‖H‖² in expectation. The noise share is the
  median over anchors of the part of ‖H‖² that is floor.
- **Cross-fit ⟨A,B⟩.** Fit the quadratic on two random halves of the patch (1,024 points each) and take the product
  ⟨Hess_A y, Hess_B y⟩_g. The two halves' noise is independent and drops out in expectation. The noise energy is
  ‖H_full‖² − ⟨A,B⟩. The halves are those of `--hessian-xfit`: one permutation per anchor from seed 20260913 (each
  record's environment row holds `xfit_seed` and `half`).
- **φ.** A SiLU MLP of the label, trained on 80% of the rows with early stopping on the other 20%. Its Hessian replaces
  the label's.
- **Analytic floor.** E‖Ĥ‖²_W − ‖H̄‖²_W = tr(W Σ_qq), so the floor can be estimated from the residuals of the single
  full fit and subtracted (Appendix B, Eq. `eq:floor`). Here W is the Gram matrix of the g-norm in the packed quadratic
  coordinates (`gnorm_gram`). The homoscedastic estimate is σ_q²τ, with σ_q² = RSS/(n − p) the residual variance of the
  label's local quadratic and τ = tr(W [(AᵀA)⁻¹]_qq) a design quantity. The HC2 estimate is the sandwich Σ_i
  r_i²/(1 − l_ii) m_iᵀW m_i, which allows the noise variance to change within a patch.
- **Partials and †.** A partial is the density-controlled partial Spearman correlation with local R² (multi-scale
  density controls, Freedman-Lane p, 32-block cluster bootstrap with 2,000 resamples). "†" means the bootstrap interval
  excludes zero.
- **Probe-side quantities.** The gain Γ = 2⟨H,K⟩_g − ‖K‖²_g is positive exactly where adding the probe's bending lowers
  the quadratic part of the patch error. Γ_S uses K_S = pf_tan in place of K. Capture = 1 − ‖H − K‖²/‖H‖² is the share
  of ‖H‖² that K removes at its own scale. The denoised cos is ⟨H,K⟩/(‖H‖_HC2 ‖K‖); 1 − cos² is what K leaves at its
  best scalar rescaling.
- **Cells.** One encoder, label and probe: 40 in all. ‖H‖ does not depend on the probe, so the 40 cells hold 20 distinct
  Hessian cells, each seen against two K's.

## 1. The noise floor

- The noise share by cross-fit (1 − ⟨A,B⟩/‖H_full‖²) is 0.45 to 0.66 across the 20 encoder x label cells (median 0.51).
  As a share of the anchor sums it is 0.48 to 0.72.
- The cross-fit product is negative at 0 to 7% of anchors (median 3%), so the signal is well above its own sampling
  noise.
- The half-patch norm (each 1,024-point half fitted alone, the two averaged per anchor) is 1.24 to 1.36 times the
  full-patch norm (median 1.27). A floor that doubles when the points halve would give sqrt(1 + noise share) = 1.20 to
  1.29.
- The analytic floor gives a noise share of 0.39 to 0.60 (median 0.48) homoscedastic and 0.45 to 0.65 (median 0.52) HC2.
  HC2 is above the homoscedastic floor by 0.00 to 0.08 of ‖H‖², because the label noise is heteroscedastic within a
  patch, and within −0.015 to +0.028 of the cross-fit share.
- The corrected squared norm is negative at 0 to 2% of anchors (homoscedastic) and 0 to 3% (HC2; the most, 2.7%, on
  DINOv3 stellar_mass), against 0 to 7% negative cross-fit products. So the analytic estimate is the less noisy one.
- The label's residual after its local quadratic is 38 to 61% of the local label variance (median over anchors of
  RSS/(n·lv)). The local quadratic explains about half of the label's variance in a 2,048-neighbour patch.

## 2. The H/K gap shrinks but stays

Ratio of medians, H over K:

| probe | half-patch (1,024 points) | plain (2,048) | ‖H‖ − floor (homoscedastic) | ‖H‖ − floor (HC2) | cross-fit | φ |
|---|---|---|---|---|---|---|
| alpha = 100 | 5.8 to 14.0 (median 8.4) | 4.6 to 11.0 (median 6.6) | 3.5 to 7.4 (median 4.8) | 3.3 to 7.4 (median 4.5) | 3.2 to 7.5 (median 4.5) | 4.2 to 9.2 (median 5.6) |
| alpha* | 2.9 to 4.7 (median 3.8) | 2.3 to 3.7 (median 2.9) | 1.7 to 2.5 (median 2.0) | 1.6 to 2.5 (median 1.9) | 1.6 to 2.5 (median 1.9) | 1.9 to 3.1 (median 2.4) |

Cross-fit over plain is 0.59 to 0.73 (median 0.67) in every cell. That is sqrt(1 − noise share), as the floor model
predicts. On the ViT-B mag_r anchors at alpha = 100, ‖H‖ 111 against ‖K‖ 18.6 becomes 79 by cross-fit, 79 by HC2, 83 by
the homoscedastic floor and 91 by φ, so the ratio goes from 6.0 to 4.2 (cross-fit) or 4.9 (φ), and is 7.5 on the
1,024-point halves. HC2 and cross-fit agree on the ratio in every cell. They fail in different ways (cross-fit if the
halves are not independent, HC2 if the leverage formula is wrong), so the surviving gap does not rest on one estimator.

## 3. The negative partials with local R²

Counts of encoders (of 5) whose partial is negative with †:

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

The noise energy carries the plain negative association in every cell where one exists (5 of 5 † for mag_r and photo_z
at alpha = 100). With it removed, the cross-fit product has no † negative for mag_r, smooth_fraction or stellar_mass on
any encoder or probe. The mag_r cross-fit partials are −0.08 to +0.09 at alpha = 100; at alpha* they are positive with †
on ViT-B, CLIP-B and ConvNeXt-B (+0.13 to +0.17).

φ does not clear mag_r. ‖Hess φ‖ keeps a † negative partial on DINOv3 (−0.25) and ViT-L (−0.23) at alpha = 100 and on
DINOv3 (−0.22) at alpha*, where cross-fit reads −0.06, −0.08 and +0.02. photo_z keeps a † negative partial on 3 of 5
encoders by cross-fit and 5 of 5 by φ at alpha = 100 (ViT-B −0.22 / −0.25, DINOv3 −0.27 / −0.44, ConvNeXt-B −0.27 /
−0.31), and on 2 of 5 by cross-fit and 3 of 5 by φ at alpha*. ViT-L photo_z at alpha* is a sign disagreement with a † (φ
−0.29 †, cross-fit +0.02).

The mismatch columns follow the Hessian columns in every cell (mismatch φ for mag_r: DINOv3 −0.30 † and ViT-L −0.20 † at
alpha = 100, DINOv3 −0.33 † at alpha*). So for smooth_fraction and stellar_mass by both denoisers, and for mag_r by
cross-fit, the probe does not disagree more with the label where the fit is poor; the label Hessian is noisier there.

The analytic floor gives the same picture. The corrected norm clears mag_r, smooth_fraction and stellar_mass of every †
negative. photo_z keeps the negative association at alpha = 100 (HC2 on CLIP-B −0.20, ConvNeXt-B −0.29, DINOv3 −0.35;
the homoscedastic version adds ViT-B −0.24) and on DINOv3 alone at alpha* (−0.36). σ_q² is negatively associated with
local R² with † in 40 of 40 cells (−0.47 to −0.84), the floor σ_q²τ in only 24 of 40. The design factor τ varies within
a cell, and its own partial with local R² runs from −0.55 to +0.10, † negative in three cells (`floor.partials.tau` in
the records). So the floor's ranking across anchors is not σ_q²'s alone. The 40 of 40 states the artefact directly,
given the local-label-variance control that every partial here carries: the label's residual after its local quadratic
is larger where the probe fits worse. `TABLE.md` section 5 gives every partial of all 18 floor-correction columns and a
count table per label and probe of encoders negative or positive with †.

### The halving control

The cross-fit product uses two 1,024-point fits, so its nulls could come from the smaller fits (more noise, less power)
instead of from the cancellation. The control runs the same partials on the plain ‖Hess y‖_g and ‖Hess y − K‖_g of each
half fit alone (half A, half B and their per-anchor mean; `‖H‖ half mean / A / B` and `mismatch half mean` in
`TABLE.md`).

Halving makes the association stronger. The half-mean partial is more negative than the full-patch partial in 38 of 40
cells (shift −0.11 to +0.02, median −0.04). It keeps every † of the full-patch column and adds three (mag_r on CLIP-B
and ConvNeXt-B at alpha = 100, on ViT-B at alpha*), for 19 † negatives against 16 plain, 5 cross-fit and 11 φ. The two
halves share their mean's † status in 37 of 40 cells. The exceptions are CLIP-B mag_r alpha = 100, ViT-B mag_r alpha*
and CLIP-B stellar_mass alpha = 100, so two of the three † that halving adds rest on one half only. The mismatch
half-mean partial is likewise more negative than the full-patch mismatch in 38 of 40 cells. So the cross-fit null for
mag_r, smooth_fraction and stellar_mass comes from the cancellation of the floor, and the floor's negative association
with local R² grows as the floor does when the patch shrinks.

### Where cross-fit and φ agree

- The per-anchor Spearman between ⟨A,B⟩ and ‖Hess φ‖² is 0.54 to 0.85 (median 0.72); cross-fit over φ medians is 0.76 to
  0.91.
- cos(Hess φ, Hess y) is 0.72 to 0.88. cos(Hess φ, Hess y fitted on the rows φ never saw) is 0.29 to 0.42, and the
  cosine of that held-out fit with the full-row fit is 0.41 to 0.49 (`cos_holdout_y_vs_full_p25_p50_p75` in the
  records). These two numbers do not settle whether φ memorises the label, since the full-row fit contains the held-out
  rows and is not an independent reference. By the rule used here (φ counts as a denoised label only if the first cosine
  is at least as high as the second), φ fails in all 40 cells.
- φ's held-out R² is 0.695 to 0.794 (train 0.737 to 0.868), against ridge OOF 0.477 to 0.588 (alpha = 100) or 0.640 to
  0.725 (alpha*).
- φ sits between plain and cross-fit on H/K in 40 of 40 cells: its Hessian keeps some of φ's own fitting residue, while
  cross-fit is unbiased for the squared norm. φ's partials are the more negative of the two in 49 of 80 cells. The 31
  exceptions are spread over the labels (stellar_mass 11, mag_r 10, smooth_fraction 6, photo_z 4). In 26 of them φ is
  positive or zero, the mag_r ones all on CLIP-B, ViT-B and ConvNeXt-B. In the other 5 both are negative with φ the less
  negative (ViT-B photo_z alpha* −0.24 † against −0.26 †, the rest without †).
- In 5 of 80 partial cells the signs disagree and one method has †: CLIP-B mag_r (φ positive †, cross-fit −0.05 to
  −0.07; the Hessian and mismatch columns at alpha = 100 and the mismatch column at alpha*), DINOv3 mag_r alpha* and
  ViT-L photo_z alpha* (φ negative †, cross-fit +0.02). With the alpha = 100 mag_r cells above, these are the cells
  where the two denoisers disagree on mag_r.

## 4. The analytic floor against the cross-fit product

`TABLE.md` section 6, per anchor within each of the 20 cells:

- Spearman between ‖H‖² − floor and ⟨A,B⟩: 0.78 to 0.92 (median 0.84) homoscedastic, 0.79 to 0.93 (median 0.85) HC2.
- Ratio of medians, corrected over ⟨A,B⟩: 0.98 to 1.17 (median 1.10) homoscedastic, 0.95 to 1.04 (median 1.00) HC2. The
  homoscedastic floor is too small by about a tenth of the signal; HC2 removes that bias.
- Spearman between the analytic floor and the noise energy: 0.83 to 0.94 (homoscedastic) and 0.85 to 0.94 (HC2); HC2
  floor over noise energy medians 0.98 to 1.07 (median 1.04).
- Partials: the HC2-corrected norm and ⟨A,B⟩ have the same sign in 36 of 40 cells (the four exceptions are all within
  ±0.04 of zero, none with †) and the same † status in 33 of 40. The shift HC2 − cross-fit is −0.09 to +0.08 (median
  −0.02). The seven † disagreements are same-sign partials of the same size whose intervals fall on either side of zero
  (CLIP-B photo_z alpha = 100: HC2 −0.20 †, cross-fit −0.14; ViT-B photo_z alpha = 100: −0.22 against −0.22 †; ViT-B
  stellar_mass alpha = 100: +0.13 against +0.14 †; CLIP-B mag_r and stellar_mass, ConvNeXt-B mag_r and ViT-B photo_z at
  alpha*: ±0.01 to 0.02 apart).

## 5. The probe side

Medians over anchors per cell:

| probe | Γ > 0 share of anchors | capture Γ/‖H‖²_HC2 | denoised cos ⟨H,K⟩/(‖H‖_HC2 ‖K‖) | best-scale residual 1 − cos² |
|---|---|---|---|---|
| alpha = 100 | 0.61 to 0.95 (median 0.91) | 0.03 to 0.19 (median 0.11) | 0.18 to 0.54 (median 0.40) | 0.71 to 0.94 (median 0.84) |
| alpha* | 0.66 to 0.97 (median 0.90) | 0.09 to 0.38 (median 0.28) | 0.39 to 0.67 (median 0.55) | 0.55 to 0.85 (median 0.70) |

Γ is positive at most anchors in every cell, so the probe bends in the right direction, and Γ_S is within 0.83 to 1.06
of Γ. But capture on the corrected norm says K at its own scale removes only 3 to 19% (alpha = 100) or 9 to 38% (alpha*)
of the denoised Hessian's squared norm. Even at the best scalar rescaling the probe leaves 55 to 94% of it (cos² 0.06 to
0.45). The highest captures are smooth_fraction at alpha* (0.35 to 0.38 on ConvNeXt-B, ViT-L and ViT-B), the lowest
stellar_mass at alpha* (0.09 to 0.10 on DINOv3 and CLIP-B). These columns sit next to the primary mismatch ‖H − K‖_g and
do not replace it. Read scale-free, the primary mismatch is mostly a gap in size rather than direction, and the size gap
stays after the floor is removed.

Among the probe-side columns (⟨H,K⟩, Γ, Γ_S, denoised cos, capture) the only † negative partials are single stellar_mass
cells of ⟨H,K⟩ (DINOv3 −0.14 at alpha = 100, CLIP-B −0.15 at alpha*) and of Γ and Γ_S (CLIP-B −0.20 at alpha*). The
best-scale residual is one minus a squared alignment, so its 12 † negatives are the alignment's positives. For mag_r, Γ
is positive with † on 3 of 5 (alpha = 100) and 4 of 5 (alpha*) encoders and the denoised cos on 3 and 2, so the probe is
better aligned with the denoised Hessian where it fits well. The quadratic-mismatch SSE share is positive with † in 31
of 40 cells and the probe's off-quadratic share in 28 of 40: where the fit is good, more of what is left is curvature
mismatch rather than label noise.

### The SSE decomposition

The paper prints these shares in Section 4 and Appendix B. The probe's local out-of-fold SSE splits exactly into the label residual after its best local quadratic (RSS = (n − p)
σ_q²), the probe's off-quadratic part, their cross term, and the projected mismatch by block (constant, linear,
quadratic). The shares sum to one. The last column is the bound RSS/n ≤ (1 − R²)·lv, with σ_q² normalised by n
(`TABLE.md` calls it the "P2 bound"); with the n − p normalisation it carries a factor (1 − p/n), 0.925 at
p/n = 153/2048. Medians over anchors across the 20 cells per probe:

| probe | label residual | probe off-quadratic | cross | constant | linear | quadratic mismatch | RSS/n ≤ (1 − R²) lv holds |
|---|---|---|---|---|---|---|---|
| alpha = 100 | 0.69 to 0.79 (median 0.76) | 0.01 to 0.04 | −0.14 to −0.04 | 0.01 to 0.05 | 0.09 to 0.22 | 0.10 to 0.15 (median 0.12) | 0.98 to 1.00 |
| alpha* | 0.96 to 1.55 (median 1.12) | 0.20 to 0.71 | −1.43 to −0.32 | 0.00 | 0.02 to 0.04 | 0.09 to 0.12 (median 0.11) | 0.04 to 0.63 (median 0.19) |

At alpha = 100 the probe is locally quadratic to within 1 to 4% of its SSE. Three quarters of its local error is label
noise the quadratic cannot fit, and at most about an eighth is quadratic (curvature) mismatch, with the constant and
linear blocks the rest. That eighth is an upper bound, because the fitted label quadratic carries noise. The bound holds
at 98 to 100% of anchors.

At alpha* the tuned ridge probe is far from locally quadratic. 20 to 71% of its SSE is off-quadratic and the cross term
with the label residual is large and negative, so the probe fits the label's non-quadratic residual inside the patch and
the label-residual share exceeds one. The bound assumes a locally quadratic prediction and does not apply there (it
holds at 4 to 63% of anchors). The quadratic-mismatch share is at most about a tenth at both probes, with the same
upper-bound caveat.

## What this does not establish

- The cross-fit identity needs the two halves' noise to be independent. Neighbours shared through the common anchor and
  the 2,048-neighbour overlap between halves break that mildly, in the direction of overstating the signal.
- φ's held-out R² is an early-stopping choice on the same 20%, so it is optimistic by a few hundredths. The leakage-free
  comparator is the held-out-rows cosine, and that does not settle memorisation either.
- The analytic floor assumes the label's local residuals are uncorrelated across neighbours (HC2 lets their variance
  change) and that the local quadratic is the right mean model. Agreement with the cross-fit to 5% in the median does
  not show the quadratic mean model is adequate, since both estimators count what the chart quadratic does not fit as
  floor.
- Γ, capture and the denoised cos divide by the HC2-corrected norm, which is NaN at the 0 to 3% of anchors where the
  corrected squared norm is not positive. Those anchors are dropped from the medians and partials of the scale-free
  columns only.
- The SSE decomposition reads the probe as a local quadratic. At alpha* that reading fails, so the label-residual and
  cross shares there describe how far the probe is from quadratic, not how much of its error is label noise.
