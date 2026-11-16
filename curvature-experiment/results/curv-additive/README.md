# Adding the decoder's curvature term to the probe: the additive test

Does the decoder's curvature term add held-out accuracy when we keep the whole probe and put the term on top? At the
tuned penalty it does not, in five encoders. At α = 100 it does, and a linear twin of each label gains as much, so what
it buys back there is the bending the penalty took.

This directory brings the 2026-11-11 pod run into the repository (it was first written up in an internal report).
The numbers are unchanged; the code that produced them is now in the package.
It answers a reviewer's question about the intervention from the other side: the intervention replaces the probe's
normal readout by the curvature term, this test adds the term to the readout.

- Pre-registration as written before any label was read (2026-11-11 14:18 UTC, addendum 14:35 UTC):
  `PREREGISTRATION.md`.
- Summaries, one per encoder and fold design: `summaries/<encoder>_{nested,oof}.json` (every number below; nested is
  the primary design). Run records `records/curv_additive_<encoder>.jsonl`.
- Code: `python -m curvyprobes curv-additive` (`src/curvyprobes/experiments/curv_additive.py`, numerics in
  `curv_additive_fit.py`) wrote the per-anchor Gram matrices on the pod; `python -m curvyprobes curv-additive-analyse`
  (`curv_additive_analyse.py`) turned them into the summaries on the workstation.
- The numbers the paper cites: `python paper/generate/additive_gen.py` (guard test `paper/tests/test_additive_gen.py`).
- Known-answer check: `tests/unit/experiments/test_curv_additive_known_answer.py`.

## What was measured

At each of the 512 ViT-B anchors (and the same draw for DINOv3, CLIP-B, ConvNeXt-B and ViT-L) we took the 2,048
nearest neighbours. The probe's weight splits there into a tangent, a radial and an in-sphere normal part w_S. The
decoder's in-sphere second fundamental form turns w_S into the bending the probe inherits, and evaluated at a
neighbour's chart coordinates u it gives the curvature term q(x) = ½⟨w_S, II^S⟩(u, u). On the sheet x·w_S equals q to
second order, so q is the part of the probe's own normal readout that the decoder's geometry accounts for.

The operation, per label: cut the finite rows into the paper's five folds; for fold f fit ridge on the other four;
compute q for every neighbour from that fold's weight; on the neighbours outside fold f regress the probe's residual
on q with an intercept, which gives γ; score the neighbours inside fold f with and without γ q. The gain is the drop
in squared error summed over the five folds, over the patch's total sum of squares: a change in local R² on rows that
fitted nothing. "Per anchor" fits a γ at every anchor; "shared" fits one γ per label and fold for all anchors.

Two kinds of label with nothing to find went through the same pipeline: a linear twin of each label (its ridge fit
plus its residuals in a random order) and two isotropic linear labels.

## The numbers

Ranges over the 20 encoder-label cells unless a line says ViT-B (from `python paper/generate/additive_gen.py`):

| | α = 100 | α* |
|---|---|---|
| gain, a γ per anchor | +0.009 to +0.023 | +0.0002 to +0.0025, with 26 to 52% of the γ's negative |
| the same as a share of what tuning the penalty gains | 4 to 13% | -- |
| gain, one γ per label | -- | at most +0.0003, at most 0.84% of the local affine floor on ViT-B |
| linear twins | +0.005 to +0.024 (a γ per anchor); with one γ per label 0 of 20 cells above the twin, 7 below | at most +0.00003 (one γ per label) |
| real minus twin, a γ per anchor, ViT-B | +0.003 to +0.008 | -- |
| rescaling the probe's normal readout per anchor instead | -- | 2 to 16 times the curvature term's per-anchor gain |

## Why it makes sense

The curvature term is already in the probe: on the data q and x·w_S have cosine 0.41 to 0.44 on ViT-B at α*. So γ
only changes the weight on the part of the normal readout that the sheet's bending accounts for. Least squares leaves
the residual orthogonal to what it fitted, up to the penalty (Appendix E's identity ⟨r, X_c P w⟩ = α‖Pw‖²). At
α = 100 the right side is large, the residual still points along the fitted normal readout, and γ q buys part of it
back, for a real label and for its linear twin alike. At α* the right side is near zero and so is γ. What the tuned
probe leaves in the chart points along other normal directions than w_S, and one γ cannot turn w_S.

## What it does not show

- Other decoders: one sheet (16 latents, width 250, seed 0).
- Other normal weights: the feature is the probe's own ⟨w_S, II^S⟩. A free chart quadratic per anchor holds over half
  the affine floor in cross-fitted terms on ViT-B (report section 7) and loses on held-out rows at this patch size.
- Zero: at α* the result is below the pre-registered bars, not zero; ViT-B redshift's one-γ gain is above zero and
  above its twin's, at 0.84% of the floor.
- Independence across encoders: the five share galaxies and labels.

## Provenance

Remote compute server ("the pod"), 2026-11-11, CPU only, torch never imported, 8 threads per run. Inputs and their
sha256 are in each record's environment row; they equal `curvature-experiment/results/geom-control/inputs.SHA256SUMS`. Checks that passed before any number was read
(internal report, section 14): every out-of-fold R² equals the committed alpha-select record to 6e-15; at α = 100 the run's
all-out-of-fold vectors reproduce the committed geom-control `oof:S_model` and `oof:S` arrays to 4e-13 relative at
every anchor in all five encoders; the known-answer check on a quadratic graph passed seven of seven. The 78 MB
per-encoder arrays stayed on the pod and are not published.

Brought into the package on 2026-11-15: the runner and the analysis are the scripts that ran, with type annotations,
the runner split into `curv_additive.py` and `curv_additive_fit.py`, the thread setting moved to `threadpoolctl`, the
analysis's copy of `stats.block_weights` replaced by the package function it copied, and the geometry copy and the
known-answer check turned into unit tests. Run on ViT-B's arrays copied back from the pod,
`python -m curvyprobes curv-additive-analyse --npz curv_additive_vit_base.npz --floor-dir results/floor` with
`--committed-npz <geom-control alpha100 npz>` (nested design) and without it (`--design oof`) reproduces
`summaries/vit_base_nested.json` and `summaries/vit_base_oof.json` bit for bit (largest relative difference 0 over
every number).
