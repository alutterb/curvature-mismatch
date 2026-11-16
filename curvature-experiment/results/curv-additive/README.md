# Adding the decoder's curvature term to the probe: the additive test

The paper's intervention replaces the probe's normal readout by the decoder's curvature term. This test keeps the whole
probe, adds the term on top, and asks whether held-out accuracy improves. At the tuned penalty α* it does not, in any of
five encoders. At α = 100 it does, but a linear twin of each label gains as much, so what the term buys back there is
the bending that the penalty removed.

## Terms

- **Anchor and patch.** One of the 512 ViT-B anchors (the same draw for DINOv3, CLIP-B, ConvNeXt-B and ViT-L) and its
  2,048 nearest neighbours.
- **Curvature term q.** At an anchor the probe's weight splits into a tangent, a radial and an in-sphere normal part
  w_S. The decoder's in-sphere second fundamental form II^S turns w_S into the bending the probe inherits. At a
  neighbour with chart coordinates u this gives q(x) = ½⟨w_S, II^S⟩(u, u). On the decoder's surface x·w_S equals q to
  second order, so q is the part of the probe's own normal readout that the decoder's geometry accounts for.
- **γ and the gain.** Per label, the finite rows of a patch are cut into the paper's five folds. For fold f we fit ridge
  on the other four and compute q for every neighbour from that fold's weight. On the neighbours outside fold f we
  regress the probe's residual on q with an intercept, which gives γ. We then score the neighbours inside fold f with
  and without γ q. The gain is the drop in squared error, summed over the five folds, divided by the patch's total sum
  of squares. It is a change in local R² on rows that fitted nothing.
- **Per anchor and shared.** "Per anchor" fits a γ at every anchor. "Shared" fits one γ per label and fold for all
  anchors.
- **Linear twin.** The label's ridge fit plus its residuals in a random order, a label with nothing to find. Two
  isotropic linear labels went through the same pipeline as a second such null.

## Files and commands

- `PREREGISTRATION.md`, written before any label was read (2026-11-11 14:18 UTC, addendum 14:35 UTC).
- `python -m curvyprobes curv-additive` (`src/curvyprobes/experiments/curv_additive.py`, numerics in
  `curv_additive_fit.py`) wrote the per-anchor Gram matrices on a remote CPU server, recorded in
  `records/curv_additive_<encoder>.jsonl`. `python -m curvyprobes curv-additive-analyse` (`curv_additive_analyse.py`)
  turned them into the summaries `summaries/<encoder>_{nested,oof}.json` on a workstation. Every number below is in the
  summaries; nested is the primary fold design.
- `python paper/generate/additive_gen.py` prints the numbers the paper cites (guard test
  `paper/tests/test_additive_gen.py`).
- `tests/unit/experiments/test_curv_additive_known_answer.py` is a known-answer check on a quadratic graph.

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

The curvature term is already in the probe: on ViT-B at α* the cosine between q and x·w_S on the data is 0.41 to 0.44.
So γ only changes the weight on the part of the normal readout that the surface's bending accounts for. Least squares
leaves the residual orthogonal to what it fitted, up to the penalty; the ridge identity is ⟨r, X_c P w⟩ = α‖Pw‖². At
α = 100 the right side is large, the residual still points along the fitted normal readout, and γ q buys part of it
back, for a real label and its linear twin alike. At α* the right side is near zero, and so is γ. What the tuned probe
leaves in the chart points along normal directions other than w_S, and one γ cannot turn w_S.

## What it does not show

- Other decoders. There is one (16 latents, width 250, seed 0).
- Other normal weights. The feature is the probe's own ⟨w_S, II^S⟩. In an internal report (not published), a free chart
  quadratic per anchor holds over half the affine floor in cross-fitted terms on ViT-B, and loses on held-out rows at
  this patch size.
- A zero effect. At α* the result is below the pre-registered bars, not zero. ViT-B redshift's one-γ gain is above zero
  and above its twin's, at 0.84% of the floor.
- Independence across encoders. The five share galaxies and labels.

## Provenance

The Gram matrices were computed on 2026-11-11, CPU only, with torch never imported and 8 threads per run. Each record's
environment row lists the inputs and their sha256, which equal
`curvature-experiment/results/geom-control/inputs.SHA256SUMS`. These checks passed before any number was read:

- every out-of-fold R² equals the committed alpha-select record to 6e-15;
- at α = 100 the run's all-out-of-fold vectors reproduce the committed geom-control `oof:S_model` and `oof:S` arrays to
  4e-13 relative at every anchor in all five encoders;
- the known-answer check passed seven of seven.

The 78 MB per-encoder arrays stayed on the server and are not published. The package code is the code that ran,
reorganised (type annotations, `threadpoolctl` for threads, the package's `stats.block_weights` in place of a copy). On
ViT-B's arrays, `python -m curvyprobes curv-additive-analyse --npz curv_additive_vit_base.npz --floor-dir results/floor`
with `--committed-npz <geom-control alpha100 npz>` (nested design) and without it (`--design oof`) reproduces
`summaries/vit_base_nested.json` and `summaries/vit_base_oof.json` bit for bit (largest relative difference 0 over every
number).
