# Real labels by band of decoder bending (stage R1), ViT-B

This stage measures how much of a real label's curvature the paper's linear probe reads, and whether it reads more
where the embedding surface bends strongly. Stage K (`../planted-k/`) asked the same for labels we planted. Here each
of the paper's four real labels on ViT-B is read next to a linear twin, a stand-in that is linear in the embedding.

At the tuned penalty the probe captures 0.58 to 0.64 of a real label's curvature and 0.95 to 0.99 of its twin's. It
captures 0.65 to 0.72 in the 16 most strongly bent patterns and 0.47 to 0.52 in the 36 most weakly bent ones. So the
real labels have curvature that the tuned probe does not read, and the probe reads less of it where the surface bends
weakly. An internal review had forecast that the labels would sit on their twins; none of the four does.

The design, the gate and the predictions were committed in `PREREGISTRATION.md` before any real label was read. The
record names the code commit and the sha256 of the pre-registration (`f8e51dd4…f05314b3`); the commits are in the
private research repository (`curvature-experiment/README.md`, "Published edits"). The run opened the label table
once, after the gate had passed.

- Command: `python -m curvyprobes real-r1` (`src/curvyprobes/experiments/real_r1.py`, `real_r1_inputs.py`,
  `real_r1_fit.py`, `real_r1_summary.py`). Inputs, commands and run times are under "Reproducing" and "Compute"; the
  full run took 10.2 minutes on 8 CPU threads.
- `TABLE.md` holds every number below, written by `make_table.py` from `records/`; `make_figures.py` writes
  `figures/`.
- `curvature-experiment/notebooks/10.3_real_labels_stage_r1_replication.ipynb` reruns the label-free part and
  recomputes every real-label number from the records.

## Terms

- An **anchor** is one of 512 held-out ViT-B galaxies, the committed draw. Its **patch** is its 2,048 nearest
  neighbours in the embedding. A neighbour's **chart coordinates** are its 16 coordinates in the decoder's tangent
  plane at the anchor.
- At each anchor the decoder's in-sphere second fundamental form gives 136 **bending patterns**, ranked from strongest
  to weakest. A **band** is a range of ranks. The **strong band** is the 16 strongest patterns and the **weak band**
  the 36 weakest.
- The **probe** is ridge regression on the 768 embedding coordinates, out of fold on the paper's five folds. The
  **fixed penalty** is α = 100. The **tuned penalty** α\* is 0.316 on ViT-B.
- The **curvature** of a function on a patch is the Hessian of its least-squares quadratic in the chart coordinates,
  written in the basis of the 136 patterns. We fit it separately on two random halves of the patch, A and B: h for the
  label, κ for the probe's out-of-fold prediction.
- The **capture** of a band is Σ (κ_A h_B + κ_B h_A)/2 ÷ Σ h_A h_B over the anchors and the band's patterns, that is,
  the regression coefficient of the probe's curvature on the label's. The two halves' fitting errors are independent,
  so the label's fitting noise does not inflate the denominator. A label that its probe reproduces reads 1.
- The capture equals **alignment** ÷ **size**. The alignment is the share of the label's curvature energy that is of
  the probe's kind. The size is how much larger the label's curvature is than the probe's along the probe's own
  pattern.
- A **linear twin** is the label's tuned ridge fit on all its rows plus independent Gaussian noise, scaled so that the
  twin's out-of-fold R² at the tuned penalty equals the label's. There are eight draws. A twin is linear in the
  embedding, so all of its curvature in the chart comes from the surface bending. **One twin draw against the
  others** is the capture of one draw minus that of the other seven pooled. It shows what "label minus twin" looks
  like for a label that is a twin.
- An **interval** is the 2.5 to 97.5 percentile range of a block bootstrap over the anchors with 32 blocks.

## The pre-registered statements

The run marks each statement once per label; the ids are the ones in the record and in `TABLE.md`. P and F are the
pre-registration's predictions and falsifiers, O1 and O2 our own forecasts, G the gate.

| id | statement | mag_r | photo_z | smooth_fraction | stellar_mass |
|---|---|---|---|---|---|
| G | the gate: near least squares a linear target reads 1 | held (once, before the labels) | | | |
| P1 | the twin's capture, strong band minus weak band, fixed penalty, has an interval above zero | held, 0.095 | held, 0.060 | held, 0.129 | held, 0.036 |
| F3 | falsifier: that interval includes zero or lies below | not met | not met | not met | not met |
| P2 | the twin at the tuned penalty reads within [0.90, 1.10] and its two bands differ by at most 0.10 | held, 0.954 | held, 0.984 | held, 0.987 | held, 0.959 |
| F4 | falsifier: label minus twin at the tuned penalty has an interval that includes zero in all three views | not met | not met | not met | not met |
| O1 | ours: label minus twin over all patterns, tuned penalty, lies below zero | held, −0.322 | held, −0.408 | held, −0.408 | held, −0.319 |
| O2 | ours: the contrast of label minus twin, strong band minus weak band, lies above zero | held, 0.218 | held, 0.167 | held, 0.167 | held, 0.230 |

The internal review gave F4 low confidence of being met; it was not met for any label. The pre-registration calls a
difference between a label and its twin established only when its interval excludes zero and it lies outside the range
of one twin draw against the others. By that rule O2 is established for mag_r, smooth_fraction and stellar_mass and
not for photo_z (see "Where the shortfall sits").

## The gate: a linear label reads 1

The gate targets are linear functions of the embedding along 8 principal and 8 random directions, each with four noisy
copies at the real labels' noise level, probed near least squares. There the probe reproduces a linear function, so
the capture must be 1.

| targets | all patterns | strong band | weak band |
|---|---|---|---|
| noise-free | 1.000 | 1.000 | 1.000 |
| noisy | 1.011 [1.003, 1.020] | 1.007 [0.997, 1.016] | 1.015 [0.996, 1.031] |

Both are within the tolerances fixed in advance (0.05 and 0.10). The one part in a hundred left on the noisy targets is
real: a probe's out-of-fold prediction for a row is fitted on four fifths of that row's neighbours and keeps a little
of their noise. A label and its twin carry the same amount.

Near least squares the capture is 1 in any basis, so the gate does not test the pattern basis or the order of the
bands. That order rests on the spectra check, on stage K, and on the fixed-penalty rows of the next table.

## What a linear label reads

The capture of each label's eight twin draws pooled, at both penalties:

| | mag_r | photo_z | smooth_fraction | stellar_mass |
|---|---|---|---|---|
| tuned, all patterns | 0.954 [0.940, 0.968] | 0.984 [0.962, 1.004] | 0.987 [0.966, 1.009] | 0.959 [0.939, 0.980] |
| tuned, strong band / weak band | 0.959 / 0.946 | 0.986 / 0.994 | 0.981 / 0.948 | 0.955 / 0.984 |
| fixed, all patterns | 0.323 [0.313, 0.333] | 0.314 [0.299, 0.330] | 0.345 [0.326, 0.366] | 0.306 [0.289, 0.327] |
| fixed, strong band / weak band | 0.364 / 0.269 | 0.361 / 0.301 | 0.403 / 0.274 | 0.341 / 0.305 |

At the tuned penalty the probe reads a linear label's curvature almost whole, in both bands. At the fixed penalty it
reads about a third, and reads the strong band better than the weak band (P1: 0.04 to 0.13, every interval above
zero; for stellar_mass, [0.002, 0.071], by 0.002). The penalty shrinks the weight most along the directions the weakly
bent patterns need. Since a twin's curvature comes from the bending by construction, this says nothing yet about a
real label.

## The real labels read below their twins

Tuned penalty. The difference between label and twin has its interval from resampling the same blocks of anchors for
both.

| | mag_r | photo_z | smooth_fraction | stellar_mass |
|---|---|---|---|---|
| label, all patterns | 0.632 [0.588, 0.670] | 0.575 [0.524, 0.634] | 0.579 [0.551, 0.612] | 0.640 [0.594, 0.697] |
| label − twin, all patterns | −0.322 [−0.362, −0.284] | −0.408 [−0.471, −0.347] | −0.408 [−0.445, −0.364] | −0.319 [−0.360, −0.266] |
| one twin draw against the others, all patterns | −0.030 to +0.039 | −0.052 to +0.031 | −0.042 to +0.059 | −0.048 to +0.061 |
| alignment, label / twin | 0.73 / 1.00 | 0.74 / 1.00 | 0.72 / 1.02 | 0.76 / 0.99 |
| size, label / twin | 1.16 / 1.04 | 1.28 / 1.02 | 1.24 / 1.03 | 1.18 / 1.03 |

For every label the shortfall is 5 to 8 times the largest gap between one twin draw and the others. So a real label is
more than a linear function of the embedding plus noise. Alignment and size are point values without intervals. About
a quarter of a label's curvature energy is not of the probe's kind (alignment 0.72 to 0.76), and no rescaling of the
probe's curvature would reach it. Along its own pattern the probe bends too little: the label's curvature there is
1.16 to 1.28 times the probe's.

At the fixed penalty the label reads 0.16 to 0.20 and its twin 0.31 to 0.35, so the label stays below its twin by 0.12
to 0.16.

This run does not show why the curvature goes unread, or whether another linear probe could read it. The tuned probe
is optimal in squared error over all rows, not in curvature captured, and only the fixed and tuned probes were scored.
The run fits no local probes, so it cannot tell apart the two explanations in section 10 of `PREREGISTRATION.md`: one
weight shared by all neighbourhoods, or curvature that no linear function of the embedding has. Stage K measured the
cost of one weight on planted labels, and `../local-probes/` fits local probes on these labels.

## Where the shortfall sits

The label's capture in each of eight bands, strongest first, then the strong and weak bands and the contrast
T = (label − twin in the strong band) − (label − twin in the weak band). Tuned penalty:

| | mag_r | photo_z | smooth_fraction | stellar_mass |
|---|---|---|---|---|
| eight bands, ranks 1, 2–4, 5–8, 9–16, 17–32, 33–64, 65–100, 101–136 | 0.72, 0.74, 0.71, 0.69, 0.66, 0.58, 0.53, 0.48 | 0.69, 0.69, 0.58, 0.64, 0.58, 0.53, 0.50, 0.49 | 0.81, 0.67, 0.61, 0.61, 0.55, 0.51, 0.48, 0.47 | 0.76, 0.71, 0.72, 0.69, 0.61, 0.60, 0.60, 0.52 |
| strong band, label / twin | 0.714 / 0.959 | 0.650 / 0.986 | 0.673 / 0.981 | 0.719 / 0.955 |
| weak band, label / twin | 0.483 / 0.946 | 0.491 / 0.994 | 0.473 / 0.948 | 0.518 / 0.984 |
| contrast T | 0.218 [0.133, 0.310] | 0.167 [0.093, 0.237] | 0.167 [0.075, 0.280] | 0.230 [0.175, 0.301] |
| T for one twin draw against the others | −0.078 to +0.100 | −0.241 to +0.189 | −0.157 to +0.152 | −0.253 to +0.080 |

![Capture by band, label against twin](figures/capture_by_band.png)

The twins are flat across the bands. The labels fall from about 0.7 to 0.8 in the strongest pattern to about 0.5 in
the weakest 36. T is 0.17 to 0.23 with its interval above zero for all four labels. It lies outside the twin draws'
range for mag_r and stellar_mass, and for smooth_fraction by a small margin (0.167 against a range up to 0.152). For
photo_z it lies inside (0.167 against 0.189), so there we do not call it established.

A label whose own curvature is spread evenly over the 136 patterns would also give this sign, because a linear
function's curvature concentrates in the strong patterns. The pre-registration left that reading open, so we looked at
where the unread curvature lies. Its cross-fit energy per pattern is the energy of label minus probe, HH − 2N + KK. In
units of the label's mean energy per pattern, at the tuned penalty:

| ranks | 1 | 2–4 | 5–8 | 9–16 | 17–32 | 33–64 | 65–100 | 101–136 |
|---|---|---|---|---|---|---|---|---|
| mag_r: label | 8.58 | 5.83 | 3.76 | 2.11 | 1.22 | 0.85 | 0.53 | 0.34 |
| mag_r: not in the probe | 1.61 | 0.75 | 0.69 | 0.50 | 0.35 | 0.28 | 0.20 | 0.15 |
| photo_z: not in the probe | 1.56 | 0.80 | 0.80 | 0.47 | 0.46 | 0.30 | 0.21 | 0.14 |
| smooth_fraction: not in the probe | 1.55 | 0.86 | 0.65 | 0.54 | 0.54 | 0.33 | 0.20 | 0.13 |
| stellar_mass: not in the probe | 1.31 | 0.80 | 0.55 | 0.44 | 0.44 | 0.27 | 0.15 | 0.14 |

It is not spread evenly. A strongly bent pattern holds about ten times the unread energy of a weakly bent one, while
the label's own energy falls by a factor of 25 to 50. As a share of the label's energy the unread part is 0.17 to 0.22
in the strong band and 0.41 to 0.46 in the weak band. In absolute terms most of it sits in the middle ranks: 26 to 28%
in the 16 strongest patterns, 58 to 63% in ranks 17 to 100, 11 to 14% in the 36 weakest.

![Curvature energy per pattern by band](figures/energy_by_band.png)

This does not show that bending strength is the cause, because the bands differ in more than strength. Stage K found
that the curvatures a local probe cannot read lie along chart directions where the patch is thin, and that the
decoder's ranking captures only part of that.

So the pre-registration's hypothesis, that the surface's bending limits what a linear probe reads of a label's
curvature, holds in the form the bands can test: more is read where the surface bends strongly, established for three
labels (smooth_fraction by a small margin) and not for photo_z. The penalty is a separate limit, gone at α\*. All of
this is an association across bands of one decoder on one encoder.

## Checks on the instrument

- **Spectra.** The stored geometry on the remote server gives the committed ii-rank spectra to a median relative
  difference of 2 × 10⁻⁸. The run stops otherwise.
- **The probe is the paper's.** For each label the out-of-fold predictions equal the paper's code path to 9 × 10⁻¹³ of
  the label's standard deviation, and the out-of-fold R² at the tuned penalty equals the committed value to four
  decimals (0.6645, 0.6666, 0.6746, 0.6397).
- **Anchors.** The draw equals the committed anchors. All 512 entered for mag_r and smooth_fraction, 509 for photo_z
  and stellar_mass, where three anchors had fewer than 1,024 neighbours with a finite label.
- **Denominators.** The lower bound of every pooled denominator is at least 0.57 of its value, for every label, twin,
  penalty and view, so every view can be read.
- **Dress rehearsal** (`rehearsal.py`, `records/rehearsal/`, label-free, on the real embeddings at all 512 anchors).
  The committed code reproduces exactly the rehearsal with stand-in labels in the pre-registration's second
  clarification, which lists its results. A stand-in that is linear in the embedding sits on its twin (label − twin
  +0.009 [−0.047, 0.062]), and stand-ins with a planted quadratic sit below it.
- **Two codes.** The repository code and the pilot's scratch code agree at the same anchors to 10⁻⁷ for the
  noise-free sums. The remote server (stored geometry and the parquet) and the workstation (decoder weights and the
  sealed embeddings) give the same 8-anchor gate to three decimals.
- **Known answers** (`tests/unit/experiments/test_real_r1_*.py`). On a synthetic sheet a linear label reads 1, and a
  label with a planted quadratic the sheet does not bend in reads |K|²/(|K|² + γ²|H|²), with and without noise.

## Limitations

- The intervals are a little narrow. In the rehearsal the 95% interval of a twin draw against the others held zero in
  84 of 96 cases. The label-minus-twin differences are several interval widths from zero, so they do not depend on
  this. The contrast for photo_z does, and so does P1 for stellar_mass, whose interval clears zero by 0.002.
- "Curvature" means what a quadratic in 16 chart coordinates on 2,048 neighbours holds. Signal off the chart, which
  the tuned probe reads and a chart quadratic cannot, is outside both sums. An independent check puts it at 0.05 to
  0.22 of the probe's local R².
- "Bending strength" is the decoder's ranking of its own patterns. The internal review measured a cosine of 0.58 to
  0.68 between the decoder's curvature and the data's.
- The twin's noise is Gaussian, equal across rows and independent of the embedding. A real label's residual is none of
  these. The twin matches how much the probe leaves unexplained, not how that residual is structured.
- Every capture carries the leak of about one part in a hundred from the gate. A label and its twin share it.
- One encoder, one decoder seed, one patch size, one chart dimension. The runner takes the other four encoders by
  name. Decoder seeds 1 and 2, a chart that does not use the decoder, a probe refitted without each anchor's
  neighbours (which removes the leak), and more than eight twin draws were not run.

## Reproducing

    # label-free, on a machine with the embeddings and the decoder weights (about 4 minutes for 64 anchors)
    python -m curvyprobes real-r1 --encoder vit_base --stage gate --anchors 0:64 \
      --embeddings <record store>/physics_embeddings_ecb80982ad81fd93.npz \
      --decoder-weights <decoder_d16_seed0.pt> --out <directory> --threads 8

    # the full run, on the remote CPU server, from an archive of the commit
    python -m curvyprobes real-r1 --encoder vit_base --stage all --commit <commit> --threads 8 \
      --embeddings /path/to/data/EffDim/sweep-out/hf/physics/vit_base_test.parquet --embedding-column vit_base_galaxies \
      --geometry /path/to/data/EffDim/sweep-out/geometry/vit_base/09_probe_facing_geometry_d16_seed0.npz \
      --label-table /path/to/data/effdim/labels_Smith42_galaxies_v2.0_test.parquet \
      --out /path/to/data/effdim/cp-real-r1/out

    python curvature-experiment/results/real-r1/make_table.py
    python curvature-experiment/results/real-r1/make_figures.py

The label table stayed on the remote server. The command opens it only for `--stage all`, only on all anchors, and
only after the gate and the probe check have passed.

`records/real_r1_vit_base_d16.jsonl` has an `environment` row (commit, input hashes, constants), a `gate` row and its
mark, a `label` row and six marks per label, and a `done` row. `records/real_r1_vit_base_d16.npz` holds, per anchor and
view, the three cross-fit sums for each label, its linear part and each twin draw, the gate's sums, and the bootstrap
counts. Neither holds a label value or anything per row.

## Compute

| run | where | wall |
|---|---|---|
| full run: spectra check, gate, four labels, 512 anchors | remote server CPU, 8 threads | 10.2 min |
| 8-anchor gate check of the deployed commit, cold start | remote server CPU, 8 threads | 14.5 min, 12 of them imports and the parquet read |
| dress rehearsal with stand-in labels, 512 anchors | workstation, 8 threads | 21 min |
| label-free pilot and gate, scratch code | workstation, 6 threads | about 35 min |

No GPU. On the remote server the run wrote about 6.5 MB, only under `/path/to/data/effdim/cp-real-r1/`.
