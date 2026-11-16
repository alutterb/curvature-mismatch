# Real labels by band of decoder bending (stage R1), ViT-B

How much of a real label's curvature does the paper's linear probe read, and does it read more where the embedding
surface bends strongly? Stage K answered this for labels we wrote ourselves. This stage reads the paper's four real
labels on ViT-B, each next to a linear twin, after a gate that had to pass before any label was opened.

- Design, statistic, gate, predictions and falsifiers, fixed in advance: `PREREGISTRATION.md`.
- Every number below: `TABLE.md`, written by `make_table.py` from `records/`. Figures: `figures/`, by `make_figures.py`.
- A notebook that reruns the label-free part and recomputes every real-label number from the records:
  `curvature-experiment/notebooks/10.3_real_labels_stage_r1_replication.ipynb`.
- Code: `python -m curvyprobes real-r1` (`src/curvyprobes/experiments/real_r1.py`, `real_r1_inputs.py`,
  `real_r1_fit.py`, `real_r1_summary.py`).

**Result.** At the tuned penalty the probe captures 0.58 to 0.64 of a real label's curvature, where it captures 0.95
to 0.99 of the curvature of a label that is linear in the embedding. It captures 0.65 to 0.72 in the 16 most
strongly bent patterns and 0.47 to 0.52 in the 36 most weakly bent ones. So the real labels have curvature that the
tuned linear probe does not read, and the probe reads less of a label's curvature where the surface bends weakly.
The review forecast that the labels would sit on their twins. They do not, and that forecast failed for all four
labels.

## Terms

- **Anchor, patch.** ViT-B has 512 held-out anchor galaxies, the committed draw. A patch is an anchor's 2,048
  nearest neighbours in the embedding.
- **Chart coordinates.** The 16 coordinates of a neighbour in the decoder's tangent plane at the anchor.
- **Bending pattern, band.** At an anchor the decoder's in-sphere second fundamental form lists 136 patterns,
  strongest first. A band is a range of ranks. The **strong band** is the 16 strongest patterns, the **weak band**
  the 36 weakest.
- **Probe, penalty.** Ridge regression on the 768 embedding coordinates, out of fold on the paper's five folds. The
  **fixed penalty** is α = 100. The **tuned penalty** is α\*, 0.316 on ViT-B.
- **Curvature of a function on a patch.** The Hessian of its least-squares quadratic in the chart coordinates. We
  fit it on two random halves of the patch, A and B, and write it in the basis of the 136 patterns: h for the label,
  κ for the probe's out-of-fold prediction, fitted on the same rows by the same least squares.
- **Capture.** For a band, Σ (κ_A h_B + κ_B h_A)/2 ÷ Σ h_A h_B over the anchors and the band's patterns. It is the
  regression coefficient of the probe's curvature on the label's. The fitting errors of the two halves are
  independent, so the label's fitting noise does not inflate the denominator. A label that its probe reproduces
  reads 1.
- **Alignment, size.** The capture equals alignment ÷ size. The alignment is the share of the label's curvature
  energy that is of the probe's kind. The size is how much larger the label's curvature is than the probe's along
  the probe's own pattern.
- **Linear twin.** The label's tuned ridge fit on all its rows, plus independent Gaussian noise, eight draws, at the
  level where the twin's out-of-fold R² at the tuned penalty equals the label's. A twin is linear in the embedding,
  so on a bent surface it is curved in the chart, and all of that curvature is the bending's.
- **Interval.** The 2.5 to 97.5 percentiles of a 32-block bootstrap over the anchors.
- **One twin draw against the others.** The capture of one twin draw minus that of the other seven pooled. It shows
  what "label minus twin" looks like for a label that is a twin.

## What was fixed in advance, and in what order

A squash merge keeps the content of this branch and not its order. The annotated tag `real-r1-run` keeps the
order. It points at the commit that holds the records, on the branch as it stood when the run was made, and the
steps below are its ancestors (`git log real-r1-run` lists them).

| step | commit | time (−0500, 2026-11-12) |
|---|---|---|
| pre-registration, committed alone, no real label read | `real-r1-run~9`, `ae5345e22e81aaaea0818d8ed0f8cd09ea4c75de` | 11:30 |
| clarification 1: four things the code review found, none changing a constant or a statement | `real-r1-run~6` | 12:14 |
| clarification 2: a dress rehearsal with stand-in labels, what one label can resolve, how results will be worded | `real-r1-run~5` | 13:11 |
| code and unit tests, after simplification and code review | `real-r1-run~4` to `real-r1-run~1` | 13:31 |
| the run on the pod, from the clean tree at `real-r1-run~1` | records in `real-r1-run`, `c23c65667955c7a7c0b4984c7c809e812ab0ce58` | 13:46 to 13:57 |

Both full hashes, of the pre-registration commit and of the records commit, are reachable from the tag `real-r1-run`.
They are not ancestors of this branch, which was rebased.

The record names the code commit it ran from: `git rev-parse real-r1-run~1` prints the hash in the record's
`repo_head` field, which `TABLE.md` shows. The record also names the sha256 of the pre-registration as it stood
with both clarifications (`f8e51dd4…f05314b3`). The label table was opened once, inside the run, after the gate had
passed.

What ran before the label table was opened, all label-free: a 128-anchor pilot and a 512-anchor run of the gate with
scratch code; 8-anchor runs of the gate on the workstation and on the pod; and the dress rehearsal of clarification 2.

## The pre-registered statements

Each is marked by code, once per label. "Fixed" is α = 100, "tuned" is α\*. The values are in `TABLE.md`.

| id | statement | mag_r | photo_z | smooth_fraction | stellar_mass |
|---|---|---|---|---|---|
| G | the gate: near least squares a linear target reads 1 | held (once, before the labels) | | | |
| P1 | the twin's capture, strong band minus weak band, fixed penalty, has an interval above zero | held, 0.095 | held, 0.060 | held, 0.129 | held, 0.036 |
| F3 | falsifier: that interval includes zero or lies below | not met | not met | not met | not met |
| P2 | the twin at the tuned penalty reads within [0.90, 1.10] and its two bands differ by at most 0.10 | held, 0.954 | held, 0.984 | held, 0.987 | held, 0.959 |
| F4 | falsifier: label minus twin at the tuned penalty has an interval that includes zero in all three views | not met | not met | not met | not met |
| O1 | ours: label minus twin over all patterns, tuned penalty, lies below zero | held, −0.322 | held, −0.408 | held, −0.408 | held, −0.319 |
| O2 | ours: the contrast of label minus twin, strong band minus weak band, lies above zero | held, 0.218 | held, 0.167 | held, 0.167 | held, 0.230 |

The review forecast, with low confidence, that F4 would be met. It was not, for any label. Our two forecasts held
for all four. By the wording rule of clarification 2, O2 is established for mag_r, smooth_fraction and
stellar_mass and is not established for photo_z (section "Where the shortfall sits").

## The gate: a linear label reads 1

**What we measured.** Linear functions of the embedding along 8 principal and 8 random directions, each with four
noisy copies at the real labels' noise level, probed near least squares. There the probe reproduces a linear
function, so the capture must be 1.

| targets | all patterns | strong band | weak band |
|---|---|---|---|
| noise-free | 1.000 | 1.000 | 1.000 |
| noisy | 1.011 [1.003, 1.020] | 1.007 [0.997, 1.016] | 1.015 [0.996, 1.031] |

**Reading.** The noisy targets read 1 within the tolerances fixed in advance (0.05 and 0.10). The cross-fit takes
the noise out of numerator and denominator. The one part in a hundred that is left is real: a probe's out-of-fold
prediction for a row is fitted on four fifths of that row's neighbours and holds a little of their noise. A label
and its twin carry the same amount.

The gate stage also checked, label-free, that this code's probe is the paper's: its predictions differ from the
paper's own code path by at most 9 × 10⁻¹³ of the target's standard deviation.

**What the gate does not test.** The pattern basis and the order of the bands. Near least squares the capture is 1
in any basis. The order rests on the spectra check, on stage K, and on the fixed-penalty row of the next section.

## The twins: what a linear label reads

**What we measured.** For each label, the capture of its eight twin draws pooled, at both penalties.

| | mag_r | photo_z | smooth_fraction | stellar_mass |
|---|---|---|---|---|
| tuned, all patterns | 0.954 [0.940, 0.968] | 0.984 [0.962, 1.004] | 0.987 [0.966, 1.009] | 0.959 [0.939, 0.980] |
| tuned, strong band / weak band | 0.959 / 0.946 | 0.986 / 0.994 | 0.981 / 0.948 | 0.955 / 0.984 |
| fixed, all patterns | 0.323 [0.313, 0.333] | 0.314 [0.299, 0.330] | 0.345 [0.326, 0.366] | 0.306 [0.289, 0.327] |
| fixed, strong band / weak band | 0.364 / 0.269 | 0.361 / 0.301 | 0.403 / 0.274 | 0.341 / 0.305 |

**Reading.** At the tuned penalty a linear probe reads the curvature of a linear label almost whole, in strong and
weak bands alike. So the tuned penalty is not what limits it. At the paper's fixed penalty it reads a third, and
reads the strongly bent patterns better than the weakly bent ones (P1: 0.04 to 0.13, every interval above zero, for
stellar_mass by a margin of 0.002, interval [0.002, 0.071]). The penalty shrinks the weight most along the
directions the weakly bent patterns need. This is the review's "price list", on real embeddings, with no label
curvature in play.

**What it does not show.** Anything about a real label. A twin's curvature is the bending's by construction.

## The real labels read below their twins

**What we measured.** For each label, the capture of the label and of its twin, and their difference with an
interval from resampling the same blocks of anchors for both. Tuned penalty:

| | mag_r | photo_z | smooth_fraction | stellar_mass |
|---|---|---|---|---|
| label, all patterns | 0.632 [0.588, 0.670] | 0.575 [0.524, 0.634] | 0.579 [0.551, 0.612] | 0.640 [0.594, 0.697] |
| label − twin, all patterns | −0.322 [−0.362, −0.284] | −0.408 [−0.471, −0.347] | −0.408 [−0.445, −0.364] | −0.319 [−0.360, −0.266] |
| one twin draw against the others, all patterns | −0.030 to +0.039 | −0.052 to +0.031 | −0.042 to +0.059 | −0.048 to +0.061 |
| alignment, label / twin | 0.73 / 1.00 | 0.74 / 1.00 | 0.72 / 1.02 | 0.76 / 0.99 |
| size, label / twin | 1.16 / 1.04 | 1.28 / 1.02 | 1.24 / 1.03 | 1.18 / 1.03 |

**Reading.** The probe captures about six tenths of a real label's curvature and nearly all of its twin's. The
difference is 5 to 8 times the largest gap between one twin draw and the others, for every label. So a label is
more than a linear function of the embedding plus noise. Its curvature is not that of its own linear fit.

The two factors say what kind of miss it is. They are descriptive point values without intervals. About a quarter
of a label's curvature energy is not of the probe's kind (alignment 0.72 to 0.76, against 1.00 for a twin). No
rescaling of the probe's curvature would reach it. And along its own pattern the probe bends too little. The label's
curvature there is 1.16 to 1.28 times the probe's.

At the fixed penalty the label reads 0.16 to 0.20 over all patterns where its twin reads 0.31 to 0.35. The penalty
costs both, and the label stays below its twin by 0.12 to 0.16.

**Against the earlier estimate.** From medians in the committed records, an earlier check put the probe's share of
the label's curvature near 0.7 at the tuned penalty and near 0.3 at the fixed one, in the patch's function metric.
The direct cross-fit measurement gives 0.58 to 0.64 and 0.16 to 0.20.

**What it does not show.** Whether another linear probe could read the unread curvature, or why it goes unread. The
tuned probe is the ridge fit whose penalty is tuned for out-of-fold R², close to least squares. Its optimality is in
squared error over all rows, not in curvature captured: a weight vector that fits the label a little worse could
read more of its curvature, and only the fixed and tuned probes were scored. This run fits no local probes, so it
does not separate the two alternatives of `PREREGISTRATION.md` section 10: one weight for all neighbourhoods, or
curvature that no linear function of the embedding has. Stage K's K2 measured the cost of one weight on planted
labels.

## Where the shortfall sits

**What we measured.** The same captures by band of decoder strength. Tuned penalty, the label's capture in each of
the eight bands, strongest first, then the two headline bands and the contrast T = (label − twin in the strong
band) − (label − twin in the weak band):

| | mag_r | photo_z | smooth_fraction | stellar_mass |
|---|---|---|---|---|
| eight bands, ranks 1, 2–4, 5–8, 9–16, 17–32, 33–64, 65–100, 101–136 | 0.72, 0.74, 0.71, 0.69, 0.66, 0.58, 0.53, 0.48 | 0.69, 0.69, 0.58, 0.64, 0.58, 0.53, 0.50, 0.49 | 0.81, 0.67, 0.61, 0.61, 0.55, 0.51, 0.48, 0.47 | 0.76, 0.71, 0.72, 0.69, 0.61, 0.60, 0.60, 0.52 |
| strong band, label / twin | 0.714 / 0.959 | 0.650 / 0.986 | 0.673 / 0.981 | 0.719 / 0.955 |
| weak band, label / twin | 0.483 / 0.946 | 0.491 / 0.994 | 0.473 / 0.948 | 0.518 / 0.984 |
| contrast T | 0.218 [0.133, 0.310] | 0.167 [0.093, 0.237] | 0.167 [0.075, 0.280] | 0.230 [0.175, 0.301] |
| T for one twin draw against the others | −0.078 to +0.100 | −0.241 to +0.189 | −0.157 to +0.152 | −0.253 to +0.080 |

![Capture by band, label against twin](figures/capture_by_band.png)

**Reading.** The twins are flat across the bands. The labels fall, band by band, from about 0.7 to 0.8 in the
strongest pattern to about 0.5 in the weakest 36. The probe reads more of a label's curvature where the surface
bends strongly. The contrast is 0.17 to 0.23 and its interval is above zero for all four labels. It lies outside
what one twin draw gives against the others for mag_r and stellar_mass, and for smooth_fraction by a small margin
(0.167 against a range up to 0.152). For photo_z it lies inside (0.167 against a range up to 0.189), so for photo_z
we do not call the contrast established.

**Is the unread curvature just spread evenly?** The pre-registration left this reading open: a label's own
curvature spread evenly over the 136 patterns would give the same sign, because a linear function's curvature
concentrates in the strong patterns. So we looked at where the curvature that the probe does not have lies. Its
cross-fit energy per pattern is the energy of label minus probe, HH − 2N + KK. In units of the label's mean energy
per pattern, at the tuned penalty:

| ranks | 1 | 2–4 | 5–8 | 9–16 | 17–32 | 33–64 | 65–100 | 101–136 |
|---|---|---|---|---|---|---|---|---|
| mag_r: label | 8.58 | 5.83 | 3.76 | 2.11 | 1.22 | 0.85 | 0.53 | 0.34 |
| mag_r: not in the probe | 1.61 | 0.75 | 0.69 | 0.50 | 0.35 | 0.28 | 0.20 | 0.15 |
| photo_z: not in the probe | 1.56 | 0.80 | 0.80 | 0.47 | 0.46 | 0.30 | 0.21 | 0.14 |
| smooth_fraction: not in the probe | 1.55 | 0.86 | 0.65 | 0.54 | 0.54 | 0.33 | 0.20 | 0.13 |
| stellar_mass: not in the probe | 1.31 | 0.80 | 0.55 | 0.44 | 0.44 | 0.27 | 0.15 | 0.14 |

It is not spread evenly. A strongly bent pattern holds about ten times the unread energy of a weakly bent one. The
label's own energy falls faster still, by a factor of 25 to 50. So the unread curvature follows the decoder's
ranking and is flatter than the label's: as a share of the label's energy it is 0.17 to 0.22 in the strong band and
0.41 to 0.46 in the weak band. In absolute terms most of it sits in the middle: 26 to 28% in the 16 strongest
patterns, 58 to 63% in ranks 17 to 100, 11 to 14% in the 36 weakest.

![Curvature energy per pattern by band](figures/energy_by_band.png)

**What it does not show.** That bending strength is the cause. The bands differ in more than strength. Stage K
found that the curvatures a local probe cannot read lie along chart directions where the patch is thin, and that
the decoder's ranking finds only part of that structure. This run compares bands on one surface.

## What this means for the owner's hypothesis

The hypothesis: the bending of the embedding surface limits what a linear probe reads of a label's curvature.

- **A linear probe reads the curvature the bending gives it, and no more.** A label that is linear in the embedding
  is read whole at the tuned penalty. A real label is read to about six tenths. Label minus twin over all patterns
  lies below zero for all four labels, with intervals far from zero. Two things are missing, by the two factors,
  which are descriptive point values without intervals. About a quarter of the label's curvature energy is of
  another kind than the probe's. And along its own pattern the probe bends 14 to 22% too little.
- **It reads more where the surface bends strongly.** 0.65 to 0.72 in the 16 strongest patterns, 0.47 to 0.52 in the
  36 weakest, with flat twins. Established for three labels, one of them (smooth_fraction) by a small margin, and
  not for photo_z.
- **The penalty is a second limit, and a separate one.** At α = 100 even a linear label is read to a third, and
  less in the weak band. At α\* that limit is gone and the first two remain.

So the result supports the hypothesis in the form the bands can test. It is an association across bands of one
decoder on one encoder. Whether it enters the paper is the owner's decision; nothing under `paper/` was touched.

## Checks on the instrument

- **Spectra.** The pod's stored geometry gives the committed ii-rank spectra to a median relative difference of
  2 × 10⁻⁸. The run stops otherwise.
- **The probe is the paper's.** For each label the out-of-fold predictions equal the paper's code path to
  9 × 10⁻¹³ of the label's standard deviation, and the out-of-fold R² at the tuned penalty equals the committed value
  to four decimals (0.6645, 0.6666, 0.6746, 0.6397).
- **Anchors.** The draw equals the committed anchors. All 512 entered for mag_r and smooth_fraction, 509 for photo_z
  and stellar_mass, where three anchors had fewer than 1,024 neighbours with a finite label.
- **Denominators.** The lower bound of every pooled denominator is at least 0.57 of its value, for every label, twin,
  penalty and view. So every view can be read.
- **Dress rehearsal** (`rehearsal.py`, `records/rehearsal/`, label-free, on the real embeddings at all 512
  anchors). A stand-in that is linear in the embedding sits on its twin: label − twin +0.009 [−0.047, 0.062]. Stand-ins
  with a planted quadratic sit below: −0.186 [−0.231, −0.144] and −0.122 [−0.172, −0.071], with contrasts 0.29 and
  0.20. A stand-in whose linear part is nearly flat in the chart has a weak-band denominator not told from zero and
  cannot be read. The committed code reproduces the scratch rehearsal of clarification 2 exactly.
- **Two codes.** The repository code and the scratch code of the pilot agree at the same anchors to 10⁻⁷ for the
  noise-free sums. The pod, with stored geometry and the parquet, and the workstation, with decoder weights and the
  sealed embeddings, give the same 8-anchor gate to three decimals.
- **Known answers** (`tests/unit/experiments/test_real_r1_*.py`). On a synthetic sheet a linear label reads 1, and
  a label with a planted quadratic the sheet does not bend in reads |K|²/(|K|² + γ²|H|²), with and without noise.

## Limitations, sorted

Nothing here is known to be wrong. One forecast failed and is reported as failed: the review's, that the labels
would sit on their twins.

**Needs a qualification.**

- *The intervals are a little narrow.* In the rehearsal the 95% interval of a twin draw against the others held zero
  in 84 of 96 cases. The differences reported here are several interval widths from zero, so the reading of the
  shortfall does not rest on it. The contrast for photo_z does, and we do not call it established. P1 for
  stellar_mass does too: its interval clears zero by 0.002.
- *"Curvature" means what a quadratic in 16 chart coordinates on 2,048 neighbours holds.* Signal off the chart, which
  the tuned probe reads and a chart quadratic cannot, is outside both sums. An independent check puts it at 0.05 to
  0.22 of the probe's local R².
- *"Bending strength" is the decoder's ranking of its own patterns.* The review measured a cosine of 0.58 to 0.68
  between the decoder's curvature and the data's.
- *The twin's noise is Gaussian, equal across rows and independent of the embedding.* A real label's residual is
  none of these. The twin matches how much the probe leaves unexplained, and nothing about its structure.
- *A capture carries the instrument's leak of about one part in a hundred.* A label and its twin share it.
- *One encoder, one decoder seed, one patch size, one chart dimension.*

**Wants more.** None of these blocks the result.

- The other four encoders. The runner takes them by name; running them is the owner's call.
- Decoder seeds 1 and 2, and a chart that does not use the decoder.
- A probe refitted without each anchor's neighbours, which would remove the leak by construction.
- More twin draws, for a sharper reference than eight.

## Reproducing

    # label-free, on a machine with the embeddings and the decoder weights (about 4 minutes for 64 anchors)
    python -m curvyprobes real-r1 --encoder vit_base --stage gate --anchors 0:64 \
      --embeddings <record store>/physics_embeddings_ecb80982ad81fd93.npz \
      --decoder-weights <decoder_d16_seed0.pt> --out <directory> --threads 8

    # the full run, on the pod (CPU, inside tmux), from an archive of the commit
    python -m curvyprobes real-r1 --encoder vit_base --stage all --commit <commit> --threads 8 \
      --embeddings /path/to/data/EffDim/sweep-out/hf/physics/vit_base_test.parquet --embedding-column vit_base_galaxies \
      --geometry /path/to/data/EffDim/sweep-out/geometry/vit_base/09_probe_facing_geometry_d16_seed0.npz \
      --label-table /path/to/data/effdim/labels_Smith42_galaxies_v2.0_test.parquet \
      --out /path/to/data/effdim/cp-real-r1/out

    python curvature-experiment/results/real-r1/make_table.py
    python curvature-experiment/results/real-r1/make_figures.py

The label table stays on the pod. The command opens it only for `--stage all`, only on all anchors, and only after
the gate and the probe check have passed. Record layout (`records/real_r1_vit_base_d16.jsonl`): an `environment` row
(commit, input hashes, constants), a `gate` row and its mark, a `label` row and six marks per label, a `done` row.
`records/real_r1_vit_base_d16.npz` holds, per anchor and view, the three cross-fit sums for each label, its linear
part and each twin draw, the gate's sums, and the bootstrap counts. It holds no label value and nothing per row.

## Compute

| run | where | wall |
|---|---|---|
| full run: spectra check, gate, four labels, 512 anchors | pod CPU, 8 threads | 10.2 min |
| 8-anchor gate check of the deployed commit, cold start | pod CPU, 8 threads | 14.5 min, 12 of them imports and the parquet read |
| dress rehearsal with stand-in labels, 512 anchors | workstation, 8 threads | 21 min |
| label-free pilot and gate, scratch code | workstation, 6 threads | about 35 min |

No GPU. On the pod the run wrote only under `/path/to/data/effdim/cp-real-r1/`: the deployed tree (1.5 MB), the
records (4.9 MB), the 8-anchor check and three small logs, about 6.5 MB in all. The volume had 14 GB free.
