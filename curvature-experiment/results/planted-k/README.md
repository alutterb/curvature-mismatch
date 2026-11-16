# Planted labels on the real embeddings (stage K), ViT-B

How much of a label's curvature does a linear probe capture on the galaxy embeddings? A real label cannot answer
this. Its true curvature is unknown: about half of a fitted label Hessian's squared norm is fitting noise. So we keep
the real manifold and write the label ourselves. A label we write has a curvature we know, and we can read how much
of it a probe captures without fitting any Hessian. No real label is read anywhere in this run.

- Design, statistics, seeds, predictions and falsifiers: `PREREGISTRATION.md`.
- Every statistic of the run: `TABLE.md`, written by `make_table.py` from `records/`.
- A walkthrough notebook (10.2) reran 128 of the anchors and checked them against `records/`; it is not part of this
  public snapshot, since the paper does not cite stage K.
- Code: `python -m curvyprobes planted-k` (`src/curvyprobes/experiments/planted_k.py`, `planted_k1.py`,
  `planted_k2.py`, `planted_k2_summary.py`, `planted_labels.py`).

**Result.** All thirteen predictions held and neither falsifier was met, on all 512 ViT-B anchors. A probe fitted
on one neighbourhood reads about half of a curvature the manifold itself bends in, and reads the decoder's strong
bending patterns better than its weak ones. One weight shared by all neighbourhoods keeps 0.81 of what a probe per
neighbourhood reads when the planted curvature keeps its sign, and 0.39 when it reverses across the latent space.
With label noise at the level of the real labels the first of these two costs disappears and the second stays.

## Terms

- **Anchor, patch.** ViT-B has 512 held-out anchor galaxies, the committed draw. A patch is an anchor's 2,048
  nearest neighbours in the embedding.
- **Chart coordinates u.** The 16 coordinates of a neighbour in the decoder's tangent plane at the anchor.
- **Bending pattern, strength.** At an anchor the decoder's in-sphere second fundamental form lists 136 symmetric
  matrices V_1, …, V_136 with strengths σ_1 ≥ … ≥ σ_136: unit weight along the k-th normal direction bends a probe
  by σ_k V_k.
- **Planted label.** A label we write on the real embeddings, so that its curvature is known.
- **Flat readout.** The least-squares affine function of u.
- **Probe, penalty.** Ridge regression on the 768 embedding coordinates with a fitted intercept; the penalty α is
  added to the Gram matrix of the centred training rows. A local probe is fitted on one patch, the global probe on
  all 86,471 rows. α\* is the paper's tuned penalty, 0.316 on ViT-B.
- **Normalised gain.** (SSE_flat − SSE_probe)/SSE_flat out of fold: the share of what the flat readout misses that
  the probe recovers. 1 is all of the curvature, 0 is none.
- **Curved part, captured share.** On a set of rows of a patch, the curved part c of a label is its chart quadratic
  minus its chart-affine fit. The captured share of a probe is the regression coefficient of its out-of-fold
  prediction p on c, pooled over anchors: Σ⟨p, c⟩/Σ⟨c, c⟩.
- **Even, flip, linear.** The three kinds of label K2 plants on all rows: a quadratic in the whitened decoder latent
  z; the same with its sign reversed on one side of the hyperplane z_1 = 0 (the flip boundary); a linear function
  of the embedding, the control.
- **Own side.** The neighbours of an anchor that sit on the anchor's side of the flip boundary.
- **Interval.** The 2.5 to 97.5 percentile range of a 32-block bootstrap over anchors, 2,000 resamples.

## What was fixed in advance, and in what order

The squash merge keeps the content of this branch and not its order, so the hashes on tag `planted-k-run`
(`fm/cp-planted-k` as it stood before the rebase onto main) are the record of it.

| step | commit | time (−0500) |
|---|---|---|
| pre-registration, committed alone, before this code had run on the real embeddings | `0b88e97` | 2026-11-12 00:20 |
| code, unit tests on synthetic sheets, simplification, code review | `10e86fc` to `8b3f61a` | 00:23 to 00:59 |
| dated clarification of one descriptor (the only change to the pre-registration) | `4208e2e` | 00:59 |
| full run, from a clean tree at `6d63562` | records in `e4c2e7b` | 01:04 to 01:33 |

After the rebase onto main the same steps are `2bb97cd`, `c1e0602` to `5564274`, `6794883`, and `80a2b5e` with
records in `fa053e6`.

What ran on the real embeddings before the full run:

- An 8-anchor run (positions 0 to 7), three times, to check that the code runs and that the simplification and the
  review fixes changed no number. We looked at the structure of its record and its timings. Its statistics are not
  reported.
- `pilot_check.py`, which reruns the review's pilot (its 64 anchors, its own label draws) with this code. It only
  reproduces numbers the review had printed.

We put the simplification and the code review before the full run. A fix found after the results were seen would
have meant a second run of an experiment whose first answer was known.

## The pre-registered statements

| id | statement | value | result |
|---|---|---|---|
| K1-P1 | gain of the 16 strongest patterns at α = 0.01 is in [0.48, 0.58] | 0.529 | held |
| K1-P2 | gain of the 36 weakest patterns at α = 0.01 is in [0.33, 0.43] | 0.384 | held |
| K1-P3 | gain of the 16 strongest at α = 0.316 is in [0.32, 0.42] | 0.351 | held |
| K1-P4 | gain of the 36 weakest at α = 0.316 is in [0.13, 0.23] | 0.173 | held |
| K1-P5 | best-read tenth of Hessian directions at α = 0.01 is above 0.6 | 0.719 | held |
| K1-P6 | worst-read tenth at α = 0.01 is below 0.05 | −0.007 | held |
| K2-P1 | control: the global probe at α\* captures more than 0.9 of a linear label's curved part | 0.966 | held |
| K2-P2 | for every kind, the share at α = 100 is below half of the share at α\* | 0.16, 0.14, 0.29 of it | held |
| K2-P3 | even labels: global α\* over local is in [0.6, 0.85] | 0.805 | held |
| K2-P4 | that ratio is lower for each flip label than for its even partner, own side | 8 of 8 draws | held |
| K2-N1 | noise moves the global share at α\* by at most 0.03, for every kind | at most 0.002 | held |
| K2-N2 | K2-P4 with label noise, local probe at its selected penalty | 8 of 8 draws | held |
| K2-N3 | every noisy label selects a local penalty above 0.01 | smallest 0.032 | held |
| F1 | falsifier: the interval of (16 strongest − 36 weakest) at α = 0.316 includes zero | [0.162, 0.189] | not met |
| F2 | falsifier: the interval of R(flip) − R(even), own side, includes zero or lies above it | [−0.676, −0.302] | not met |

Two of these held with less room than the others. K2-P3's value is inside its range and its interval, [0.762,
0.875], reaches above it. And the pilot's absolute levels for K2 did not all come back: the local probe reads 0.53
of an even label's curvature here where the pilot's four draws gave 0.62 (section K2).

The predictions came from a pilot on a subset of these anchors. On the 384 anchors that no check of the review
touched, the six K1 statistics read 0.526, 0.383, 0.348, 0.173, 0.718 and −0.007, so all six hold there too. The K2
labels are new draws.

## K1: which curvature a probe on one neighbourhood reads

**What we planted.** At each anchor, for each of the decoder's 136 bending patterns, the noise-free label
y_k = ½uᵀV_k u on the anchor's 2,048 neighbours. The manifold bends exactly as V_k in one normal direction. So the
angle between the manifold's bending and the label's Hessian is 0 for every one of these labels, and a law in that
angle alone says a probe reads all of each.

**What we measured.** The flat readout and a ridge probe on the 768 coordinates, both out of fold in five folds
inside the patch, at the penalties 0.01 and 0.316. Then the normalised gain of each label, averaged over the
patterns of a band. Median over anchors, interval in square brackets:

| penalty | 16 strongest | 36 weakest | strongest − weakest | best-read tenth | worst-read tenth |
|---|---|---|---|---|---|
| 0.01 | 0.529 [0.514, 0.551] | 0.384 [0.364, 0.423] | 0.145 [0.123, 0.155] | 0.719 [0.704, 0.739] | −0.007 [−0.019, 0.000] |
| 0.316 | 0.351 [0.325, 0.386] | 0.173 [0.143, 0.220] | 0.178 [0.162, 0.189] | 0.438 [0.396, 0.474] | 0.014 [0.011, 0.017] |

**A probe reads about half, with the angle at zero.** The gain is 0.53 for the strong patterns and 0.38 for the
weak ones at the penalty that suits a noise-free label. The angle is 0 in every column, so it explains none of
this. The review's pilot gives the reason: along its own bending directions the data follow the decoder's
second-order term at a squared correlation of 0.05 to 0.21, so the height a probe has to read sits in coordinates
that carry mostly something else. That measurement is the review's (its check C4) and was not repeated here.

**The decoder's ranking carries information, weakly.** The 16 strongest patterns are read better than the 36
weakest at 98.6% of anchors at 0.01 and at 99.8% at 0.316, and the interval of the difference stays away from zero.
So F1 is not met: the decoder's strengths do say something about what a probe reads. The order is not clean,
though. By band of strength the gain at 0.01 runs 0.47, 0.51, 0.54, 0.54, 0.53, 0.49, 0.44, 0.38: the single
strongest pattern is read less well than patterns 5 to 32, and the weakest band keeps 0.38 with a strength that is
4% of the strongest.

**Direction decides more than strength.** Ridge is linear in the label, so the 136 fits give the gain of every
Hessian. We chose the best-read and the worst-read tenth of Hessian directions on three folds' test points and
scored them on the other two. The best-read tenth reads 0.72 and the worst-read tenth reads nothing. What
separates them is the patch. Beyond its chart-affine fit, the height ½uᵀHu of a best-read Hessian has variance
1.04 s⁴/2 on the patch, and that of a worst-read one 0.17, with s² the mean variance of a chart coordinate. The
curvatures a probe cannot read lie along chart directions where the patch is thin. The decoder's ranking finds
part of this: the best-read tenth has 0.31 of its energy in the 16 strongest patterns and the worst-read 0.18,
against 0.12 by chance.

**The penalty.** At 0.316, the penalty the pilot's noisy labels selected, every band reads less and the gap
between strong and weak widens from 0.145 to 0.178.

**What K1 does not show.** The labels are noise-free and are functions of the decoder's chart, which contains the
tangent projection of the data's scatter off the sheet. The gain is counted beyond a flat readout that already
explains 0.39 to 0.52 of a pure quadratic on these patches. Nothing here is a real label.

## K2: one weight against a probe per neighbourhood

**What we planted.** On all 86,471 rows, eight draws of each kind, standardised: even_j = ½zᵀB_j z with B_j a random
symmetric matrix; flip_j = sign(z_1) even_j; linear_j = v_j · x.

**What we measured.** The paper's global ridge, out of fold on the paper's folds, at α = 100 and α\*; and a ridge
probe on each patch, out of fold inside the patch. For each we read the captured share of the planted curved part,
pooled over anchors, then averaged over the eight draws.

**Two scorings.** The flip boundary runs through almost every patch: 5 of the 512 patches lie wholly on one side.
There a flip label is not a quadratic in u, and its chart quadratic misses 0.41 of the patch variance against 0.10
for an even label. So the pre-registration scores each anchor on its own side: the median anchor keeps 1,608 of its
2,048 neighbours, and 11 anchors with fewer than 512 are left out. On its own side a flip label is its even partner
up to sign and a constant, and the local probe reads the same share of both (at every anchor the two shares agree
to 1 × 10⁻⁷ in the stored arrays). The comparison of the two kinds then rests on the global probe alone. Statements
about the linear and even labels use the full patch, as the pilot did.

Noise-free, captured share:

| kind, scoring | global, α = 100 | global, α\* | global, α = 0.001 | local, 0.01 | R = global α\* / local |
|---|---|---|---|---|---|
| linear, full patch | 0.283 | 0.966 [0.964, 0.968] | 1.000 | 0.941 | 1.027 |
| even, full patch | 0.068 | 0.423 [0.400, 0.448] | 0.461 | 0.526 [0.464, 0.579] | 0.805 [0.762, 0.875] |
| even, own side | 0.068 | 0.427 [0.398, 0.454] | 0.465 | 0.519 [0.438, 0.584] | 0.824 [0.771, 0.917] |
| flip, own side | 0.027 | 0.201 [0.103, 0.277] | 0.223 | 0.519 [0.438, 0.584] | 0.388 [0.235, 0.475] |
| flip, full patch | 0.027 | 0.204 [0.140, 0.264] | 0.228 | 0.513 [0.457, 0.560] | 0.398 [0.302, 0.475] |

**The control passes.** A linear label can be fitted exactly, and the global probe at α\* captures 0.966 of its
curved part, 1.000 near least squares. So the captured share reads 1 when the answer is 1.

**The penalty takes the curvature first.** At α = 100 the global probe captures 0.28 of the curvature of a label it
could fit exactly, and 0.07 of an even label's, while its R² over all rows is still 0.79 for the linear labels.

**One weight costs a fifth where the curvature keeps its sign.** For even labels the global probe at α\* captures
0.42 and a probe per neighbourhood 0.53, so R = 0.81. The near-least-squares global probe reads 0.46, so the
penalty is not what holds the global probe back. One weight has to serve every neighbourhood, and it also gets the
local slope wrong: on a patch the global probe's R² at α\* is 0.35 where the flat readout's is 0.50, while it
captures 0.42 of the curvature. A normalised gain would be negative here and would hide the capture.

**It costs three fifths where the curvature reverses.** On its own side a flip label is as readable as its even
partner for a local probe (0.519 for both). The global probe captures 0.20 of it against 0.43, and R falls from
0.82 to 0.39. The difference is −0.44 [−0.68, −0.30], and the flip ratio is below the even ratio in each of the
eight draws (0.29 to 0.51 against 0.77 to 0.86). So F2 is not met. A weight that bends the probe the right way on
one side of the boundary bends it the wrong way on the other. This is the synthetic study's result on the shared
weight, with a known answer, on the real manifold. The scoring does not make it: on the full patch R(flip) is 0.40.

### With label noise at the real level

**How the level was set.** For each real label the committed hess-denoise record holds the median over anchors of
the share of a patch's label variance that the label's own chart quadratic leaves unexplained: 0.449, 0.470, 0.577
and 0.485 on ViT-B. We added independent Gaussian noise to each planted label until its own median share reached
their median, 0.4774. That took a noise standard deviation of 0.29 to 0.48 of the label's.

**What we measured.** The same captured shares, against the noise-free curved part, with the probes fitted on the
noisy labels. The local probe's penalty was selected per label from the noisy label's out-of-fold R² alone.

| kind, scoring | global, α\* | local at 0.01 | selected local penalty | local at the selected penalty | R = global α\* / local |
|---|---|---|---|---|---|
| linear, full patch | 0.968 | 0.942 | 0.032 or 0.1 | 0.821 | 1.179 [1.155, 1.207] |
| even, full patch | 0.424 | 0.526 | 0.1, all eight draws | 0.372 [0.293, 0.445] | 1.139 [1.004, 1.384] |
| even, own side | 0.428 | 0.520 | 0.1, all eight draws | 0.369 [0.264, 0.455] | 1.160 [0.994, 1.519] |
| flip, own side | 0.201 | 0.518 | 0.1, all eight draws | 0.368 [0.263, 0.455] | 0.547 [0.393, 0.617] |

**Noise moves no share at a fixed penalty.** Every readout is linear in the label and the noise is independent of
the curved part, so the expected share is unchanged. The global shares moved by at most 0.002, and the local share
at 0.01 reads 0.526 with and without noise.

**Noise moves the penalty, and with it the local probe.** A noisy label selects 0.1 where a noise-free one is best
read at 0.01, and at 0.1 the local probe captures 0.37 of an even label's curvature where it captured 0.53. The
global probe is fitted on 69,000 rows and keeps α\*. So at this noise level the shared weight reads more of an even
label's curvature than a probe per neighbourhood: R = 1.14, in each of the eight draws (1.08 to 1.20). Where the
curvature keeps its sign, a probe per neighbourhood buys nothing.

**Where the curvature reverses the cost stays.** The global probe captures 0.20 of a flip label and the local
probe at its selected penalty 0.37, R = 0.55, and the flip ratio is below the even ratio in each of the eight draws.

**What K2 does not show.**

- Anything about a real label. The planted curvature is 0.37 to 0.38 of the patch variance for the even and flip
  labels. The review estimates 0.04 to 0.10 for a real label, so a real label's curvature is harder to read than
  these.
- The noise is independent and equal across rows, and all of a real label's residual was counted as noise. Part of
  that residual is signal off the chart that a linear probe can read.
- One penalty per noisy label, selected over all anchors. A penalty selected patch by patch was not tried.
- One encoder, one decoder seed, one patch size, one flip boundary (the first latent coordinate), and labels that
  are quadratics in the decoder's own latent.
- The pilot's levels. Its four draws on 64 anchors gave 0.62 for the local probe on even labels and R = 0.73; eight
  new draws on 512 anchors give 0.53 and 0.81. The per-draw local shares here run from 0.49 to 0.60, so the draw of
  B matters at that size.

## Checks on the instrument

- **Decoder gate.** The decoder's in-sphere singular values at the 512 anchors differ from the committed ii-rank
  spectra by a median 4.6 × 10⁻⁵ and a 95th percentile 1.6 × 10⁻⁴, against limits of 10⁻³ and 10⁻². The run stops
  before planting a label if either limit is passed. Weights sha256 `593274be…856c8163`.
- **Anchor draw.** Equal to the committed anchors, or the run stops.
- **Bootstrap blocks.** 32 of 32 realised; the run stops if the clustering returns fewer, since a collapsed
  bootstrap gives intervals of zero width.
- **Against the pilot** (`pilot_check.py`). On the pilot's 64 anchors with the pilot's
  labels, this code gives the pilot's K1 band gains to 0.001 (0.534, 0.382, 0.367, 0.175 against 0.534, 0.381,
  0.367, 0.176) and its K2 shares per draw to 0.013 at most. Only the fold draws differ.
- **Known answers** (`tests/unit/experiments/test_planted_*.py`). On a synthetic sheet that bends in one pattern Q,
  the gain of the label ½uᵀHu is cos² of the Frobenius angle between H and Q, for H and for −H. On a sheet with
  two far patches, one weight reads a curvature that keeps its sign and loses one that reverses.
- **Clean tree.** The environment row records the commit and that no tracked file differed from it.

## What follows, and what does not

For someone probing an embedding: on a real manifold that bends in every pattern, the angle between bending and a
label's Hessian says little. What a probe reads of a curvature depends on where that curvature lies in the patch,
on the penalty, and on whether one weight has to serve regions that curve in opposite ways.

Stage R of the review's protocol reads real labels band by band of decoder strength. F1 not being met gives that
reading a footing: the bands differ in how well they can be read. It does not say what a real label's curvature
is. Whether any of this enters the paper is the owner's decision; nothing under `paper/` was touched.

## Reproducing

    python -m curvyprobes planted-k --encoder vit_base \
      --embeddings <record store>/physics_embeddings_ecb80982ad81fd93.npz \
      --decoder-weights <decoder_d16_seed0.pt> --out <directory> --threads 8
    python curvature-experiment/results/planted-k/make_table.py <directory> <directory>/TABLE.md

The decoder weights are not in the repository. Their sha256 is in the record's environment row, and the command
checks any decoder against the committed spectra before it plants a label. Without `--decoder-weights` the command
refits the decoder with the production call (about 51 minutes at four threads on the workstation; `--save-decoder`
keeps the weights). `--anchors START:STOP` runs a subset of the anchors, which reproduces the full run's K1 arrays
and noise-free K2 arrays at those anchors; the noisy K2 labels take their noise level from the anchors that are run,
so their arrays differ from the full run's. `--stage k1` or `--stage k2` runs one stage.

Record layout (`records/planted_k_vit_base_d16.jsonl`): an `environment` row (commit, input hashes, seeds,
constants, thread pools), a `k1` and a `k2` row with the statistics above, one `mark` row per pre-registered
statement, and a `done` row. The per-anchor arrays are in `planted_k_vit_base_d16_k1.npz` (gain of every pattern at
every anchor) and `_k2.npz` (numerators and denominators of every captured share).

## What a pod run of the other four encoders needs

The runner takes any of the five paper encoders by name. Only ViT-B was run: the other four need inputs that sit on
the pod, and pod use was not approved for this task. For each of `dinov3_vitb16`, `clip_base`, `convnext_base` and
`vit_large`:

- **Embeddings.** The encoder's parquet in the pinned snapshot (`physics/<enc>_test.parquet`, column
  `<enc>_galaxies`), passed as `--embeddings <parquet> --embedding-column <enc>_galaxies`. Rows are L2-normalised on
  read, as in every other runner.
- **Decoder.** The pod stores the d = 16 geometry at the anchors and not the decoder weights. K2 needs the latent
  code of every row, so the stored geometry is not enough: each encoder needs a seed-0 refit by the production
  call, which the command does when no weights are given. The gate then compares the refit with the committed
  `ii_rank_<enc>_d16_spectra.npz`. The ViT-B refit made on the workstation agreed with the pod's spectra to a
  median 5 × 10⁻⁵, so we expect a pod refit to pass, and the run stops if it does not.
- **Committed references.** All are in the repository for the five encoders: the spectra, the alpha-select record
  and the hess-denoise record. The four other encoders' labels selected two values of α\* (0.1 and 0.316), so the
  global probe runs at both and every statement about α\* is marked at each, with the value appended to its id. The
  noise target is each encoder's own median residual share (0.44 to 0.51).
- **Compute.** CPU only, and no label table. By the ViT-B timings, about an hour per encoder for the refit and half
  an hour for the two stages at 8 threads. Pod rules as in `CLAUDE.md`.
- **The pre-registration.** Its predictions were made from a ViT-B pilot. Before a run on another encoder, an
  amendment has to say which predictions carry over unchanged and which are ViT-B numbers.

## Compute

Workstation CPU (i7-1280P), 8 BLAS threads, three other jobs on the machine (load 8 to 9).

| run | wall | CPU (user) |
|---|---|---|
| full run, 512 anchors: decoder, geometry and gate 3.3 min, neighbours and bootstrap blocks 0.3 min, K1 11.5 min, K2 13.7 min | 28.8 min | 3.45 h |
| check against the pilot, 64 anchors | 3.6 min | about 0.25 h |
| 8-anchor run, three times | 45 s each | about 0.08 h each |

No GPU, no pod, no decoder refit.
