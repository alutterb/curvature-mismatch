# Pre-registration: stage R1 and the local probes on QM9, MoLFormer-XL

**Date:** 2026-11-14. **Status:** committed before this task has read any QM9 label. No number computed from a QM9
label by this task's code exists yet. The commit that first holds this file precedes every commit that holds a QM9
label record; `README.md` will name both hashes, and each label run writes this file's sha256 into its record.

**What this fixes:** the encoder, the decoder, the anchors, the penalties, the order of work, the predictions with
their confidence, and how each outcome is read. Everything else is the design of the two ViT-B stages, unchanged:
`curvature-experiment/results/real-r1/PREREGISTRATION.md` (stage R1) and
`curvature-experiment/results/local-probes/PREREGISTRATION.md` (the local probes). Section numbers below written
"R1 §n" and "LP §n" point there. A change after any QM9 label is read is a dated clarification at the end of this
file that says why. The text above it stays.

## 1. The question

The paper owner, 2026-11-14: "I'm thinking that perhaps for galaxy embeddign data and these particular labels, it
doesn't matter much, but it COULD matter for another dataset. Right? I mean we saw that with our toy example." Then:
"How about we do this same experiment on the QM9 data while we work on finishing up the paper."

On ViT-B the paper's tuned probe left 0.006 to 0.016 of a neighbourhood's held-out variance in curvature it did not
read, and the best curvature-only refit bought 0.0015 to 0.0039 of local R² (the bend refit 0.006 to 0.0095, most of
it off the chart). The labels' curved part was only 0.061 to 0.085 of a neighbourhood's variance. So the one question
here: **on a dataset whose labels are exact and more curved on the chart, does reading the probe's unread curvature
buy more local R² than on galaxies, and how much more?** Same stages, same code, one encoder, four labels.

## 2. Terms and design

Every term (anchor, patch, chart coordinates u, bending patterns, strengths, bands, views, halves, capture,
alignment, size, linear twin, level, refit, bend refit, sheet refit, ceiling, gain and its split, unread curvature,
predicted gain, bend ratio, shadow, interval, twin range) is defined in LP §2 and R1 §5, §7, §8, and is used here
unchanged. The statistics, seeds, grids, tolerances, bootstrap (32 blocks, 2,000 resamples, seed 20261125) and the
owner's test (LP §7) are the committed code's, unchanged. What differs:

- **Embeddings.** MoLFormer-XL (`ibm-research/MoLFormer-XL-both-10pct` at `361063d0`), the masked mean of the last
  hidden state over each SMILES string of the QM9 molecule table: 130,744 molecules × 768, the October battery's
  parquet (sha256 `2fdae058…6be87668`), rows scaled to unit length by the committed reader. Why this encoder (from
  an internal planning note): D = 768 as ViT-B; no duplicated embeddings; pretrained
  on SMILES only, while the ChemBERTa-2 MTR models were pretrained on descriptors that include molar refractivity,
  close to alpha.
- **Labels.** gap (HOMO-LUMO gap, eV), mu (dipole moment, D), alpha (isotropic polarizability, bohr³), cv (heat
  capacity at 298 K, cal/mol K), from `curvature-experiment/data/qm9/qm9_molecules.parquet` (sha256
  `c74aba84…7206dea`), each its own column, no sentinels, rows in the table's order (the order the embeddings were
  made in). In that order the list seeds the twins: gap 0, mu 1, alpha 2, cv 3. The values are DFT (B3LYP) results,
  not measurements: no catalogue noise. What a probe does not read of them is what the embedding does not carry
  linearly.
- **Decoder.** The seed-0 plain auto-encoder of the paper (`AEConfig()`: hidden 250, 250, 250; the paper's holdout
  split; sphere projection) at d = 16, fitted for this task on pod CPU by `python -m curvyprobes decoder-fit` at
  commit `e4468fd`: variance explained 0.92161 (the October GPU fit at d = 16 read 0.92161), weights sha256
  `b2d49f77…c8cce2a`, geometry at the anchors `24b75914…05b455ae`. Its in-sphere spectra at the anchors
  (`inputs/ii_rank_molformer_xl_d16_spectra.npz`) are the reference every run is checked against (median relative
  difference at most 1e-3, 95th percentile at most 1e-2, R1 §4). d = 16, not the encoder's estimated d_ID = 11, so
  that the 136 patterns and stage K's eight bands are the same as on ViT-B and every number sits band for band beside
  it.
- **Anchors.** The paper's draw (seed 20260902) at n = 130,744, 512 anchors (`inputs/anchors_qm9.npz`; equal to the
  October battery's stored draw), k = 2,048 neighbours, which is 1/64 of the data (ViT-B 1/42).
- **Penalties.** The fixed penalty α = 100 (secondary) and the tuned α\* per label (primary), selected by the
  committed rule (`src/curvyprobes/probes/alpha_star.py`, nested five-fold selection, `python -m curvyprobes alpha-select
  --domain qm9`) after this file is committed. α\* reads the labels, so its record is the first QM9 label record.

## 3. What was seen before this file

No QM9 label value. The label table has not been opened in this task. What was seen:

- The October QM9 battery (`curvature-experiment/results/qm9/QM9_REPORT.md`) and, in the record store, the summary
  rows of its MoLFormer-XL records (`scaling__molformer_xl__main_{xfit,d16}.jsonl`), which are computed from the
  labels: global out-of-fold R² at α = 100 of 0.73 (gap), 0.39 (mu), 0.65 (alpha), 0.76 (cv); the median over
  anchors of the in-sample R² gain of a label's chart quadratic over its chart-linear fit, at d = 16, 0.17, 0.18,
  0.13, 0.15 (ViT-B's records give 0.11, 0.10, 0.14, 0.10 by the same code).
- The ViT-B results of stage R1, the local probes and capture-r2, with their records.
- A label-free gate pilot on the workstation, 16 anchors, from the decoder weights (an internal pilot, not
  published). Its numbers agree with the full gate below.
- **The gate on all 512 anchors** (pod CPU, commit `0154880`, the stored geometry, records in `records/*_gate.*`),
  with a label-free stand-in for α\* and the noise target (`inputs/provisional_alpha_table.jsonl`: α = 0.316, ViT-B's
  α\*, and R² 0.69, the median of the battery's R² above). Stage R1's gate held: noise-free capture within 3.3e-5 of 1,
  noisy capture 1.003 (all patterns), 1.006 (strong band), 1.004 (weak band). The local-probes gate:

  | statement | QM9 value | ViT-B value | tolerance | result |
  |---|---|---|---|---|
  | G1, largest gain of any refit on the linear targets | 0.00009 | 0.00017 | at most 0.002 | held |
  | G2, straight-line part beyond its allowance | −0.0007 (none beyond) | −0.0005 | at most 0 | held |
  | G3, unread curvature removed: noise-free; noisy, all patterns (ceiling); noisy, strong band (sheet) | 1.04; 0.57; 1.10 | 1.01; 0.53; 1.10 | 0.9; 0.3; 0.3 | held |
  | G4, realised over predicted curved gain, sheet and ceiling | 0.89, 1.02 | 0.89, 1.00 | 1 ± 0.15 | held |
  | G5, the gain split's planted parts | 1.00, 0.99, 0.99 | 1.00, 1.00, 1.00 | 1 ± 0.10 | held |
  | D1, held out, decoder height at least a least-squares chart quadratic, every band | −0.22 to −0.19 | +0.04 to +0.06 | at least 0 | **failed** |
  | D2, held out, ridge chart quadratic at most 0.05 above decoder height, strong band | 0.215 | −0.004 | at most 0.05 | **failed** |

  At the tuned stand-in penalty, on noisy quadratics planted in every pattern at 6% of the patch variance, the
  ceiling gains 0.030 of local R² (ViT-B 0.029), the sheet refit 0.018 (0.018), the bend refit 0.0031 (0.0015; curved
  +0.0072, off-chart −0.0041). Planted in the strong band: 0.030, 0.047, 0.010 (ViT-B 0.027, 0.044, 0.009). The
  optimal probe captures 0.41 of the planted curvature in every pattern (ViT-B 0.09). On the noisy linear targets
  every refit loses 0.0004 to 0.0005 and chooses no correction at 75 to 79% of fits.

  **What a normal coordinate is on a MoLFormer-XL patch** (medians over anchors and the band's patterns):

  | band | decoder height, in sample | held out: decoder height | held out: chart quadratic, least squares | held out: chart quadratic, ridge | ViT-B, held out: height / least squares |
  |---|---|---|---|---|---|
  | 1 | 0.139 | 0.136 | 0.360 | 0.384 | 0.121 / 0.082 |
  | 9–16 | 0.113 | 0.112 | 0.297 | 0.326 | 0.192 / 0.138 |
  | 65–100 | 0.026 | 0.023 | 0.211 | 0.248 | 0.096 / 0.049 |
  | 101–136 | 0.009 | 0.005 | 0.191 | 0.230 | 0.046 / −0.000 |
  | all | 0.036 | 0.033 | 0.221 | 0.255 | 0.116 / 0.071 |

  So on ViT-B the decoder's height was the better second-order description of a normal coordinate; here a free
  chart quadratic explains 0.19 to 0.36 of it held out and the decoder's height only 0.005 to 0.14. The data's
  normal coordinates hold second-order structure that the decoder's sheet does not have (LP §9, F4's reading). That
  is the main new fact before any label, and it bears on the bend refit and the sheet refit (section 6).

- **At the fixed penalty the probe is far from a linear readout, as on ViT-B.** On the gate's noise-free linear
  targets the optimal probe at α = 100 captures 0.53 of their curvature and has local R² 0.80, and the bend refit gains
  0.092 of local R² on them (0.040 curved, 0.052 off-chart); ViT-B's gate read 0.29, 0.66 and 0.147. So at the fixed
  penalty a refit's gain on a label is mostly the shrinkage of the probe's linear part; it is read only against the
  label's twins, which share it, and carries no forecast.

## 4. Inputs and checks

As R1 §4 and LP §4, with the inputs of section 2 and the domain switch `--domain qm9`. Each label's out-of-fold R² at
its tuned fold penalties must equal the alpha-select record's within 1e-4, and its predictions must be the paper's
code path within 1e-6 of the label's standard deviation. Rows where a label is not finite are handled as in LP §4.

## 5. The gate in the label runs

Stage R1 and the local probes each rerun their gate inside the label run, from the real alpha-select record: the
tuned penalty is the median of the four labels' α\*, and the noise target the median of their out-of-fold R² at α\*.
Every gate statement (R1 §6; LP §5, G1 to G5) must hold again or that run reads no label. D1 and D2 are recorded and
are known to fail (section 3).

## 6. Predictions

Confidence is our probability that the statement holds. Statements Q are read from the records by
`make_table.py` in this directory, written after this file and before any label is read; statements with ViT-B ids
are marked by the committed code, unchanged.

### 6.1 The comparison with ViT-B (the question of section 1)

ViT-B's values are those of its committed records at the tuned penalty: the label's curved share of held-out
variance 0.061 to 0.085, unread curvature in variance units 0.0059 to 0.0162, the ceiling's gain 0.0015 to 0.0039,
the sheet refit's 0.0012 to 0.0036, the bend refit's 0.0059 to 0.0095 (curved part 0.0022 to 0.0039), stage R1's
capture 0.58 to 0.64 (twins 0.95 to 0.99), out-of-fold R² 0.64 to 0.68. "Most" means at least three of the four
QM9 labels.

| id | statement | confidence | basis |
|---|---|---|---|
| Q1 | the label's curved share of held-out variance exceeds ViT-B's largest (0.085) for most labels | 0.60 | the battery's label-quadratic gain at d = 16 is 0.13 to 0.18 here against 0.10 to 0.14 on ViT-B by the same code; on ViT-B the curved share sat 0.03 to 0.05 below that in-sample gain, which puts QM9 at about 0.08 to 0.15 |
| Q2 | unread curvature in variance units (the label's curved share times level's unread share, as in LP's table; biased low) exceeds ViT-B's median (0.0083) for most labels | 0.65 | a larger curved share (Q1) with a similar unread share; the probe reads more of a planted quadratic here (0.41 against 0.09), which works against this |
| Q3 | the ceiling's gain exceeds ViT-B's largest (0.0039) for most labels | 0.55 | Q2, and the gate's ceiling removing 0.57 of planted unread curvature with noise (ViT-B 0.53) |
| Q4 | the ceiling's gain is below 0.03 of local R² for every label | 0.80 | unread curvature at most about 0.04 of variance, and the ceiling removes about half of it on 1,024 rows |
| Q5 | the bend refit's total gain exceeds ViT-B's largest (0.0095) for most labels | 0.55 | a normal coordinate here is 0.19 to 0.36 chart quadratic held out (ViT-B at most 0.14), so a weight moved along it can reach more of the label's curvature; on the gate's planted quadratics, which follow the decoder's patterns, it reached only a little more (curved 0.0072 against 0.0056) |
| Q6 | the sheet refit's curved gain is below half the ceiling's for most labels | 0.60 | D1 and D2 failed: the decoder's heights are a small part of the data's second-order structure here, so a refit on them alone should miss most of what a free chart quadratic reads; on ViT-B the two were about equal |
| Q7 | stage R1's capture of the label at the tuned penalty is above ViT-B's largest (0.64) for most labels | 0.45 | the probe reads more of planted curvature on these patches (0.41 against 0.09), but the labels are more curved; we do not know which wins |
| Q8 | the out-of-fold R² at α\* is below 0.64 (ViT-B's smallest) for mu and above 0.68 (ViT-B's largest) for gap, alpha and cv | 0.55 | the battery's R² at α = 100 (0.39 for mu; 0.65 to 0.76 for the others) and ViT-B's rise from α = 100 to α\* (0.14 to 0.16) |

Q8 is the noise level: exact labels do not make the probe's residual small. On ViT-B the probe left 0.33 to 0.36 of a
label's variance unexplained; we expect a similar share here for gap, alpha and cv and more for mu.

**The headline forecast**, recorded and not marked by itself: Q1 to Q3 hold and Q4 holds. The cost of curvature on
QM9 is larger than on galaxies, about two to five times in local R², and still a few hundredths of local variance at
most.

### 6.2 The committed statements, read on QM9

Stage R1 (R1 §9), per label: P1 (twin's strong-minus-weak capture at α = 100 above zero) 0.60; P2 (twin's capture at
α\* in [0.90, 1.10], bands within 0.10) 0.80; F4 (label minus twin includes zero everywhere) 0.15; O1 (label below
twin over all patterns) 0.80; O2 (label minus twin, strong minus weak band, above zero) 0.40. P1 held for all four
ViT-B labels; we give it 0.60 here because nothing yet tells us how the twins' bands read on this surface. O2 is less
likely than on ViT-B because a normal coordinate here carries chart curvature in the weak band too.

The local probes (LP §9), per label: T1 (twins gain at most 0.002) 0.90; T2 (capture equals stage R1's within 0.001)
0.95; N1 (ceiling's gain above the twins') 0.80; N2 (ceiling's gain between 0.002 and 0.03) 0.70; N3 (bend refit's
curved gain below half the ceiling's) 0.35; N4 (bend refit's total gain below 0.01) 0.45; N5 (bend ratio below 0.3)
0.60; N6 (ceiling's realised over predicted gain in [0.6, 1.2]) 0.60; W1 0.30 (it failed for all four ViT-B labels,
for a reason in its own design, LP README); F1 (ceiling above 0.03) 0.15; F2 (bend refit's curved gain at least the
ceiling's) 0.40.

The owner's test (LP §7): H1 (shape gap negatively associated with local R², established) 0.35 per label, and for at
least two of the four labels 0.35 (ViT-B: one of four); H2 0.25; H3 0.45; H4 (the ceiling's gain where the unread
curvature is larger) 0.75. Basis: the shadow is a share of a curved part that is larger here, so it should order
neighbourhoods by accuracy a little more often than on galaxies; the per-anchor shadow is still a ratio of noisy
sums.

## 7. What each outcome would mean

- **Q1 to Q3 hold.** The owner's suspicion holds on this dataset: with labels that are more curved on the chart, the
  shared weight leaves more curvature unread and reading it buys more local R². How much more is the ratio of the
  ceiling's gains, reported per label next to ViT-B's.
- **Q1 holds, Q3 fails.** The labels are more curved, but the probe reads that curvature anyway (Q7 then likely
  holds): the shared weight's bending fits these labels better.
- **Q1 fails.** QM9's labels are not more curved on the chart than the galaxy labels at this patch size, and the
  October battery's in-sample gain measured fitting noise as much as curvature.
- **Q5 holds with Q6.** On these embeddings a linear readout moved along the normal directions reads curvature that
  the decoder's own heights miss: the data's normal coordinates carry the curvature, and the wall measured on ViT-B
  (scatter off the sheet) is lower here.
- **Q4 fails (or F1 holds).** A neighbourhood loses more than 0.03 of its R² to curvature the shared weight does not
  read: a cost that would matter in practice.

A failed prediction is reported as failed. No constant is changed after a label is read.

## 8. What this run cannot show

- More than one encoder, one decoder seed, one patch size and one chart dimension. The comparison with ViT-B differs
  in both the data and the encoder, so it shows that the cost can differ, not why.
- Curvature beyond a quadratic in 16 chart coordinates on 2,048 neighbours, and what a refit on more than 1,024 rows
  would read (LP §11).
- Anything at the fixed penalty beyond the twin comparison (section 3).

## 9. Order of work

1. This file is committed alone.
2. `make_table.py` with the Q statements, the owner's test script for QM9, and their tests, on the gate records and
   on ViT-B's records, before any label is read.
3. On the pod, from one deployed commit: alpha-select (`--domain qm9`), then stage R1 `--stage all`, then the local
   probes `--stage all` (each reruns its gate first).
4. The owner's test from the records; records, table, README, figures, the replication notebook
   `curvature-experiment/notebooks/10.6_qm9_local_probes_replication.ipynb`.

## Clarifications

### Clarification 1, 2026-11-14, after the QM9 labels were read

**Capture against local R² was out of this task's scope on QM9.** The galaxy work that the owner asked to repeat had
three parts: stage R1, the local probes, and capture against local R² at both penalties
(`curvature-experiment/results/capture-r2/`). Section 1 names only the first two, and sections 6 and 9 pre-register
only those two and the owner's test. The third was not run on QM9 and nothing from it was forecast or read here. The
owner's test (H1, H2) is related but covers only part of it: it relates the shadow, not capture's magnitude, to local
R², and only at α\*. Capture against local R² on QM9, at α = 100 and at α\* with the twins' R² as the null, is a named
follow-up. This is written down because the omission was not stated before.

### Clarification 2, 2026-11-14, after the QM9 labels were read

**The alpha-select record carries neither the code commit nor this file's sha256.** The header promises that each
label run writes this file's sha256 into its record, and section 2 makes α\*'s record the first QM9 label record.
`records/12_alpha_select_molformer_xl.jsonl` has `repo_head: null` and no `preregistration_sha256` field. The
alpha-select runner reads the commit from `.git`, and the pod ran it from an archive of `3b0cb8d` that had no `.git`.
It also writes no pre-registration hash. For that record the promise was not met. The records of stage R1 and the
local probes carry both (`3b0cb8d`, `f706911c…7945ba0e`); that hash is of this file as committed in `e157cf3`, up to
and including the heading "Clarifications", and these clarifications change the file's current hash.

Two things tie the α\* record to this file. First, the pod log (not published) starts alpha-select at
17:50:44 UTC, after `e157cf3` (17:45), and the record's rows are stamped 17:52 to 17:54. Second, both label runs
checked that each label's out-of-fold R² at its tuned fold penalties equals the alpha-select record's within 1e-4
(section 4); the largest difference is 1.4e-13. The code is not changed, and no value read from the record changes.
