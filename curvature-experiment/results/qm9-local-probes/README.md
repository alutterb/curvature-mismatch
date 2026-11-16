# Stage R1 and the local probes on QM9, MoLFormer-XL

This directory runs stage R1 (`../real-r1/`) and the local probes (`../local-probes/`) unchanged on QM9: 130,744 small
molecules embedded by MoLFormer-XL, with four labels that are exact quantum-chemistry values (no catalogue noise). It
is Appendix C of the paper. The third galaxy stage, capture against local R² at both penalties (`../capture-r2/`), was
not run on QM9 (`PREREGISTRATION.md`, Clarification 1).

On QM9 a free chart quadratic fitted on half of each neighbourhood (the ceiling) raises the held-out local R² by 0.023
to 0.041, against 0.0015 to 0.0039 on ViT-B, ten to fifteen times more. The bend refit, which stays linear in the
embedding, raises it by 0.044 to 0.049 (ViT-B 0.0059 to 0.0095). For gap, alpha and cv that removes 18 to 22% of the
tuned probe's held-out error in a neighbourhood, and for mu, whose probe reads least, 8%. On the labels' linear twins
every refit loses 0.0002 to 0.0007.

Two things make the difference. The labels are about twice as curved on the chart: the curved part is 0.12 to 0.15 of a
neighbourhood's variance, against 0.06 to 0.09. And the tuned probe leaves a larger share of that curvature unread, so
the unread curvature is 0.025 to 0.080 of the variance, three to five times ViT-B's. Stage R1's capture, the share of a
label's curvature the tuned probe reads, is about the same on both: 0.40 to 0.69 here, 0.58 to 0.64 on ViT-B. So on this
dataset the shared weight's curvature costs a few hundredths of local R², where on galaxies it cost a few thousandths.
We had forecast the direction but not the size: we gave 0.80 to the ceiling's gain staying below 0.03 for every label,
and it passed 0.03 for gap and mu. The alignment-association test also holds here. For every label, neighbourhoods where the
tuned probe bends differently from the label have a lower local R² (partial Spearman −0.29 to −0.51 under the paper's
controls), where on ViT-B this held for one label of four.

![QM9 against ViT-B](figures/qm9_vs_vitb.png)

`PREREGISTRATION.md` fixed the design and predictions before any QM9 label was read, after the decoder fit and the
label-free gates; it points to the two ViT-B pre-registrations for every definition it does not change. The label
records name the code commit (`3b0cb8d`) and the sha256 of the pre-registration as committed in `e157cf3`, before its
clarifications (`f706911c…`); the commits are in the private research repository (`curvature-experiment/README.md`). The
alpha-select record names neither, because it ran from an archive without `.git` (`PREREGISTRATION.md`, Clarification
2). The server log (not published) starts it at 17:50:44 UTC, after `e157cf3` (17:45 UTC, 2026-11-14), and both label
runs checked that each label's out-of-fold R² at its tuned fold penalties equals the alpha-select record's within 1e-4
(largest difference 1.4e-13). The QM9 label table is committed (`curvature-experiment/data/qm9/`); within this stage
only the label runs read it, after their gates had passed.

- Commands: `python -m curvyprobes decoder-fit`, `alpha-select`, `real-r1` and `local-probes`, each with
  `--domain qm9`; see "Reproducing". On 8 CPU threads of a remote server the decoder fit took 55 minutes and the two
  label runs 12.4 and 45.6 minutes.
- `TABLE.md` holds every number below, written by `make_table.py` from `records/`. `compare.py` computes the
  comparison with ViT-B and the statements Q1 to Q8; `make_figures.py` writes `figures/qm9_vs_vitb.png`;
  `owner_test.py` runs the alignment-association test.
- `curvature-experiment/notebooks/10.6_qm9_local_probes_replication.ipynb` reruns the label-free gate on 16 anchors
  and recomputes every label number from the records.

## Terms

The terms are those of `../local-probes/README.md` (defined in `../local-probes/PREREGISTRATION.md`, section 2, and
`../real-r1/PREREGISTRATION.md`, sections 5 to 8). What differs on QM9:

- The **anchors** are the paper's 512 anchors drawn from the 130,744 molecules, and a patch is an anchor's 2,048
  nearest neighbours in the 768-dimensional embedding. The chart and the 136 bending patterns come from a seed-0
  decoder at d = 16 fitted on these embeddings.
- The **optimal probe** is the paper's ridge probe at the tuned penalty α\*, out of fold. α\* is 0.1 (gap), 0.316
  (mu), 0.032 (alpha) and 0.1 (cv), chosen by the committed rule after the pre-registration (on ViT-B 0.316 for all
  four).
- The **curved share** is the share of a neighbourhood's held-out variance that is the label's chart quadratic. The
  **unread curvature, in variance units,** is the curved share times the share of the label's curvature that the level
  leaves unread. It is biased low (see "Limitations").

## QM9 next to ViT-B

All at the tuned penalty, from `TABLE.md`; ViT-B is the range over its four labels.

| quantity | gap | mu | alpha | cv | ViT-B |
|---|---|---|---|---|---|
| out-of-fold R² at α\* | 0.827 | 0.510 | 0.808 | 0.871 | 0.640 to 0.675 |
| optimal probe's local R² | 0.737 | 0.354 | 0.777 | 0.796 | 0.502 to 0.614 |
| stage R1 capture, label | 0.598 | 0.402 | 0.650 | 0.688 | 0.575 to 0.640 |
| stage R1 capture, twin | 0.988 | 0.986 | 0.993 | 0.995 | 0.954 to 0.987 |
| curved share of held-out variance | 0.153 | 0.153 | 0.123 | 0.132 | 0.061 to 0.085 |
| unread curvature, variance units | 0.046 | 0.080 | 0.031 | 0.025 | 0.006 to 0.016 |
| ceiling gain | 0.035 | 0.041 | 0.026 | 0.023 | 0.0015 to 0.0039 |
| sheet refit gain | 0.030 | 0.031 | 0.022 | 0.020 | 0.0012 to 0.0036 |
| bend refit gain | 0.047 | 0.049 | 0.048 | 0.044 | 0.0059 to 0.0095 |
| bend refit gain, curved part | 0.027 | 0.029 | 0.022 | 0.020 | 0.0022 to 0.0039 |
| bend refit gain, off-chart part | 0.020 | 0.019 | 0.026 | 0.024 | 0.0037 to 0.0062 |
| every refit's gain on the twins | −0.0003 | −0.0007 to −0.0006 | −0.0003 | −0.0003 to −0.0002 | −0.0006 to −0.0005 |

## The pre-registered statements

The ids are the ones in the record and in `TABLE.md`. Q1 to Q8 are the new statements comparing QM9 with ViT-B
(`compare.py`; "most" is at least three of the four labels):

| id | statement | confidence | values (gap, mu, alpha, cv) | result |
|---|---|---|---|---|
| Q1 | the curved share exceeds 0.085 for most labels | 0.60 | 0.153, 0.153, 0.123, 0.132 | held |
| Q2 | unread curvature in variance units exceeds 0.0083 for most labels | 0.65 | 0.046, 0.080, 0.031, 0.025 | held |
| Q3 | the ceiling's gain exceeds 0.0039 for most labels | 0.55 | 0.035, 0.041, 0.026, 0.023 | held |
| Q4 | the ceiling's gain is below 0.03 for every label | 0.80 | 0.035, 0.041, 0.026, 0.023 | **failed** |
| Q5 | the bend refit's gain exceeds 0.0095 for most labels | 0.55 | 0.047, 0.049, 0.048, 0.044 | held |
| Q6 | the sheet refit's curved gain is below half the ceiling's for most labels (values: sheet over ceiling) | 0.60 | 0.86, 0.75, 0.86, 0.86 | **failed** |
| Q7 | stage R1's capture exceeds 0.64 for most labels | 0.45 | 0.598, 0.402, 0.650, 0.688 | **failed** |
| Q8 | out-of-fold R² at α\* below 0.64 for mu, above 0.68 for gap, alpha, cv | 0.55 | 0.827, 0.510, 0.808, 0.871 | held |

The headline forecast (Q1 to Q4 all hold) failed through Q4, because the gain was larger than forecast. Q6 failed:
the decoder's heights describe the data's normal coordinates poorly here (see "The gate"), so we expected them to miss
most of what a free chart quadratic reads, but on the labels they read three quarters or more of it. Q7 failed because
the tuned probe reads about the same share of a label's curvature as on ViT-B.

The statements of the two ViT-B stages, marked by the same code, with our confidence for QM9:

| id | statement | our confidence on QM9 | gap | mu | alpha | cv |
|---|---|---|---|---|---|---|
| G, G1–G5 | both gates, rerun in the label runs at the real α\* | check | held | | | |
| D1, D2 | the decoder's height describes a normal coordinate as well as a chart quadratic | seen before | failed | | | |
| P1 | the twin's capture, strong minus weak band, at α = 100, above zero | 0.60 | held | held | held | held |
| P2 | the twin's capture at α\* in [0.90, 1.10], bands within 0.10 | 0.80 | held | held | held | held |
| O1 | the label's capture below its twin's, all patterns | 0.80 | held | held | held | held |
| O2 | label minus twin, strong minus weak band, above zero | 0.40 | held, 0.128 | held, 0.133 | held, 0.077 | held, 0.069 |
| F4 | falsifier: label minus twin includes zero everywhere | 0.15 | not met | not met | not met | not met |
| T1 | on the twins no refit gains more than 0.002 | 0.90 | held | held | held | held |
| T2 | the optimal probe's capture is stage R1's within 0.001 | 0.95 | held | held | held | held |
| N1 | the ceiling's gain, label minus twin, above zero and the twin range | 0.80 | held | held | held | held |
| N2 | the ceiling's gain between 0.002 and 0.03 | 0.70 | failed, 0.035 | failed, 0.041 | held, 0.026 | held, 0.023 |
| N3 | the bend refit's curved gain below half the ceiling's | 0.35 | failed, 0.77 | failed, 0.70 | failed, 0.87 | failed, 0.88 |
| N4 | the bend refit's total gain below 0.01 | 0.45 | failed, 0.047 | failed, 0.049 | failed, 0.048 | failed, 0.044 |
| N5 | the bend ratio below 0.3 | 0.60 | held, 0.050 | held, 0.035 | held, 0.049 | held, 0.045 |
| N6 | the ceiling's realised curved gain 0.6 to 1.2 of its predicted gain | 0.60 | held, 0.92 | held, 0.91 | held, 0.93 | held, 0.93 |
| W1 | the bend refit's reach rises with the height share across the bands | 0.30 | failed, −0.69 | failed, −0.74 | failed, −0.71 | failed, −0.86 |
| F1 | falsifier: the ceiling gains more than 0.03 | 0.15 | met | met | not met | not met |
| F2 | falsifier: the bend refit's curved gain at least the ceiling's | 0.40 | not met | not met | not met | not met |
| H1 | the shape gap over all patterns is negatively associated with the optimal probe's local R², established | 0.35 | held, −0.369 | held, −0.507 | held, −0.301 | held, −0.289 |
| H2 | the length error over all patterns is negatively associated with the optimal probe's local R², established | 0.25 | failed, −0.174 | held, −0.162 | held, −0.163 | failed, −0.114 |
| H3 | the bend refit's curved gain is negatively associated with the alignment, established | 0.45 | held, −0.393 | held, −0.241 | held, −0.335 | held, −0.264 |
| H4 | the ceiling's gain is positively associated with the optimal probe's unread curvature, established | 0.75 | held, 0.945 | held, 0.887 | held, 0.934 | held, 0.907 |

The gains passed the upper bounds set on galaxies (N2 and N4 failed, F1 was met), which is the finding of Q4 again.
The bend refit's curved gain was not below half the ceiling's (N3), as we expected. The shape gap ordered
neighbourhoods by local R² for all four labels (H1), where we had given it 0.35 per label.

## The gate

The gate is the ViT-B one: linear functions of the embedding, which no refit should improve, and quadratics planted
in the chart at 6% of a target's variance, which the sheet refit and the ceiling must recover, on all 512 anchors.
Every gate statement held, before the pre-registration with a label-free stand-in for α\*, and again inside each label
run at the real α\* (`TABLE.md`). On the linear targets no refit gained more than 0.0001 of local R².

The data-side check, how much of each normal coordinate the decoder's height and a free chart quadratic explain held
out, differs from ViT-B. Held out, the decoder's height explains 0.005 (weakest band) to 0.16 of a
normal coordinate, and a free chart quadratic 0.19 to 0.36. On ViT-B the height explained 0.05 to 0.19 and the free
quadratic less than the height. So on MoLFormer-XL the normal coordinates carry second-order structure in the chart
that the decoder's sheet does not have, about a fifth of their variance in every band. This does not show whether
that structure is the data's or a misfit of this decoder at d = 16 (the encoder's estimated intrinsic dimension is
11, `../qm9/QM9_REPORT.md`).

## Stage R1 on QM9

The tuned probe captures 0.60 (gap), 0.40 (mu), 0.65 (alpha) and 0.69 (cv) of a label's curvature over all 136
patterns, against 0.986 to 0.995 for the twins (label minus twin −0.31 to −0.58). It reads less in the weakly bent
patterns than in the strongly bent ones, beyond what the twins do (contrast 0.07 to 0.13, against 0.17 to 0.23 on
ViT-B). As on ViT-B, a probe that is linear in the embedding bends with the surface and reads the label's curvature
only where the label bends with it.

## The refits on QM9

Each refit is fitted on one half of the patch and scored on the other, over five random half-splits, both ways. At
the tuned penalty, in held-out local R²:

| label | optimal probe's local R² | bend refit | sheet refit | ceiling | linear twins, every refit |
|---|---|---|---|---|---|
| gap | 0.737 | 0.0468 [0.0391, 0.0562] | 0.0302 [0.0252, 0.0363] | 0.0349 [0.0296, 0.0416] | −0.0003 |
| mu | 0.354 | 0.0486 [0.0409, 0.0558] | 0.0310 [0.0238, 0.0390] | 0.0413 [0.0328, 0.0497] | −0.0007 to −0.0006 |
| alpha | 0.777 | 0.0482 [0.0426, 0.0530] | 0.0221 [0.0180, 0.0263] | 0.0258 [0.0215, 0.0301] | −0.0003 |
| cv | 0.796 | 0.0441 [0.0394, 0.0490] | 0.0199 [0.0171, 0.0226] | 0.0230 [0.0202, 0.0257] | −0.0003 to −0.0002 |

Every refit's gain on a label lies above the range of one twin draw against the others. The ceiling's realised curved
gain is 0.91 to 0.93 of its predicted gain, so its gain is curvature it reads. The bend refit's gain is 0.020 to 0.029
curved and 0.019 to 0.026 off the chart, and its curved part alone is 0.70 to 0.88 of the ceiling's. The bends it fits
are small next to the curvature the optimal probe left unread (bend ratio 0.035 to 0.050), as on ViT-B.

Two factors multiply to make the gain ten to fifteen times ViT-B's. First, the labels are more curved (chart quadratic
0.12 to 0.15 of a neighbourhood's held-out variance, against 0.06 to 0.09), so with the same share read, the tuned
probe leaves 0.025 to 0.080 of the variance unread as chart curvature, against 0.006 to 0.016. Second, a refit on
1,024 rows recovers more of it here: the ceiling's predicted gain is 0.56 (mu) to 0.99 (cv) of the unread curvature,
against 0.26 to 0.33 on ViT-B. A label that is less noisy around its curvature lets a half-patch refit find it.

This does not show that a better global probe would do as well, since every refit here is fitted per neighbourhood.
Nor does it show that the gain comes from the decoder's bending as such, since the bend refit's off-chart part is as
large as its curved part.

## The alignment-association test

As on ViT-B: across the 512 neighbourhoods, the partial Spearman correlation of the shape gap with the tuned probe's
local R² under the paper's controls, with the eight twins as the null. For every label the probe reads the label worse
where it bends differently from it:

| label | shape gap: partial ρ | p | interval | twins' range | ViT-B (same label order: mag_r, photo_z, smooth_fraction, stellar_mass) |
|---|---|---|---|---|---|
| gap | −0.369 | 0.0001 | [−0.529, −0.145] | −0.066 to 0.074 | −0.144 |
| mu | −0.507 | 0.0001 | [−0.587, −0.417] | −0.113 to 0.064 | −0.008 |
| alpha | −0.301 | 0.0001 | [−0.416, −0.171] | −0.023 to 0.067 | 0.011 |
| cv | −0.289 | 0.0001 | [−0.423, −0.153] | −0.095 to 0.024 | −0.108 |

The ceiling gains where the tuned probe left the most curvature unread, with rank correlations of 0.89 to 0.95 (ViT-B
0.46 to 0.71), and the bend refit's curved gain is larger where the alignment is lower for all four labels (ViT-B three
of four). On galaxies the tuned probe left 0.6 to 1.6% of a neighbourhood's variance unread as curvature, too small a
part to order neighbourhoods by the probe's accuracy; here it leaves 2.5 to 8%. This is an association across the
neighbourhoods of one surface. It does not show that the shape gap causes the lower R², since another property of a
neighbourhood that goes with both could produce it.

## Limitations

- The comparison with ViT-B changes the data and the encoder at once. It shows that the cost of the shared weight's
  curvature can be ten times larger or more on another dataset, not which of the two makes it so. The other QM9
  encoders would separate them; the code accepts them (`--domain qm9 --encoder`).
- The absolute level of the unread curvature is biased low, as on ViT-B (`../local-probes/README.md`, "Limitations").
  On the labels' noise-free linear parts the optimal probe's unread share reads −0.11 to −0.15 instead of 0 (ViT-B
  −0.21 to −0.26). Every gain and predicted gain is a difference between refits and is not affected.
- A gain is what a refit on 1,024 rows reads, and the refits are local. A refit on more rows would read more.
- The decoder was fitted for this stage, on CPU, and is not the GPU decoder of the earlier QM9 runs (variance
  explained 0.92161 for both). One decoder seed, one patch size, one chart dimension (d = 16, above the estimated 11).
  A decoder at d = 11, or seeds 1 and 2, would show whether the second-order structure the decoder misses moves with
  the decoder.
- At the fixed penalty α = 100 the gains are mostly the probe's shrinkage (bend refit 0.087 to 0.129, ceiling 0.039
  to 0.065 on the labels; the gate's linear targets show the same, `PREREGISTRATION.md` section 3). They are in
  `TABLE.md` and carry no statement.
- Not run: capture against local R² on QM9 at both penalties with the twins' R² as the null, as `../capture-r2/` ran it
  on ViT-B, and a global probe that pays for curvature, which on QM9 would have something to find.

## Reproducing

    # on the remote CPU server (8 threads), from an archive of the commit
    python -m curvyprobes decoder-fit --encoder molformer_xl --d 16 --commit <commit> --threads 8 \
      --embeddings /path/to/data/EffDim/qm9-out/hf/molecules/molformer_xl.parquet \
      --embedding-column molformer_xl_molecules --out <decoder directory>
    python -m curvyprobes alpha-select --domain qm9 --encoder molformer_xl --threads 8 \
      --parquet-path /path/to/data/EffDim/qm9-out/hf/molecules/molformer_xl.parquet \
      --embedding-column molformer_xl_molecules --label-table <qm9_molecules.parquet> --record-path <alpha record>
    COMMON="--domain qm9 --encoder molformer_xl --d 16 --commit <commit> --threads 8 \
      --embeddings /path/to/data/EffDim/qm9-out/hf/molecules/molformer_xl.parquet --embedding-column molformer_xl_molecules \
      --geometry <decoder directory>/09_probe_facing_geometry_d16_seed0.npz \
      --spectra <decoder directory>/ii_rank_molformer_xl_d16_spectra.npz --alpha-table <alpha record>"
    python -m curvyprobes real-r1 $COMMON --stage all --label-table <qm9_molecules.parquet> --out <run directory>
    python -m curvyprobes local-probes $COMMON --stage all --label-table <qm9_molecules.parquet> \
      --r1-record <run directory>/real_r1_molformer_xl_d16.jsonl --out <run directory>
    # the label-free gates: --stage gate, with --alpha-table inputs/provisional_alpha_table.jsonl

    python curvature-experiment/results/qm9-local-probes/owner_test.py
    python curvature-experiment/results/qm9-local-probes/make_table.py
    python curvature-experiment/results/qm9-local-probes/make_figures.py

Records (`records/`):

- `decoder_fit_molformer_xl_d16_seed0.jsonl`: the decoder fit.
- `12_alpha_select_molformer_xl.jsonl`: α\* and the out-of-fold R² per label.
- `real_r1_molformer_xl_d16.*` and `local_probes_molformer_xl_d16.*`: the label runs, in the layout of the ViT-B
  stages' records. Their `_gate` versions are the label-free gates before the pre-registration.
- `local_probes_owner_test_molformer_xl_d16.jsonl`: the alignment-association test.

They hold no label value and nothing per row. Inputs (`inputs/`): the anchor draw, the decoder's spectra at the
anchors, and the label-free provisional penalty table. The decoder weights (sha256 `b2d49f77…c8cce2a`, 5 MB) are in
`curvature-experiment/decoders/`. The geometry at the anchors (303 MB) is not in the repository.

## Compute

| run | where | wall |
|---|---|---|
| decoder fit at d = 16, geometry and spectra | remote server CPU, 8 threads | 55 min, 13 of them imports and the parquet read; the fit 39 min |
| stage R1's label-free gate, 512 anchors | remote server CPU, 8 threads | 4.7 min |
| the local probes' label-free gate with the data-side check, 512 anchors | remote server CPU, 8 threads | 21 min |
| alpha-select, four labels | remote server CPU, 8 threads | 3.7 min |
| stage R1, gate and four labels | remote server CPU, 8 threads | 12.4 min |
| the local probes, gate and four labels | remote server CPU, 8 threads | 45.6 min |
| gate pilot, 16 anchors, both stages | workstation, 6 threads | 5 min |
| the alignment-association test, 10,000 permutations per association | workstation, 4 threads | 26 min |

No GPU. On the remote server the runs wrote about 351 MB under `/path/to/data/effdim/cp-qm9-local/`, most of it the
geometry at the anchors (303 MB). The QM9 label table was read on the server only, and only per-anchor statistics and
aggregates came back.
