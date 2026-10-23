1 of 1 encoders have records
0 of 1 encoders complete their battery (main_xfit, seed1, seed2, cf, thin, robust; main_d16 where d_run != 16)

## d per encoder

d_ID = median of mle, two_nn, tle, mind_mlk, rounded half to even (Python round), on a 10,000-row subsample of the row-normalised embeddings (one shared k-NN, k = 10); d_run = min(d_ID, 20).

| encoder | D | params | d_ID | d_run | mle | two_nn | tle | mind_mlk |
|---|---|---|---|---|---|---|---|---|
| synth | 32 | 1 | 2 | 2 | 2.00 | 2.00 | 2.00 | 2.00 |

In effdim, tle and mle are the same formula (the mean of the per-point Levina-Bickel estimate), so where tle == mle the median of the four is the mean of mle and the next value in sorted order. The pre-registered d is kept.

- tle equals mle (exact float equality) in 1 of 1 encoders
- synth: middle pair two_nn, tle (d_ID = round of their mean)

## Synthetic intrinsic-dimension check (unit spheres)

Estimate minus true dimension; n = 10,000 points on a unit sphere of true dimension d, rotated into R^D.

| true d | D | mle | two_nn | tle | mind_mlk |
|---|---|---|---|---|---|
| 8 | 384 | +0.66 | -0.10 | +0.66 | -0.01 |
| 8 | 768 | +0.66 | -0.10 | +0.66 | -0.01 |
| 8 | 3072 | +0.66 | -0.10 | +0.66 | -0.01 |
| 16 | 384 | -0.30 | -1.62 | -0.30 | -1.46 |
| 16 | 768 | -0.30 | -1.62 | -0.30 | -1.46 |
| 16 | 3072 | -0.30 | -1.62 | -0.30 | -1.46 |
| 24 | 384 | -2.36 | -3.64 | -2.36 | -4.01 |
| 24 | 768 | -2.36 | -3.64 | -2.36 | -4.01 |
| 24 | 3072 | -2.36 | -3.64 | -2.36 | -4.01 |

- read low at true d = 24 in every D: mle, two_nn, tle, mind_mlk (of 4)

## Duplicate embeddings

Rows whose embedding equals another row's exactly (sweep/embedding_duplicates.py).

- synth: --

## (a) Mismatch partial negative and significant

### at d_run (main_xfit)

- gap: 0 of 1
- mu: 0 of 1
- alpha: 1 of 1
- cv: 0 of 1

### at d = 16 (main_d16, or main_xfit where d_run = 16)

- gap: 0 of 0
- mu: 0 of 0
- alpha: 0 of 0
- cv: 0 of 0

## (c) Counterfactual: model-normal help exceeds random help, and help > 0.5 (at d_run)

- gap: help > random help in 0 of 1; help > 0.5 in 0 of 1
- mu: help > random help in 0 of 1; help > 0.5 in 0 of 1
- alpha: help > random help in 1 of 1; help > 0.5 in 1 of 1
- cv: help > random help in 0 of 1; help > 0.5 in 0 of 1

## (c') Counterfactual: sign reversal hurts (model-normal hurt > 0.5 and > random hurt, at d_run)

- gap: hurt > 0.5 and hurt > random hurt in 0 of 1
- mu: hurt > 0.5 and hurt > random hurt in 0 of 1
- alpha: hurt > 0.5 and hurt > random hurt in 1 of 1
- cv: hurt > 0.5 and hurt > random hurt in 0 of 1

## (d) Thinned-anchor sign test p_help < 0.05 (at d_run)

- gap: 0 of 1
- mu: 0 of 1
- alpha: 0 of 1
- cv: 0 of 1

## Alignment partial (descriptive; no molecular prior for its sign), at d_run

- gap: 1 negative-significant / 0 positive-significant / 0 non-significant (of 1)
- mu: 0 negative-significant / 0 positive-significant / 1 non-significant (of 1)
- alpha: 0 negative-significant / 0 positive-significant / 1 non-significant (of 1)
- cv: 0 negative-significant / 1 positive-significant / 0 non-significant (of 1)

## Per encoder and label

| encoder | d_run | label | mismatch @d_run | alignment @d_run | mismatch @16 | help | random help | hurt | p_help (thinned) |
|---|---|---|---|---|---|---|---|---|---|
| synth | 2 | gap | +0.18 | -0.14 | -- | 0.42 | 0.46 | 0.54 | 0.5 |
| synth | 2 | mu | +0.14 | +0.05 (ns) | -- | 0.24 | 0.27 | 0.76 | 1 |
| synth | 2 | alpha | -0.74 | -0.07 (ns) | -- | 0.53 | 0.46 | 0.53 | 1 |
| synth | 2 | cv | +0.15 | +0.18 | -- | 0.42 | 0.44 | 0.48 | 1 |

## Encoders that break a claim

- (a) mismatch negative and significant at d_run, gap: synth
- (a) mismatch negative and significant at d_run, mu: synth
- (a) mismatch negative and significant at d_run, alpha: none
- (a) mismatch negative and significant at d_run, cv: synth
- (a) mismatch negative and significant at d = 16, gap: none
- (a) mismatch negative and significant at d = 16, mu: none
- (a) mismatch negative and significant at d = 16, alpha: none
- (a) mismatch negative and significant at d = 16, cv: none
- (c) help > random help, gap: synth
- (c) help > 0.5, gap: synth
- (c) help > random help, mu: synth
- (c) help > 0.5, mu: synth
- (c) help > random help, alpha: none
- (c) help > 0.5, alpha: none
- (c) help > random help, cv: synth
- (c) help > 0.5, cv: synth
- (c') hurt > 0.5 and hurt > random hurt, gap: synth
- (c') hurt > 0.5 and hurt > random hurt, mu: synth
- (c') hurt > 0.5 and hurt > random hurt, alpha: none
- (c') hurt > 0.5 and hurt > random hurt, cv: synth
- (d) sign test p_help < 0.05, gap: synth
- (d) sign test p_help < 0.05, mu: synth
- (d) sign test p_help < 0.05, alpha: synth
- (d) sign test p_help < 0.05, cv: synth

## Reproduction guard (robust job)

- synth: exact PASS, 8 split cells and 36 counterfactual values, max |diff| 0 (split), 0 (counterfactual)
- not run: none

## Stale encoders

- none

## d file in the environment rows

molecules_d.json sha256 ae5a2ada22b12cb0189b5dfce62a97ef57ed29743461943f129cc791a6771717; every split, cf and robust record should carry it.

- synth: 3 of 3 records carry it

## Wall time and peak RSS per job

Exit 124: killed by the --timeout-h limit.

| job | exit | wall (h) | peak RSS (GB) |
|---|---|---|---|
| synth__main_xfit | 0 | 1.00 | 1.0 |

## Stated limits

- Only ChemFM 1B -> 3B is a model-size pair; the five ChemBERTa-2 models share one architecture (5M/10M/77M are pretraining-set sizes).
- The MTR models were pretrained on RDKit descriptors including molar refractivity (close to alpha), so alpha is expected near-linear for them.
- Neighbourhoods (k = 2,048 of 130,744 molecules) cover about 1/64 of the data (galaxies: 1/42).
- Special tokens are inside the mean pool.
- The ChemBERTa-2 tokenizer drops bracket-atom detail ([N+] -> N, [O-] -> O, [nH] -> n), so molecules that differ only there share an embedding (see Duplicate embeddings); zero nearest-neighbour distances pull their two_nn estimate below 1.
- ChemFM inputs carry no BOS (token id 1 is the atom 'He') and no trailing eos (its pretraining appended one).
- d = 20 is the cap and sits at an open question from the d = 20 spike findings; the d = 16 baseline covers it.
