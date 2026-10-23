1 of 1 encoders have records
0 of 1 encoders complete all 6 jobs

## (a) Mismatch partial negative and significant (main_xfit record)

- mag_r: 0 of 1
- photo_z: 0 of 1
- smooth_fraction: 0 of 1
- stellar_mass: 1 of 1

## (b) Alignment partial sign and significance (main_xfit record)

Paper's claim per label (main.tex): mag_r and photo_z positive and significant; stellar_mass non-significant; smooth_fraction no stated claim ("less consistent"). Exceptions are encoders that do not match their label's claim.

- mag_r: 1 negative-significant / 0 positive-significant / 0 non-significant (of 1); paper claim: positive-significant
- photo_z: 0 negative-significant / 1 positive-significant / 0 non-significant (of 1); paper claim: positive-significant
- smooth_fraction: 0 negative-significant / 1 positive-significant / 0 non-significant (of 1); no paper claim
- stellar_mass: 0 negative-significant / 0 positive-significant / 1 non-significant (of 1); paper claim: non-significant

## (c) Counterfactual: model-normal help exceeds random help, and help > 0.5

- mag_r: help > random help in 0 of 1; help > 0.5 in 0 of 1
- photo_z: help > random help in 0 of 1; help > 0.5 in 0 of 1
- smooth_fraction: help > random help in 1 of 1; help > 0.5 in 0 of 1
- stellar_mass: help > random help in 1 of 1; help > 0.5 in 1 of 1

## (c') Counterfactual: sign reversal hurts (model-normal hurt > 0.5 and > random hurt)

- mag_r: hurt > 0.5 and hurt > random hurt in 0 of 1
- photo_z: hurt > 0.5 and hurt > random hurt in 0 of 1
- smooth_fraction: hurt > 0.5 and hurt > random hurt in 0 of 1
- stellar_mass: hurt > 0.5 and hurt > random hurt in 1 of 1

## (d) Thinned-anchor sign test p_help < 0.05

- mag_r: 0 of 1
- photo_z: 0 of 1
- smooth_fraction: 0 of 1
- stellar_mass: 0 of 1

## Encoders that break a claim

- (a) mismatch negative and significant, mag_r: synth
- (a) mismatch negative and significant, photo_z: synth
- (a) mismatch negative and significant, smooth_fraction: synth
- (a) mismatch negative and significant, stellar_mass: none
- (b) alignment positive and significant, mag_r: synth
- (b) alignment positive and significant, photo_z: none
- (b) alignment non-significant, stellar_mass: none
- (c) help > random help, mag_r: synth
- (c) help > 0.5, mag_r: synth
- (c) help > random help, photo_z: synth
- (c) help > 0.5, photo_z: synth
- (c) help > random help, smooth_fraction: none
- (c) help > 0.5, smooth_fraction: synth
- (c) help > random help, stellar_mass: none
- (c) help > 0.5, stellar_mass: none
- (c') hurt > 0.5 and hurt > random hurt, mag_r: synth
- (c') hurt > 0.5 and hurt > random hurt, photo_z: synth
- (c') hurt > 0.5 and hurt > random hurt, smooth_fraction: synth
- (c') hurt > 0.5 and hurt > random hurt, stellar_mass: none
- (d) sign test p_help < 0.05, mag_r: synth
- (d) sign test p_help < 0.05, photo_z: synth
- (d) sign test p_help < 0.05, smooth_fraction: synth
- (d) sign test p_help < 0.05, stellar_mass: synth

## Reproduction guard (robust job)

- synth: exact PASS, 8 split cells and 36 counterfactual values, max |diff| 0 (split), 0 (counterfactual)
- not run: none

## Stale encoders

- none
