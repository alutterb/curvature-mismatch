# Tensor fidelity

Pass lines (fixed in source before any run): noise-free small fixture at n=1000, per label the median over seeds of the median pf_full cosine >= 0.8 and mismatch-norm Spearman >= 0.7 (Spearman not tested for lam0: its true mismatch is only a ridge-shrinkage residual, about 3% of |hess_y|, so its mismatch columns are marked n/i).

What the pre-registered line can and cannot show: on the unit sphere <w_N, II> = <w_N, II_tan> - (w.x_hat) g, and the radial term -(w.x_hat) g is recovered by any estimate with the right tangent plane (w is shared, x_hat is the data point). It dominates pf_full for most labels, so the pf_full line mostly certifies that trivial part. The informative test of the full contraction is the in-sphere part pf_tan, reported beside it against the same 0.8 line; that second line was added after review, not pre-registered. Cosines ignore scale: the relerr columns give the magnitude error.

**Pre-registered (pf_full): FAIL**

**In-sphere part (pf_tan, added after review): FAIL**

| label | cos pf_full | cos pf_tan | rho mismatch | pre-registered | pf_tan line |
|---|---|---|---|---|---|
| lin | +0.333 | +0.002 | +0.713 | FAIL | FAIL |
| nonlin | +0.567 | +0.018 | +0.808 | FAIL | FAIL |
| lam0 | +0.528 | -0.011 | -- | FAIL | FAIL |
| lam0.5 | +0.230 | -0.011 | +0.397 | FAIL | FAIL |
| lam1 | +0.074 | -0.017 | +0.410 | FAIL | FAIL |
| lam2 | +0.100 | -0.020 | +0.350 | FAIL | FAIL |

## Small fixture (d=4, D=64), medians over seeds

| n | noise | label | cos pf_full | cos pf_tan | cos hess_y | cos mismatch | rho mismatch | rho align | p25 cos pf_tan | relerr pf_tan | relerr hess_y | relerr mismatch | var. expl. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1000 | 0 | lin | +0.333 | +0.002 | +0.457 | +0.451 | +0.713 | +0.249 | -0.053 | 14.593 | 1.943 | 1.685 | 0.600 |
| 1000 | 0 | nonlin | +0.567 | +0.018 | +0.444 | +0.437 | +0.808 | +0.683 | -0.041 | 2.916 | 1.874 | 1.850 | 0.600 |
| 1000 | 0 | lam0 | +0.528 | -0.011 | +0.327 | n/i | n/i | +0.023 | -0.071 | 7.941 | 2.963 | 2.658 | 0.600 |
| 1000 | 0 | lam0.5 | +0.230 | -0.011 | +0.286 | +0.250 | +0.397 | +0.283 | -0.069 | 20.563 | 1.996 | 1.945 | 0.600 |
| 1000 | 0 | lam1 | +0.074 | -0.017 | +0.258 | +0.231 | +0.410 | +0.303 | -0.084 | 19.086 | 2.291 | 2.584 | 0.600 |
| 1000 | 0 | lam2 | +0.100 | -0.020 | +0.280 | +0.242 | +0.350 | +0.092 | -0.098 | 14.239 | 2.671 | 2.875 | 0.600 |
| 1000 | 0.125 | lin | +0.318 | -0.005 | +0.484 | +0.489 | +0.728 | +0.179 | -0.058 | 14.950 | 1.979 | 1.603 | 0.594 |
| 1000 | 0.125 | nonlin | +0.566 | +0.029 | +0.444 | +0.446 | +0.808 | +0.694 | -0.041 | 2.809 | 1.859 | 1.800 | 0.594 |
| 1000 | 0.125 | lam0 | +0.528 | -0.005 | +0.348 | n/i | n/i | +0.041 | -0.075 | 8.383 | 2.843 | 2.344 | 0.594 |
| 1000 | 0.125 | lam0.5 | +0.241 | -0.020 | +0.297 | +0.264 | +0.383 | +0.284 | -0.081 | 19.210 | 1.987 | 1.902 | 0.594 |
| 1000 | 0.125 | lam1 | +0.072 | -0.021 | +0.261 | +0.250 | +0.418 | +0.282 | -0.086 | 18.598 | 2.203 | 2.500 | 0.594 |
| 1000 | 0.125 | lam2 | +0.119 | -0.024 | +0.276 | +0.247 | +0.353 | +0.095 | -0.101 | 14.026 | 2.550 | 2.756 | 0.594 |

## Paper scale (d=16, D=768, n=86,471)

Read-out (not a pass line):

| n | noise | label | cos pf_full | cos pf_tan | cos hess_y | cos mismatch | rho mismatch | rho align | p25 cos pf_tan | relerr pf_tan | relerr hess_y | relerr mismatch | var. expl. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
