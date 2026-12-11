# Mesh convergence on random kappa fields (corr_len = 0.05)

No analytical solution exists here, so each resolution is compared against a reference solution at n = 257 on the same kappa field, averaged over 8 fields (sigma = 0.5, field parameters from command line). Cost is the mean over all fields.

Commit 'c804ea89', 2026-10-02T18:00:40+00:00.

| n | mean rel. error | max rel. error | order | cost/sample [s] |
|---|---|---|---|---|
| 33 | 9.250e-03 | 1.174e-02 | --- | 0.0067 |
| 65 | 2.324e-03 | 2.917e-03 | 1.99 | 0.0283 |
| 129 | 4.712e-04 | 5.899e-04 | 2.30 | 0.1651 |
