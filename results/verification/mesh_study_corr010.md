# Mesh convergence on random kappa fields (corr_len = 0.1)

No analytical solution exists here, so each resolution is compared against a reference solution at n = 257 on the same kappa field, averaged over 8 fields (sigma = 0.5, field parameters from config '.\configs\data_train.yaml'). Cost is the mean over all fields.

Commit 'e7ca1415', 2026-10-02T17:51:16+00:00.

| n | mean rel. error | max rel. error | order | cost/sample [s] |
|---|---|---|---|---|
| 33 | 2.636e-03 | 3.747e-03 | --- | 0.0069 |
| 65 | 6.368e-04 | 9.078e-04 | 2.05 | 0.0274 |
| 129 | 1.278e-04 | 1.824e-04 | 2.32 | 0.1567 |
