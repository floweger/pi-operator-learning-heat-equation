# Solver verification (constant kappa = 5.0)

Element: bilinear (ElementQuad1), expected L2 order: 2.
Commit 'cc03c90a', 2026-09-26T07:30:40+00:00.

| n | h | DOFs | rel. L2 error | observed order |
|---|---|---|---|---|
| 8 | 0.1429 | 64 | 1.748e-02 | - |

| 16 | 0.0667 | 256 | 3.752e-03 | 2.22 |

| 32 | 0.0323 | 1024 | 8.760e-04 | 2.10 |

| 64 | 0.0159 | 4096 | 2.119e-04 | 2.05 |

| 128 | 0.0079 | 16384 | 5.228e-05 | 2.02 |
