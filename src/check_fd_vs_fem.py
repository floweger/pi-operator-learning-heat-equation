"""How far apart are the FEM solution and the solution of the PINO difference scheme?

The data loss pulls a model toward the FEM solution (Q1 elements, kappa
interpolated between the nodes). The PINO physics loss pulls it toward the
solution of the conservative difference scheme in losses.pde_residual_grid
(kappa averaged at the midpoints between nodes). Both are second order, but
they are not the same discrete solution. Since the test error is measured
against FEM, a model that learns the scheme perfectly still has an error of
about the distance between the two.

This script
  1. builds the sparse matrix A(kappa) of the difference scheme on the
     interior nodes (u = 0 on the boundary, f = 1) and solves A u = f for
     every test field,
  2. checks that this solution makes pde_residual_grid zero (so A is the
     same scheme as the loss) and, for kappa = 1, compares the scheme and
     FEM with the series solution,
  3. reports the relative L2 distance between the scheme and FEM over the
     test fields, defined like the test error (all nodes, physical units),
  4. for the given runs, reports the error of the model against FEM and
     against the scheme.

No training. Run from the repository root:
    python src/check_fd_vs_fem.py [--run RUN ...] [--out results/figures]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from scipy.sparse.linalg import spsolve

from data import HeatDataset
from fem import grid_permutation, make_basis, solve_sample
from losses import pde_residual_grid
from verify import analytical, git_hash

DEFAULT_RUNS = [
    "pino_physics_n2048", "pino_physics_n2048_s1", "pino_physics_n2048_s2",
    "pino_physics_n2048_200k", "pino_physics_n2048_200k_s1", "pino_physics_n2048_200k_s2",
    "pino_hybrid_n2048_all_l1", "pino_hybrid_n2048_all_l1_s1", "pino_hybrid_n2048_all_l1_s2",
    "pino_hybrid_n2048_all_l1_200k",
]


def fd_matrix(kappa):
    """Matrix of the difference scheme in losses.pde_residual_grid.

    kappa: (N, N) nodal values, first axis = x.
    Returns A, a sparse ((N-2)^2, (N-2)^2) matrix with A u_inner = f on the
    interior nodes (row-major order over the interior, first axis = x), so that
    pde_residual_grid(u) = A u_inner - f.
    """
    n_nodes = kappa.shape[0]
    h = 1.0 / (n_nodes - 1)
    m = n_nodes - 2  # interior nodes per axis
    # kappa at the midpoints, same averaging as pde_residual_grid
    kx = 0.5 * (kappa[1:, :] + kappa[:-1, :])  # kx[i, j] between nodes (i, j) and (i+1, j)
    ky = 0.5 * (kappa[:, 1:] + kappa[:, :-1])  # ky[i, j] between nodes (i, j) and (i, j+1)

    i, j = np.meshgrid(np.arange(1, n_nodes - 1), np.arange(1, n_nodes - 1), indexing="ij")
    i, j = i.ravel(), j.ravel()
    row = (i - 1) * m + (j - 1)

    k_east, k_west = kx[i, j], kx[i - 1, j]
    k_north, k_south = ky[i, j], ky[i, j - 1]

    rows = [row]
    cols = [row]
    vals = [(k_east + k_west + k_north + k_south) / h ** 2]
    # neighbors; boundary neighbors are zero (u = 0) and drop out
    for di, dj, k in ((1, 0, k_east), (-1, 0, k_west), (0, 1, k_north), (0, -1, k_south)):
        ni, nj = i + di, j + dj
        inside = (ni >= 1) & (ni <= n_nodes - 2) & (nj >= 1) & (nj <= n_nodes - 2)
        rows.append(row[inside])
        cols.append(((ni - 1) * m + (nj - 1))[inside])
        vals.append(-k[inside] / h ** 2)
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(m * m, m * m))


def solve_fd(kappa, f=1.0):
    """Solution of the difference scheme on the full grid, (N, N), zero on the boundary."""
    n_nodes = kappa.shape[0]
    m = n_nodes - 2
    u_inner = spsolve(fd_matrix(kappa.astype(np.float64)), np.full(m * m, f))
    u = np.zeros((n_nodes, n_nodes))
    u[1:-1, 1:-1] = u_inner.reshape(m, m)
    return u


def rel_l2(a, b):
    """Relative L2 distance of a to b per field, over all nodes. a, b: (n, N, N)."""
    a, b = a.reshape(len(a), -1), b.reshape(len(b), -1)
    return np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)


def summary(values):
    q1, med, q3 = np.percentile(values, [25, 50, 75])
    return {"mean": float(np.mean(values)), "median": float(med), "q1": float(q1),
            "q3": float(q3), "max": float(np.max(values))}


def scheme_residual(u_fd, kappa):
    """Largest |pde_residual_grid| of the scheme solutions, in float64."""
    u = torch.tensor(u_fd, dtype=torch.float64)[..., None]
    k = torch.tensor(kappa, dtype=torch.float64)[..., None]
    return float(pde_residual_grid(u, k, f=1.0).abs().max())


def constant_kappa_check(n_nodes):
    """kappa = 1: scheme and FEM against the series solution, at the nodes."""
    grid = np.linspace(0.0, 1.0, n_nodes)
    xx, yy = np.meshgrid(grid, grid, indexing="ij")
    u_exact = analytical(xx.ravel(), yy.ravel(), 1.0).reshape(1, n_nodes, n_nodes)
    u_fd = solve_fd(np.ones((n_nodes, n_nodes)))[None]
    basis = make_basis(n_nodes)
    u_fem, _ = solve_sample(basis, np.ones(basis.N))
    u_fem = u_fem[grid_permutation(basis, n_nodes)].reshape(1, n_nodes, n_nodes)
    return {"fd_vs_series": float(rel_l2(u_fd, u_exact)[0]),
            "fem_vs_series": float(rel_l2(u_fem, u_exact)[0]),
            "fd_vs_fem": float(rel_l2(u_fd, u_fem)[0])}


@torch.no_grad()
def fno_predictions(run_name, device, chunk=32):
    """Prediction of an FNO run on all test fields, (n, N, N), physical units."""
    from plot_prediction import load_run  # imports matplotlib, so only when needed
    model, test, architecture, arch, regime = load_run(run_name, device)
    if architecture != "fno":
        raise ValueError(f"{run_name}: only FNO runs are supported, got {architecture}")
    out = []
    for start in range(0, test.n_samples, chunk):
        idx = torch.arange(start, min(start + chunk, test.n_samples), device=test.coords.device)
        kappa_n, coords, _, _ = test.grid_batch(idx)
        u_n = model(kappa_n, coords).reshape(len(idx), -1)
        out.append(test.denormalize(u_n).cpu().numpy())
    return np.concatenate(out).reshape(-1, test.res, test.res), arch, regime


def main(run_names, out_dir):
    test = HeatDataset("data/test")
    n, res = test.n_samples, test.res
    kappa = test.kappa_phys.cpu().numpy().astype(np.float64).reshape(n, res, res)
    u_fem = test.u_raw.cpu().numpy().astype(np.float64).reshape(n, res, res)

    # 1. Scheme solution for every test field
    u_fd = np.stack([solve_fd(k) for k in kappa])

    # 2. Checks: the matrix is the loss's scheme; kappa = 1 against the series
    residual = scheme_residual(u_fd, kappa)
    const = constant_kappa_check(res)
    print(f"Largest |pde_residual_grid| of the scheme solutions: {residual:.2e} (f = 1)")
    print(f"kappa = 1: scheme vs series {const['fd_vs_series']:.2e}, "
          f"FEM vs series {const['fem_vs_series']:.2e}, scheme vs FEM {const['fd_vs_fem']:.2e}")
    if residual > 1e-8:
        raise SystemExit("The matrix does not match pde_residual_grid; stopping.")

    # 3. Distance between the scheme and FEM on the test fields
    distance = rel_l2(u_fd, u_fem)
    d = summary(distance)
    print(f"\nScheme vs FEM on {n} test fields (relative L2): mean {d['mean']:.2e}, "
          f"median {d['median']:.2e}, IQR {d['q1']:.2e}-{d['q3']:.2e}, max {d['max']:.2e}")

    # 4. Models against FEM and against the scheme
    device = "cuda" if torch.cuda.is_available() else "cpu"
    runs = []
    if run_names:
        print(f"\n{'run':<32} {'model, regime':<20} {'vs FEM':>9} {'vs scheme':>10}  (means)")
    for name in run_names:
        if not (Path("results") / name / "checkpoint.pt").exists():
            print(f"{name:<32} skipped (no checkpoint)")
            continue
        pred, arch, regime = fno_predictions(name, device)
        vs_fem, vs_fd = rel_l2(pred, u_fem), rel_l2(pred, u_fd)
        runs.append({"run": name, "model": arch, "regime": regime,
                     "vs_fem": summary(vs_fem), "vs_scheme": summary(vs_fd)})
        print(f"{name:<32} {arch + ', ' + regime:<20} {vs_fem.mean():>9.5f} {vs_fd.mean():>10.5f}")

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "fd_vs_fem.json"
    path.write_text(json.dumps({
        "max_scheme_residual": residual,
        "constant_kappa": const,
        "scheme_vs_fem": d,
        "runs": runs,
        "plotting_commit": git_hash(),
    }, indent=2))
    print(f"\nWrote {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", nargs="*", default=DEFAULT_RUNS,
                        help="FNO runs to compare (default: the PINO runs at n = 2048)")
    parser.add_argument("--out", type=Path, default=Path("results") / "figures")
    args = parser.parse_args()
    main(args.run, args.out)
