"""Is the DeepONet physics-only limit a conditioning problem?

For each model, on every 4th test field (64 fields), the prediction is compared
with the solution of the difference scheme of losses.pde_residual_grid
(check_fd_vs_fem.solve_fd). The residual r is pde_residual_grid of the
prediction itself (boundary values included, as in training). Its part caused
by the coarse modes of the interior error e = prediction - scheme solution is
A e_low (A = matrix of the scheme), so error and loss can be compared:

  err vs FD        relative L2 error against the scheme solution
  rel resid        ||r|| / ||f|| on the interior nodes (f = 1); its square
                   is the training loss_pde
  eig pos          where ||A e|| / ||e|| (interior error only) lies between the
                   smallest (0) and the largest (1) eigenvalue of A, log scale
  err in k<=3      share of the error energy in sine modes sqrt(k^2+l^2) <= 3
  resid from k<=3  ||A e_low||^2 / ||r||^2: share of the residual energy
                   caused by these modes

Ill-conditioning would show as a large error in low modes that causes only a
small part of the residual. No training. Run from the repository root:
    python src/check_conditioning.py
"""
import sys, json, numpy as np, torch
from scipy.sparse.linalg import eigsh
from scipy.fft import dstn
from check_fd_vs_fem import fd_matrix, solve_fd
from plot_prediction import load_run
from data import HeatDataset
from losses import pde_residual_grid

dev = "cpu"
test = HeatDataset("data/test")
n, N = test.n_samples, test.res
kappa = test.kappa_phys.numpy().astype(np.float64).reshape(n, N, N)
u_fem = test.u_raw.numpy().astype(np.float64).reshape(n, N, N)
m = N - 2
idx = range(0, n, 4)  # 64 fields
A = {i: fd_matrix(kappa[i]) for i in idx}
u_fd = {i: solve_fd(kappa[i]) for i in idx}
lam = {}
for i in idx:
    lmin = eigsh(A[i], k=1, sigma=0, which="LM", return_eigenvectors=False)[0]
    lmax = eigsh(A[i], k=1, which="LA", return_eigenvectors=False)[0]
    lam[i] = (lmin, lmax)

@torch.no_grad()
def predict(name):
    model, t, arch, _, _ = load_run(name, dev)
    out = []
    for i in idx:
        ii = torch.tensor([i])
        if arch == "fno":
            kn, c, _, _ = t.grid_batch(ii); un = model(kn, c).reshape(1, -1)
        elif getattr(model, "trunk_kappa", False):
            un = model(t.branch[ii], t.coords, t.kappa_n[ii].reshape(1, -1))
        else:
            un = model(t.branch[ii], t.coords)
        out.append(t.denormalize(un).numpy().reshape(N, N).astype(np.float64))
    return out

K = 3  # low modes: sqrt(k^2+l^2) <= K
kk = np.arange(1, m + 1); kabs = np.sqrt(kk[:, None]**2 + kk[None, :]**2)
def split(e):
    c = dstn(e[1:-1, 1:-1], type=1, norm="ortho")
    lo = np.zeros((N, N)); hi = np.zeros((N, N))
    from scipy.fft import idstn
    lo[1:-1, 1:-1] = idstn(np.where(kabs <= K, c, 0), type=1, norm="ortho")
    hi[1:-1, 1:-1] = idstn(np.where(kabs > K, c, 0), type=1, norm="ortho")
    return lo, hi

runs = {"DeepONet data": "ablation_sensors_stride8", "DeepONet physics (autograd)": "ablation_kappa_physics_n2048",
        "DeepONet physics (grid)": "dgrid_physics_n2048",
        "DeepONet physics (grid, 4225 sensors)": "dgrid_physics_n2048_stride1", "FNO data": "pino_data_n2048_w16", "PINO physics": "pino_physics_n2048",
        # Additional DeepONet variants (section 4.6): kappa at the query point in
        # the trunk, width 175 (size of the FNO), and both.
        "DeepONet data (width 175)": "deeponet_data_n2048_w175",
        "DeepONet physics (grid, kappa in trunk)": "dgrid_physics_n2048_trunkkappa",
        "DeepONet physics (grid, width 175)": "dgrid_physics_n2048_w175",
        "DeepONet physics (grid, width 175, kappa in trunk)": "dgrid_physics_n2048_trunkkappa_w175"}
preds = {k: predict(v) for k, v in runs.items()}
preds["FEM solution"] = [u_fem[i] for i in idx]
f = np.ones(m * m)
rows = []
for name, P in preds.items():
    eps, R, leff_rel, lo_err, lo_res = [], [], [], [], []
    for p, i in zip(P, idx):
        e = p - u_fd[i]                       # error against the scheme solution
        r = pde_residual_grid(torch.tensor(p)[None, ..., None], torch.tensor(kappa[i])[None, ..., None],
                              f=1.0).numpy().ravel()   # residual of the prediction, as in training
        eps.append(np.linalg.norm(e) / np.linalg.norm(u_fd[i]))
        R.append(np.linalg.norm(r) / np.linalg.norm(f))
        le = np.linalg.norm(A[i] @ e[1:-1, 1:-1].ravel()) / np.linalg.norm(e[1:-1, 1:-1])
        leff_rel.append(np.log(le / lam[i][0]) / np.log(lam[i][1] / lam[i][0]))  # 0 = lowest mode, 1 = highest
        lo, hi = split(e)
        lo_err.append(np.linalg.norm(lo) ** 2 / np.linalg.norm(e[1:-1, 1:-1]) ** 2)
        rl = A[i] @ lo[1:-1, 1:-1].ravel()
        lo_res.append(np.linalg.norm(rl) ** 2 / np.linalg.norm(r) ** 2)
    bnd = np.mean([np.max(np.abs(p[[0, -1], :])) for p in P])
    rows.append((name, np.mean(eps), np.median(R), np.median(leff_rel), np.median(lo_err), np.median(lo_res), bnd))
print(f"lambda_min median {np.median([l[0] for l in lam.values()]):.1f}, lambda_max {np.median([l[1] for l in lam.values()]):.0f}")
print(f"{'model':30}{'err vs FD':>10}{'rel resid':>11}{'eig pos':>9}{'err in k<=3':>12}{'resid from k<=3':>16}{'max|u| bnd':>11}")
for r in rows: print(f"{r[0]:30}{r[1]:10.4f}{r[2]:11.4f}{r[3]:9.2f}{r[4]:12.2f}{r[5]:16.3f}{r[6]:11.1e}")

with open("results/figures/conditioning.json", "w") as fh:
    json.dump([dict(zip(["model", "err_vs_fd", "rel_resid_median", "eig_pos_median",
                         "err_share_low_median", "resid_share_low_median", "max_boundary"], r))
               for r in rows], fh, indent=2, default=float)
print("Wrote results/figures/conditioning.json")
