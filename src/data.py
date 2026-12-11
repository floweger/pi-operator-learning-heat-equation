"""Dataset loading, normalization and trunk point sampling."""

from pathlib import Path

import numpy as np
import torch


def reference_stats(train_path):
    """Normalization statistics that use no FEM solution.

    kappa: mean and std of log(kappa) over all fields of the training pool.
        kappa fields cost no FEM solve, so using the whole pool is free and
        keeps the statistics the same for every number of training fields.
    u: mean and std over the grid of the exact solution for constant
        kappa = 1 (Fourier series). This only sets the scale of the network
        output and of the residual; it carries no information about the
        solutions for the random kappa fields.
    """
    from verify import analytical

    kappa = np.load(Path(train_path) / "dataset.npz")["kappa"]
    res = kappa.shape[-1]
    grid = np.linspace(0.0, 1.0, res)
    xx, yy = np.meshgrid(grid, grid, indexing="ij")
    u_ref = analytical(xx.ravel(), yy.ravel(), kappa=1.0)

    log_kappa = np.log(kappa)
    return {
        "kappa_mean": float(log_kappa.mean()),
        "kappa_std": float(log_kappa.std()),
        "u_mean": float(u_ref.mean()),
        "u_std": float(u_ref.std()),
    }


class HeatDataset:
    """Load a dataset of steady-state diffusion solutions and provide training batches."""
    def __init__(self, path, n_samples=None, stats=None, sensor_stride=1, device="cpu"):
        raw = np.load(Path(path) / "dataset.npz")
        kappa, u = raw["kappa"], raw["u"]

        if n_samples is not None:
            if n_samples > len(kappa):
                raise ValueError(
                    f"asked for {n_samples} samples, dataset has {len(kappa)}"
                )
            kappa, u = kappa[:n_samples], u[:n_samples]

        self.n_samples = len(kappa)
        self.res = kappa.shape[-1]
        self.kappa_phys = torch.tensor(
            kappa.reshape(self.n_samples, -1), dtype=torch.float32, device=device
        )
        grad = np.gradient(
            kappa,
            1.0 / (self.res - 1),
            1.0 / (self.res - 1),
            axis=(-2, -1),
            edge_order=2,
        )
        self.grad_kappa_phys = torch.tensor(
            np.stack(grad, axis=-1).reshape(self.n_samples, -1, 2),
            dtype=torch.float32,
            device=device,
        )

        if stats is None:
            stats = {
                "kappa_mean": float(np.log(kappa).mean()),
                "kappa_std": float(np.log(kappa).std()),
                "u_mean": float(u.mean()),
                "u_std": float(u.std()),
            }
        self.stats = stats

        kappa_n = (np.log(kappa) - stats["kappa_mean"]) / stats["kappa_std"]
        u_n = (u - stats["u_mean"]) / stats["u_std"]

        self.kappa_n = torch.tensor(
            kappa_n[..., None], dtype=torch.float32, device=device
        )  # (batch, Nx, Ny, 1)

        kappa_sensors = kappa_n[:, ::sensor_stride, ::sensor_stride]
        self.n_sensors = kappa_sensors.shape[1] * kappa_sensors.shape[2]

        self.branch = torch.tensor(
            kappa_sensors.reshape(self.n_samples, -1), dtype=torch.float32, device=device
        )
        self.u = torch.tensor(
            u_n.reshape(self.n_samples, -1), dtype=torch.float32, device=device
        )
        self.u_raw = torch.tensor(
            u.reshape(self.n_samples, -1), dtype=torch.float32, device=device
        )

        grid = np.linspace(0.0, 1.0, self.res)
        xx, yy = np.meshgrid(grid, grid, indexing="ij")
        self.coords = torch.tensor(
            np.stack([xx.ravel(), yy.ravel()], axis=1),
            dtype=torch.float32, device=device
        )

        interior = torch.zeros(self.res, self.res, dtype=torch.bool)
        interior[1:-1, 1:-1] = True
        self.interior_idx = torch.nonzero(interior.ravel(), as_tuple=True)[0].to(device)

        boundary = torch.ones(self.res, self.res, dtype=torch.bool)
        boundary[1:-1, 1:-1] = False
        self.boundary_idx = torch.nonzero(boundary.ravel(), as_tuple=True)[0].to(self.branch.device)

    def denormalize(self, u_n):
        """Convert normalized output back to physical units."""
        return u_n * self.stats["u_std"] + self.stats["u_mean"]

    def batch(self, idx, n_points, generator=None):
        """One training batch: branch inputs, trunk coordinates, targets.
        
        A random subset of trunk points is drawn per batch rather than using
        all res*res of them, which keeps each step cheap and matches where the
        physics residual will later be evaluated.
        """
        device = self.branch.device
        point_idx = torch.randint(
            self.coords.shape[0], (n_points,), device=device, generator=generator
        )
        return self.branch[idx], self.coords[point_idx], self.u[idx][:, point_idx]

    def collocation_batch(self, idx, n_points, generator=None):
        """Random interior nodes, independently for every sample in the batch."""
        pos = torch.randint(0, len(self.interior_idx), (len(idx), n_points), device=self.branch.device, generator=generator)
        node_idx = self.interior_idx[pos] # (batch, n_points)
        coords = self.coords[node_idx] # (batch, n_points, 2)
        kappa = self.kappa_phys[idx[:, None], node_idx] # (batch, n_points)
        grad_kappa = self.grad_kappa_phys[idx[:, None], node_idx] # (batch, n_points, 2)
        return self.branch[idx], coords, kappa, grad_kappa 

    def boundary_batch(self, idx):
        """All boundary nodes, shared by all samples in the batch."""
        coords = self.coords[self.boundary_idx] # (n_points, 2)
        return self.branch[idx], coords

    def grid_batch(self, idx):
        """Full fields on the grid for grid models (FNO).
        
        Returns kappa_n (model input), coords (shared by all samples),
        kappa (physical units, for PDE residual), target (u_n), each
        (batch, res, res, channels) with the first grid axis = x."""
        n = len(idx)
        coords = self.coords.reshape(self.res, self.res, 2).expand(n, -1, -1, -1) # (batch, res, res, 2)
        kappa = self.kappa_phys[idx].reshape(n, self.res, self.res, 1) # (batch, res, res, 1)
        target = self.u[idx].reshape(n, self.res, self.res, 1) # (batch, res, res, 1)
        return self.kappa_n[idx], coords, kappa, target
