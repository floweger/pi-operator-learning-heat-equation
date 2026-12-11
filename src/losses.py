"""Loss terms: FEM data, PDE residual and boundary condition.

DeepONet: pde_residual, physics_loss, boundary_loss, data_loss (pointwise,
derivatives with autograd).
FNO (PINO): pde_residual_grid, physics_loss_grid, boundary_loss_grid
(on the grid, derivatives with finite differences). data_loss works for both.
Unlike the DeepONet losses, the two grid losses take the model output u_n
instead of the model: one FNO call gives the whole field, so the PDE and the
boundary term share it (one forward and backward pass instead of two, which
also matters for the cost comparison).
All residuals are in physical units and all losses are means, so lambda_pde and
lambda_bc mean the same for both models.
"""

import torch
import torch.nn.functional as F


def derivatives(u, coords):
    """Gradient and Laplacian of u with respect to the coordinates.

    u:      (batch, n_points), computed pointwise from coords
    coords: (batch, n_points, 2) with requires_grad=True
    Returns grad_u (batch, n_points, 2) and lap_u (batch, n_points).

    Summing over all points before each grad call is correct only because
    every u[b, n] depends on coords[b, n] alone (see forward_pointwise).
    """
    grad_u = torch.autograd.grad(u.sum(), coords, create_graph=True)[0]
    u_xx = torch.autograd.grad(grad_u[..., 0].sum(), coords, create_graph=True)[0][..., 0]
    u_yy = torch.autograd.grad(grad_u[..., 1].sum(), coords, create_graph=True)[0][..., 1]
    return grad_u, u_xx + u_yy


def pde_residual(u_phys, coords, kappa, grad_kappa, f):
    """Residual of -div(kappa grad u) = f in expanded form.

    -(kappa * lap(u) + grad(kappa) . grad(u)) - f, zero for the exact solution.
    u_phys must be in physical units.
    """
    grad_u, lap_u = derivatives(u_phys, coords)
    return -(kappa * lap_u + (grad_kappa * grad_u).sum(-1)) - f


def physics_loss(model, branch, coords, kappa, grad_kappa, stats):
    """Mean squared PDE residual at the collocation points.

    coords: (batch, n_points, 2), one set of points per sample.
    """
    coords = coords.requires_grad_(True)
    u_n = model.forward_pointwise(branch, coords)
    u_phys = u_n * stats["u_std"] + stats["u_mean"]
    r = pde_residual(u_phys, coords, kappa, grad_kappa, f=1.0)
    return (r ** 2).mean()


def boundary_loss(model, branch, boundary_coords, stats):
    """Mean squared violation of u = 0 on the boundary, in normalized units.

    boundary_coords: (n_points, 2), shared by all samples (no derivatives needed).
    Dividing by u_std puts this term on the same scale as the data loss;
    in physical units (u ~ 0.07) it would be too small to have any effect.
    """
    u_n = model(branch, boundary_coords)
    u_phys = u_n * stats["u_std"] + stats["u_mean"]
    return ((u_phys / stats["u_std"]) ** 2).mean()


def data_loss(model, branch, coords, target):
    """Mean squared error against the FEM solution, in normalized units.

    coords: (n_points, 2), shared by all samples, as returned by HeatDataset.batch.
    Same computation as the original loss in train.py.
    """
    u_n = model(branch, coords)
    return torch.nn.functional.mse_loss(u_n, target)

def pde_residual_grid(u_phys, kappa, f):
    """Residual of -div(kappa grad u) = f on the interior nodes of a uniform grid.

    Conservative differences (finite-volume form): kappa at the midpoints
    between nodes, fluxes between neighboring nodes, h = 1 / (N - 1) from the
    grid size. Used for the PINO loss term. Second order in h.

    u_phys, kappa: (batch, Nx, Ny, 1), u_phys in physical units
    f: a number or a field of shape (batch, Nx, Ny, 1)
    Returns (batch, Nx-2, Ny-2), zero for the exact solution of the scheme.
    """
    u = u_phys.squeeze(-1)  # (batch, Nx, Ny)
    kappa = kappa.squeeze(-1)  # (batch, Nx, Ny)
    if torch.is_tensor(f):
        f = f.squeeze(-1)[:, 1:-1, 1:-1]  # (batch, Nx-2, Ny-2), interior nodes
    h = 1.0 / (u.shape[1] - 1)

    # kappa at the midpoints between nodes, fluxes between neighboring nodes
    kappa_x_half = 0.5 * (kappa[:, 1:, :] + kappa[:, :-1, :])  # (batch, Nx-1, Ny)
    kappa_y_half = 0.5 * (kappa[:, :, 1:] + kappa[:, :, :-1])  # (batch, Nx, Ny-1)

    flux_x = kappa_x_half * (u[:, 1:, :] - u[:, :-1, :]) / h  # (batch, Nx-1, Ny)
    flux_y = kappa_y_half * (u[:, :, 1:] - u[:, :, :-1]) / h  # (batch, Nx, Ny-1)

    div_flux_x = (flux_x[:, 1:, 1:-1] - flux_x[:, :-1, 1:-1]) / h  # (batch, Nx-2, Ny-2)
    div_flux_y = (flux_y[:, 1:-1, 1:] - flux_y[:, 1:-1, :-1]) / h  # (batch, Nx-2, Ny-2)

    # Compute the PDE residual using the conservative form
    return -(div_flux_x + div_flux_y) - f

def physics_loss_grid(u_n, kappa, stats):
    """Mean squared PDE residual on the interior nodes of the grid.

    u_n:   (batch, Nx, Ny, 1), model output in normalized units
    kappa: (batch, Nx, Ny, 1), physical kappa
    """
    u_phys = u_n * stats["u_std"] + stats["u_mean"]
    r = pde_residual_grid(u_phys, kappa, f=1.0)
    return (r ** 2).mean()


def boundary_mask(nx, ny, device=None):
    """(nx, ny) boolean mask, True on the boundary nodes of the grid."""
    mask = torch.ones(nx, ny, dtype=torch.bool, device=device)
    mask[1:-1, 1:-1] = False
    return mask


def boundary_loss_grid(u_n, stats):
    """Mean squared violation of u = 0 on the boundary nodes, in normalized units.

    Same definition as boundary_loss for the DeepONet: u_phys / u_std, squared
    and averaged over all boundary nodes of all samples. Every boundary node
    counts once (corners included).
    u_n: (batch, Nx, Ny, 1), model output in normalized units.
    """
    u_n = u_n.squeeze(-1)  # (batch, Nx, Ny)
    u_phys = u_n * stats["u_std"] + stats["u_mean"]
    on_boundary = boundary_mask(u_n.shape[1], u_n.shape[2], device=u_n.device)
    return ((u_phys[:, on_boundary] / stats["u_std"]) ** 2).mean()
