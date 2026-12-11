"""Tests for the FNO model and the grid-based physics loss (PINO).

Run from the repository root with either of:
    python -m pytest tests/
    python tests/test_pino.py

Conventions these tests expect (same as the DeepONet code):
- Fields are (batch, Nx, Ny, 1) on a uniform grid over the unit square,
  first axis x, second axis y (meshgrid with indexing="ij", as in data.py).
- coords: (batch, Nx, Ny, 2) with x in channel 0 and y in channel 1.
- The FNO returns u_n = (u - u_mean) / u_std and has no built-in boundary
  condition; u = 0 on the boundary is a loss term (soft constraint), as for
  the DeepONet.
- physics_loss_grid(u_n, kappa, stats) and boundary_loss_grid(u_n, stats)
  take the model output, so one FNO call serves both terms.
- pde_residual_grid(u_phys, kappa, f) works in physical units, takes the grid
  spacing from the shape (h = 1 / (N - 1)), and returns the residual on the
  interior nodes, (batch, Nx - 2, Ny - 2). f is either a number or a field of
  the same shape as u_phys.
"""

import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from losses import (boundary_loss_grid, boundary_mask, data_loss,  # noqa: E402
                    pde_residual_grid, physics_loss_grid)
from models import FNO  # noqa: E402


def grid_coords(n, batch=1):
    """(batch, n, n, 2) coordinates of a uniform grid, indexing "ij"."""
    g = torch.linspace(0.0, 1.0, n)
    x, y = torch.meshgrid(g, g, indexing="ij")
    return torch.stack([x, y], dim=-1).expand(batch, n, n, 2).clone()


def manufactured(coords):
    """u* = sin(pi x) sin(pi y), kappa* = 1 + 0.5 x, f* = -div(kappa* grad u*).

    kappa* depends on x only, so swapped axes in the residual would show up.
    Returns u, kappa, f, each (batch, Nx, Ny, 1), in float64.
    """
    x, y = coords[..., 0].double(), coords[..., 1].double()
    u = torch.sin(math.pi * x) * torch.sin(math.pi * y)
    kappa = 1.0 + 0.5 * x
    u_x = math.pi * torch.cos(math.pi * x) * torch.sin(math.pi * y)
    lap_u = -2.0 * math.pi ** 2 * u
    f = -(kappa * lap_u + 0.5 * u_x)
    return u[..., None], kappa[..., None], f[..., None]


# --- FNO -------------------------------------------------------------------

def test_fno_output_shape():
    torch.manual_seed(0)
    model = FNO()
    for n in (65, 33):  # the same weights work on any grid size
        out = model(torch.randn(3, n, n, 1), grid_coords(n, batch=3))
        assert out.shape == (3, n, n, 1), (n, out.shape)


def test_fno_gradients_reach_all_parameters():
    torch.manual_seed(0)
    model = FNO()
    out = model(torch.randn(2, 33, 33, 1), grid_coords(33, batch=2))
    out.pow(2).mean().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"no gradient for {name}"
        assert torch.isfinite(p.grad).all(), f"non-finite gradient for {name}"


def test_fno_has_no_built_in_boundary_condition():
    # Soft constraint: an untrained FNO is not zero on the boundary.
    torch.manual_seed(0)
    out = FNO()(torch.randn(2, 17, 17, 1), grid_coords(17, batch=2)).squeeze(-1)
    edge = out[:, boundary_mask(17, 17)]
    assert edge.abs().max() > 1e-3, edge.abs().max()


# --- residual on the grid ---------------------------------------------------

def test_residual_shape_and_scalar_source():
    coords = grid_coords(17, batch=2)
    u = torch.zeros(2, 17, 17, 1)
    r = pde_residual_grid(u, torch.ones_like(u), f=1.0)
    assert r.shape == (2, 15, 15), r.shape
    # u = 0 everywhere: the residual is -f at every interior node.
    assert torch.allclose(r, torch.full_like(r, -1.0)), r


def test_residual_exact_for_quadratic():
    # -u'' = 1 with u = x (1 - x) / 2 and kappa = 1. Second differences are
    # exact for quadratics, so the discrete residual must vanish (this also
    # checks the 1/h^2 scaling).
    coords = grid_coords(33).double()
    x = coords[..., 0:1]
    u = 0.5 * x * (1.0 - x)
    r = pde_residual_grid(u, torch.ones_like(u), f=1.0)
    assert r.abs().max() < 1e-9, r.abs().max()


def test_residual_converges_second_order():
    # Manufactured solution with variable kappa: halving h must cut the
    # residual by about 4 (second order).
    rms = []
    for n in (33, 65):
        u, kappa, f = manufactured(grid_coords(n))
        rms.append(pde_residual_grid(u, kappa, f).pow(2).mean().sqrt().item())
    ratio = rms[0] / rms[1]
    assert 3.5 < ratio < 4.5, (rms, ratio)


def test_residual_small_for_fem_solutions():
    # The FEM solutions (bilinear elements) are not exact solutions of the
    # difference scheme, but close: measured RMS 0.005 for f = 1.
    path = ROOT / "data" / "train" / "dataset.npz"
    if not path.exists():
        print("  (skipped: data/train/dataset.npz not found)")
        return
    with np.load(path) as raw:
        kappa = torch.tensor(raw["kappa"][:16], dtype=torch.float64)[..., None]
        u = torch.tensor(raw["u"][:16], dtype=torch.float64)[..., None]
    rms = pde_residual_grid(u, kappa, f=1.0).pow(2).mean().sqrt().item()
    assert rms < 0.02, rms


# --- loss --------------------------------------------------------------------

def test_physics_loss_grid_uses_physical_units():
    # The exact solution in normalized units must give a loss of ~0: the loss
    # has to convert u_n back with u_std and u_mean.
    coords = grid_coords(33).double()
    x = coords[..., 0:1]
    u_phys = 0.5 * x * (1.0 - x)
    stats = {"u_mean": 0.03, "u_std": 0.02}
    u_n = (u_phys - stats["u_mean"]) / stats["u_std"]
    loss = physics_loss_grid(u_n, torch.ones_like(u_phys), stats)
    assert loss < 1e-12, loss


STATS = {"u_mean": 0.03, "u_std": 0.02}


def as_normalized(u_phys):
    return (u_phys - STATS["u_mean"]) / STATS["u_std"]


def test_boundary_mask():
    mask = boundary_mask(5, 4)
    assert mask.shape == (5, 4)
    assert int(mask.sum()) == 2 * 5 + 2 * 4 - 4  # every node once
    assert not mask[1:-1, 1:-1].any()


def test_boundary_loss_grid_zero_for_zero_boundary():
    # u_phys = 0 on the whole boundary. In normalized units that is
    # -u_mean / u_std, not 0, so this also checks the conversion.
    coords = grid_coords(17).double()
    x, y = coords[..., 0:1], coords[..., 1:2]
    loss = boundary_loss_grid(as_normalized(x * (1 - x) * y * (1 - y)), STATS)
    assert loss < 1e-20, loss


def test_boundary_loss_grid_same_definition_as_deeponet():
    # Constant u_phys = c: loss = (c / u_std)^2, as in losses.boundary_loss.
    c = 0.01
    loss = boundary_loss_grid(as_normalized(torch.full((1, 17, 17, 1), c, dtype=torch.float64)),
                              STATS)
    expected = (c / STATS["u_std"]) ** 2
    assert abs(loss.item() - expected) < 1e-12, (loss.item(), expected)


def test_boundary_loss_grid_counts_corners_once():
    # One corner at u_phys = 1, everything else 0: the loss is
    # (1 / u_std)^2 divided by the number of boundary nodes, 4 (N - 1).
    n = 9
    u_phys = torch.zeros(1, n, n, 1, dtype=torch.float64)
    u_phys[0, 0, 0, 0] = 1.0
    loss = boundary_loss_grid(as_normalized(u_phys), STATS)
    expected = (1.0 / STATS["u_std"]) ** 2 / (4 * (n - 1))
    assert abs(loss.item() - expected) < 1e-9 * expected, (loss.item(), expected)


def test_data_loss_works_for_fno():
    # data_loss(model, input, coords, target) only calls the model, so it can be
    # used for the FNO with the full field as target.
    torch.manual_seed(0)
    model = FNO()
    kappa_n, coords = torch.randn(2, 17, 17, 1), grid_coords(17, batch=2)
    target = torch.randn(2, 17, 17, 1)
    loss = data_loss(model, kappa_n, coords, target)
    expected = (model(kappa_n, coords) - target).pow(2).mean()
    assert torch.isclose(loss, expected), (loss, expected)


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as err:  # noqa: BLE001  (also report crashes)
            failed += 1
            print(f"FAIL  {name}: {type(err).__name__}: {err}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
