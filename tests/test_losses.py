"""Tests for the loss terms and the physics-related parts of the dataset.

Run from the repository root with either of:
    python -m pytest tests/
    python tests/test_losses.py

The PDE residual is checked against a manufactured solution: pick u and kappa,
compute the matching source f by hand, and the residual must vanish.
"""

import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data import HeatDataset  # noqa: E402
from losses import boundary_loss, data_loss, derivatives, pde_residual  # noqa: E402
from models import DeepONet  # noqa: E402


# --- manufactured solution ------------------------------------------------
# u*     = sin(pi x) sin(pi y)
# kappa* = 1 + 0.5 x y      (not symmetric in its gradient: swapped axes show up)
# f*     = -(kappa* lap(u*) + grad(kappa*) . grad(u*))

def manufactured(coords):
    x, y = coords[..., 0], coords[..., 1]
    u = torch.sin(math.pi * x) * torch.sin(math.pi * y)
    kappa = 1.0 + 0.5 * x * y
    grad_kappa = torch.stack([0.5 * y, 0.5 * x], dim=-1)
    u_x = math.pi * torch.cos(math.pi * x) * torch.sin(math.pi * y)
    u_y = math.pi * torch.sin(math.pi * x) * torch.cos(math.pi * y)
    lap_u = -2.0 * math.pi ** 2 * u
    f = -(kappa * lap_u + grad_kappa[..., 0] * u_x + grad_kappa[..., 1] * u_y)
    return u, kappa, grad_kappa, f


def random_coords(batch=4, n_points=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(batch, n_points, 2, dtype=torch.float64, generator=g).requires_grad_(True)


def test_residual_vanishes_for_manufactured_solution():
    coords = random_coords()
    u, kappa, grad_kappa, f = manufactured(coords)
    r = pde_residual(u, coords, kappa.detach(), grad_kappa.detach(), f.detach())
    assert r.abs().max().item() < 1e-10


def test_residual_detects_swapped_kappa_gradient():
    # Guards against mixing up the x and y axes of grad kappa.
    coords = random_coords()
    u, kappa, grad_kappa, f = manufactured(coords)
    swapped = grad_kappa.flip(-1)
    r = pde_residual(u, coords, kappa.detach(), swapped.detach(), f.detach())
    assert r.abs().max().item() > 1e-2


def test_derivatives_do_not_mix_samples():
    # u_b = a_b (x^2 + y^2) has Laplacian 4 a_b. If the batch were mixed by the
    # summation inside derivatives(), every sample would get the same value.
    coords = random_coords(batch=3)
    a = torch.tensor([1.0, -2.0, 5.0], dtype=torch.float64)
    u = a[:, None] * (coords[..., 0] ** 2 + coords[..., 1] ** 2)
    grad_u, lap_u = derivatives(u, coords)
    assert torch.allclose(lap_u, 4.0 * a[:, None].expand_as(lap_u))
    assert torch.allclose(grad_u, 2.0 * a[:, None, None] * coords)


def test_forward_pointwise_matches_forward():
    torch.manual_seed(0)
    model = DeepONet(n_sensors=81)
    branch = torch.randn(3, 81)
    coords = torch.rand(20, 2)
    shared = model(branch, coords)
    pointwise = model.forward_pointwise(branch, coords.expand(3, -1, -1))
    assert torch.allclose(shared, pointwise, atol=1e-6)


def test_data_loss_is_plain_mse():
    torch.manual_seed(0)
    model = DeepONet(n_sensors=81)
    branch, coords, target = torch.randn(3, 81), torch.rand(20, 2), torch.randn(3, 20)
    expected = torch.nn.functional.mse_loss(model(branch, coords), target)
    assert torch.equal(data_loss(model, branch, coords, target), expected)


class ConstantModel(torch.nn.Module):
    """Returns the same normalized value everywhere."""

    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, branch, coords):
        return torch.full((branch.shape[0], coords.shape[0]), self.value)


def test_boundary_loss_zero_for_zero_temperature():
    stats = {"u_mean": 0.03, "u_std": 0.02}
    # u_phys = 0  <=>  u_n = -u_mean / u_std
    model = ConstantModel(-stats["u_mean"] / stats["u_std"])
    loss = boundary_loss(model, torch.zeros(2, 81), torch.rand(10, 2), stats)
    assert loss.item() < 1e-12


def test_boundary_loss_in_normalized_units():
    # u_phys = u_std everywhere must give a loss of exactly 1.
    stats = {"u_mean": 0.03, "u_std": 0.02}
    model = ConstantModel(1.0 - stats["u_mean"] / stats["u_std"])
    loss = boundary_loss(model, torch.zeros(2, 81), torch.rand(10, 2), stats)
    assert abs(loss.item() - 1.0) < 1e-5


# --- dataset: grad kappa and point sampling -------------------------------

def smooth_kappa(res):
    grid = np.linspace(0.0, 1.0, res)
    x, y = np.meshgrid(grid, grid, indexing="ij")
    kappa = np.exp(0.3 * np.sin(2 * np.pi * x) + y ** 2)
    dk_dx = kappa * 0.6 * np.pi * np.cos(2 * np.pi * x)
    dk_dy = kappa * 2.0 * y
    return kappa, dk_dx, dk_dy


def write_dataset(folder, kappa):
    """Minimal dataset.npz in the format HeatDataset reads."""
    rng = np.random.default_rng(0)
    u = rng.random(kappa.shape) + 0.1
    np.savez(Path(folder) / "dataset.npz", kappa=kappa.astype(np.float32), u=u.astype(np.float32))


def grad_kappa_error(res):
    kappa, dk_dx, dk_dy = smooth_kappa(res)
    with tempfile.TemporaryDirectory() as tmp:
        write_dataset(tmp, kappa[None])
        ds = HeatDataset(tmp)
    exact = np.stack([dk_dx, dk_dy], axis=-1).reshape(-1, 2)
    interior = ds.interior_idx.numpy()
    diff = ds.grad_kappa_phys[0].numpy()[interior] - exact[interior]
    return np.abs(diff).max()


def test_grad_kappa_second_order():
    # Central differences: halving h should cut the error by about 4.
    errors = [grad_kappa_error(res) for res in (17, 33, 65)]
    orders = [math.log2(errors[i] / errors[i + 1]) for i in range(2)]
    assert all(1.8 < o < 2.2 for o in orders), (errors, orders)


def test_grad_kappa_matches_coords_ordering():
    # grad_kappa_phys[:, k] must belong to the same point as coords[k].
    res = 65
    kappa, dk_dx, dk_dy = smooth_kappa(res)
    with tempfile.TemporaryDirectory() as tmp:
        write_dataset(tmp, kappa[None])
        ds = HeatDataset(tmp)
    x, y = ds.coords[:, 0].double(), ds.coords[:, 1].double()
    exact_dx = torch.exp(0.3 * torch.sin(2 * math.pi * x) + y ** 2) * 0.6 * math.pi * torch.cos(2 * math.pi * x)
    interior = ds.interior_idx
    err = (ds.grad_kappa_phys[0, interior, 0].double() - exact_dx[interior]).abs().max()
    scale = exact_dx[interior].abs().max()
    # Relative error at the level of the finite-difference error; a mix-up of
    # the point ordering or of the x and y axes gives errors of order 1.
    assert (err / scale).item() < 1e-2, (err / scale).item()


def test_collocation_batch_pairs_samples_and_points():
    res, n = 17, 5
    rng = np.random.default_rng(1)
    kappa = np.exp(rng.normal(size=(n, res, res)))
    with tempfile.TemporaryDirectory() as tmp:
        write_dataset(tmp, kappa)
        ds = HeatDataset(tmp)
    idx = torch.tensor([3, 0, 4])
    n_points = len(idx)  # equal to the batch size on purpose: wrong pairing would not crash
    g = torch.Generator().manual_seed(0)
    branch, coords, k, gk = ds.collocation_batch(idx, n_points, generator=g)

    assert coords.shape == (3, n_points, 2) and k.shape == (3, n_points) and gk.shape == (3, n_points, 2)
    assert torch.equal(branch, ds.branch[idx])
    # Interior only: no coordinate on the boundary.
    assert coords.min() > 0.0 and coords.max() < 1.0
    # Each value must come from its own sample at its own point.
    for b in range(len(idx)):
        for p in range(n_points):
            i = int(round(coords[b, p, 0].item() * (res - 1)))
            j = int(round(coords[b, p, 1].item() * (res - 1)))
            assert abs(k[b, p].item() - kappa[idx[b], i, j]) < 1e-5


def test_boundary_batch_covers_boundary_only():
    res = 17
    kappa, _, _ = smooth_kappa(res)
    with tempfile.TemporaryDirectory() as tmp:
        write_dataset(tmp, kappa[None])
        ds = HeatDataset(tmp)
    _, coords = ds.boundary_batch(torch.tensor([0]))
    on_edge = (coords == 0.0) | (coords == 1.0)
    assert coords.shape == (4 * (res - 1), 2)
    assert on_edge.any(dim=-1).all()


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except AssertionError as err:
            failed += 1
            print(f"FAIL  {name}: {err}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
