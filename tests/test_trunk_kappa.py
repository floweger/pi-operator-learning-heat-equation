"""Tests for the DeepONet option trunk_kappa (kappa at the query point in the trunk).

With `trunk_kappa: true` in cfg["model"], the trunk receives (x, y, kappa_n(x))
instead of (x, y), so the basis functions depend on the field locally. The
output stays a linear combination of the trunk functions. The option tests
whether the physics-informed DeepONet fails because its output at x has no
direct access to kappa(x). These tests check:

- without the option, the DeepONet is unchanged (parameters, forward);
- with the option, forward needs kappa_n, the output at a node depends on
  kappa only at that node and through the branch, and the autograd path
  refuses to run;
- grid coordinates and the flattened kappa_n use the same node order;
- train.py trains the option with the grid residual in the physics regime and
  rejects it in every other combination.

Run from the repository root with either of:
    python -m pytest tests/
    python tests/test_trunk_kappa.py
"""

import math
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data import HeatDataset  # noqa: E402
from models import DeepONet  # noqa: E402
from test_n_kappa import N_POOL, N_TRAIN, make_workspace, run, inside  # noqa: E402

SMALL = {"p": 4, "branch_hidden": 8, "trunk_hidden": 8, "n_layers": 2}


def test_default_unchanged():
    torch.manual_seed(0)
    model = DeepONet(n_sensors=81)
    assert sum(p.numel() for p in model.parameters()) == 34851
    branch, coords = torch.randn(3, 81), torch.rand(20, 2)
    assert model(branch, coords).shape == (3, 20)
    try:
        model(branch, coords, torch.zeros(3, 20))
    except ValueError:
        pass
    else:
        raise AssertionError("kappa_n was accepted without trunk_kappa")


def test_trunk_kappa_shapes_and_errors():
    torch.manual_seed(0)
    model = DeepONet(n_sensors=81, trunk_kappa=True)
    # One more trunk input: 50 more weights in the first trunk layer.
    assert sum(p.numel() for p in model.parameters()) == 34851 + 50
    branch, coords, kappa_n = torch.randn(3, 81), torch.rand(20, 2), torch.randn(3, 20)
    assert model(branch, coords, kappa_n).shape == (3, 20)
    for call in (lambda: model(branch, coords),
                 lambda: model.forward_pointwise(branch, coords.expand(3, -1, -1))):
        try:
            call()
        except (ValueError, NotImplementedError):
            continue
        raise AssertionError("trunk_kappa model ran without kappa or with autograd")


def test_output_depends_on_local_kappa_only():
    # Changing kappa_n at one node (with the same branch input) must change the
    # output at that node and nowhere else.
    torch.manual_seed(0)
    model = DeepONet(n_sensors=9, trunk_kappa=True, **SMALL)
    branch, coords, kappa_n = torch.randn(2, 9), torch.rand(10, 2), torch.randn(2, 10)
    with torch.no_grad():
        base = model(branch, coords, kappa_n)
        changed = kappa_n.clone()
        changed[0, 3] += 1.0
        out = model(branch, coords, changed)
    diff = (out - base).abs()
    assert diff[0, 3] > 1e-6, diff
    diff[0, 3] = 0.0
    assert diff.max() < 1e-7, diff


def test_coords_and_kappa_same_node_order():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_workspace(root)
        with inside(root):
            ds = HeatDataset("data/train")
    res = ds.res
    grid = torch.linspace(0.0, 1.0, res)
    k = torch.arange(res * res)
    # Flattened node k is grid node (i, j) = (k // res, k % res), first axis = x.
    assert torch.allclose(ds.coords[:, 0], grid[k // res])
    assert torch.allclose(ds.coords[:, 1], grid[k % res])
    flat = ds.kappa_n.reshape(ds.n_samples, -1)
    assert torch.equal(flat[:, k], ds.kappa_n[:, k // res, k % res, 0])


def test_train_physics_grid_with_trunk_kappa():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_workspace(root)
        history, metrics = run(root, regime="physics", n_train=N_POOL, residual="grid",
                               model={**SMALL, "trunk_kappa": True})
    for name in ("train_loss", "loss_pde", "loss_bc"):
        assert all(math.isfinite(v) for v in history[name]), name
    assert math.isfinite(metrics["test_error"])
    expected = sum(p.numel() for p in DeepONet(n_sensors=25, trunk_kappa=True, **SMALL).parameters())
    assert metrics["parameter_count"] == expected


def test_trunk_kappa_rejected_elsewhere():
    bad = [
        dict(regime="physics", n_train=N_POOL),                         # autograd residual
        dict(regime="hybrid", n_train=N_TRAIN, n_kappa=N_POOL, residual="grid"),
        dict(regime="data", n_train=N_TRAIN),
        dict(regime="physics", n_train=N_POOL, residual="grid", architecture="nomad"),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_workspace(root)
        for case in bad:
            try:
                run(root, model={**SMALL, "trunk_kappa": True}, **case)
            except ValueError:
                continue
            raise AssertionError(f"trunk_kappa was accepted for {case}")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
