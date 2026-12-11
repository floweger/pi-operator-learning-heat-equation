"""Tests for the DeepONet with the PDE residual on the grid (`residual: grid`).

With `residual: grid` the DeepONet is evaluated at all grid nodes and the
physics and boundary terms use the same finite-difference functions as the
FNO (losses.physics_loss_grid, boundary_loss_grid) instead of automatic
differentiation at random collocation points. These tests run train.py end to
end on the tiny synthetic workspace of test_n_kappa.py and check:

- the DeepONet path gives exactly the same physics and boundary loss as the
  FNO path when both models predict the same field. The test field is not
  symmetric in x and y, so swapped grid axes after the reshape are caught;
- one model call per step serves both terms, as for the FNO;
- a real DeepONet trains with the new key in the physics and hybrid regimes;
- without the key, the DeepONet keeps the autograd residual;
- an unknown value of the key is rejected.

Run from the repository root with either of:
    python -m pytest tests/
    python tests/test_deeponet_grid.py
"""

import math
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import train  # noqa: E402
from test_n_kappa import N_POOL, N_TRAIN, make_workspace, run  # noqa: E402

FNO_MODEL = {"modes1": 4, "modes2": 4, "width": 8, "pad": 2, "n_layers": 2}


def field(xy):
    """A smooth test field that is not symmetric in x and y and not zero on
    the boundary, as a function of coordinates (..., 2)."""
    x, y = xy[..., 0], xy[..., 1]
    return torch.sin(math.pi * x) * torch.sin(2 * math.pi * y) + 0.3 * x + 0.1


class FakeDeepONet(nn.Module):
    """Predicts field(coords) for every sample; counts its calls."""
    calls = 0

    def __init__(self, n_sensors, **kwargs):
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(()))

    def forward(self, branch, coords):
        FakeDeepONet.calls += 1
        values = field(coords) * (1 + self.scale)          # (n_points,)
        return values.expand(branch.shape[0], -1)            # (batch, n_points)


class FakeFNO(nn.Module):
    """Predicts the same field on the grid, (batch, Nx, Ny, 1); counts its calls."""
    calls = 0

    def __init__(self, **kwargs):
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(()))

    def forward(self, kappa_n, coords):
        FakeFNO.calls += 1
        return (field(coords) * (1 + self.scale))[..., None]


def run_with_fakes(root, **overrides):
    """run() with train.DeepONet and train.FNO replaced by the fake models."""
    old = train.DeepONet, train.FNO
    train.DeepONet, train.FNO = FakeDeepONet, FakeFNO
    FakeDeepONet.calls = FakeFNO.calls = 0
    try:
        return run(root, **overrides)
    finally:
        train.DeepONet, train.FNO = old


def test_grid_residual_same_as_fno():
    # Same field, same seed, so the same kappa batches: the first logged
    # physics and boundary losses must agree to rounding.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_workspace(root)
        h_don, _ = run_with_fakes(root, regime="physics", n_train=N_POOL, residual="grid")
        h_fno, _ = run_with_fakes(root, regime="physics", n_train=N_POOL,
                                  architecture="fno", model=FNO_MODEL)
    for name in ("loss_pde", "loss_bc"):
        a, b = h_don[name][0], h_fno[name][0]
        assert math.isclose(a, b, rel_tol=1e-5), (name, a, b)


def test_grid_residual_one_model_call_per_step():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_workspace(root)
        run_with_fakes(root, regime="physics", n_train=N_POOL, residual="grid")
        don_calls = FakeDeepONet.calls
        run_with_fakes(root, regime="physics", n_train=N_POOL,
                       architecture="fno", model=FNO_MODEL)
        fno_calls = FakeFNO.calls
    # Same number of training steps and evaluations: equal calls means one
    # call per step for both terms, as for the FNO.
    assert don_calls == fno_calls, (don_calls, fno_calls)


def test_real_deeponet_trains_with_grid_residual():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_workspace(root)
        for regime, n_kappa in (("physics", N_POOL), ("hybrid", N_POOL)):
            n_train = N_POOL if regime == "physics" else N_TRAIN
            history, metrics = run(root, regime=regime, n_train=n_train, n_kappa=n_kappa,
                                   residual="grid")
            for name in ("train_loss", "loss_pde", "loss_bc"):
                assert all(math.isfinite(v) for v in history[name]), (regime, name)
            assert math.isfinite(metrics["test_error"]), (regime, metrics)


def test_default_keeps_autograd_residual():
    # Without the key the DeepONet must still use the autograd residual at
    # random collocation points, i.e. differ from the grid residual.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_workspace(root)
        h_default, _ = run(root, regime="physics", n_train=N_POOL)
        h_auto, _ = run(root, regime="physics", n_train=N_POOL, residual="autograd")
        h_grid, _ = run(root, regime="physics", n_train=N_POOL, residual="grid")
    assert h_default["train_loss"] == h_auto["train_loss"]
    assert h_default["loss_pde"][0] != h_grid["loss_pde"][0]


def test_unknown_residual_rejected():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_workspace(root)
        try:
            run(root, regime="physics", n_train=N_POOL, residual="grids")
        except ValueError:
            return
    raise AssertionError("residual: grids was accepted")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
