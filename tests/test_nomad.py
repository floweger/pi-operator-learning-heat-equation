"""Tests for the NOMAD model (nonlinear decoder) and its use in train.py.

NOMAD replaces the dot product of the DeepONet by a decoder network that maps
the branch output and the query point to the solution. It has the same
interface as the DeepONet, so train.py runs it through the DeepONet code paths.
These tests check:

- output shapes of both forward methods, and that they agree;
- second derivatives with respect to the coordinates work (autograd residual);
- the output is not a linear combination of fixed functions of x, i.e. the
  decoder is really nonlinear in the branch output;
- with the default sizes and 81 sensors, NOMAD has about as many parameters
  as the DeepONet of the study;
- train.py trains NOMAD in all regimes, with the autograd and the grid
  residual, and records the architecture in metrics.json.

Run from the repository root with either of:
    python -m pytest tests/
    python tests/test_nomad.py
"""

import math
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from models import NOMAD, DeepONet  # noqa: E402
from test_n_kappa import N_POOL, N_TRAIN, make_workspace, run  # noqa: E402

NOMAD_MODEL = {"p": 4, "branch_hidden": 8, "decoder_hidden": 8, "n_layers": 2}


def test_shapes_and_paths_agree():
    torch.manual_seed(0)
    model = NOMAD(n_sensors=81)
    branch = torch.randn(8, 81)
    coords = torch.rand(100, 2)
    out = model(branch, coords)
    assert out.shape == (8, 100), out.shape
    out_pw = model.forward_pointwise(branch, coords.expand(8, -1, -1))
    assert out_pw.shape == (8, 100), out_pw.shape
    assert torch.allclose(out, out_pw, atol=1e-6)


def test_second_derivatives():
    torch.manual_seed(0)
    model = NOMAD(n_sensors=81)
    branch = torch.randn(4, 81)
    coords = torch.rand(4, 50, 2, requires_grad=True)
    u = model.forward_pointwise(branch, coords)
    grad = torch.autograd.grad(u.sum(), coords, create_graph=True)[0]
    u_xx = torch.autograd.grad(grad[..., 0].sum(), coords)[0][..., 0]
    assert u_xx.shape == (4, 50)
    assert torch.isfinite(u_xx).all() and u_xx.abs().sum() > 0


def test_decoder_is_nonlinear_in_branch_output():
    # For a DeepONet, u(x) is affine in the branch output b: u(b1 + b2) - u(b2)
    # equals u(b1) - u(0) at every x. For NOMAD this must not hold.
    torch.manual_seed(0)
    model = NOMAD(n_sensors=4, p=6, branch_hidden=8, decoder_hidden=16, n_layers=2)
    x = torch.rand(1, 30, 2)
    b1, b2 = torch.randn(1, 6), torch.randn(1, 6)
    zero = torch.zeros(1, 6)
    with torch.no_grad():
        lhs = model._decode(b1 + b2, x) - model._decode(b2, x)
        rhs = model._decode(b1, x) - model._decode(zero, x)
    assert not torch.allclose(lhs, rhs, atol=1e-4)


def test_parameter_count_close_to_deeponet():
    n_nomad = sum(p.numel() for p in NOMAD(n_sensors=81).parameters())
    n_deeponet = sum(p.numel() for p in DeepONet(n_sensors=81).parameters())
    assert n_nomad == 34801, n_nomad
    assert abs(n_nomad - n_deeponet) / n_deeponet < 0.01, (n_nomad, n_deeponet)


def test_train_runs_all_regimes():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_workspace(root)
        cases = [
            dict(regime="data", n_train=N_TRAIN),
            dict(regime="physics", n_train=N_POOL),
            dict(regime="physics", n_train=N_POOL, residual="grid"),
            dict(regime="hybrid", n_train=N_TRAIN, n_kappa=N_POOL),
            dict(regime="hybrid", n_train=N_TRAIN, n_kappa=N_POOL, residual="grid"),
        ]
        for case in cases:
            history, metrics = run(root, architecture="nomad", model=NOMAD_MODEL, **case)
            assert all(math.isfinite(v) for v in history["train_loss"]), case
            assert math.isfinite(metrics["test_error"]), (case, metrics)
            assert metrics["architecture"] == "nomad", metrics["architecture"]
            expected = sum(p.numel() for p in NOMAD(n_sensors=25, **NOMAD_MODEL).parameters())
            assert metrics["parameter_count"] == expected, (metrics["parameter_count"], expected)


def test_grid_and_autograd_residual_differ():
    # The key `residual` must also switch the residual for NOMAD.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_workspace(root)
        h_auto, _ = run(root, architecture="nomad", model=NOMAD_MODEL,
                        regime="physics", n_train=N_POOL)
        h_grid, _ = run(root, architecture="nomad", model=NOMAD_MODEL,
                        regime="physics", n_train=N_POOL, residual="grid")
    assert h_auto["loss_pde"][0] != h_grid["loss_pde"][0]


def test_unknown_architecture_rejected():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_workspace(root)
        try:
            run(root, architecture="nomads", model=NOMAD_MODEL, n_train=N_TRAIN)
        except ValueError:
            return
    raise AssertionError("architecture: nomads was accepted")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
