"""Tests for HeatDataset.grid_batch, the full-field batches for the FNO.

Run from the repository root with either of:
    python -m pytest tests/
    python tests/test_grid_batch.py

grid_batch(idx) must return, for the samples idx in this order,
    kappa_n  (batch, res, res, 1)  normalized log kappa, the model input
    coords   (batch, res, res, 2)  grid coordinates, x in channel 0
    kappa    (batch, res, res, 1)  physical kappa, for the residual
    target   (batch, res, res, 1)  normalized FEM solution u_n
with the first grid axis = x (meshgrid with indexing="ij"), i.e. the same
layout as the flat arrays used by the DeepONet (coords, kappa_phys, u).
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data import HeatDataset  # noqa: E402

RES = 17
N_FIELDS = 6
IDX = torch.tensor([3, 0, 4])  # not sorted: the order must be kept


def make_dataset(folder):
    """dataset.npz with fields that differ along x and y, so swapped axes show."""
    rng = np.random.default_rng(0)
    kappa = np.exp(0.5 * rng.normal(size=(N_FIELDS, RES, RES)))
    u = rng.random((N_FIELDS, RES, RES)) * 0.07
    np.savez(Path(folder) / "dataset.npz",
             kappa=kappa.astype(np.float32), u=u.astype(np.float32))
    return kappa.astype(np.float32), u.astype(np.float32)


def load(folder, **kwargs):
    return HeatDataset(folder, n_samples=5, **kwargs)


def test_shapes_and_types():
    with tempfile.TemporaryDirectory() as tmp:
        make_dataset(tmp)
        out = load(tmp, sensor_stride=4).grid_batch(IDX)
    expected = [(3, RES, RES, 1), (3, RES, RES, 2), (3, RES, RES, 1), (3, RES, RES, 1)]
    for name, tensor, shape in zip(("kappa_n", "coords", "kappa", "target"), out, expected):
        assert torch.is_tensor(tensor), f"{name} is {type(tensor).__name__}, not a tensor"
        assert tensor.shape == shape, (name, tensor.shape)
        assert tensor.dtype == torch.float32, (name, tensor.dtype)


def test_kappa_and_target_match_raw_fields():
    with tempfile.TemporaryDirectory() as tmp:
        kappa_raw, u_raw = make_dataset(tmp)
        ds = load(tmp)
        _, _, kappa, target = ds.grid_batch(IDX)
    assert np.allclose(kappa[..., 0].numpy(), kappa_raw[IDX.numpy()])
    u = target[..., 0].numpy() * ds.stats["u_std"] + ds.stats["u_mean"]
    assert np.allclose(u, u_raw[IDX.numpy()], atol=1e-6)


def test_coords_first_axis_is_x():
    with tempfile.TemporaryDirectory() as tmp:
        make_dataset(tmp)
        _, coords, _, _ = load(tmp).grid_batch(IDX)
    grid = torch.linspace(0.0, 1.0, RES)
    x, y = torch.meshgrid(grid, grid, indexing="ij")
    for b in range(len(IDX)):
        assert torch.allclose(coords[b, ..., 0], x), "channel 0 is not x"
        assert torch.allclose(coords[b, ..., 1], y), "channel 1 is not y"


def test_same_layout_as_flat_arrays():
    # Flattening a grid field must give the arrays the DeepONet uses, point by
    # point: coords, kappa_phys and u share one node order.
    with tempfile.TemporaryDirectory() as tmp:
        make_dataset(tmp)
        ds = load(tmp)
        _, coords, kappa, target = ds.grid_batch(IDX)
    n = len(IDX)
    assert torch.equal(coords.reshape(n, -1, 2)[0], ds.coords)
    assert torch.equal(kappa.reshape(n, -1), ds.kappa_phys[IDX])
    assert torch.equal(target.reshape(n, -1), ds.u[IDX])


def test_kappa_n_is_normalized_log_kappa():
    with tempfile.TemporaryDirectory() as tmp:
        kappa_raw, _ = make_dataset(tmp)
        ds = load(tmp)
        kappa_n, _, _, _ = ds.grid_batch(IDX)
    expected = (np.log(kappa_raw[IDX.numpy()]) - ds.stats["kappa_mean"]) / ds.stats["kappa_std"]
    assert np.allclose(kappa_n[..., 0].numpy(), expected, atol=1e-5)


def test_kappa_n_matches_branch_at_stride_1():
    # With every node as a sensor, the branch input is the flattened kappa_n.
    with tempfile.TemporaryDirectory() as tmp:
        make_dataset(tmp)
        ds = load(tmp, sensor_stride=1)
        kappa_n, _, _, _ = ds.grid_batch(IDX)
    assert torch.equal(kappa_n.reshape(len(IDX), -1), ds.branch[IDX])


def test_kappa_n_is_full_field_for_any_stride():
    # The FNO always gets the full field; sensor_stride only thins the branch.
    with tempfile.TemporaryDirectory() as tmp:
        make_dataset(tmp)
        fine = load(tmp, sensor_stride=1).grid_batch(IDX)[0]
        coarse = load(tmp, sensor_stride=8).grid_batch(IDX)[0]
    assert torch.equal(fine, coarse)


def test_only_selected_samples():
    # A batch of one sample must contain that sample only.
    with tempfile.TemporaryDirectory() as tmp:
        make_dataset(tmp)
        ds = load(tmp)
        one = ds.grid_batch(torch.tensor([4]))
        three = ds.grid_batch(IDX)
    for a, b in zip(one, three):
        assert a.shape[0] == 1
        assert torch.equal(a[0], b[2])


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
