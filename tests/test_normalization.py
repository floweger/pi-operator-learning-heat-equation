"""Tests for the FEM-free normalization of the physics-informed regime.

Run from the repository root with either of:
    python -m pytest tests/
    python tests/test_normalization.py
"""

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data import HeatDataset, reference_stats  # noqa: E402


def write_dataset(folder, kappa, u):
    np.savez(Path(folder) / "dataset.npz",
             kappa=kappa.astype(np.float32), u=u.astype(np.float32))


def random_pool(n=6, res=17, seed=0):
    rng = np.random.default_rng(seed)
    kappa = np.exp(0.5 * rng.normal(size=(n, res, res)))
    u = rng.random((n, res, res)) * 0.07
    return kappa, u


def test_reference_stats_ignore_fem_solutions():
    # Replacing every solution u must not change the statistics.
    kappa, u = random_pool()
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        write_dataset(a, kappa, u)
        write_dataset(b, kappa, 100.0 * u + 3.0)
        assert reference_stats(a) == reference_stats(b)


def test_reference_u_scale_matches_constant_kappa_solution():
    # Exact solution of -lap(u) = 1 on the unit square: mean ~0.0351 over the
    # domain. On a 65 x 65 grid the node average (boundary zeros included)
    # is ~0.0341.
    kappa, u = random_pool(res=65)
    with tempfile.TemporaryDirectory() as tmp:
        write_dataset(tmp, kappa, u)
        stats = reference_stats(tmp)
    assert abs(stats["u_mean"] - 0.03405) < 1e-4
    assert abs(stats["u_std"] - 0.02216) < 1e-4


def test_reference_stats_same_for_every_number_of_fields():
    # With reference stats the normalization of a run does not depend on
    # n_samples, unlike the default (FEM-based) statistics.
    kappa, u = random_pool()
    with tempfile.TemporaryDirectory() as tmp:
        write_dataset(tmp, kappa, u)
        ref = reference_stats(tmp)
        small = HeatDataset(tmp, n_samples=2, stats=ref)
        large = HeatDataset(tmp, n_samples=6, stats=ref)
        default_small = HeatDataset(tmp, n_samples=2)
        default_large = HeatDataset(tmp, n_samples=6)
    assert small.stats == large.stats == ref
    assert default_small.stats["u_mean"] != default_large.stats["u_mean"]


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
