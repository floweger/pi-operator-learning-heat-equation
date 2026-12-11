"""Tests for stratified batches in the hybrid regime (config key `stratified`).

A stratified batch keeps the ratio of labeled (with FEM solution) and
unlabeled kappa fields of the pool. The labeled fields get the data term and
the physics terms, the unlabeled ones only the physics terms.

Run from the repository root with either of:
    python -m pytest tests/
    python tests/test_stratified.py
"""

import math
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import train  # noqa: E402
from test_n_kappa import N_POOL, N_TRAIN, make_workspace, run  # noqa: E402


def test_batch_composition():
    # n_train = 128, n_kappa = 2048, batch 32: 2 labeled, 30 unlabeled.
    gen = torch.Generator().manual_seed(0)
    for _ in range(200):
        labeled, both = train.stratified_indices(128, 2048, 32, generator=gen)
        assert len(labeled) == 2 and len(both) == 32
        assert bool((labeled < 128).all())
        assert torch.equal(both[:2], labeled)
        assert bool((both[2:] >= 128).all()) and bool((both[2:] < 2048).all())


def test_at_least_one_labeled_field():
    # n_train = 32: the exact ratio would be 0.5 fields per batch.
    labeled, both = train.stratified_indices(32, 2048, 32)
    assert len(labeled) == 1 and len(both) == 32
    labeled, both = train.stratified_indices(16, 2048, 32)
    assert len(labeled) == 1


def test_all_indices_reached():
    # Over many batches every labeled and every unlabeled field is drawn.
    gen = torch.Generator().manual_seed(0)
    seen = set()
    for _ in range(500):
        _, both = train.stratified_indices(4, 16, 8, generator=gen)
        seen.update(both.tolist())
    assert seen == set(range(16)), sorted(seen)


def test_invalid_settings_rejected():
    for args in ((32, 32, 32), (64, 32, 32), (31, 32, 1)):
        try:
            train.stratified_indices(*args)
        except ValueError:
            continue
        raise AssertionError(f"no error for {args}")


def test_stratified_run_uses_no_fem_solution_outside_budget():
    # u is NaN outside the FEM budget: a stratified hybrid run must stay finite.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_workspace(root, nan_u_after=N_TRAIN)
        history, _ = run(root, regime="hybrid", n_train=N_TRAIN, n_kappa=N_POOL,
                         stratified=True)
    assert all(math.isfinite(v) for v in history["train_loss"]), history["train_loss"]


def test_stratified_changes_training():
    # Same seed, with and without stratified batches: the runs must differ.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_workspace(root)
        plain, _ = run(root, regime="hybrid", n_train=N_TRAIN, n_kappa=N_POOL)
        strat, _ = run(root, regime="hybrid", n_train=N_TRAIN, n_kappa=N_POOL,
                       stratified=True)
    assert plain["train_loss"] != strat["train_loss"]


def test_stratified_needs_hybrid_and_larger_pool():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_workspace(root)
        for overrides in ({"regime": "data", "n_kappa": N_POOL},
                          {"regime": "hybrid", "n_kappa": N_TRAIN}):
            try:
                run(root, n_train=N_TRAIN, stratified=True, **overrides)
            except ValueError:
                continue
            raise AssertionError(f"no error for {overrides}")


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
