"""Tests for decoupling the number of kappa fields (n_kappa) from n_train.

These tests run train.py end to end on a tiny synthetic dataset in a
temporary folder (17 x 17 grid, a few steps). They describe the expected
behavior of the config key `n_kappa`:

- The physics term may use n_kappa fields; the data term only n_train.
- No FEM solution outside the first n_train samples is ever used, not even
  for the normalization.
- Without `n_kappa` in the config, nothing changes.

Run from the repository root with either of:
    python -m pytest tests/
    python tests/test_n_kappa.py
"""

import json
import math
import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import train  # noqa: E402

RES = 17
N_POOL = 8
N_TRAIN = 4

BASE_CONFIG = {
    "seed": 0,
    "n_points": 16,
    "n_collocation": 16,
    "batch_size": 4,
    "sensor_stride": 4,
    "model": {"p": 4, "branch_hidden": 8, "trunk_hidden": 8, "n_layers": 2},
    "lr": 1.0e-3,
    "lr_decay_every": 10,
    "lr_decay": 0.5,
    "n_steps": 12,
    "eval_every": 4,
}


def write_split(folder, seed, kappa, u):
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "dataset.npz",
             kappa=kappa.astype(np.float32), u=u.astype(np.float32))
    (folder / "metadata.json").write_text(json.dumps({"config": {"seed": seed}}))


def make_workspace(root, extra_kappa_seed=1, nan_u_after=None):
    """data/train, data/val, data/test in `root`.

    extra_kappa_seed: seed for the kappa fields with index >= N_TRAIN, so that
        two workspaces can differ only in the fields outside the FEM budget.
    nan_u_after: set u to NaN for all training samples from this index on.
        Any use of these FEM solutions then turns the loss into NaN.
    """
    rng = np.random.default_rng(0)
    kappa = np.exp(0.5 * rng.normal(size=(N_POOL, RES, RES)))
    extra = np.random.default_rng(extra_kappa_seed)
    kappa[N_TRAIN:] = np.exp(0.5 * extra.normal(size=(N_POOL - N_TRAIN, RES, RES)))
    u = rng.random((N_POOL, RES, RES)) * 0.07
    if nan_u_after is not None:
        u[nan_u_after:] = np.nan
    write_split(root / "data" / "train", 0, kappa, u)

    for name, seed in (("val", 1), ("test", 2)):
        r = np.random.default_rng(10 + seed)
        write_split(root / "data" / name, seed,
                    np.exp(0.5 * r.normal(size=(3, RES, RES))),
                    r.random((3, RES, RES)) * 0.07)


@contextmanager
def inside(folder):
    old = Path.cwd()
    os.chdir(folder)
    try:
        yield
    finally:
        os.chdir(old)


def run(root, **overrides):
    """Run train.main in `root` and return (history, metrics)."""
    cfg = {**BASE_CONFIG, "run_name": "run", **overrides}
    with inside(root):
        Path("cfg.yaml").write_text(yaml.safe_dump(cfg))
        train.main("cfg.yaml", overwrite=True)
        history = json.loads(Path("results/run/history.json").read_text())
        metrics = json.loads(Path("results/run/metrics.json").read_text())
    return history, metrics


def all_finite(values):
    return all(math.isfinite(v) for v in values)


def test_hybrid_uses_no_fem_solution_outside_budget():
    # u is NaN for every sample outside the FEM budget. A hybrid run that
    # reads kappa fields from the whole pool must still stay finite.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_workspace(root, nan_u_after=N_TRAIN)
        history, metrics = run(root, regime="hybrid", n_train=N_TRAIN, n_kappa=N_POOL)
    assert all_finite(history["train_loss"]), history["train_loss"]
    assert all_finite(history["loss_data"]) and all_finite(history["loss_pde"])
    assert all(math.isfinite(v) for v in metrics["stats"].values()), metrics["stats"]


def test_hybrid_normalization_from_budget_only():
    # With the default normalization ("data"), the statistics must come from
    # the first n_train samples only, not from all n_kappa fields.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_workspace(root)
        _, metrics = run(root, regime="hybrid", n_train=N_TRAIN, n_kappa=N_POOL)
        # Close the file before the folder is deleted (Windows keeps open
        # files locked).
        with np.load(root / "data" / "train" / "dataset.npz") as raw:
            kappa, u = raw["kappa"][:N_TRAIN], raw["u"][:N_TRAIN]
    expected = {
        "kappa_mean": float(np.log(kappa).mean()),
        "kappa_std": float(np.log(kappa).std()),
        "u_mean": float(u.mean()),
        "u_std": float(u.std()),
    }
    assert metrics["stats"] == expected, (metrics["stats"], expected)


def test_physics_uses_no_fem_solution_at_all():
    # Every training u is NaN. The physics regime must not touch any of them.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_workspace(root, nan_u_after=0)
        history, _ = run(root, regime="physics", n_train=N_TRAIN, n_kappa=N_POOL)
    assert all_finite(history["train_loss"]), history["train_loss"]


def test_hybrid_physics_term_sees_fields_outside_budget():
    # Two workspaces that differ only in the kappa fields with index >= n_train.
    # If n_kappa is used, the physics term sees them and the runs differ.
    histories = []
    for extra_seed in (1, 2):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_workspace(root, extra_kappa_seed=extra_seed)
            history, _ = run(root, regime="hybrid", n_train=N_TRAIN, n_kappa=N_POOL)
            histories.append(history["loss_pde"])
    assert histories[0] != histories[1], "n_kappa has no effect on the physics term"


def test_n_kappa_default_is_n_train():
    # Without n_kappa in the config, a run must be identical to one with
    # n_kappa = n_train.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_workspace(root)
        without, _ = run(root, regime="hybrid", n_train=N_TRAIN)
        explicit, _ = run(root, regime="hybrid", n_train=N_TRAIN, n_kappa=N_TRAIN)
    assert without["train_loss"] == explicit["train_loss"]
    assert without["val_error"] == explicit["val_error"]


def test_data_regime_ignores_n_kappa():
    # The data regime has no physics term: n_kappa must not change anything,
    # including the random number sequence.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_workspace(root)
        without, _ = run(root, regime="data", n_train=N_TRAIN)
        with_key, _ = run(root, regime="data", n_train=N_TRAIN, n_kappa=N_POOL)
    assert without["train_loss"] == with_key["train_loss"]
    assert without["val_error"] == with_key["val_error"]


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
