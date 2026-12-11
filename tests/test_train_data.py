"""Tests for the config key `train_data` of train.py (path of the training pool).

A larger pool (e.g. data/train8192) starts with the same fields as
data/train. These tests run train.py end to end on a tiny synthetic workspace
(see test_n_kappa.py) and check:

- the key is used for the training set and for the kappa pool of the
  physics term, so n_train can exceed the size of data/train;
- with the same n_train, a larger pool with the same prefix gives exactly the
  same run as data/train;
- the reference normalization stays tied to data/train.

Run from the repository root with either of:
    python -m pytest tests/
    python tests/test_train_data.py
"""

import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from test_n_kappa import N_POOL, make_workspace, run  # noqa: E402

FNO_CFG = {"architecture": "fno", "regime": "physics",
           "model": {"modes1": 4, "modes2": 4, "width": 8, "pad": 2, "n_layers": 2}}
N_BIG = 2 * N_POOL


def make_big_pool(root):
    """data/train_big: the fields of data/train followed by N_POOL new ones."""
    small = np.load(root / "data" / "train" / "dataset.npz")
    rng = np.random.default_rng(99)
    res = small["kappa"].shape[-1]
    kappa = np.concatenate([small["kappa"],
                            np.exp(0.5 * rng.normal(size=(N_POOL, res, res)))])
    u = np.concatenate([small["u"], rng.random((N_POOL, res, res)) * 0.07])
    folder = root / "data" / "train_big"
    folder.mkdir(parents=True)
    np.savez(folder / "dataset.npz", kappa=kappa.astype(np.float32), u=u.astype(np.float32))
    (folder / "metadata.json").write_text(json.dumps({"config": {"seed": 0}}))


def test_larger_pool_allows_more_fields():
    # n_train = N_BIG is more than data/train holds. This only works if both
    # the training set and the kappa pool of the physics term read the new path.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_workspace(root)
        make_big_pool(root)
        history, metrics = run(root, n_train=N_BIG, train_data="data/train_big", **FNO_CFG)
    assert all(math.isfinite(v) for v in history["train_loss"]), history["train_loss"]
    assert math.isfinite(metrics["test_error"]), metrics


def test_without_key_data_train_is_too_small():
    # Guard for the test above: without the key the same run must fail.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_workspace(root)
        try:
            run(root, n_train=N_BIG, **FNO_CFG)
        except ValueError as err:
            assert "asked for" in str(err), err
        else:
            raise AssertionError("n_train larger than data/train did not fail")


def test_same_prefix_gives_same_run():
    # With n_train = N_POOL only the shared prefix is used: the run must be
    # identical to the one on data/train, and the normalization the same.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_workspace(root)
        make_big_pool(root)
        h_small, m_small = run(root, n_train=N_POOL, **FNO_CFG)
        h_big, m_big = run(root, n_train=N_POOL, train_data="data/train_big", **FNO_CFG)
    assert h_small["train_loss"] == h_big["train_loss"], (h_small["train_loss"],
                                                          h_big["train_loss"])
    assert m_small["test_error"] == m_big["test_error"]
    assert m_small["stats"] == m_big["stats"]


def test_reference_normalization_stays_on_data_train():
    # More fields must not change the reference statistics, which are computed
    # from data/train for every physics-only run.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_workspace(root)
        make_big_pool(root)
        _, m_small = run(root, n_train=N_POOL, **FNO_CFG)
        _, m_big = run(root, n_train=N_BIG, train_data="data/train_big", **FNO_CFG)
    assert m_big["stats"] == m_small["stats"], (m_big["stats"], m_small["stats"])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
