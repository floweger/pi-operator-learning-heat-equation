"""Tests for training and evaluating the FNO with train.py (architecture: fno).

These tests run train.py end to end on the tiny synthetic workspace of
test_n_kappa.py (17 x 17 grid, a few steps) and check:

- the FNO trains in all three regimes and writes its results;
- no FEM solution outside the first n_train samples is used, also not by
  the physics term on the kappa pool;
- the physics and boundary terms share one model call per step;
- predict() gives the same values in chunks as in one call, for both models;
- the DeepONet path is not changed by the new key;
- early stopping (config key `patience`) stops at the right step.

Run from the repository root with either of:
    python -m pytest tests/
    python tests/test_train_fno.py
"""

import math
import sys
import tempfile
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import train  # noqa: E402
from data import HeatDataset  # noqa: E402
from models import DeepONet, FNO  # noqa: E402
from test_n_kappa import (BASE_CONFIG, N_POOL, N_TRAIN, inside,  # noqa: E402
                          make_workspace, run)

FNO_CFG = {"architecture": "fno",
           "model": {"modes1": 4, "modes2": 4, "width": 8, "pad": 2, "n_layers": 2}}


def all_finite(values):
    return all(math.isfinite(v) for v in values)


def test_fno_trains_in_every_regime():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_workspace(root)
        for regime in ("data", "physics", "hybrid"):
            history, metrics = run(root, regime=regime, n_train=N_TRAIN, **FNO_CFG)
            assert all_finite(history["train_loss"]), (regime, history["train_loss"])
            assert all_finite([metrics["val_error"], metrics["test_error"]]), (regime, metrics)
            assert metrics["architecture"] == "fno", metrics
            expected = {"data": ["data"], "physics": ["pde", "bc"],
                        "hybrid": ["data", "pde", "bc"]}[regime]
            for name in expected:
                assert all_finite(history[f"loss_{name}"]), (regime, name)


def test_fno_hybrid_uses_no_fem_solution_outside_budget():
    # u is NaN outside the FEM budget. The physics term reads kappa fields from
    # the whole pool, but must never touch their (missing) FEM solutions.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_workspace(root, nan_u_after=N_TRAIN)
        history, metrics = run(root, regime="hybrid", n_train=N_TRAIN, n_kappa=N_POOL,
                               **FNO_CFG)
    assert all_finite(history["train_loss"]), history["train_loss"]
    assert all(math.isfinite(v) for v in metrics["stats"].values()), metrics["stats"]


def test_fno_physics_uses_no_fem_solution_at_all():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_workspace(root, nan_u_after=0)
        history, _ = run(root, regime="physics", n_train=N_TRAIN, n_kappa=N_POOL, **FNO_CFG)
    assert all_finite(history["train_loss"]), history["train_loss"]


def count_training_calls(root, **overrides):
    """Number of FNO forward calls in training mode (evaluation excluded)."""
    calls = []
    original = FNO.forward

    def counting_forward(self, *args, **kwargs):
        if self.training:
            calls.append(1)
        return original(self, *args, **kwargs)

    FNO.forward = counting_forward
    try:
        run(root, **overrides)
    finally:
        FNO.forward = original
    return len(calls)


def test_one_model_call_for_physics_and_boundary():
    # physics: one call per step for both terms; hybrid: one more for the data.
    n_steps = 5
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_workspace(root)
        physics = count_training_calls(root, regime="physics", n_train=N_TRAIN,
                                       n_steps=n_steps, **FNO_CFG)
        hybrid = count_training_calls(root, regime="hybrid", n_train=N_TRAIN,
                                      n_steps=n_steps, **FNO_CFG)
    assert physics == n_steps, physics
    assert hybrid == 2 * n_steps, hybrid


def test_fno_stratified_runs():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_workspace(root, nan_u_after=N_TRAIN)
        history, _ = run(root, regime="hybrid", n_train=N_TRAIN, n_kappa=N_POOL,
                         stratified=True, **FNO_CFG)
    assert all_finite(history["train_loss"]), history["train_loss"]


def test_fno_config_needs_no_point_counts():
    # n_points and n_collocation only matter for the DeepONet; an FNO config
    # without them must work.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_workspace(root)
        cfg = {**BASE_CONFIG, "run_name": "run", "regime": "hybrid", "n_train": N_TRAIN,
               "n_kappa": N_POOL, **FNO_CFG}
        del cfg["n_points"], cfg["n_collocation"]
        with inside(root):
            Path("cfg.yaml").write_text(yaml.safe_dump(cfg))
            train.main("cfg.yaml", overwrite=True)
            assert Path("results/run/metrics.json").exists()


def run_with_val_errors(root, val_errors, **overrides):
    """Run train.main with evaluate() on the validation set replaced by a list."""
    values = iter(val_errors)
    original = train.evaluate

    def fake_evaluate(model, dataset):
        # The validation and the test split of the workspace have 3 samples
        # each; only the values during training (validation) are checked.
        if dataset.n_samples == 3:
            return next(values, 1.0)
        return original(model, dataset)

    train.evaluate = fake_evaluate
    try:
        return run(root, **overrides)
    finally:
        train.evaluate = original


def test_patience_stops_after_no_improvement():
    # Best value at step 2, then no improvement: with evaluation every 2 steps
    # and patience 4, the run stops at step 6.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_workspace(root)
        history, metrics = run_with_val_errors(
            root, [0.5, 0.4, 0.45, 0.46, 0.3], regime="data", n_train=N_TRAIN,
            n_steps=40, eval_every=2, patience=4)
    assert history["step"] == [0, 2, 4, 6], history["step"]
    assert metrics["best_step"] == 2 and metrics["stopped_at"] == 6, metrics
    assert metrics["val_error"] == 0.4, metrics


def test_patience_resets_on_improvement():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_workspace(root)
        history, metrics = run_with_val_errors(
            root, [0.5, 0.6, 0.4, 0.45, 0.46, 0.47], regime="data", n_train=N_TRAIN,
            n_steps=40, eval_every=2, patience=4)
    assert history["step"] == [0, 2, 4, 6, 8], history["step"]
    assert metrics["best_step"] == 4 and metrics["stopped_at"] == 8, metrics


def test_without_patience_all_steps_run():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_workspace(root)
        history, metrics = run_with_val_errors(
            root, [0.5] + [0.9] * 20, regime="data", n_train=N_TRAIN,
            n_steps=12, eval_every=2)
    assert history["step"] == [0, 2, 4, 6, 8, 10], history["step"]
    assert metrics["stopped_at"] is None and metrics["best_step"] == 0, metrics


def test_unknown_architecture_rejected():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_workspace(root)
        try:
            run(root, regime="data", n_train=N_TRAIN, architecture="unet")
        except ValueError:
            return
    raise AssertionError("no error for architecture 'unet'")


def test_deeponet_default_unchanged():
    # Without the key, and with architecture: deeponet, a run is identical.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_workspace(root)
        without, _ = run(root, regime="hybrid", n_train=N_TRAIN, n_kappa=N_POOL)
        explicit, metrics = run(root, regime="hybrid", n_train=N_TRAIN, n_kappa=N_POOL,
                                architecture="deeponet")
    assert without["train_loss"] == explicit["train_loss"]
    assert without["val_error"] == explicit["val_error"]
    assert metrics["architecture"] == "deeponet"


def load_train_split(root):
    with inside(root):
        return HeatDataset("data/train", sensor_stride=4)


def test_predict_chunks_match_single_call():
    # predict() works in chunks; the result must not depend on the chunk size,
    # and must equal one call on all samples.
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_workspace(root)
        ds = load_train_split(root)
    idx = torch.arange(ds.n_samples)
    for model in (DeepONet(n_sensors=ds.n_sensors, p=4, branch_hidden=8,
                           trunk_hidden=8, n_layers=2),
                  FNO(**FNO_CFG["model"])):
        model.eval()
        with torch.no_grad():
            if isinstance(model, FNO):
                kappa_n, coords, _, _ = ds.grid_batch(idx)
                single = model(kappa_n, coords).reshape(ds.n_samples, -1)
            else:
                single = model(ds.branch, ds.coords)
        for chunk in (1, 3, 64):
            chunked = train.predict(model, ds, chunk=chunk)
            assert chunked.shape == (ds.n_samples, ds.res * ds.res), chunked.shape
            assert torch.allclose(chunked, single, atol=1e-6), (type(model).__name__, chunk)


def test_evaluate_fno_is_relative_l2_in_physical_units():
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_workspace(root)
        ds = load_train_split(root)
    model = FNO(**FNO_CFG["model"])
    error = train.evaluate(model, ds)
    pred = train.predict(model, ds) * ds.stats["u_std"] + ds.stats["u_mean"]
    expected = (torch.linalg.norm(pred - ds.u_raw, dim=1)
                / torch.linalg.norm(ds.u_raw, dim=1)).mean().item()
    assert abs(error - expected) < 1e-6, (error, expected)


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
