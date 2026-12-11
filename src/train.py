"""Train a DeepONet, a NOMAD or an FNO on the steady-state diffusion dataset.

Usage:
    python src/train.py --config configs/deeponet_n512_seed0.yaml [--overwrite]

Optional config keys for the training regime (defaults in brackets):
    regime         data | physics | hybrid                    [data]
    lambda_pde     weight of the PDE residual loss            [1.0]
    lambda_bc      weight of the boundary loss                [1.0]
    normalization  data | reference          [reference for physics, else data]
    n_collocation  residual points per sample and step        [n_points]
    n_kappa        kappa fields for the physics term          [n_train]
    stratified     hybrid only, n_kappa > n_train: one shared batch with
                   labeled and unlabeled fields in the ratio of the pool
                   (see stratified_indices)                   [false]
    architecture   deeponet | nomad | fno                     [deeponet]
    patience       stop when the validation error has not improved for this
                   many steps; off if not set                 [none]

With architecture fno, cfg["model"] holds the FNO arguments (modes1, modes2,
width, pad, n_layers) and the model works on the full grid: the data term uses
all grid nodes of each field (n_points is not used), the physics and boundary
terms use the grid residual (losses.physics_loss_grid, boundary_loss_grid) and
one model call per step for both (n_collocation is not used). sensor_stride
only affects the DeepONet branch input.

With architecture deeponet, cfg["model"] may set trunk_kappa: true; the trunk
then also receives the normalized kappa at the query point (physics only with
`residual: grid`, see models.DeepONet).

With architecture nomad, cfg["model"] holds the NOMAD arguments (p,
branch_hidden, decoder_hidden, n_layers). NOMAD has the same interface as the
DeepONet and uses all of its code paths, including `residual: grid`.

The run is written to results/<run_name>/. An existing folder is never
overwritten unless --overwrite is given, so that no reported number can be
silently replaced by a later run.
"""

import argparse
import json
import time
from pathlib import Path

import torch
import yaml

from data import HeatDataset, reference_stats
from losses import boundary_loss, data_loss, physics_loss, physics_loss_grid, boundary_loss_grid
from models import NOMAD, DeepONet, FNO
from verify import git_hash

def relative_l2_error(pred, target):
    """Mean relative L2 error over a batch of full fields, in physical units.
    
    pred, target: (n_samples, n_points)
    """

    rel_l2_per_sample = torch.linalg.norm(pred - target, dim=1) / torch.linalg.norm(target, dim=1)
    return rel_l2_per_sample.mean().item()

@torch.no_grad()
def predict(model, dataset, chunk=64):
    """u_n on all grid nodes of every sample, (n_samples, res * res)."""
    out = []
    for start in range(0, dataset.n_samples, chunk):
        idx = torch.arange(start, min(start + chunk, dataset.n_samples),
                           device=dataset.coords.device)
        if isinstance(model, FNO):
            kappa_n, coords, _, _ = dataset.grid_batch(idx)
            out.append(model(kappa_n, coords).reshape(len(idx), -1))
        elif getattr(model, "trunk_kappa", False):
            # The trunk also needs kappa at every grid node (same order as coords).
            kappa_n = dataset.kappa_n[idx].reshape(len(idx), -1)
            out.append(model(dataset.branch[idx], dataset.coords, kappa_n))
        else:
            out.append(model(dataset.branch[idx], dataset.coords))
    return torch.cat(out)

@torch.no_grad()
def evaluate(model, dataset):
    """Relative L2 error on all points of every sample in the dataset"""
    model.eval()
    pred = predict(model, dataset)
    pred = pred * dataset.stats["u_std"] + dataset.stats["u_mean"]
    target = dataset.u_raw
    return relative_l2_error(pred, target)

def stratified_indices(n_train, n_kappa, batch_size, device="cpu", generator=None):
    """Indices of one stratified batch for the hybrid regime.

    The kappa pool holds n_kappa fields; the first n_train of them have an FEM
    solution (labeled), the rest do not (unlabeled). A stratified batch keeps
    this ratio: n_labeled = round(batch_size * n_train / n_kappa) labeled
    fields, at least 1, so that every step has a data term, and the rest
    unlabeled. Example: n_train = 128, n_kappa = 2048, batch_size = 32 gives
    2 labeled and 30 unlabeled fields. For n_train = 32 the exact ratio would
    be 0.5 fields, so the minimum of 1 doubles the share of labeled fields.

    Returns (idx_labeled, idx_all): idx_labeled indexes the labeled fields
    (data term), idx_all = idx_labeled followed by the unlabeled fields
    (physics and boundary terms). Both index the pool, whose first n_train
    fields are the training set.
    """
    if n_kappa <= n_train:
        raise ValueError("stratified batches need n_kappa > n_train")
    n_labeled = max(1, round(batch_size * n_train / n_kappa))
    n_unlabeled = batch_size - n_labeled
    if n_unlabeled < 1:
        raise ValueError(f"batch_size {batch_size} too small for a stratified batch")
    idx_labeled = torch.randint(n_train, (n_labeled,), device=device, generator=generator)
    idx_unlabeled = n_train + torch.randint(n_kappa - n_train, (n_unlabeled,),
                                            device=device, generator=generator)
    return idx_labeled, torch.cat([idx_labeled, idx_unlabeled])


def check_split_seeds(paths):
    """Refuse to train if two data splits were generated with the same seed.

    A shared seed means identical kappa fields in both splits, e.g. the
    validation set being a copy of the first training samples.
    """
    seeds = {}
    for path in paths:
        meta_path = Path(path) / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"{meta_path} missing, cannot check the seed")
        seed = json.loads(meta_path.read_text())["config"]["seed"]
        if seed in seeds:
            raise ValueError(
                f"{path} and {seeds[seed]} were both generated with seed {seed}; "
                "regenerate one of them with a different seed"
            )
        seeds[seed] = path


def prepare_out_dir(run_name, overwrite):
    """Create results/<run_name>/, refusing to reuse an existing folder."""
    out_dir = Path("results") / run_name
    if out_dir.exists() and any(out_dir.iterdir()) and not overwrite:
        raise FileExistsError(
            f"{out_dir} already exists. Choose a new run_name or pass "
            "--overwrite if replacing the old results is intended."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def main(config_path, overwrite=False):
    cfg = yaml.safe_load(Path(config_path).read_text())

    # Fail before any work is done: wrong seeds or an existing run folder.
    check_split_seeds([cfg.get("train_data", "data/train"), "data/val", "data/test"])
    out_dir = prepare_out_dir(cfg["run_name"], overwrite)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg["seed"])

    # Training regime: which loss terms enter the total loss.
    #   data:    L_data
    #   physics: lambda_pde * L_pde + lambda_bc * L_bc   (no FEM solutions used)
    #   hybrid:  L_data + lambda_pde * L_pde + lambda_bc * L_bc
    regime = cfg.get("regime", "data")
    active_terms = {
        "data": ["data"],
        "physics": ["pde", "bc"],
        "hybrid": ["data", "pde", "bc"],
    }
    if regime not in active_terms:
        raise ValueError(f"unknown regime '{regime}', expected data, physics or hybrid")

    # Normalization statistics:
    #   data:      from the FEM solutions of the n_train training samples
    #   reference: without any FEM solution (see data.reference_stats)
    # The physics regime defaults to "reference", so that it uses no FEM data
    # at all and its statistics do not change with n_train.
    normalization = cfg.get("normalization", "reference" if regime == "physics" else "data")
    if normalization not in ("data", "reference"):
        raise ValueError(f"unknown normalization '{normalization}', expected data or reference")
    stats = reference_stats("data/train") if normalization == "reference" else None

    # 1. Load the three splits.
    stride = cfg.get("sensor_stride", 1)
    n_kappa = cfg.get("n_kappa", cfg["n_train"])
    if cfg.get("residual", "autograd") not in ("autograd", "grid"):
        raise ValueError("residual must be autograd or grid")
    # Stratified batches (hybrid only): one batch of batch_size fields with
    # labeled and unlabeled fields in the ratio n_train : (n_kappa - n_train).
    # The labeled fields get the data term and the physics terms, the
    # unlabeled ones only the physics terms. All losses stay means, so lambda
    # sets the weighting as before; only how often each field is seen changes.
    stratified = bool(cfg.get("stratified", False))
    if stratified and (regime != "hybrid" or n_kappa <= cfg["n_train"]):
        raise ValueError("stratified needs regime hybrid and n_kappa > n_train")
    # trunk_kappa (DeepONet only): the trunk also gets kappa at the query point.
    # Supported only for physics only with the grid residual, where kappa is
    # known at every node the model is evaluated at.
    trunk_kappa = bool(cfg.get("model", {}).get("trunk_kappa", False))
    if trunk_kappa and (cfg.get("architecture", "deeponet") != "deeponet"
                        or cfg.get("residual", "autograd") != "grid" or regime != "physics"):
        raise ValueError("trunk_kappa needs architecture deeponet, residual grid and regime physics")
    
    train_path = cfg.get("train_data", "data/train")
    train = HeatDataset(train_path, n_samples=cfg["n_train"], stats=stats,
                        sensor_stride=stride, device=device)
    kappa_pool = HeatDataset(train_path, n_samples=n_kappa, stats=train.stats,
                            sensor_stride=stride, device=device)
    val = HeatDataset("data/val", stats=train.stats, 
                      sensor_stride=stride, device=device)
    test = HeatDataset("data/test", stats=train.stats, 
                       sensor_stride=stride, device=device)

    # 2. Build the model and the optimizer.
    architecture = cfg.get("architecture", "deeponet")
    if architecture not in ("deeponet", "nomad", "fno"):
        raise ValueError(f"unknown architecture '{architecture}', expected deeponet, nomad or fno")
    # NOMAD has the interface of the DeepONet (branch input + coordinates), so
    # every non-FNO code path below serves both.
    if architecture == "fno":
        model = FNO(**cfg["model"]).to(device)
    elif architecture == "nomad":
        model = NOMAD(n_sensors=train.n_sensors, **cfg["model"]).to(device)
    else:
        model = DeepONet(n_sensors=train.n_sensors, **cfg["model"]).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=cfg["lr_decay_every"], gamma=cfg["lr_decay"]
    )

    weights = {
        "data": 1.0,
        "pde": cfg.get("lambda_pde", 1.0),
        "bc": cfg.get("lambda_bc", 1.0),
    }
    # Point counts for the DeepONet; the FNO always uses all grid nodes.
    n_collocation = cfg.get("n_collocation", cfg.get("n_points"))

    # 3. Training loop over cfg["n_steps"]:
    # train_time: cumulative training time (evaluation excluded) at each
    # evaluation, to see whether the time per step drifts during a run.
    history = {"step": [], "train_loss": [], "val_error": [], "lr": [], "train_time": []}
    for name in active_terms[regime]:
        history[f"loss_{name}"] = []
    best_val = float("inf")
    best_step = 0
    patience = cfg.get("patience")
    stopped_at = None
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    t_eval = 0.0
    for step in range(cfg["n_steps"]):
        model.train()
        terms = {}
        if stratified:
            idx, idx_kappa = stratified_indices(cfg["n_train"], n_kappa,
                                                cfg["batch_size"], device=device)
        if regime in ("data", "hybrid"):
            if not stratified:
                idx = torch.randint(train.n_samples, (cfg["batch_size"],), device=device)
            if architecture == "fno":
                kappa_n, coords, _, target = train.grid_batch(idx)
                terms["data"] = data_loss(model, kappa_n, coords, target)
            else:
                branch, coords, target = train.batch(idx, cfg["n_points"])
                terms["data"] = data_loss(model, branch, coords, target)
        if regime in ("physics", "hybrid"):
            if not stratified:
                idx_kappa = torch.randint(kappa_pool.n_samples, (cfg["batch_size"],),
                                          device=device)
            if architecture == "fno":
                # The pool's target is never used: fields beyond n_train have
                # no FEM solution. One model call for the PDE and boundary terms.
                kappa_n, coords, kappa, _ = kappa_pool.grid_batch(idx_kappa)
                u_n = model(kappa_n, coords)
                terms["pde"] = physics_loss_grid(u_n, kappa, train.stats)
                terms["bc"] = boundary_loss_grid(u_n, train.stats)
            elif cfg.get("residual", "autograd") == "grid":
                branch = kappa_pool.branch[idx_kappa]
                coords = kappa_pool.coords
                kappa_n_grid, _, kappa, _ = kappa_pool.grid_batch(idx_kappa)
                if trunk_kappa:
                    u_n = model(branch, coords, kappa_n_grid.reshape(len(idx_kappa), -1))
                else:
                    u_n = model(branch, coords)
                u_n = u_n.reshape(len(idx_kappa), kappa_pool.res, kappa_pool.res, 1)
                terms["pde"] = physics_loss_grid(u_n, kappa, train.stats)
                terms["bc"] = boundary_loss_grid(u_n, train.stats)

            else:
                branch, coords, kappa, grad_kappa = kappa_pool.collocation_batch(idx_kappa, n_collocation)
                terms["pde"] = physics_loss(model, branch, coords, kappa, grad_kappa, train.stats)
                branch, boundary_coords = kappa_pool.boundary_batch(idx_kappa)
                terms["bc"] = boundary_loss(model, branch, boundary_coords, train.stats)

        loss = torch.zeros((), device=device)
        for name, value in terms.items():
            loss = loss + weights[name] * value
        optimizer.zero_grad()
        loss.backward()
        last_lr = optimizer.param_groups[0]["lr"]
        optimizer.step()
        scheduler.step()

        if step % cfg["eval_every"] == 0:
            if device == "cuda":
                torch.cuda.synchronize()
            t_eval_start = time.perf_counter()
            history["train_time"].append(t_eval_start - t0 - t_eval)
            val_error = evaluate(model, val)
            if val_error < best_val:
                best_val = val_error
                best_step = step
                torch.save(model.state_dict(), out_dir / "checkpoint.pt")

            history["step"].append(step)
            history["train_loss"].append(loss.item())
            history["val_error"].append(val_error)
            # Learning rate of the step just taken, read before scheduler.step().
            history["lr"].append(last_lr)
            for name, value in terms.items():
                history[f"loss_{name}"].append(value.item())
            print(f"step {step:6d} | train loss {loss.item():.4e} | "
                  f"val error {val_error:.4e} | lr {last_lr:.2e}")
            t_eval += time.perf_counter() - t_eval_start

            # Early stopping: the reported model is the best checkpoint either
            # way, so stopping only saves the steps after it.
            if patience is not None and step - best_step >= patience:
                stopped_at = step
                print(f"No improvement for {step - best_step} steps (best at step "
                      f"{best_step}), stopping.")
                break

    if device == "cuda":
        torch.cuda.synchronize()
    t_train = time.perf_counter() - t0

    # 4. Evaluate on the test set.
    model.load_state_dict(torch.load(out_dir / "checkpoint.pt", weights_only=True))
    train_error = evaluate(model, train)
    print(f"Train error: {train_error:.4e}")
    val_error = evaluate(model, val)
    print(f"Val error: {val_error:.4e}")
    test_error = evaluate(model, test)
    print(f"Test error: {test_error:.4e}")

    # 5. Write results:
    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump({
            "regime": regime,
            "architecture": architecture,
            "normalization": normalization,
            "stats": train.stats,
            "test_error": test_error,
            "val_error": best_val,
            "best_step": best_step,
            "stopped_at": stopped_at,
            "train_error": train_error,
            "training_time": t_train - t_eval,
            "eval_time": t_eval,
            "parameter_count": sum(p.numel() for p in model.parameters()),
            "device": device,
            "git_hash": git_hash(),
        }, f, indent=2)
    with open(out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--overwrite", action="store_true",
                        help="allow replacing an existing results/<run_name>/ folder")
    args = parser.parse_args()
    main(args.config, args.overwrite)
