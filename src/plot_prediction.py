"""Plot the prediction error of trained models on one test sample.

One group of runs (one --run with several names): a single row with the
coefficient field kappa, the FEM reference solution and the prediction error
(prediction minus FEM) of every run, each with its own color scale.

Several groups (--run given more than once): a grid with one row per group,
e.g. one row per architecture and one column per regime. The first column
shows kappa (first row) and the FEM solution (second row). Within a row all
errors share one symmetric color scale, so the regimes can be compared
directly; the rows have their own scales (the errors of the two models differ
by about a factor of ten).

The relative L2 error of each run on this sample is given above its panel.
Works for the DeepONet and the FNO (PINO). The output is
results/figures/<name>_sample<k>.pdf and .png; choose a new --name to keep an
earlier figure.

Usage:
    python src/plot_prediction.py --run ablation_sensors_stride8 pino_physics_n2048
    python src/plot_prediction.py --name prediction_overview \\
        --run ablation_sensors_stride8 tune_lambda_n2048_l0.01 ablation_kappa_physics_n512 \\
        --run pino_data_n2048_w16 pino_hybrid_n2048_all_l1 pino_physics_n2048
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

import figstyle
from data import HeatDataset, reference_stats
from models import FNO, NOMAD, DeepONet

REGIME_LABELS = {"data": "data only", "physics": "physics only", "hybrid": "hybrid"}


def load_run(run_name, device):
    """Model, test set and labels of one run, with the normalization it was trained with."""
    run_dir = Path("results") / run_name
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    metrics = json.loads((run_dir / "metrics.json").read_text())
    architecture = cfg.get("architecture", "deeponet")
    regime = cfg.get("regime", "data")
    stride = cfg.get("sensor_stride", 1)
    # Newer runs store the statistics; older ones recompute them the way
    # train.py did (reference statistics for physics only, else the training set).
    stats = metrics.get("stats")
    if stats is None:
        normalization = cfg.get("normalization", "reference" if regime == "physics" else "data")
        if normalization == "reference":
            stats = reference_stats("data/train")
        else:
            stats = HeatDataset(cfg.get("train_data", "data/train"), n_samples=cfg["n_train"],
                                sensor_stride=stride, device=device).stats
    test = HeatDataset("data/test", stats=stats, sensor_stride=stride, device=device)
    if architecture == "fno":
        model = FNO(**cfg["model"]).to(device)
    elif architecture == "nomad":
        model = NOMAD(n_sensors=test.n_sensors, **cfg["model"]).to(device)
    else:
        # cfg["model"] may contain trunk_kappa (kappa at the query point in the trunk).
        model = DeepONet(n_sensors=test.n_sensors, **cfg["model"]).to(device)
    model.load_state_dict(torch.load(run_dir / "checkpoint.pt", weights_only=True,
                                     map_location=device))
    model.eval()
    arch = ("DeepONet" if architecture == "deeponet"
            else "NOMAD" if architecture == "nomad"
            else "FNO" if regime == "data" else "PINO")
    return model, test, architecture, arch, REGIME_LABELS[regime]


@torch.no_grad()
def predict_sample(model, test, architecture, idx):
    """Prediction in physical units on the full grid, shape (res, res)."""
    if architecture == "fno":
        kappa_n, coords, _, _ = test.grid_batch(torch.tensor([idx], device=test.coords.device))
        u_n = model(kappa_n, coords).reshape(1, -1)
    elif getattr(model, "trunk_kappa", False):
        u_n = model(test.branch[idx:idx + 1], test.coords, test.kappa_n[idx:idx + 1].reshape(1, -1))
    else:
        u_n = model(test.branch[idx:idx + 1], test.coords)
    return test.denormalize(u_n)[0].cpu().numpy().reshape(test.res, test.res)


def errors_of(run_names, sample_idx, device):
    """[(error field, architecture label, regime label, relative L2 error)], u_fem."""
    out, u_fem = [], None
    for run_name in run_names:
        model, test, architecture, arch, regime = load_run(run_name, device)
        u_fem = test.u_raw[sample_idx].cpu().numpy().reshape(test.res, test.res)
        diff = predict_sample(model, test, architecture, sample_idx) - u_fem
        rel = float(np.linalg.norm(diff) / np.linalg.norm(u_fem))
        out.append((diff, arch, regime, rel))
        print(f"{run_name}: relative L2 error on test sample {sample_idx}: {rel:.4f}")
    return out, u_fem


def one_row(groups, sample_idx, device):
    errors, u_fem = errors_of(groups[0], sample_idx, device)
    kappa = np.load(Path("data/test") / "dataset.npz")["kappa"][sample_idx]
    fig, axes = plt.subplots(1, 2 + len(errors), figsize=(figstyle.FULL, 2.0))
    figstyle.field_panel(fig, axes[0], kappa, "Coefficient $\\kappa$", "viridis")
    figstyle.field_panel(fig, axes[1], u_fem, "FEM solution $u$", "inferno")
    for ax, (e, arch, regime, rel) in zip(axes[2:], errors):
        figstyle.field_panel(fig, ax, e, f"Error, {arch}, {regime}\n(rel. $L^2$: {rel:.4f})",
                             "RdBu_r", symmetric=True)
    return fig


def grid(groups, sample_idx, device):
    rows = [errors_of(g, sample_idx, device) for g in groups]
    u_fem = rows[0][1]
    kappa = np.load(Path("data/test") / "dataset.npz")["kappa"][sample_idx]
    ncols = 1 + max(len(g) for g in groups)
    fig, axes = plt.subplots(len(groups), ncols, squeeze=False,
                             figsize=(figstyle.FULL, 1.75 * len(groups) + 0.2))
    first_col = [(kappa, "Coefficient $\\kappa$", "viridis"),
                 (u_fem, "FEM solution $u$", "inferno")]
    for i, (errors, _) in enumerate(rows):
        if i < len(first_col):
            field, title, cmap = first_col[i]
            figstyle.field_panel(fig, axes[i, 0], field, title, cmap, colorbar="right")
        else:
            axes[i, 0].set_visible(False)
        vmax = max(np.abs(e).max() for e, *_ in errors)
        for j, (e, arch, regime, rel) in enumerate(errors, start=1):
            im = figstyle.field_panel(fig, axes[i, j], e,
                                      f"{arch}, {regime}\n(rel. $L^2$: {rel:.4f})",
                                      "RdBu_r", symmetric=True, vmax=vmax, colorbar=None)
        for j in range(len(errors) + 1, ncols):
            axes[i, j].set_visible(False)
        # One color scale per row, shared by all errors of that row.
        figstyle.add_colorbar(fig, im, axes[i, 1:len(errors) + 1], label="error")
    return fig


def main(groups, sample_idx, name, out_dir):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    figstyle.apply()
    fig = one_row(groups, sample_idx, device) if len(groups) == 1 else grid(groups, sample_idx, device)
    path = figstyle.save(fig, out_dir, f"{name}_sample{sample_idx}")
    print(f"Wrote {path} and .png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", nargs="+", action="append", required=True,
                        help="run names; give --run several times for a grid with one row each")
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--name", default="prediction",
                        help="file name without extension (default: prediction)")
    parser.add_argument("--out", type=Path, default=Path("results") / "figures")
    args = parser.parse_args()
    main(args.run, args.sample, args.name, args.out)
