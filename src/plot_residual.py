"""Show where a trained model is wrong: prediction error and PDE residual.

For one test sample this plots kappa, |grad kappa|, the prediction error
against the FEM solution and the PDE residual of the prediction. It also prints
how strongly the error and the residual follow |grad kappa|, which tells
whether the model struggles where kappa changes quickly.

Works for every regime: the residual of a data-driven model is just as
informative as that of a physics-informed one.

DeepONet runs only (the residual is taken with automatic differentiation).

Usage:
    python src/plot_residual.py --run diag_physics_stride8_100k [--sample 0]
                                [--out results/figures]
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

import figstyle
from data import HeatDataset
from losses import pde_residual
from models import DeepONet


def rank_correlation(a, b):
    """Spearman rank correlation, without scipy."""
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main(run_name, sample_idx, out_dir):
    run_dir = Path("results") / run_name
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Normalization statistics must be the ones the model was trained with.
    # Newer runs store them in metrics.json; older runs recompute them from
    # the same training split.
    metrics = json.loads((run_dir / "metrics.json").read_text())
    stride = cfg.get("sensor_stride", 1)
    train = HeatDataset("data/train", n_samples=cfg["n_train"], stats=metrics.get("stats"),
                        sensor_stride=stride, device=device)
    test = HeatDataset("data/test", stats=train.stats,
                       sensor_stride=stride, device=device)

    model = DeepONet(n_sensors=test.n_sensors, **cfg["model"]).to(device)
    model.load_state_dict(torch.load(run_dir / "checkpoint.pt", weights_only=True,
                                     map_location=device))
    model.eval()

    res = test.res
    branch = test.branch[sample_idx:sample_idx + 1]

    # Prediction error on the full grid, in physical units.
    with torch.no_grad():
        u_pred = test.denormalize(model(branch, test.coords))[0]
    u_fem = test.u_raw[sample_idx]
    error = (u_pred - u_fem).cpu().numpy().reshape(res, res)
    rel_err = float(torch.linalg.norm(u_pred - u_fem) / torch.linalg.norm(u_fem))

    # PDE residual at all interior nodes (boundary set to NaN in the plot).
    interior = test.interior_idx
    coords = test.coords[interior][None].clone().requires_grad_(True)
    u_n = model.forward_pointwise(branch, coords)
    u_phys = test.denormalize(u_n)
    kappa_int = test.kappa_phys[sample_idx, interior][None]
    grad_kappa_int = test.grad_kappa_phys[sample_idx, interior][None]
    r = pde_residual(u_phys, coords, kappa_int, grad_kappa_int, f=1.0)
    r = r.detach()[0].cpu().numpy()

    residual = np.full(res * res, np.nan)
    residual[interior.cpu().numpy()] = r
    residual = residual.reshape(res, res)

    kappa = test.kappa_phys[sample_idx].cpu().numpy().reshape(res, res)
    grad_norm = torch.linalg.norm(test.grad_kappa_phys[sample_idx], dim=-1)
    grad_norm = grad_norm.cpu().numpy().reshape(res, res)

    # How much do error and residual follow |grad kappa|? Interior nodes only.
    inner = (slice(1, -1), slice(1, -1))
    g = grad_norm[inner].ravel()
    rho_err = rank_correlation(np.abs(error[inner]).ravel(), g)
    rho_res = rank_correlation(np.abs(residual[inner]).ravel(), g)
    top = g >= np.quantile(g, 0.9)
    r_abs = np.abs(residual[inner]).ravel()
    rms_top = float(np.sqrt(np.mean(r_abs[top] ** 2)))
    rms_rest = float(np.sqrt(np.mean(r_abs[~top] ** 2)))

    print(f"run {run_name}, test sample {sample_idx}")
    print(f"  relative L2 error            {rel_err:.4f}")
    print(f"  RMS residual (interior)      {np.sqrt(np.mean(r ** 2)):.4f}   (source f = 1)")
    print(f"  rank corr. |error| vs |grad kappa|     {rho_err:+.2f}")
    print(f"  rank corr. |residual| vs |grad kappa|  {rho_res:+.2f}")
    print(f"  RMS residual, top 10 % |grad kappa|    {rms_top:.4f}")
    print(f"  RMS residual, other 90 %               {rms_rest:.4f}")

    figstyle.apply()
    fig, axes = plt.subplots(1, 4, figsize=(figstyle.FULL, 2.0))
    figstyle.field_panel(fig, axes[0], kappa, "Coefficient $\\kappa$", "viridis")
    figstyle.field_panel(fig, axes[1], grad_norm, "$|\\nabla\\kappa|$", "magma")
    figstyle.field_panel(fig, axes[2], error, "Prediction $-$ FEM", "RdBu_r", symmetric=True)
    figstyle.field_panel(fig, axes[3], residual, "PDE residual $r$", "PuOr", symmetric=True)

    path = figstyle.save(fig, out_dir, f"residual_{run_name}_sample{sample_idx}")
    print(f"Wrote {path} and .png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("results") / "figures")
    args = parser.parse_args()
    main(args.run, args.sample, args.out)
