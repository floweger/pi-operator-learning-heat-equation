"""Generate a FEM dataset for the steady-state diffusion problem.

Usage:
    python generate_data.py --config configs/<yaml_file>
"""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import yaml

from verify import git_hash

from fem import make_basis, grid_permutation, solve_sample

def sample_log_gaussian_field(rng, n, corr_len, sigma):
    if not 0.0 < corr_len < 1.0:
        raise ValueError("corr_len is in domain units; expected 0 < corr_len < 1")
    
    noise = rng.standard_normal((n, n))

    freq = np.fft.fftfreq(n, d=1.0 / n)
    kx, ky = np.meshgrid(freq, freq, indexing="ij")

    kernel = np.exp(-2.0 * (np.pi * corr_len) ** 2 * (kx**2 + ky**2))

    field = np.real(np.fft.ifft2(np.fft.fft2(noise) * kernel))

    std = field.std()
    if std < 1e-12:
        raise RuntimeError("filtered field is degenerated; corr_len too large")
    field /= std

    kappa = np.exp(sigma * field)
    if not np.isfinite(kappa).all():
        raise RuntimeError("non-finite kappa field")
    return kappa

def main(config_path, overwrite=False):
    cfg = yaml.safe_load(Path(config_path).read_text())
    kappa_only = bool(cfg.get("kappa_only", False))

    out_dir = Path("data") / cfg["name"]
    if (out_dir / "dataset.npz").exists() and not overwrite:
        raise SystemExit(f"{out_dir / 'dataset.npz'} exists; pass --overwrite to replace it")
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(cfg["seed"])
    res = cfg["resolution"]
    n_samples = cfg["n_samples"]

    if not kappa_only:
        basis = make_basis(res)
        order = grid_permutation(basis, res)
        solutions = np.empty((n_samples, res, res), dtype=np.float32)
        costs = []
    kappas = np.empty((n_samples, res, res), dtype=np.float32)
    wall_start = time.perf_counter()
    for i in range(n_samples):
        kappa_grid = sample_log_gaussian_field(
            rng, res, cfg["corr_len"], cfg["sigma"]
        )
        kappas[i] = kappa_grid
        if not kappa_only:
            kappa_dofs = np.empty(basis.N)
            kappa_dofs[order] = kappa_grid.ravel()
            u, cost = solve_sample(basis, kappa_dofs)
            solutions[i] = u[order].reshape(res, res)
            costs.append(cost)
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{n_samples} samples")
    wall_total = time.perf_counter() - wall_start

    arrays = {"kappa": kappas} if kappa_only else {"kappa": kappas, "u": solutions}
    np.savez_compressed(out_dir / "dataset.npz", **arrays)

    metadata = {
        "config": cfg,
        "git_hash": git_hash(),
        "cost": {"wall_total_s": wall_total},
        "machine": {
            "cpu": platform.processor(),
            "platform": platform.platform(),
        },
    }
    if not kappa_only:
        t_assemble = np.array([c["t_assemble"] for c in costs])
        t_solve = np.array([c["t_solve"] for c in costs])
        metadata["n_dofs"] = int(basis.N)
        metadata["cost"].update({
            "per_sample_mean_s": float((t_assemble + t_solve).mean()),
            "per_sample_std_s": float((t_assemble + t_solve).std()),
            "assemble_mean_s": float(t_assemble.mean()),
            "solve_mean_s": float(t_solve.mean()),
        })
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Wrote {n_samples} samples to {out_dir} in {wall_total:.1f} s")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--overwrite", action="store_true",
                        help="replace an existing dataset in data/<name>")
    args = parser.parse_args()
    main(args.config, args.overwrite)