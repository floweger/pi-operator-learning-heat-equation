"""Measure the cost model for the cost-accuracy study: seconds and FLOPs.

Two parts:

1. FEM data generation, per sample:
   - seconds: assemble + solve with the same code as generate_data.py, on
     kappa fields from data/train (median over --fem-samples fields).
   - FLOPs (estimate): sparse LU factorization of the condensed system plus
     the two triangular solves, counted from the sparsity of the LU factors
     (SuperLU with COLAMD ordering, as in scipy's spsolve). Assembly is not
     counted; it is a small number of operations per element but takes a
     visible share of the time because of Python overhead.

2. Training, per step, for each step type in REGIMES (DeepONet and FNO):
   - FLOPs: see below. These go into the cost axis in FLOPs.
   - seconds (only with --timing): NOT used for the cost axis any more. On the
     laptop GPU the short timing runs were not reproducible (the GPU slows down
     under load, by up to 90 % within one session), so plot_cost_accuracy.py
     takes the seconds per step from the real runs instead (10th percentile of
     the 2000-step intervals in history.json). The timing code is kept for
     other machines.
     train.main is run with a short step count in a scratch folder
     (results/benchmark/), exactly the training code of the real runs. The
     time per step is taken from train_time in history.json between the
     first and the last evaluation, so the warmup steps are left out. This is
     repeated --repeats times and the median is used. The repeats go round
     the regimes in turn (data, physics, hybrid, ..., data, physics, ...), so
     that a laptop GPU that slows down as it heats up affects every regime in
     the same way. In a first version all repeats of one regime ran in a row;
     the regime measured last then looked up to 30 % slower.
   - FLOPs: train.main is run under torch's FlopCounterMode once with 1 step
     and once with 1 + K steps. Both runs do the same evaluations (at step 0
     and the final evaluation), so the difference divided by K is the cost of
     one training step (forward, backward and, for the physics term, the
     autograd derivatives). FlopCounterMode counts matrix products only
     (mm, addmm, bmm, ...); element-wise operations such as tanh are not
     counted. For these small MLPs the matrix products dominate. For the FNO
     the FFTs are added with the usual estimate of 5 N log2(N) FLOPs per
     complex transform of length N (half of it for the real-to-complex and
     complex-to-real transforms), registered below with
     torch.utils.flop_counter.register_flop_formula.

Writes results/benchmark/cost_model.json.

Usage:
    python src/benchmark_cost.py [--fem-samples 200] [--flop-steps 10]
                                 [--timing --steps 3000 --repeats 3]

Run it on an otherwise idle machine; the times depend on other load.
"""

import argparse
import json
import math
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as spla
import torch
import yaml
from skfem import condense
from torch.utils.flop_counter import FlopCounterMode, register_flop_formula

import train
from fem import diffusion, grid_permutation, make_basis, solve_sample, unit_source
from verify import git_hash

OUT_DIR = Path("results") / "benchmark"

# One config per regime. The time and FLOPs per step do not depend on n_train,
# n_kappa or lambda: every step uses batch_size fields with n_points data points
# and n_collocation residual points each. Both hybrid variants are measured to
# check this.
REGIMES = {
    "data": "configs/budget_data_n128.yaml",
    "physics": "configs/ablation_kappa_physics_n2048.yaml",
    "hybrid_all_fields": "configs/tune_lambda_n128_l1.yaml",
    "hybrid_matched": "configs/diag_nkappa_n128_l1.yaml",
    "fno_data": "configs/pino_data_n2048_w16.yaml",
    "fno_physics": "configs/pino_physics_n2048.yaml",
    "fno_hybrid": "configs/pino_hybrid_n64_all_l1.yaml",
    # DeepONet with the PDE residual on the grid (residual: grid)
    "physics_grid": "configs/dgrid_physics_n2048.yaml",
    "hybrid_grid": "configs/dgrid_hybrid_n128.yaml",
}


# FFT FLOPs (not counted by FlopCounterMode). n = number of points of the
# transformed dimensions on the real side, batch = all other dimensions.
def _fft_size(shape, dim):
    n = math.prod(shape[d] for d in dim)
    return n, math.prod(shape) // n


try:
    @register_flop_formula(torch.ops.aten._fft_r2c)
    def _fft_r2c_flop(x_shape, dim, *args, out_shape=None, **kwargs):
        n, batch = _fft_size(x_shape, dim)
        return int(2.5 * n * math.log2(n) * batch)

    @register_flop_formula(torch.ops.aten._fft_c2r)
    def _fft_c2r_flop(x_shape, dim, *args, out_shape=None, **kwargs):
        n, batch = _fft_size(out_shape, dim)
        return int(2.5 * n * math.log2(n) * batch)

    @register_flop_formula(torch.ops.aten._fft_c2c)
    def _fft_c2c_flop(x_shape, dim, *args, out_shape=None, **kwargs):
        n, batch = _fft_size(x_shape, dim)
        return int(5 * n * math.log2(n) * batch)
except RuntimeError:  # already registered (module imported twice)
    pass


def lu_flops(matrix):
    """FLOPs of a sparse LU factorization and one forward/backward solve."""
    lu = spla.splu(matrix.tocsc(), permc_spec="COLAMD")
    L = lu.L.tocsc()
    U = lu.U.tocsr()
    # Entries below the diagonal of column k of L, right of the diagonal of
    # row k of U. Pivot k costs l_k divisions and l_k * u_k multiply-adds.
    l_k = np.diff(L.indptr) - 1
    u_k = np.diff(U.indptr) - 1
    factor = float(np.sum(l_k + 2.0 * l_k * u_k))
    solve = 2.0 * float(L.nnz + U.nnz)
    return factor + solve, {"nnz_L": int(L.nnz), "nnz_U": int(U.nnz),
                            "factor_flops": factor, "solve_flops": solve}


def benchmark_fem(n_fields):
    raw = np.load(Path("data/train") / "dataset.npz")
    kappas = raw["kappa"][:n_fields]
    res = kappas.shape[-1]
    basis = make_basis(res)
    order = grid_permutation(basis, res)

    times = []
    for kappa_grid in kappas:
        kappa_dofs = np.empty(basis.N)
        kappa_dofs[order] = kappa_grid.ravel()
        _, cost = solve_sample(basis, kappa_dofs)
        times.append(cost["t_assemble"] + cost["t_solve"])

    # FLOPs from the first field; the sparsity pattern is the same for all.
    kappa_dofs = np.empty(basis.N)
    kappa_dofs[order] = kappas[0].ravel()
    A = diffusion.assemble(basis, kappa=basis.interpolate(kappa_dofs))
    b = unit_source.assemble(basis)
    A_int, _, _, _ = condense(A, b, D=basis.get_dofs())
    flops, detail = lu_flops(A_int)

    metadata = json.loads((Path("data/train") / "metadata.json").read_text())
    return {
        "seconds_per_sample_median": float(np.median(times)),
        "seconds_per_sample_mean": float(np.mean(times)),
        "seconds_per_sample_generation": metadata["cost"]["per_sample_mean_s"],
        "n_fields_timed": int(n_fields),
        "flops_per_sample": flops,
        "flops_detail": detail,
        "n_unknowns": int(A_int.shape[0]),
    }


def scratch_config(base_path, name, n_steps, eval_every):
    cfg = yaml.safe_load(Path(base_path).read_text())
    cfg.update(run_name=f"benchmark/{name}", n_steps=n_steps, eval_every=eval_every)
    path = OUT_DIR / f"{name}.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def time_per_step(base_path, name, n_steps):
    """Seconds per training step from one short run."""
    cfg_path = scratch_config(base_path, f"{name}_time", n_steps, n_steps // 4)
    train.main(str(cfg_path), overwrite=True)
    history = json.loads((OUT_DIR / f"{name}_time" / "history.json").read_text())
    steps, t = np.array(history["step"]), np.array(history["train_time"])
    # From the first to the last evaluation: leaves out the warmup steps.
    return float((t[-1] - t[1]) / (steps[-1] - steps[1]))


def count_flops(base_path, name, extra_steps):
    totals = {}
    for n_steps in (1, 1 + extra_steps):
        cfg_path = scratch_config(base_path, f"{name}_flops", n_steps, 10 ** 9)
        counter = FlopCounterMode(display=False)
        with counter:
            train.main(str(cfg_path), overwrite=True)
        totals[n_steps] = counter.get_total_flops()
    return (totals[1 + extra_steps] - totals[1]) / extra_steps


def main(steps, repeats, fem_samples, flop_steps, timing):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("FEM ...")
    fem = benchmark_fem(fem_samples)
    print(f"  {1e3 * fem['seconds_per_sample_median']:.2f} ms/sample, "
          f"{fem['flops_per_sample'] / 1e6:.1f} MFLOP/sample")

    # Timing (optional): the regimes take turns within every repeat.
    per_repeat = {regime: [] for regime in REGIMES}
    for r in range(repeats if timing else 0):
        for regime, cfg_path in REGIMES.items():
            per_repeat[regime].append(time_per_step(cfg_path, regime, steps))
            print(f"  repeat {r + 1}, {regime}: "
                  f"{1e3 * per_repeat[regime][-1]:.2f} ms/step")

    training = {}
    for regime, cfg_path in REGIMES.items():
        flops = count_flops(cfg_path, regime, flop_steps)
        training[regime] = {"config": cfg_path, "flops_per_step": flops}
        if timing:
            training[regime]["seconds_per_step"] = float(np.median(per_repeat[regime]))
            training[regime]["seconds_per_step_repeats"] = per_repeat[regime]
        print(f"{regime}: {flops / 1e6:.1f} MFLOP/step")

    result = {
        "fem": fem,
        "training": training,
        "settings": {"steps": steps, "repeats": repeats, "fem_samples": fem_samples,
                     "flop_steps": flop_steps, "timing": timing,
                     "timing_order": "interleaved",
                     "fft_flops": "5 N log2 N per complex transform, half for real ones"},
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "cpu": platform.processor(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "git_hash": git_hash(),
        "date": time.strftime("%Y-%m-%d %H:%M"),
    }
    (OUT_DIR / "cost_model.json").write_text(json.dumps(result, indent=2))
    # The scratch runs are not results; keep only the cost model.
    for path in OUT_DIR.iterdir():
        if path.is_dir():
            shutil.rmtree(path)
        elif path.suffix == ".yaml":
            path.unlink()
    print(f"\nWrote {OUT_DIR / 'cost_model.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--timing", action="store_true",
                        help="also time short runs (not used for the cost axis)")
    parser.add_argument("--steps", type=int, default=3000,
                        help="training steps per timing run (default 3000)")
    parser.add_argument("--repeats", type=int, default=3,
                        help="timing runs per regime (default 3)")
    parser.add_argument("--fem-samples", type=int, default=200,
                        help="kappa fields for the FEM timing (default 200)")
    parser.add_argument("--flop-steps", type=int, default=10,
                        help="extra steps for the FLOP difference (default 10)")
    args = parser.parse_args()
    main(args.steps, args.repeats, args.fem_samples, args.flop_steps, args.timing)
