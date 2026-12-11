"""Mesh convergence study on random kappa fields.

No analytical solution exists for variable kappa, so each resolution is
compared against a fine reference solution on the same kappa field. The field
parameters (corr_len, sigma) are taken from a dataset config, so the study
checks exactly the setting the data is generated with. Resolution, seed and
sample count of that config are ignored: the study uses its own grids.

Usage:
    python src/mesh_study.py --config configs/data_train.yaml
    python src/mesh_study.py --corr-len 0.05 --sigma 0.5

Output: results/verification/mesh_study_corr<corr_len>.json and .md,
e.g. mesh_study_corr010.json for corr_len = 0.1.
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from fem import make_basis, grid_permutation, solve_sample
from generate_data import sample_log_gaussian_field
from verify import git_hash

# Node counts of the form 2^k + 1, so that every coarse grid is an exact
# subset of the reference grid.
REFERENCE = 257
RESOLUTIONS = [33, 65, 129]
N_FIELDS = 8
RNG_SEED = 12345
OUT_DIR = Path("results/verification")


def subsample(field, target):
    n = field.shape[0]
    if (n - 1) % (target - 1) != 0:
        raise ValueError(f"cannot subsample {n} to {target} on aligned nodes.")
    step = (n - 1) // (target - 1)
    return field[::step, ::step]


def solve_on_grid(n, kappa_grid):
    basis = make_basis(n)
    order = grid_permutation(basis, n)

    kappa_dofs = np.empty(basis.N)
    kappa_dofs[order] = kappa_grid.ravel()

    u, cost = solve_sample(basis, kappa_dofs)
    return u[order].reshape(n, n), cost["t_assemble"] + cost["t_solve"]


def output_tag(corr_len):
    """File tag from corr_len, e.g. 0.1 -> 'corr010', 0.05 -> 'corr005'."""
    return f"corr{corr_len:.2f}".replace(".", "")


def write_results(rows, meta):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = output_tag(meta["corr_len"])

    json_path = OUT_DIR / f"mesh_study_{tag}.json"
    json_path.write_text(json.dumps({**meta, "rows": rows}, indent=2))

    source = f"config '{meta['config']}'" if meta["config"] else "command line"
    lines = [
        f"# Mesh convergence on random kappa fields (corr_len = {meta['corr_len']})",
        "",
        "No analytical solution exists here, so each resolution is compared "
        "against a reference solution at "
        f"n = {meta['reference_resolution']} on the same kappa field, averaged "
        f"over {meta['n_fields']} fields (sigma = {meta['sigma']}, field "
        f"parameters from {source}). Cost is the mean over all fields.",
        "",
        f"Commit '{meta['git_hash'][:8]}', {meta['timestamp_utc']}.",
        "",
        "| n | mean rel. error | max rel. error | order | cost/sample [s] |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        order = "---" if r["order"] is None else f"{r['order']:.2f}"
        lines.append(
            f"| {r['n']} | {r['mean_rel_err']:.3e} | {r['max_rel_err']:.3e} "
            f"| {order} | {r['cost_per_sample_s']:.4f} |"
        )
    lines.append("")
    md_path = OUT_DIR / f"mesh_study_{tag}.md"
    md_path.write_text("\n".join(lines))
    print(f"\nWrote {json_path} and {md_path}")


def main(corr_len, sigma, n_fields, config_path):
    print(f"mesh study: corr_len = {corr_len}, sigma = {sigma}, "
          f"{n_fields} fields, reference n = {REFERENCE}")

    rng = np.random.default_rng(RNG_SEED)
    errors = {n: [] for n in RESOLUTIONS}
    costs = {n: [] for n in RESOLUTIONS}

    for i in range(n_fields):
        kappa_fine = sample_log_gaussian_field(rng, REFERENCE, corr_len, sigma)
        u_ref, _ = solve_on_grid(REFERENCE, kappa_fine)

        for n in RESOLUTIONS:
            u_coarse, cost = solve_on_grid(n, subsample(kappa_fine, n))
            u_ref_coarse = subsample(u_ref, n)
            rel = np.linalg.norm(u_coarse - u_ref_coarse) / np.linalg.norm(u_ref_coarse)
            errors[n].append(float(rel))
            costs[n].append(cost)

        print(f"field {i + 1}/{n_fields} done")

    print(f"\n{'n':>6} {'mean rel. err':>15} {'max':>12} {'order':>7} {'cost/sample [s]':>17}")
    rows = []
    prev = None
    for n in RESOLUTIONS:
        e = np.array(errors[n])
        mean_err = float(e.mean())
        order = None if prev is None else float(np.log2(prev / mean_err))
        cost = float(np.mean(costs[n]))
        rows.append({
            "n": n,
            "mean_rel_err": mean_err,
            "max_rel_err": float(e.max()),
            "order": order,
            "cost_per_sample_s": cost,
        })
        prev = mean_err
        order_str = "---" if order is None else f"{order:.2f}"
        print(f"{n:6d} {mean_err:15.3e} {e.max():12.3e} {order_str:>7} {cost:17.4f}")

    write_results(rows, {
        "config": config_path,
        "reference_resolution": REFERENCE,
        "n_fields": n_fields,
        "rng_seed": RNG_SEED,
        "corr_len": corr_len,
        "sigma": sigma,
        "git_hash": git_hash(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=str,
                        help="dataset config to take corr_len and sigma from")
    parser.add_argument("--corr-len", type=float,
                        help="correlation length (overrides the config)")
    parser.add_argument("--sigma", type=float,
                        help="spread of log-kappa (overrides the config)")
    parser.add_argument("--n-fields", type=int, default=N_FIELDS)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text()) if args.config else {}
    corr_len = args.corr_len if args.corr_len is not None else cfg.get("corr_len")
    sigma = args.sigma if args.sigma is not None else cfg.get("sigma")
    if corr_len is None or sigma is None:
        parser.error("give --config or both --corr-len and --sigma")

    main(corr_len, sigma, args.n_fields, args.config)
