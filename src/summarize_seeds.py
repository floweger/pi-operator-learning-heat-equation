"""Seed repeats at the best hybrid setting per budget.

For n_train = 16, 32, 64, 128, 512, 2048 the best hybrid setting (found with seed 0 in
the lambda search) is compared with the pure regimes at the same budget, each
with seeds 0, 1, 2:

  hybrid        the best setting per budget (see SETTINGS)
  data only     budget_data_n<n>
  physics only  ablation_kappa_physics_n2048 (2048 fields, same for every
                budget) and, at n_train = 64, ablation_kappa_physics_n64

Seed 0 is the original run, seeds 1 and 2 are the runs seed_<name>_s1/_s2.

Printed per budget: mean and spread (min-max) of the validation and test
error for every group, and the gain of the hybrid mean over the best pure
mean. The gain counts as clear only if the hybrid range and the best pure
range do not overlap. Selection used seed 0 on the validation error, so the
test error of seeds 1 and 2 is the fairest check.

Usage:
    python src/summarize_seeds.py [--out results/figures]
"""

import argparse
import json
from pathlib import Path

import numpy as np

from verify import git_hash

RESULTS = Path("results")
SEEDS = (0, 1, 2)

# Best hybrid setting per budget from the lambda search (seed 0).
SETTINGS = {
    16: "tune_lambda_n16_l10_bc10", # physics on all 2048 fields, lambda = 10
    32: "tune_lambda_n32_l1",       # physics on all 2048 fields, lambda = 1
    64: "diag_nkappa_n64_l1",       # physics on the 64 labeled fields, lambda = 1
    128: "diag_nkappa_n128_l0.1",   # physics on the 128 labeled fields, lambda = 0.1
    512: "diag_nkappa_n512_l0.1",   # physics on the 512 labeled fields, lambda = 0.1
    2048: "tune_lambda_n2048_l0.01",  # all fields have FEM data, lambda = 0.01
}
PHYSICS = {n: ["ablation_kappa_physics_n2048"] for n in SETTINGS}
PHYSICS[64].append("ablation_kappa_physics_n64")


def run_names(base):
    # The data-only runs at 2048 come from the sensor ablation and use other names.
    if base == "ablation_sensors_stride8":
        return [base, f"{base}_seed1", f"{base}_seed2"]
    return [base if s == 0 else f"seed_{base}_s{s}" for s in SEEDS]


def data_only_name(n):
    return "ablation_sensors_stride8" if n == 2048 else f"budget_data_n{n}"


def load_group(base):
    """Validation and test errors for all seeds that have finished."""
    val, test, missing = [], [], []
    for name in run_names(base):
        path = RESULTS / name / "metrics.json"
        if not path.exists():
            missing.append(name)
            continue
        metrics = json.loads(path.read_text())
        val.append(metrics["val_error"])
        test.append(metrics["test_error"])
    return {"base": base, "val": val, "test": test, "missing": missing}


def fmt(values):
    if not values:
        return f"{'-':>24}"
    v = np.array(values)
    return f"{v.mean():.4f} ({v.min():.4f}-{v.max():.4f}, n={len(v)})"


def main(out_dir):
    summary = []
    for n, hybrid_base in SETTINGS.items():
        groups = {"hybrid": load_group(hybrid_base),
                  "data only": load_group(data_only_name(n))}
        for base in PHYSICS[n]:
            groups[f"physics only, {base.rsplit('_n', 1)[1]} fields"] = load_group(base)

        print(f"\n=== n_train = {n}  (hybrid: {hybrid_base})")
        print(f"  {'group':<28} {'val: mean (min-max)':>32} {'test: mean (min-max)':>32}")
        for label, g in groups.items():
            print(f"  {label:<28} {fmt(g['val']):>32} {fmt(g['test']):>32}")
            for name in g["missing"]:
                print(f"    missing: {name}")

        entry = {"n_train": n, "hybrid": hybrid_base, "groups": groups}
        pure = {k: g for k, g in groups.items() if k != "hybrid" and g["val"]}
        hyb = groups["hybrid"]
        if hyb["val"] and pure:
            for split in ("val", "test"):
                best_label = min(pure, key=lambda k: np.mean(pure[k][split]))
                best = pure[best_label][split]
                gain = np.mean(hyb[split]) / np.mean(best) - 1
                enough = min(len(hyb[split]), len(best)) >= 2
                clear = enough and max(hyb[split]) < min(best)
                note = ("(only one seed, no spread yet)" if not enough else
                        "(ranges do not overlap)" if clear else "(ranges overlap)")
                print(f"  {split}: hybrid vs. best pure ({best_label}): "
                      f"{100 * gain:+.1f} %  {note}")
                entry[f"{split}_gain"] = gain
                entry[f"{split}_best_pure"] = best_label
                entry[f"{split}_clear"] = bool(clear)
        summary.append(entry)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "seeds_summary.json").write_text(json.dumps({
        "seeds": list(SEEDS),
        "plotting_commit": git_hash(),
        "budgets": summary,
    }, indent=2))
    print(f"\nWrote {out_dir / 'seeds_summary.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=RESULTS / "figures")
    args = parser.parse_args()
    main(args.out)
