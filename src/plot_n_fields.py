"""Test error over the number of kappa fields, with and without FEM data.

Compares two ways to use n coefficient fields:

  data only     n fields with an FEM solution each (n FEM solves)
  physics only  n fields without any FEM solution (PDE residual only)
  hybrid        n fields with an FEM solution plus the physics term, in the
                final setting of plot_cost_accuracy.py (DeepONet: best lambda
                and n_kappa per budget; FNO: physics on all 2048 fields,
                lambda = 1). The physics term may use more than n fields.

for both architectures (DeepONet and FNO / PINO). The x-axis is the same
for both regimes, but the cost is not: data only needs n FEM solves, physics
only needs none. The figure shows how much a field is worth with and without
its solution.

Each point is the mean test error over the seeds that exist (best-validation
checkpoint); the error bars span the smallest and largest seed. The number of
seeds is stored in the JSON file. Reference lines: the mean-field baseline and
the FEM discretization error at the training resolution (65 x 65, against a
257 x 257 reference).

Usage:
    python src/plot_n_fields.py [--out results/figures]
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
import numpy as np

import figstyle
import plot_cost_accuracy as pca
from verify import git_hash

RESULTS = Path("results")
N_FIELDS = [16, 32, 64, 128, 512, 2048]
MESH_STUDY = RESULTS / "verification" / "mesh_study_corr010.json"
RESOLUTION = 65

COLORS = figstyle.REGIME_COLORS
MARKERS = figstyle.REGIME_MARKERS
LINESTYLES = figstyle.ARCH_LINESTYLES
ARCH_LABELS = figstyle.ARCH_LABELS
REGIME_LABELS = {"data": "data only\n($n$ FEM solutions)",
                 "hybrid": "hybrid\n($n$ FEM solutions + physics)",
                 "physics": "physics only\n($n$ fields, no FEM data)"}
MUTED = figstyle.MUTED


def run_names(arch, regime, n):
    """Run names for seeds 0, 1, 2 of one setting."""
    if arch == "deeponet_grid":
        if regime == "data":
            return []  # the data term does not use the residual
        base = (pca.DGRID_HYBRID if regime == "hybrid" else pca.DGRID_PHYSICS)[n]
        return pca.seed_names(base)
    if regime == "hybrid":
        return pca.seed_names(pca.HYBRID[n] if arch == "deeponet" else pca.FNO_HYBRID[n])
    if arch == "deeponet" and regime == "data":
        if n == 2048:
            base = "ablation_sensors_stride8"
            return [base, f"{base}_seed1", f"{base}_seed2"]
        base = f"budget_data_n{n}"
    elif arch == "deeponet":
        base = f"ablation_kappa_physics_n{n}"
    elif regime == "data":
        base = "pino_data_n2048_w16" if n == 2048 else f"pino_data_n{n}"
        return [base, f"{base}_s1", f"{base}_s2"]
    else:
        base = f"pino_physics_n{n}"
        return [base, f"{base}_s1", f"{base}_s2"]
    return [base, f"seed_{base}_s1", f"seed_{base}_s2"]


def collect():
    points = []
    for arch in ("deeponet", "deeponet_grid", "fno"):
        for regime in ("data", "hybrid", "physics"):
            for n in N_FIELDS:
                tests, trains, used = [], [], []
                for name in run_names(arch, regime, n):
                    path = RESULTS / name / "metrics.json"
                    if not path.exists():
                        continue
                    metrics = json.loads(path.read_text())
                    tests.append(metrics["test_error"])
                    if metrics.get("train_error") is not None:
                        trains.append(metrics["train_error"])
                    used.append(name)
                if not tests:
                    continue
                points.append({
                    "arch": arch, "regime": regime, "n_fields": n, "runs": used,
                    "n_seeds": len(tests),
                    "test_mean": float(np.mean(tests)),
                    "test_min": float(np.min(tests)),
                    "test_max": float(np.max(tests)),
                    "train_mean": float(np.mean(trains)) if trains else None,
                })
    return points


def main(out_dir):
    points = collect()
    baseline = json.loads((RESULTS / "baseline" / "metrics.json").read_text())["test_error"]
    mesh = json.loads(MESH_STUDY.read_text())
    fem_error = next(r["mean_rel_err"] for r in mesh["rows"] if r["n"] == RESOLUTION)

    print(f"{'architecture':<24} {'regime':<8} {'fields':>6} {'seeds':>5} "
          f"{'test mean':>10} {'min':>8} {'max':>8} {'train mean':>10}")
    for p in points:
        train = f"{p['train_mean']:10.4f}" if p["train_mean"] is not None else f"{'-':>10}"
        print(f"{ARCH_LABELS[p['arch']]:<24} {p['regime']:<8} {p['n_fields']:>6} "
              f"{p['n_seeds']:>5} {p['test_mean']:10.4f} {p['test_min']:8.4f} "
              f"{p['test_max']:8.4f} {train}")

    figstyle.apply()
    fig, ax = plt.subplots(figsize=(figstyle.FULL, 2.7))
    plain = FuncFormatter(lambda v, _: f"{v:g}")

    for arch in ("deeponet", "deeponet_grid", "fno"):
        for regime in ("data", "hybrid", "physics"):
            series = [p for p in points if p["arch"] == arch and p["regime"] == regime]
            if not series:
                continue
            n = np.array([p["n_fields"] for p in series])
            mean = np.array([p["test_mean"] for p in series])
            err = np.array([[p["test_mean"] - p["test_min"] for p in series],
                            [p["test_max"] - p["test_mean"] for p in series]])
            color = COLORS[regime]
            ax.errorbar(n, mean, yerr=err, color=color,
                        ls=LINESTYLES[arch] if len(series) > 1 else "none",
                        marker=MARKERS[regime], elinewidth=0.8,
                        mfc="white" if arch == "fno" else color, mec=color,
                        mew=1.0, zorder=3)

    ax.axhline(baseline, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.text(N_FIELDS[0], baseline * 1.08, f"mean-field baseline ({baseline:.3f})",
            color=MUTED, fontsize=figstyle.TINY, va="bottom")
    ax.axhline(fem_error, color=MUTED, lw=0.8, ls=":", zorder=1)
    ax.text(N_FIELDS[0], fem_error * 1.08,
            f"FEM discretization error at ${RESOLUTION} \\times {RESOLUTION}$ "
            f"(${fem_error * 1e4:.1f} \\times 10^{{-4}}$)",
            color=MUTED, fontsize=figstyle.TINY, va="bottom")

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(N_FIELDS)
    ax.xaxis.set_major_formatter(plain)
    ax.minorticks_off()
    ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(plain)
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(fem_error * 0.7, baseline * 1.6)
    ax.set_xlabel("Number of coefficient fields $n$")
    ax.set_ylabel("Test error (relative $L^2$)")
    ax.grid(True, which="major")

    handles = [
        Line2D([], [], color=COLORS["data"], marker=MARKERS["data"], lw=0,
               label=REGIME_LABELS["data"]),
        Line2D([], [], color=COLORS["hybrid"], marker=MARKERS["hybrid"], lw=0,
               label=REGIME_LABELS["hybrid"]),
        Line2D([], [], color=COLORS["physics"], marker=MARKERS["physics"], lw=0,
               label=REGIME_LABELS["physics"]),
        Line2D([], [], color=MUTED, ls=LINESTYLES["deeponet"], marker="o", mfc=MUTED,
               label="DeepONet (filled)"),
        Line2D([], [], color=MUTED, ls=LINESTYLES["fno"], marker="o", mfc="white",
               label="FNO / PINO (open)"),
    ]
    if any(p["arch"] == "deeponet_grid" for p in points):
        handles.insert(4, Line2D([], [], color=MUTED, ls=LINESTYLES["deeponet_grid"],
                                 marker="o", mfc=MUTED,
                                 label="DeepONet,\ngrid residual (dotted)"))
    fig.legend(handles=handles, loc="outside right center")
    figstyle.save(fig, out_dir, "n_fields")
    (out_dir / "n_fields.json").write_text(json.dumps({
        "baseline_test_error": baseline,
        "fem_discretization_error": fem_error,
        "plotting_commit": git_hash(),
        "points": points,
    }, indent=2))
    print(f"\nWrote {out_dir / 'n_fields.pdf'}, .png and .json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=RESULTS / "figures")
    args = parser.parse_args()
    main(args.out)
