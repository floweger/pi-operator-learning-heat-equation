"""How many training steps does each setting need?

For every final setting of the cost study (plot_cost_accuracy.py), this plots
s*, the first evaluated step at which the validation error is within 5 % of
the best validation error of the same run, over the budget n (number of FEM
solutions; for physics only the number of kappa fields). s* is the number of
steps that enters the cost model; together with the cost per step and the FEM
cost it gives the total cost of a run.

One panel per architecture, one line per regime (mean over seeds, bars:
min-max). The dashed line marks the maximum of 100k steps: a value close to
it means the run was still improving when training ended, so its cost is
limited by the step budget and not by convergence.

Usage:
    python src/plot_convergence_steps.py [--out results/figures]
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter
import numpy as np

import figstyle
import plot_cost_accuracy as pca
from verify import git_hash

ARCHS = ("deeponet", "deeponet_grid", "fno")
# Panels: the DeepONet with the grid residual goes into the DeepONet panel.
PANELS = (("deeponet", "deeponet_grid"), ("fno",))
REGIMES = ("data", "hybrid", "physics")
LABELS = {"data": "data only", "hybrid": "hybrid",
          "physics": "physics only ($n$ fields, no FEM data)"}


def setting_base(arch, regime, n):
    """Run name (seed 0) of the final setting, as in plot_cost_accuracy.py."""
    if arch == "deeponet":
        return {"data": pca.data_only_name(n), "hybrid": pca.HYBRID.get(n),
                "physics": pca.PHYSICS.get(n)}[regime]
    if arch == "deeponet_grid":
        return {"data": None, "hybrid": pca.DGRID_HYBRID.get(n),
                "physics": pca.DGRID_PHYSICS.get(n)}[regime]
    return {"data": pca.FNO_DATA.get(n), "hybrid": pca.FNO_HYBRID.get(n),
            "physics": pca.FNO_PHYSICS.get(n)}[regime]


def collect():
    points = []
    for arch in ARCHS:
        for regime in REGIMES:
            for n in pca.BUDGETS:
                base = setting_base(arch, regime, n)
                if base is None:
                    continue
                steps, best, max_steps, used = [], [], [], []
                for name in pca.seed_names(base):
                    run_dir = pca.RESULTS / name
                    if not (run_dir / "history.json").exists():
                        continue
                    history = json.loads((run_dir / "history.json").read_text())
                    s, v = np.array(history["step"]), np.array(history["val_error"])
                    steps.append(pca.converged_step(run_dir))
                    best.append(int(s[np.argmin(v)]))
                    max_steps.append(pca.load_cfg(run_dir)["n_steps"])
                    used.append(name)
                if not steps:
                    continue
                points.append({"arch": arch, "regime": regime, "n": n, "runs": used,
                               "steps_mean": float(np.mean(steps)),
                               "steps_min": int(min(steps)), "steps_max": int(max(steps)),
                               "best_step_mean": float(np.mean(best)),
                               "n_steps": int(max(max_steps))})
    return points


def main(out_dir):
    points = collect()
    print(f"{'arch':<14}{'regime':<8}{'n':>5} {'seeds':>5} {'s* mean':>8} "
          f"{'min-max':>13} {'best step':>9}")
    for p in points:
        print(f"{p['arch']:<14}{p['regime']:<8}{p['n']:>5} {len(p['runs']):>5} "
              f"{p['steps_mean']:>8.0f} {p['steps_min']:>6}-{p['steps_max']:<6} "
              f"{p['best_step_mean']:>9.0f}")

    figstyle.apply()
    fig, axes = plt.subplots(1, 2, figsize=(figstyle.FULL, 2.7), sharey=True)
    n_max = max(p["n_steps"] for p in points)
    for i, (ax, archs) in enumerate(zip(axes, PANELS)):
        for arch in archs:
            for regime in REGIMES:
                sel = [p for p in points if p["arch"] == arch and p["regime"] == regime]
                if not sel:
                    continue
                n = [p["n"] for p in sel]
                mean = np.array([p["steps_mean"] for p in sel])
                err = np.array([[p["steps_mean"] - p["steps_min"] for p in sel],
                                [p["steps_max"] - p["steps_mean"] for p in sel]])
                color = figstyle.REGIME_COLORS[regime]
                ax.errorbar(n, mean, yerr=err, color=color,
                            marker=figstyle.REGIME_MARKERS[regime],
                            ls=figstyle.ARCH_LINESTYLES[arch], elinewidth=0.8,
                            mfc="white" if arch == "fno" else color, mec=color, zorder=3)
        ax.axhline(n_max, color=figstyle.MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
        ax.text(pca.BUDGETS[0], n_max * 1.08, f"maximum ({n_max // 1000}k steps)",
                color=figstyle.MUTED, fontsize=figstyle.TINY, va="bottom")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(pca.BUDGETS)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_yticks([1000, 2000, 5000, 10000, 20000, 50000, 100000])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}k"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(1300, 1.6 * n_max)
        ax.set_xlabel("Budget $n$ (FEM solutions or coefficient fields)")
        ax.grid(True, which="major")
        figstyle.panel_label(ax, f"({'ab'[i]}) {figstyle.ARCH_LABELS[archs[0]]}")
    axes[0].set_ylabel("Steps until within 5 % of best")

    handles = [Line2D([], [], color=figstyle.REGIME_COLORS[r], marker=figstyle.REGIME_MARKERS[r],
                      lw=1.2, label=LABELS[r]) for r in REGIMES]
    if any(p["arch"] == "deeponet_grid" for p in points):
        handles.append(Line2D([], [], color=figstyle.MUTED, ls=figstyle.ARCH_LINESTYLES[
            "deeponet_grid"], marker="o", lw=1.2, label="DeepONet, grid residual"))
    fig.legend(handles=handles, loc="outside upper center", ncol=min(len(handles), 4))
    path = figstyle.save(fig, out_dir, "convergence_steps")
    (out_dir / "convergence_steps.json").write_text(json.dumps({
        "tolerance": pca.TOL, "plotting_commit": git_hash(), "points": points}, indent=2))
    print(f"\nWrote {path}, .png and .json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=pca.RESULTS / "figures")
    args = parser.parse_args()
    main(args.out)
