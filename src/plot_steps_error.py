"""Test error over the training steps needed, per architecture, regime and budget.

Same view as Figure 3 of Wellenhof-Karner et al. (2025), "Data and Modeling
Assumptions in Physics-Informed Operator Learning": one panel per
architecture, one point per setting, test error over the training effort.
Here the training effort is s*, the first evaluated step at which the
validation error is within 5 % of the best validation error of the run (the
same s* as in the cost model and in plot_convergence_steps.py). The paper
uses the epoch of early stopping instead. The test error is the one of the
final model (best validation checkpoint), as in the cost study.

Points: mean over the seeds, as in the paper without error bars and not
connected. Color = regime, marker = budget n (number of FEM solutions; for
physics only the number of kappa fields). The dashed line marks the maximum
of 100k steps. The DeepONet with the grid residual is left out here (same
accuracy as autograd, see plot_n_fields.py).

Usage:
    python src/plot_steps_error.py [--out results/figures]
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np

import figstyle
import plot_cost_accuracy as pca
import plot_convergence_steps as pcs
from verify import git_hash

PANELS = ("deeponet", "fno")
REGIMES = ("data", "hybrid", "physics")
BUDGET_MARKERS = {16: "o", 32: "s", 64: "^", 128: "D", 512: "v", 2048: "P"}


def collect():
    """Settings of plot_convergence_steps.py with their test errors added."""
    points = []
    for p in pcs.collect():
        if p["arch"] not in PANELS:
            continue
        errors = [json.loads((pca.RESULTS / name / "metrics.json").read_text())["test_error"]
                  for name in p["runs"]]
        p.update(test_mean=float(np.mean(errors)), test_min=float(min(errors)),
                 test_max=float(max(errors)))
        points.append(p)
    return points


def main(out_dir):
    points = collect()
    print(f"{'arch':<10}{'regime':<8}{'n':>5} {'seeds':>5} {'s* mean':>8} {'test mean':>10}")
    for p in points:
        print(f"{p['arch']:<10}{p['regime']:<8}{p['n']:>5} {len(p['runs']):>5} "
              f"{p['steps_mean']:>8.0f} {p['test_mean']:>10.4f}")

    figstyle.apply()
    fig, axes = plt.subplots(1, 2, figsize=(figstyle.FULL, 3.0), sharey=True)
    n_max = max(p["n_steps"] for p in points)
    for i, (ax, arch) in enumerate(zip(axes, PANELS)):
        for p in points:
            if p["arch"] != arch:
                continue
            ax.plot(p["steps_mean"], p["test_mean"], ls="none", marker=BUDGET_MARKERS[p["n"]],
                    ms=6, color=figstyle.REGIME_COLORS[p["regime"]], mec="white", mew=0.5,
                    zorder=3)
        ax.axvline(n_max, color=figstyle.MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
        ax.set_xlim(-3000, 1.08 * n_max)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}k"))
        ax.set_yscale("log")
        ax.set_xlabel("Steps until within 5 % of best ($s^*$)")
        ax.grid(True, which="major")
        figstyle.panel_label(ax, f"({'ab'[i]}) {figstyle.ARCH_LABELS[arch]}")
    axes[0].set_ylabel("Test error (relative $L^2$)")

    regime_handles = [Line2D([], [], color=figstyle.REGIME_COLORS[r], marker="o", ls="none",
                             ms=6, label=pcs.LABELS[r]) for r in REGIMES]
    regime_handles.append(Line2D([], [], color=figstyle.MUTED, lw=0.8, ls=(0, (4, 3)),
                                 label=f"maximum ({n_max // 1000}k steps)"))
    fig.legend(handles=regime_handles, loc="outside upper center", ncol=4)
    budget_handles = [Line2D([], [], color=figstyle.MUTED, marker=m, ls="none", ms=6,
                             label=f"{n}") for n, m in BUDGET_MARKERS.items()]
    axes[1].legend(handles=budget_handles, title="Budget $n$", loc="upper right",
                   bbox_to_anchor=(0.9, 1.0), ncol=2,
                   fontsize=figstyle.SMALL, title_fontsize=figstyle.SMALL)

    path = figstyle.save(fig, out_dir, "steps_error")
    (out_dir / "steps_error.json").write_text(json.dumps({
        "tolerance": pca.TOL, "plotting_commit": git_hash(), "points": points}, indent=2))
    print(f"\nWrote {path}, .png and .json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=pca.RESULTS / "figures")
    args = parser.parse_args()
    main(args.out)
