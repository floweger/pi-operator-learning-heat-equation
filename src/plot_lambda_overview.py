"""One-figure summary of the hybrid lambda search for the supervisors.

One panel per FEM budget (n_train). x: weight of the PDE loss, y: validation
error divided by the data-only error at the same budget, so that 1 means "as
good as data only" and everything above 1 is worse. Two lines per panel:

  n_kappa = 2048     physics term on all 2048 kappa fields, most of them
                     without an FEM solution (the lambda search)
  n_kappa = n_train  physics term only on the fields that also have an FEM
                     solution (the diagnostic runs)

Each line has its own physics-only reference (dotted, same color): the
physics regime on the same kappa fields (2048 or n_train) with the same PDE
and boundary weights, lambda_bc = max(1, lambda_pde):

  lambda_pde < 1   runs physics_lambda_n<n>_l<lambda>
  lambda_pde = 1   run ablation_kappa_physics_n<n>
  lambda_pde > 1   PDE and boundary are weighted 1:1 as at lambda_pde = 1;
                   only the overall loss scale changes. A run
                   physics_lambda_n<n>_l10_bc10 is used if it exists,
                   otherwise the value at lambda_pde = 1.

The figure shows lambda_pde from LAMBDA_MIN to LAMBDA_MAX, the range covered
at every budget; the grid extensions (0.001, 100) are in lambda_search.png.
Only runs with lambda_bc = max(1, lambda_pde) are used (see summarize_lambda.py).
Budgets without a data-only run are skipped.

Usage:
    python src/plot_lambda_overview.py [--out results/figures]
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import yaml

import figstyle
from verify import git_hash

RESULTS = Path("results")
BUDGETS = [16, 32, 64, 128, 512, 2048]
N_POOL = 2048
LAMBDA_MIN, LAMBDA_MAX = 0.01, 10.0
LAMBDA_TICKS = [0.01, 0.1, 1, 10]

POOL_COLOR = figstyle.VARIANT_COLORS["all"]       # n_kappa = 2048
MATCH_COLOR = figstyle.VARIANT_COLORS["matched"]  # n_kappa = n_train
INK = figstyle.INK
MUTED = figstyle.MUTED


def read_val(name):
    path = RESULTS / name / "metrics.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())["val_error"]


def data_only(n):
    """Validation error of the data-only run at budget n, or None."""
    return read_val("ablation_sensors_stride8" if n == N_POOL else f"budget_data_n{n}")


def physics_only(n_fields):
    """{lambda_pde: val_error} of the physics regime on the first n_fields fields."""
    ref = {}
    base = read_val(f"ablation_kappa_physics_n{n_fields}")
    if base is not None:
        ref[1.0] = base
    for lam in (0.01, 0.1):
        val = read_val(f"physics_lambda_n{n_fields}_l{lam:g}")
        if val is not None:
            ref[lam] = val
    check = read_val(f"physics_lambda_n{n_fields}_l10_bc10")
    if check is not None:
        ref[10.0] = check
    elif base is not None:
        ref[10.0] = base  # same weights 1:1 as at lambda_pde = 1
    return ref


def hybrid_runs():
    """{(n_train, n_kappa): {lambda_pde: val_error}} for valid hybrid runs."""
    runs = {}
    for pattern in ("tune_lambda_*", "diag_nkappa_*"):
        for run_dir in sorted(RESULTS.glob(pattern)):
            if not (run_dir / "metrics.json").exists():
                continue
            cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
            if cfg.get("regime") != "hybrid":
                continue
            lam = float(cfg["lambda_pde"])
            if float(cfg.get("lambda_bc", 1.0)) != max(1.0, lam):
                continue  # superseded: boundary term too weak
            n = cfg["n_train"]
            key = (n, cfg.get("n_kappa", n))
            if lam in runs.setdefault(key, {}):
                raise SystemExit(f"two runs for {key}, lambda = {lam}: {run_dir.name}")
            runs[key][lam] = json.loads((run_dir / "metrics.json").read_text())["val_error"]
    return runs


def main(out_dir):
    runs = hybrid_runs()
    budgets = [n for n in BUDGETS if data_only(n) is not None]
    for n in BUDGETS:
        if n not in budgets:
            print(f"skipping n_train = {n}: no data-only run")

    figstyle.apply()
    ncols = min(len(budgets), 3 if len(budgets) > 4 else 4)
    nrows = math.ceil(len(budgets) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(figstyle.FULL, 1.75 * nrows + 0.7),
                             sharey=True, squeeze=False)
    axes = axes.ravel()
    for ax in axes[len(budgets):]:
        ax.set_visible(False)
    summary = []

    for ax, n in zip(axes, budgets):
        ref = data_only(n)
        ax.axhline(1.0, color=INK, lw=0.9, ls="--", zorder=1)

        series = [(N_POOL, POOL_COLOR, "o")]
        if n != N_POOL:
            series.append((n, MATCH_COLOR, "s"))
        for n_kappa, color, marker in series:
            phys = physics_only(n_kappa)
            if phys:
                lams = sorted(phys)
                ax.plot(lams, [phys[l] / ref for l in lams], color=color, lw=1.1,
                        ls=":", zorder=2)
            points = sorted((l, v) for l, v in runs.get((n, n_kappa), {}).items()
                            if LAMBDA_MIN <= l <= LAMBDA_MAX)
            if points:
                ax.plot([p[0] for p in points], [p[1] / ref for p in points],
                        color=color, marker=marker, zorder=3)
            summary.append({
                "n_train": n, "n_kappa": n_kappa, "data_only_val": ref,
                "physics_only_val": {str(l): v for l, v in sorted(phys.items())},
                "points": [{"lambda_pde": l, "val_error": v, "ratio": v / ref}
                           for l, v in points],
            })

        no_data = N_POOL - n
        ax.set_title(f"({'abcdefgh'[budgets.index(n)]})"
                     f" $n_\\mathrm{{train}} = {n}$", color=INK, loc="left", pad=4)
        ax.set_title(f"{no_data} unlabeled" if no_data else "all labeled",
                     color=MUTED, fontsize=figstyle.TINY, loc="right", pad=4)
        ax.set_xscale("log")
        ax.set_xticks(LAMBDA_TICKS)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlim(LAMBDA_MIN / 1.6, LAMBDA_MAX * 1.6)
        if budgets.index(n) >= len(budgets) - ncols:
            ax.set_xlabel("$\\lambda_\\mathrm{pde}$")
        ax.grid(True, axis="y")

    ax0 = axes[0]
    ax0.set_yscale("log")
    ax0.yaxis.set_minor_locator(NullLocator())
    ax0.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    # Widen the default range if a ratio falls outside it (e.g. small budgets).
    ratios = [p["ratio"] for s in summary for p in s["points"]]
    ratios += [v / s["data_only_val"] for s in summary
               for v in s["physics_only_val"].values()]
    y_low = min([0.45] + [0.9 * r for r in ratios])
    y_high = max([5.5] + [1.1 * r for r in ratios])
    ax0.set_ylim(y_low, y_high)
    ax0.yaxis.set_major_locator(FixedLocator(
        [t for t in (0.25, 0.5, 1, 2, 4, 8) if y_low <= t <= y_high]))
    for row in range(nrows):
        axes[row * ncols].set_ylabel("Val. error / data only")

    # Reading aid on the shared y axis, at the left edge of the first panel.
    ax0.text(LAMBDA_MIN / 1.5, y_high * 0.95, "$\\uparrow$ worse than data only", ha="left",
             va="top", fontsize=figstyle.TINY, color=MUTED)
    ax0.text(LAMBDA_MIN / 1.5, y_low * 1.04, "$\\downarrow$ better than data only", ha="left",
             va="bottom", fontsize=figstyle.TINY, color=MUTED)

    handles = [
        Line2D([], [], color=POOL_COLOR, marker="o",
               label="hybrid, physics on all 2048 fields"),
        Line2D([], [], color=MATCH_COLOR, marker="s",
               label="hybrid, physics only on labeled fields"),
        Line2D([], [], color=INK, lw=0.9, ls="--", label="data only"),
        Line2D([], [], color=POOL_COLOR, lw=1.1, ls=":",
               label="physics only, 2048 fields"),
        Line2D([], [], color=MATCH_COLOR, lw=1.1, ls=":",
               label="physics only, $n_\\mathrm{train}$ fields"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=3)
    figstyle.save(fig, out_dir, "lambda_overview")
    (out_dir / "lambda_overview.json").write_text(json.dumps({
        "plotting_commit": git_hash(),
        "panels": summary,
    }, indent=2))
    for s in summary:
        if not s["points"]:
            continue
        best = min(s["points"], key=lambda p: p["ratio"])
        print(f"n_train {s['n_train']:>4}, n_kappa {s['n_kappa']:>4}: best lambda "
              f"{best['lambda_pde']:g}, val {best['val_error']:.4f} "
              f"({best['ratio']:.2f} x data only)")
    print(f"\nWrote {out_dir / 'lambda_overview.pdf'}, .png and .json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=RESULTS / "figures")
    args = parser.parse_args()
    main(args.out)
