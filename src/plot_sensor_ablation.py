"""Plot the test error of the DeepONet against the branch sensor spacing.

Collects every run under results/ablation_sensors_stride*/, groups the runs by
sensor_stride and plots the test error (mean over seeds, with the individual
seeds shown as dots). Runs with a different step count than the main sweep are
drawn as separate markers. The mean-field baseline and the correlation length
of the kappa field are added as references.

Usage:
    python src/plot_sensor_ablation.py [--steps 100000] [--out results/figures]
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml

import figstyle
from verify import git_hash

RESULTS = Path("results")

# One series, recessive references (shared report style).
SERIES = figstyle.SERIES
REFERENCE = figstyle.MUTED
INK = figstyle.INK


def load_runs():
    """Return a list of dicts with stride, seed, steps and errors per run."""
    runs = []
    for run_dir in sorted(RESULTS.glob("ablation_sensors_stride*")):
        cfg_path, metrics_path = run_dir / "config.yaml", run_dir / "metrics.json"
        if not (cfg_path.exists() and metrics_path.exists()):
            print(f"skipping {run_dir.name}: config.yaml or metrics.json missing")
            continue
        cfg = yaml.safe_load(cfg_path.read_text())
        metrics = json.loads(metrics_path.read_text())
        runs.append({
            "name": run_dir.name,
            "stride": cfg["sensor_stride"],
            "seed": cfg["seed"],
            "steps": cfg["n_steps"],
            "n_train": cfg["n_train"],
            "test_error": metrics["test_error"],
            "params": metrics["parameter_count"],
            "git_hash": metrics["git_hash"],
        })
    if not runs:
        raise SystemExit("no runs found under results/ablation_sensors_stride*")
    return runs


def main(main_steps, out_dir):
    meta = json.loads(Path("data/train/metadata.json").read_text())["config"]
    res, corr_len = meta["resolution"], meta["corr_len"]
    baseline = json.loads((RESULTS / "baseline" / "metrics.json").read_text())["test_error"]

    runs = load_runs()
    main_runs = [r for r in runs if r["steps"] == main_steps]
    other_runs = [r for r in runs if r["steps"] != main_steps]

    by_stride = defaultdict(list)
    for r in main_runs:
        by_stride[r["stride"]].append(r)
    strides = sorted(by_stride)

    # Sensors sit on every stride-th grid node: spacing in domain units and
    # count per direction follow from the grid resolution.
    def spacing(stride):
        return stride / (res - 1)

    def n_sensors(stride):
        return math.ceil(res / stride) ** 2

    x = np.array([spacing(s) for s in strides])
    mean = np.array([np.mean([r["test_error"] for r in by_stride[s]]) for s in strides])

    # Summary table on stdout, so the plotted numbers can be checked.
    print(f"{'stride':>6} {'sensors':>7} {'spacing':>7} {'seeds':>5} "
          f"{'mean':>8} {'std':>8}  runs")
    for s, m in zip(strides, mean):
        errs = [r["test_error"] for r in by_stride[s]]
        std = np.std(errs, ddof=1) if len(errs) > 1 else float("nan")
        names = ", ".join(r["name"] for r in by_stride[s])
        print(f"{s:>6} {n_sensors(s):>7} {spacing(s):>7.3f} {len(errs):>5} "
              f"{m:>8.4f} {std:>8.4f}  {names}")
    for r in other_runs:
        print(f"{r['stride']:>6} {n_sensors(r['stride']):>7} "
              f"{spacing(r['stride']):>7.3f} {'-':>5} {r['test_error']:>8.4f} "
              f"{'-':>8}  {r['name']} ({r['steps'] // 1000}k steps)")

    figstyle.apply()
    fig, ax = plt.subplots(figsize=(figstyle.FULL, 2.6))

    # Reference lines first, so the data sits on top.
    ax.axhline(baseline, color=REFERENCE, lw=0.8, ls="--", zorder=1)
    ax.text(x[-1], baseline * 1.06, f"mean-field baseline ({baseline:.3f})",
            color=REFERENCE, ha="right", va="bottom", fontsize=figstyle.TINY)
    ax.axvline(corr_len, color=REFERENCE, lw=0.8, ls=":", zorder=1)
    ax.text(corr_len / 1.05, 0.2, f"correlation length ({corr_len})",
            color=REFERENCE, rotation=90, ha="right", va="top", fontsize=figstyle.TINY)

    # Main sweep: mean line, individual seeds as small dots.
    ax.plot(x, mean, color=SERIES, marker="o", zorder=3,
            label=f"mean over seeds, {main_steps // 1000}k steps")
    # Seed dots are shifted slightly left so the mean marker does not hide them.
    seed_label = "individual seeds"
    for s in strides:
        if len(by_stride[s]) > 1:
            errs = [r["test_error"] for r in by_stride[s]]
            ax.scatter([spacing(s) / 1.12] * len(errs), errs, s=7, color=SERIES,
                       alpha=0.5, linewidths=0, zorder=2, label=seed_label)
            seed_label = None  # one legend entry only

    # Runs with a different step budget, e.g. the 200k reference.
    for r in other_runs:
        ax.scatter(spacing(r["stride"]), r["test_error"], s=22, marker="D",
                   facecolors="white", edgecolors=SERIES, linewidths=1.0, zorder=4,
                   label=f"{r['steps'] // 1000}k steps (stride {r['stride']})")
        ax.annotate(f"{r['test_error']:.4f}", (spacing(r["stride"]), r["test_error"]),
                    xytext=(6, 0), textcoords="offset points",
                    ha="left", va="center", color=INK, fontsize=figstyle.TINY)

    # Direct label on the minimum.
    i_best = int(np.argmin(mean))
    ax.annotate(f"{mean[i_best]:.4f}", (x[i_best], mean[i_best]),
                xytext=(6, 0), textcoords="offset points",
                ha="left", va="center", color=INK, fontsize=figstyle.TINY)

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{spacing(s):.3g}\n({n_sensors(s)})" for s in strides])
    ax.minorticks_off()
    ax.set_yticks([0.02, 0.05, 0.1, 0.2])
    ax.set_yticklabels(["0.02", "0.05", "0.1", "0.2"])
    ax.set_ylim(0.012, 0.32)

    ax.set_xlabel("Sensor spacing in the branch input (number of sensors)")
    ax.set_ylabel("Test error (relative $L^2$)")
    ax.grid(True, axis="y")
    ax.legend(loc="lower left")

    print(f"Wrote {figstyle.save(fig, out_dir, 'sensor_ablation')} and .png")

    # Provenance stays out of the figure (it is meant for the report) and goes
    # into a sidecar file instead, so every plotted point remains traceable.
    sidecar = out_dir / "sensor_ablation.json"
    sidecar.write_text(json.dumps({
        "resolution": res,
        "corr_len": corr_len,
        "baseline_test_error": baseline,
        "main_steps": main_steps,
        "plotting_commit": git_hash(),
        "runs": runs,
    }, indent=2))
    print(f"Wrote {sidecar}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100_000,
                        help="step count of the main sweep; other runs are drawn separately")
    parser.add_argument("--out", type=Path, default=RESULTS / "figures")
    args = parser.parse_args()
    main(args.steps, args.out)
