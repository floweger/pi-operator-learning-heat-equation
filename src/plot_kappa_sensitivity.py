"""Plot the sensitivity of the physics-informed regime to the number of kappa fields.

Collects every run under results/ablation_kappa_physics_n*/ and draws two
panels:

  left:  train and test error over the number of kappa fields. The gap between
         the two lines is the generalization gap; where it closes, more fields
         stop helping.
  right: validation error over the training steps, one line per number of
         fields. Rising curves after a minimum show overfitting.

The mean-field baseline and, if present, the data-driven stride-8 result
(2048 FEM samples) are drawn as references in the left panel.

Usage:
    python src/plot_kappa_sensitivity.py [--out results/figures]
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
import numpy as np
import yaml

import figstyle
from verify import git_hash

RESULTS = Path("results")
DATA_REFERENCE = ["ablation_sensors_stride8",
                  "ablation_sensors_stride8_seed1",
                  "ablation_sensors_stride8_seed2"]

# Left panel: test error solid, train error dashed with open markers. Right
# panel: the number of fields is an ordered quantity, so one blue hue from
# light to dark (shared report style).
TEST_COLOR = figstyle.INK
TRAIN_COLOR = figstyle.INK
BLUES = figstyle.BLUES
REFERENCE = figstyle.MUTED
INK = figstyle.INK


def load_runs():
    runs = []
    for run_dir in sorted(RESULTS.glob("ablation_kappa_physics_n*")):
        paths = {name: run_dir / f"{name}" for name in
                 ("config.yaml", "metrics.json", "history.json")}
        if not all(p.exists() for p in paths.values()):
            print(f"skipping {run_dir.name}: run not finished")
            continue
        cfg = yaml.safe_load(paths["config.yaml"].read_text())
        metrics = json.loads(paths["metrics.json"].read_text())
        history = json.loads(paths["history.json"].read_text())
        val = np.array(history["val_error"])
        best = int(np.argmin(val))
        runs.append({
            "name": run_dir.name,
            "n_fields": cfg.get("n_kappa", cfg["n_train"]),
            "normalization": metrics.get("normalization", "data"),
            "test_error": metrics["test_error"],
            "train_error": metrics.get("train_error"),
            "best_val": float(val[best]),
            "best_step": int(history["step"][best]),
            "final_val": float(val[-1]),
            "ms_per_step": 1e3 * metrics["training_time"] / cfg["n_steps"],
            "steps": history["step"],
            "val_curve": history["val_error"],
            "git_hash": metrics["git_hash"],
        })
    if not runs:
        raise SystemExit("no finished runs under results/ablation_kappa_physics_n*")
    return sorted(runs, key=lambda r: r["n_fields"])


def data_reference():
    """Mean test error of the data-driven stride-8 runs, if they exist."""
    errors = []
    for name in DATA_REFERENCE:
        path = RESULTS / name / "metrics.json"
        if path.exists():
            errors.append(json.loads(path.read_text())["test_error"])
    return float(np.mean(errors)) if errors else None


def main(out_dir):
    runs = load_runs()
    baseline = json.loads((RESULTS / "baseline" / "metrics.json").read_text())["test_error"]
    data_ref = data_reference()

    norms = {r["normalization"] for r in runs}
    if norms != {"reference"}:
        print(f"warning: runs use normalization {sorted(norms)}, expected only 'reference'")

    print(f"{'fields':>6} {'train':>8} {'test':>8} {'gap':>8} {'best val':>9} "
          f"{'@ step':>7} {'final val':>9} {'ms/step':>8}")
    for r in runs:
        train = r["train_error"]
        gap = r["test_error"] - train if train is not None else float("nan")
        train_str = f"{train:8.4f}" if train is not None else f"{'-':>8}"
        print(f"{r['n_fields']:>6} {train_str} {r['test_error']:8.4f} {gap:8.4f} "
              f"{r['best_val']:9.4f} {r['best_step']:>7} {r['final_val']:9.4f} "
              f"{r['ms_per_step']:8.1f}")
    print("(train/test: best-validation checkpoint; final val: last evaluation)")

    figstyle.apply()
    fig, (ax_n, ax_t) = plt.subplots(1, 2, figsize=(figstyle.FULL, 2.5))
    plain = FuncFormatter(lambda v, _: f"{v:g}")

    # Left: train and test error over the number of fields.
    n = [r["n_fields"] for r in runs]
    test = [r["test_error"] for r in runs]
    with_train = [r for r in runs if r["train_error"] is not None]
    ax_n.plot(n, test, color=TEST_COLOR, marker="o", label="test error")
    if with_train:
        ax_n.plot([r["n_fields"] for r in with_train],
                  [r["train_error"] for r in with_train],
                  color=TRAIN_COLOR, ls="--", marker="s", mfc="white", label="train error")
    ax_n.axhline(baseline, color=REFERENCE, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax_n.text(n[-1], baseline * 1.05, f"mean-field baseline ({baseline:.3f})",
              color=REFERENCE, ha="right", va="bottom", fontsize=figstyle.TINY)
    if data_ref is not None:
        ax_n.axhline(data_ref, color=REFERENCE, lw=0.8, ls=":", zorder=1)
        ax_n.text(n[-1], data_ref * 1.05,
                  f"data only, 2048 FEM samples ({data_ref:.3f})",
                  color=REFERENCE, ha="right", va="bottom", fontsize=figstyle.TINY)
    ax_n.set_xscale("log", base=2)
    ax_n.set_yscale("log")
    ax_n.set_xticks(n)
    ax_n.xaxis.set_major_formatter(plain)
    ax_n.minorticks_off()
    ax_n.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
    ax_n.yaxis.set_major_formatter(plain)
    lowest = min([*test, *(r["train_error"] for r in with_train),
                  *([data_ref] if data_ref is not None else [])])
    ax_n.set_ylim(lowest * 0.8, baseline * 1.3)
    ax_n.set_xlabel("Number of coefficient fields")
    ax_n.set_ylabel("Relative $L^2$ error")
    ax_n.legend(loc="center right")
    figstyle.panel_label(ax_n, "(a)")

    # Right: validation error over steps, one line per number of fields.
    shades = figstyle.ordered_colors(len(runs))
    for color, r in zip(shades, runs):
        ax_t.plot(r["steps"], r["val_curve"], color=color, lw=1.0,
                  label=f"{r['n_fields']} fields")
        ax_t.scatter(r["best_step"], r["best_val"], s=14, color=color, zorder=3)
    ax_t.set_yscale("log")
    ax_t.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
    ax_t.yaxis.set_major_formatter(plain)
    ax_t.yaxis.set_minor_formatter(NullFormatter())
    ax_t.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}k"))
    ax_t.set_xlabel("Training step")
    ax_t.set_ylabel("Validation error (relative $L^2$)")
    ax_t.legend(title="dot: best checkpoint", title_fontsize=figstyle.TINY,
                fontsize=figstyle.TINY)
    figstyle.panel_label(ax_t, "(b)")

    for ax in (ax_n, ax_t):
        ax.grid(True, axis="y")
    figstyle.save(fig, out_dir, "kappa_sensitivity")
    summary = [{k: v for k, v in r.items() if k not in ("steps", "val_curve")} for r in runs]
    (out_dir / "kappa_sensitivity.json").write_text(json.dumps({
        "baseline_test_error": baseline,
        "data_driven_reference": data_ref,
        "plotting_commit": git_hash(),
        "runs": summary,
    }, indent=2))
    print(f"\nWrote {out_dir / 'kappa_sensitivity.pdf'}, .png and .json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=RESULTS / "figures")
    args = parser.parse_args()
    main(args.out)
