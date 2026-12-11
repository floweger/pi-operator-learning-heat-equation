"""Slide versions of the main figures, for the Beamer talk.

Same data as the report figures (results/figures/cost_accuracy.json, written
by plot_cost_accuracy.py), drawn for a 16:9 slide: sans-serif font, larger
text, thicker lines, fewer labels, and stages for a step-by-step build-up.
The report figures in results/figures are not touched.

Output in results/figures_slides/ (pdf + png):
  n_fields_stage1        test error over n, DeepONet only
  n_fields               ... DeepONet and FNO/PINO
  cost_accuracy_stage1   test error over total cost, all final settings
  cost_accuracy          ... with the Pareto front and a few labels
  steps_error            test error over s*, one panel per architecture
  setup_fields           coefficient field and FEM solution of test field 204
  errors_fno             prediction error on test field 204: FNO data only,
                         PINO hybrid, PINO physics only (needs torch)
  errors_deeponet        the same for the DeepONet (needs torch)
  errors                 both rows in one figure, each row with its own scale
  sensor_ablation, lambda_overview, cost_accuracy_flops, cost_breakdown
                         copies of the report figures, for the backup slides

Test field 204 is the representative field chosen by error_spectrum.py.

Usage:
    python src/plot_slides.py [--out results/figures_slides]
"""

import argparse
import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter
import numpy as np

import figstyle

RESULTS = Path("results")
CM = 1 / 2.54
WIDTH, HEIGHT = 13.5 * CM, 5.4 * CM  # figure size on the slide (text width 14 cm)
BUDGETS = [16, 32, 64, 128, 512, 2048]
REGIMES = ("data", "hybrid", "physics")
LABELS = {"data": "data only", "hybrid": "hybrid", "physics": "physics only"}
ARCH_LABELS = {"deeponet": "DeepONet", "fno": "FNO / PINO"}
COLORS = figstyle.REGIME_COLORS
MARKERS = figstyle.REGIME_MARKERS
LINESTYLES = {"deeponet": "-", "fno": "--"}
BUDGET_MARKERS = {16: "o", 32: "s", 64: "^", 128: "D", 512: "v", 2048: "P"}
SAMPLE = 204  # representative test field (error_spectrum.py)
ERROR_RUNS = {  # (run, title) per row, best setting per regime at n = 2048
    "errors_fno": [("pino_data_n2048_w16", "FNO\ndata only"),
                   ("pino_hybrid_n2048_all_l1", "PINO\nhybrid"),
                   ("pino_physics_n2048", "PINO\nphysics only")],
    "errors_deeponet": [("ablation_sensors_stride8", "DeepONet\ndata only"),
                        ("tune_lambda_n2048_l0.01", "DeepONet\nhybrid"),
                        ("ablation_kappa_physics_n512", "DeepONet\nphysics only")],
}
BACKUP = ["sensor_ablation", "lambda_overview", "cost_accuracy_flops", "cost_breakdown"]


def apply():
    """Slide style: the report style with a sans-serif font and larger sizes."""
    figstyle.apply()
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Fira Sans", "Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "axes.unicode_minus": True,
        "font.size": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "lines.linewidth": 1.8,
        "lines.markersize": 5.5,
        "axes.linewidth": 0.8,
    })


def load_points():
    data = json.loads((RESULTS / "figures" / "cost_accuracy.json").read_text())
    return [p for p in data["final_points"] if p["arch"] in ARCH_LABELS]


def series(points, arch, regime):
    return sorted((p for p in points if p["arch"] == arch and p["regime"] == regime),
                  key=lambda p: p["n_train"])


def legend_handles(archs):
    handles = [Line2D([], [], color=COLORS[r], marker=MARKERS[r], lw=1.8, label=LABELS[r])
               for r in REGIMES]
    if len(archs) > 1:
        handles += [Line2D([], [], color=figstyle.MUTED, ls=LINESTYLES[a], marker="o",
                           mfc="white" if a == "fno" else figstyle.MUTED, lw=1.8,
                           label=ARCH_LABELS[a]) for a in archs]
    return handles


def plot_series(ax, points, arch, x_key, label_regime=None):
    for regime in REGIMES:
        sel = series(points, arch, regime)
        if not sel:
            continue
        color = COLORS[regime]
        ax.plot([p[x_key] for p in sel], [p["test_mean"] for p in sel], color=color,
                marker=MARKERS[regime], ls=LINESTYLES[arch],
                mfc="white" if arch == "fno" else color, mec=color, zorder=3)


def n_fields(points, out_dir):
    for name, archs in (("n_fields_stage1", ("deeponet",)), ("n_fields", ("deeponet", "fno"))):
        fig, ax = plt.subplots(figsize=(WIDTH, HEIGHT))
        for arch in archs:
            plot_series(ax, points, arch, "n_train")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(BUDGETS)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(1.5e-3, 0.25)  # same limits in both stages
        ax.set_xlabel("Number of coefficient fields $n$")
        ax.set_ylabel("Test error")
        ax.grid(True, which="major")
        ax.legend(handles=legend_handles(("deeponet", "fno")) if len(archs) > 1
                  else legend_handles(archs), loc="center left", bbox_to_anchor=(1.01, 0.5))
        figstyle.save(fig, out_dir, name)
        plt.close(fig)


def pareto(points, key):
    front, best = [], np.inf
    for p in sorted(points, key=lambda q: (q[key], q["test_mean"])):
        if p["test_mean"] < best:
            best = p["test_mean"]
            front.append(p)
    return front


def cost_accuracy(points, out_dir):
    front = pareto(points, "seconds")
    # (label, offset in points, horizontal alignment), placed by hand
    labels = {("fno", "physics", 64): ("PINO physics, 64", (-4, -15), "right"),
              ("fno", "physics", 2048): ("PINO physics, 2048", (-10, 6), "right"),
              ("fno", "hybrid", 2048): ("PINO hybrid, 2048", (-12, -4), "right")}
    for name, stage in (("cost_accuracy_stage1", 1), ("cost_accuracy", 2)):
        fig, ax = plt.subplots(figsize=(WIDTH, HEIGHT))
        for arch in ARCH_LABELS:
            plot_series(ax, points, arch, "seconds")
        if stage == 2:
            fc = [p["seconds"] for p in front] + [1e4]
            fe = [p["test_mean"] for p in front] + [front[-1]["test_mean"]]
            ax.step(fc, fe, where="post", color=figstyle.FRONT, lw=3.0, alpha=0.6, zorder=1)
            for p in points:
                key = (p["arch"], p["regime"], p["n_train"])
                if key in labels:
                    text, offset, ha = labels[key]
                    ax.annotate(text, (p["seconds"], p["test_mean"]), xytext=offset,
                                textcoords="offset points", fontsize=8, ha=ha,
                                color=COLORS[p["regime"]])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(12, 1.2e4)
        ax.set_ylim(1.5e-3, 0.25)
        ax.set_xlabel("Total cost [s] (FEM data + training)")
        ax.set_ylabel("Test error")
        ax.grid(True, which="major")
        handles = legend_handles(tuple(ARCH_LABELS))
        if stage == 2:
            handles.append(Line2D([], [], color=figstyle.FRONT, lw=3.0, alpha=0.6,
                                  label="Pareto front"))
        ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5))
        figstyle.save(fig, out_dir, name)
        plt.close(fig)


def steps_error(points, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, HEIGHT), sharey=True)
    for ax, arch in zip(axes, ARCH_LABELS):
        for p in points:
            if p["arch"] != arch:
                continue
            ax.plot(p["converged_step"], p["test_mean"], ls="none",
                    marker=BUDGET_MARKERS[p["n_train"]], ms=6.5,
                    color=COLORS[p["regime"]], mec="white", mew=0.5, zorder=3)
        ax.axvline(100_000, color=figstyle.MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1)
        ax.set_xlim(-3000, 108_000)
        ax.set_xticks([0, 50_000, 100_000])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}k"))
        ax.set_yscale("log")
        ax.set_xlabel("Steps to convergence $s^*$")
        ax.set_title(ARCH_LABELS[arch], loc="left", fontsize=10, color=figstyle.INK)
        ax.grid(True, which="major")
    axes[0].set_ylabel("Test error")
    regime_h = [Line2D([], [], color=COLORS[r], marker="o", ls="none", ms=6, label=LABELS[r])
                for r in REGIMES]
    budget_h = [Line2D([], [], color=figstyle.MUTED, marker=m, ls="none", ms=6, label=f"$n$ = {n}")
                for n, m in BUDGET_MARKERS.items()]
    fig.legend(handles=regime_h + budget_h, loc="outside right center", ncol=1, fontsize=8)
    figstyle.save(fig, out_dir, "steps_error")
    plt.close(fig)


def small_field(fig, ax, field, title, cmap, vmin=None, vmax=None):
    """Field on the unit square for a slide: no ticks, title above."""
    im = ax.imshow(field.T, origin="lower", extent=[0, 1, 0, 1], cmap=cmap,
                   vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=8, pad=3, color=figstyle.INK)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(True)
        side.set_color(figstyle.GRID)
    return im


def colorbar_below(fig, im, axes, label=None, nbins=3):
    cb = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.06, pad=0.04,
                      aspect=25 if np.ndim(axes) else 12)
    cb.ax.tick_params(labelsize=7, length=2)
    cb.ax.xaxis.set_major_locator(MaxNLocator(nbins))
    cb.outline.set_visible(False)
    if label:
        cb.set_label(label, fontsize=8)
    return cb


def test_fields():
    data = np.load(Path("data/test") / "dataset.npz")
    res = data["kappa"].shape[-1]
    return data["kappa"][SAMPLE], data["u"][SAMPLE].reshape(res, res)


def setup_fields(out_dir):
    kappa, u = test_fields()
    fig, axes = plt.subplots(1, 2, figsize=(5.6 * CM, 4.0 * CM))
    im = small_field(fig, axes[0], kappa, "Coefficient $\\kappa$", "viridis")
    colorbar_below(fig, im, axes[0])
    im = small_field(fig, axes[1], u, "FEM solution $u$", "inferno")
    colorbar_below(fig, im, axes[1], nbins=2)
    fig.get_layout_engine().set(h_pad=0.08)
    figstyle.save(fig, out_dir, "setup_fields")
    plt.close(fig)


def prediction_errors(out_dir):
    """One row: kappa, FEM solution and the error of three runs on one shared scale."""
    try:
        import torch
        from plot_prediction import load_run, predict_sample
    except ImportError:
        print("torch not available: skipping errors_fno and errors_deeponet")
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    kappa, u = test_fields()
    rows = {}
    for name, runs in ERROR_RUNS.items():
        errors = []
        for run, title in runs:
            model, test, architecture, _, _ = load_run(run, device)
            e = predict_sample(model, test, architecture, SAMPLE) - u
            errors.append((e, title, np.linalg.norm(e) / np.linalg.norm(u)))
        rows[name] = errors
        fig, axes = plt.subplots(1, 5, figsize=(WIDTH, 5.2 * CM))
        im = small_field(fig, axes[0], kappa, "Coefficient\n$\\kappa$\n", "viridis")
        colorbar_below(fig, im, axes[0])
        im = small_field(fig, axes[1], u, "FEM solution\n$u$\n", "inferno")
        colorbar_below(fig, im, axes[1])
        vmax = max(np.abs(e).max() for e, _, _ in errors)
        for ax, (e, title, rel) in zip(axes[2:], errors):
            im = small_field(fig, ax, e, f"{title}\n{100 * rel:.2f} %", "RdBu_r",
                             vmin=-vmax, vmax=vmax)
        exp = int(np.floor(np.log10(vmax)))
        cb = colorbar_below(fig, im, list(axes[2:]),
                            label=f"prediction $-$ FEM  [$10^{{{exp}}}$]")
        cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 10 ** exp:g}"))
        figstyle.save(fig, out_dir, name)
        plt.close(fig)
    errors_both(kappa, u, rows, out_dir)


def errors_both(kappa, u, rows, out_dir):
    """Two rows (FNO/PINO, DeepONet), each with its own error scale."""
    fig, axes = plt.subplots(2, 4, figsize=(WIDTH, 7.0 * CM))
    im = small_field(fig, axes[0, 0], kappa, "Coefficient\n$\\kappa$", "viridis")
    fig.colorbar(im, ax=axes[0, 0], fraction=0.05, pad=0.03).ax.tick_params(labelsize=7)
    im = small_field(fig, axes[1, 0], u, "FEM solution\n$u$", "inferno")
    fig.colorbar(im, ax=axes[1, 0], fraction=0.05, pad=0.03).ax.tick_params(labelsize=7)
    for i, name in enumerate(("errors_fno", "errors_deeponet")):
        errors = rows[name]
        vmax = max(np.abs(e).max() for e, _, _ in errors)
        for ax, (e, title, rel) in zip(axes[i, 1:], errors):
            im = small_field(fig, ax, e, f"{title}: {100 * rel:.2f} %",
                             "RdBu_r", vmin=-vmax, vmax=vmax)
        exp = int(np.floor(np.log10(vmax)))
        cb = fig.colorbar(im, ax=list(axes[i, 1:]), fraction=0.03, pad=0.02)
        cb.ax.tick_params(labelsize=7)
        cb.ax.yaxis.set_major_locator(MaxNLocator(3))
        cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _, exp=exp: f"{v / 10 ** exp:g}"))
        cb.set_label(f"error [$10^{{{exp}}}$]", fontsize=7)
        cb.outline.set_visible(False)
    figstyle.save(fig, out_dir, "errors")
    plt.close(fig)


def copy_backup(out_dir):
    for name in BACKUP:
        for ext in (".pdf", ".png"):
            src = RESULTS / "figures" / f"{name}{ext}"
            if src.exists():
                shutil.copy2(src, out_dir / src.name)
            else:
                print(f"missing {src}: run its plot script first")


def main(out_dir):
    apply()
    out_dir.mkdir(parents=True, exist_ok=True)
    points = load_points()
    n_fields(points, out_dir)
    cost_accuracy(points, out_dir)
    steps_error(points, out_dir)
    setup_fields(out_dir)
    prediction_errors(out_dir)
    copy_backup(out_dir)
    print(f"Wrote slide figures to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=RESULTS / "figures_slides")
    args = parser.parse_args()
    main(args.out)
