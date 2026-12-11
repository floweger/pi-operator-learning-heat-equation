"""Training effort of the hybrid regime: does n_kappa change how fast it learns?

For each budget and lambda_pde where both hybrid variants exist
(n_kappa = 2048 and n_kappa = n_train), plot the validation error over the
training steps, together with the data-only run at the same budget. At
n_train = 2048 the two variants are the same run, so that row has one hybrid
line.

Why steps and not seconds: every training step uses the same batch size
(32 fields, 256 collocation points per field) whatever n_kappa is, so one
step costs the same for both hybrid variants. A difference in training
effort can only come from needing more or fewer steps. The measured times per
step are printed and stored, but on the laptop they vary by a factor of up to
3 between runs of the same setup (other load, GPU clock), so they are not
used for the comparison.

Printed per run: best validation error and its step, the first step at which
the run is within 5 % of its own best, and the first step at which it is
within 5 % of the data-only best.

Usage:
    python src/plot_convergence.py [--lambdas 0.01,1] [--out results/figures]
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
import numpy as np
import yaml

import figstyle
from verify import git_hash

RESULTS = Path("results")
N_POOL = 2048
TOL = 0.05

POOL_COLOR = figstyle.VARIANT_COLORS["all"]       # n_kappa = 2048
MATCH_COLOR = figstyle.VARIANT_COLORS["matched"]  # n_kappa = n_train
INK = figstyle.INK
MUTED = figstyle.MUTED


def load_history(run_dir):
    history = json.loads((run_dir / "history.json").read_text())
    steps = np.array(history["step"])
    val = np.array(history["val_error"])
    ms_per_step = None
    if len(history.get("train_time", [])) > 1:
        t = np.array(history["train_time"])
        ms_per_step = float(np.median(np.diff(t) / np.diff(steps)) * 1e3)
    return steps, val, ms_per_step


def first_step_below(steps, val, level):
    hit = np.nonzero(val <= level)[0]
    return int(steps[hit[0]]) if len(hit) else None


def data_only_dir(n):
    """Data-only run at budget n (the stride-8 run for the full pool)."""
    return RESULTS / ("ablation_sensors_stride8" if n == N_POOL else f"budget_data_n{n}")


def find_pairs():
    """{(n_train, lambda): {n_kappa: run_dir}} for valid hybrid runs."""
    pairs = {}
    for pattern in ("tune_lambda_*", "diag_nkappa_*"):
        for run_dir in sorted(RESULTS.glob(pattern)):
            if not (run_dir / "history.json").exists():
                continue
            cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
            if cfg.get("regime") != "hybrid":
                continue
            lam = float(cfg["lambda_pde"])
            if float(cfg.get("lambda_bc", 1.0)) != max(1.0, lam):
                continue
            n = cfg["n_train"]
            pairs.setdefault((n, lam), {})[cfg.get("n_kappa", n)] = run_dir
    # Keep only the cases with both variants (one run at n_train = 2048) and a
    # data-only run.
    return {k: v for k, v in sorted(pairs.items())
            if N_POOL in v and k[0] in v
            and (data_only_dir(k[0]) / "history.json").exists()}


def fmt_step(s):
    return f"{s // 1000}k" if s is not None else "never"


def main(out_dir, lambdas_wanted):
    pairs = {k: v for k, v in find_pairs().items() if k[1] in lambdas_wanted}
    if not pairs:
        raise SystemExit("no budget with both n_kappa variants and a data-only run")
    budgets = sorted({n for n, _ in pairs})
    lambdas = sorted({lam for _, lam in pairs})

    figstyle.apply()
    fig, axes = plt.subplots(len(budgets), len(lambdas),
                             figsize=(figstyle.FULL, min(1.45 * len(budgets) + 0.6, 8.6)),
                             squeeze=False, sharex=True)
    table = []
    print(f"{'n_train':>7} {'lambda':>7} {'variant':<18} {'best val':>9} {'@ step':>7} "
          f"{'within 5 % of own best':>23} {'within 5 % of data only':>24} {'ms/step':>8}")

    for i, n in enumerate(budgets):
        d_steps, d_val, d_ms = load_history(data_only_dir(n))
        d_best = float(d_val.min())
        for j, lam in enumerate(lambdas):
            ax = axes[i, j]
            if (n, lam) not in pairs:
                ax.set_visible(False)
                continue
            ax.plot(d_steps, d_val, color=INK, lw=0.9, ls="--", zorder=2)
            rows = [("data only", None, d_steps, d_val, d_ms)]
            variants = [(N_POOL, POOL_COLOR, "n_kappa = 2048")]
            if n != N_POOL:
                variants.append((n, MATCH_COLOR, "n_kappa = n_train"))
            for n_kappa, color, label in variants:
                steps, val, ms = load_history(pairs[(n, lam)][n_kappa])
                ax.plot(steps, val, color=color, lw=1.1, zorder=3)
                b = int(np.argmin(val))
                ax.scatter(steps[b], val[b], s=14, color=color, zorder=4)
                rows.append((label, n_kappa, steps, val, ms))

            for label, n_kappa, steps, val, ms in rows:
                best = float(val.min())
                entry = {
                    "n_train": n, "lambda_pde": lam, "variant": label, "n_kappa": n_kappa,
                    "best_val": best, "best_step": int(steps[int(np.argmin(val))]),
                    "steps_to_own_best": first_step_below(steps, val, (1 + TOL) * best),
                    "steps_to_data_only": first_step_below(steps, val, (1 + TOL) * d_best),
                    "ms_per_step_median": ms,
                }
                if label != "data only" or j == 0:
                    table.append(entry)
                    ms_str = f"{ms:8.1f}" if ms else f"{'-':>8}"
                    print(f"{n:>7} {lam:>7g} {label:<18} {best:>9.4f} "
                          f"{fmt_step(entry['best_step']):>7} "
                          f"{fmt_step(entry['steps_to_own_best']):>23} "
                          f"{fmt_step(entry['steps_to_data_only']):>24} {ms_str}")

            ax.set_title(f"$n_\\mathrm{{train}} = {n}$, $\\lambda_\\mathrm{{pde}} = {lam:g}$",
                         color=INK, loc="left", pad=3)
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}k"))
            if i == len(budgets) - 1:
                ax.set_xlabel("Training step")
            ax.grid(True, axis="y")
        axes[i, 0].set_ylabel("Val. error")

    # Same y range per row, so the two lambda panels can be compared directly.
    for i in range(len(budgets)):
        visible = [ax for ax in axes[i] if ax.get_visible()]
        lows = [ax.get_ylim()[0] for ax in visible]
        for ax in visible:
            ax.set_ylim(min(lows), 0.7)

    handles = [
        Line2D([], [], color=POOL_COLOR, lw=1.1, label="hybrid, physics on all 2048 fields"),
        Line2D([], [], color=MATCH_COLOR, lw=1.1,
               label="hybrid, physics only on labeled fields"),
        Line2D([], [], color=INK, lw=0.9, ls="--", label="data only"),
        Line2D([], [], color=MUTED, lw=0, marker="o", label="best checkpoint"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=2)
    figstyle.save(fig, out_dir, "convergence_nkappa")
    (out_dir / "convergence_nkappa.json").write_text(json.dumps({
        "tolerance": TOL,
        "plotting_commit": git_hash(),
        "runs": table,
    }, indent=2))
    print(f"\nWrote {out_dir / 'convergence_nkappa.pdf'}, .png and .json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lambdas", default="0.01,1",
                        help="comma-separated lambda_pde values to show (default 0.01,1)")
    parser.add_argument("--out", type=Path, default=RESULTS / "figures")
    args = parser.parse_args()
    main(args.out, {float(x) for x in args.lambdas.split(",")})
