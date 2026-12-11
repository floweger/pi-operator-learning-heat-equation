"""Summarize the lambda search for the hybrid regime and apply the decision rule.

Collects every run under results/tune_lambda_*/, prints the validation error
for each (budget, lambda_pde) pair, picks the best lambda per budget and decides
whether one lambda can be used for all budgets.

Decision rule (fixed before the runs, see notes/findings.md section 9):
for every lambda that was run at all budgets, compute how much worse its
validation error is than the best one at each budget. Take the lambda whose
worst case is smallest. If that worst case is at most --tol (default 5 %, the
order of the seed spread), use this one lambda for all budgets; otherwise use
the best lambda per budget.

Selection uses the validation error only. Test errors are printed for the
record but must not influence the choice.

Boundary weight: only runs with lambda_bc = max(1, lambda_pde) take part, so
the boundary term never weighs less than the PDE term (as in the physics
regime). With lambda_bc fixed at 1, the boundary was badly met for
lambda_pde >= 10 (see notes/findings.md, section 8). Older runs that break this
rule are listed as superseded and left out of the decision.

Usage:
    python src/summarize_lambda.py [--tol 0.05] [--out results/figures]
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
import yaml

from verify import git_hash

RESULTS = Path("results")

# The budget is an ordered quantity: one blue hue, light (small n_train) to
# dark (large n_train). Fixed per budget, so adding a budget repaints nothing.
BUDGET_COLORS = {16: "#86b6ef", 32: "#5b9be8", 64: "#3580dc",
                 128: "#2566b8", 512: "#194c8c", 2048: "#0e2f59"}
OTHER_COLOR = "#9ca3af"
REFERENCE = "#6b7280"
GRID = "#e5e7eb"
INK = "#1f2937"


def load_runs():
    runs = []
    for run_dir in sorted(RESULTS.glob("tune_lambda_*")):
        cfg_path, metrics_path = run_dir / "config.yaml", run_dir / "metrics.json"
        if not (cfg_path.exists() and metrics_path.exists()):
            print(f"skipping {run_dir.name}: config.yaml or metrics.json missing")
            continue
        cfg = yaml.safe_load(cfg_path.read_text())
        metrics = json.loads(metrics_path.read_text())
        if cfg.get("regime") != "hybrid":
            raise SystemExit(f"{run_dir.name} is not a hybrid run")
        # Boundary deviation at the last evaluation, as RMS in units of u_std.
        history_path = run_dir / "history.json"
        bc_rms = None
        if history_path.exists():
            history = json.loads(history_path.read_text())
            if history.get("loss_bc"):
                bc_rms = math.sqrt(history["loss_bc"][-1])
        runs.append({
            "name": run_dir.name,
            "n_train": cfg["n_train"],
            "n_kappa": cfg.get("n_kappa", cfg["n_train"]),
            "lambda_pde": float(cfg["lambda_pde"]),
            "lambda_bc": float(cfg.get("lambda_bc", 1.0)),
            "bc_rms": bc_rms,
            "val_error": metrics["val_error"],
            "test_error": metrics["test_error"],
            "training_time": metrics["training_time"],
            "git_hash": metrics["git_hash"],
        })
    if not runs:
        raise SystemExit("no runs found under results/tune_lambda_*")
    return runs


def follows_bc_rule(run):
    return run["lambda_bc"] == max(1.0, run["lambda_pde"])


def decide(by_budget, tol):
    """Apply the decision rule. Returns (single_lambda or None, details)."""
    best = {b: min(r, key=lambda x: x["val_error"]) for b, r in by_budget.items()}
    lambdas_everywhere = set.intersection(
        *[{r["lambda_pde"] for r in runs} for runs in by_budget.values()]
    )
    worst_excess = {}
    for lam in sorted(lambdas_everywhere):
        excess = []
        for b, runs in by_budget.items():
            val = next(r["val_error"] for r in runs if r["lambda_pde"] == lam)
            excess.append(val / best[b]["val_error"] - 1.0)
        worst_excess[lam] = max(excess)
    if not worst_excess:
        return None, best, worst_excess
    lam_star = min(worst_excess, key=worst_excess.get)
    single = lam_star if worst_excess[lam_star] <= tol else None
    return single, best, worst_excess


def main(tol, out_dir):
    all_runs = load_runs()
    runs = [r for r in all_runs if follows_bc_rule(r)]
    superseded = [r for r in all_runs if not follows_bc_rule(r)]
    if superseded:
        print("superseded (lambda_bc != max(1, lambda_pde)), not used:")
        for r in superseded:
            bc = f"{100 * r['bc_rms']:.1f} %" if r["bc_rms"] is not None else "-"
            print(f"  {r['name']:<28} lambda_bc {r['lambda_bc']:g}, "
                  f"val {r['val_error']:.4f}, boundary RMS {bc} of u_std")
        print()
    for b in {r["n_train"] for r in runs}:
        lams = [r["lambda_pde"] for r in runs if r["n_train"] == b]
        if len(lams) != len(set(lams)):
            raise SystemExit(f"n_train = {b}: more than one run per lambda_pde")
    by_budget = defaultdict(list)
    for r in runs:
        by_budget[r["n_train"]].append(r)
    for b in by_budget:
        by_budget[b].sort(key=lambda r: r["lambda_pde"])
    budgets = sorted(by_budget)

    kappa_counts = {r["n_kappa"] for r in runs}
    if len(kappa_counts) > 1:
        print(f"warning: runs use different n_kappa values {sorted(kappa_counts)}")

    print(f"{'n_train':>7} {'lambda':>8} {'val':>9} {'test':>9} {'bc RMS':>7}  run")
    for b in budgets:
        for r in by_budget[b]:
            bc = f"{100 * r['bc_rms']:6.1f}%" if r["bc_rms"] is not None else f"{'-':>7}"
            print(f"{b:>7} {r['lambda_pde']:>8g} {r['val_error']:>9.4f} "
                  f"{r['test_error']:>9.4f} {bc}  {r['name']}")
    print("(bc RMS: boundary deviation at the last evaluation, in units of u_std)")
    print("(test errors for the record only, not used for selection)\n")

    single, best, worst_excess = decide(by_budget, tol)
    for b in budgets:
        print(f"best lambda at n_train = {b}: {best[b]['lambda_pde']:g} "
              f"(val {best[b]['val_error']:.4f})")
    print("\nworst-case excess over the per-budget optimum:")
    for lam, ex in sorted(worst_excess.items()):
        print(f"  lambda = {lam:<6g} {100 * ex:6.1f} %")
    if single is not None:
        print(f"\n-> one lambda for all budgets: {single:g} "
              f"(worst case {100 * worst_excess[single]:.1f} % <= {100 * tol:.0f} %)")
    else:
        print(f"\n-> no lambda within {100 * tol:.0f} % at every budget: "
              "use the best lambda per budget")

    # Figure: validation error over lambda, one line per budget.
    plt.rcParams.update({
        "font.size": 10, "axes.edgecolor": REFERENCE, "axes.labelcolor": INK,
        "xtick.color": REFERENCE, "ytick.color": REFERENCE,
    })
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    for b in budgets:
        color = BUDGET_COLORS.get(b, OTHER_COLOR)
        lam = [r["lambda_pde"] for r in by_budget[b]]
        val = [r["val_error"] for r in by_budget[b]]
        ax.plot(lam, val, color=color, lw=2, marker="o", ms=7,
                label=f"n_train = {b}")
        ax.scatter(best[b]["lambda_pde"], best[b]["val_error"], s=180,
                   facecolors="none", edgecolors=color, linewidths=1.5, zorder=4)
    if single is not None:
        ax.axvline(single, color=REFERENCE, lw=1, ls=":", zorder=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    ax.xaxis.set_major_formatter(plain)
    ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(plain)
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Weight of the PDE loss $\\lambda_{pde}$")
    ax.set_ylabel("Validation error (relative $L^2$)")
    ax.grid(True, axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=9, title="circle: best $\\lambda$", title_fontsize=8)
    fig.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"lambda_search.{ext}", dpi=200)
    (out_dir / "lambda_search.json").write_text(json.dumps({
        "tol": tol,
        "decision": "single" if single is not None else "per_budget",
        "single_lambda": single,
        "best_per_budget": {str(b): best[b]["lambda_pde"] for b in budgets},
        "worst_excess": {str(k): v for k, v in worst_excess.items()},
        "plotting_commit": git_hash(),
        "bc_rule": "lambda_bc = max(1, lambda_pde)",
        "runs": runs,
        "superseded": [r["name"] for r in superseded],
    }, indent=2))
    print(f"\nWrote {out_dir / 'lambda_search.png'}, .pdf and .json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tol", type=float, default=0.05,
                        help="allowed relative excess for a single lambda (default 0.05)")
    parser.add_argument("--out", type=Path, default=RESULTS / "figures")
    args = parser.parse_args()
    main(args.tol, args.out)
