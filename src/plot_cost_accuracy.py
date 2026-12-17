"""Cost-accuracy study: error over total cost, in seconds and in FLOPs.

Compares two architectures, DeepONet and FNO (PINO), each in three training
regimes (data only, physics only, hybrid). The DeepONet also runs with the PDE
residual on the grid (`residual: grid`, finite differences as for the PINO;
runs dgrid_*), to separate the cost of the residual computation from the
architecture.

Total cost of a run = FEM data generation + training:

    cost = n_fem * (FEM cost per sample) + steps * (training cost per step)

n_fem is n_train for the data and hybrid regimes and 0 for the physics regime
(kappa fields cost no FEM solve). Where the per-sample and per-step costs come
from:

  FLOPs               results/benchmark/cost_model.json (src/benchmark_cost.py),
                      one value per step type; for the FNO including the FFTs
  FEM seconds         results/benchmark/cost_model.json
  training seconds    measured in the real runs: train_time in history.json
                      gives the time of every 2000-step interval. Per step type
                      (architecture x regime) all intervals of all valid runs
                      are pooled (without the first interval, warmup) and the
                      10th percentile is used. Other load on the laptop and a
                      hot GPU only make an interval slower, never faster, so a
                      low percentile is the undisturbed cost of a step; the
                      median would depend on how much else ran at the same
                      time. Short benchmark runs are not used: on the laptop
                      they were not reproducible (the GPU slowed down by up to
                      90 % within one session). Both hybrid variants are
                      pooled: they do the same FLOPs per step.

Figures in results/figures (PDF for the report, PNG for a quick look):

  cost_accuracy        final settings, cost in seconds (this machine, 10th
                       percentile of the step times): test error after the
                       full run, mean over seeds (bars: min-max), one point per
                       regime and budget (physics only: per number of kappa
                       fields, no FEM cost), each labeled with its budget or
                       field count. The gray step line is the Pareto front
                       over all points (no other point is both cheaper and
                       more accurate).
  cost_accuracy_flops  the same with the cost in FLOPs (matrix products and
                       FFTs for training, LU estimate for FEM).
  cost_anytime         any time during training, seconds (a) and FLOPs (b):
                       for every valid run and every evaluation, the best
                       validation error so far against the cost spent up to
                       that step. One lower envelope per regime: the best
                       error a regime can reach for a given cost.
  color = regime, filled markers and solid lines = DeepONet, open markers and
  dashed lines = FNO.

Figure results/figures/cost_breakdown.png: seconds spent on FEM data and on
training for the final settings.

Also printed and stored: how much the best validation error still improved in
the last quarter of each final run (75k-100k steps), as a measure of how far
the runs are from convergence.

Follow-up after the seminar project (--followup): the same front with the
FNO data-only and physics-only points for n <= 128 taken from the re-runs with
validation every 200 steps (runs *_e200), plus the PINO hybrid with the physics
term only on the labeled fields (pino_hybrid_n*_matched_l1_e200). Writes
cost_accuracy_followup(.pdf/.png/.json) and cost_accuracy_flops_followup only;
the step times stay those of the main study, because the *_e200 runs are never
used for them (their intervals are 200 instead of 2000 steps). The DeepONet
points keep the coarse validation of the main study.

Usage:
    python src/plot_cost_accuracy.py [--out results/figures]
                                     [--cost-model results/benchmark/cost_model.json]
                                     [--followup]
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
COST_MODEL = RESULTS / "benchmark" / "cost_model.json"
STEP_PERCENTILE = 10  # percentile of the 2000-step interval times (see docstring)
ARCHS = ("deeponet", "deeponet_grid", "fno")
REGIMES = ("data", "hybrid", "physics")
N_POOL = 2048
TOL = 0.05  # a run counts as converged once within 5 % of its own best val error
BUDGETS = [16, 32, 64, 128, 512, 2048]
SEEDS = (0, 1, 2)

# Final settings, fixed after the lambda search (notes/findings.md, section 8).
HYBRID = {
    16: "tune_lambda_n16_l10_bc10",   # physics on all 2048 fields, lambda = 10
    32: "tune_lambda_n32_l1",         # physics on all 2048 fields, lambda = 1
    64: "diag_nkappa_n64_l1",         # physics on the labeled fields, lambda = 1
    128: "diag_nkappa_n128_l0.1",     # physics on the labeled fields, lambda = 0.1
    512: "diag_nkappa_n512_l0.1",     # physics on the labeled fields, lambda = 0.1
    2048: "tune_lambda_n2048_l0.01",  # all fields have FEM data, lambda = 0.01
}
# Physics only: one setting per number of kappa fields (no FEM data).
PHYSICS = {n: f"ablation_kappa_physics_n{n}" for n in BUDGETS}
# FNO (PINO), width 16 (notes/findings.md, section 11). Hybrid: physics term on
# all 2048 fields, lambda = 1 (better than matched at every budget tested).
FNO_DATA = {n: f"pino_data_n{n}" for n in BUDGETS}
FNO_DATA[2048] = "pino_data_n2048_w16"
FNO_HYBRID = {n: f"pino_hybrid_n{n}_all_l1" for n in BUDGETS}  # missing runs are skipped
FNO_PHYSICS = {n: f"pino_physics_n{n}" for n in BUDGETS}
# DeepONet with the residual on the grid: same settings as HYBRID and PHYSICS.
DGRID_HYBRID = {n: f"dgrid_hybrid_n{n}" for n in BUDGETS}
DGRID_PHYSICS = {n: f"dgrid_physics_n{n}" for n in BUDGETS}
# Diagnostic runs with other settings (other step cost), left out of the step times.
EXCLUDED_RUNS = {"dgrid_physics_n2048_stride1",
                 # DeepONet variants after the main study (Section 4.6):
                 # other model sizes or trunk inputs, so other step costs.
                 "dgrid_physics_n2048_p200", "dgrid_physics_n2048_trunkkappa",
                 "dgrid_physics_n2048_w175", "dgrid_physics_n2048_trunkkappa_w175"}
# Follow-up runs with validation every 200 steps: never used for the step
# times or the any-time curves of the main study, only with --followup.
FOLLOWUP_TAG = "_e200"
FOLLOWUP_BUDGETS = [16, 32, 64, 128]
FOLLOWUP_MATCHED = {n: f"pino_hybrid_n{n}_matched_l1_e200" for n in BUDGETS if n <= 512}

COLORS = dict(figstyle.REGIME_COLORS, hybrid_matched=figstyle.VARIANT_COLORS["matched"])
LABELS = {"data": "data only", "physics": "physics only ($n$ fields, no FEM data)",
          "hybrid": "hybrid",
          "hybrid_matched": "hybrid, $n_\\kappa = n$"}
MARKERS = dict(figstyle.REGIME_MARKERS, hybrid_matched="s")
ARCH_LABELS = figstyle.ARCH_LABELS
LINESTYLES = figstyle.ARCH_LINESTYLES
FRONT = figstyle.FRONT
MUTED = figstyle.MUTED


def data_only_name(n):
    return "ablation_sensors_stride8" if n == N_POOL else f"budget_data_n{n}"


def seed_names(base):
    """Run names for seeds 0, 1, 2 (the 2048 data-only runs use other names)."""
    if base == "ablation_sensors_stride8":
        return [base, f"{base}_seed1", f"{base}_seed2"]
    if base.startswith("pino_"):
        return [base] + [f"{base}_s{s}" for s in SEEDS[1:]]
    return [base] + [f"seed_{base}_s{s}" for s in SEEDS[1:]]


def load_cfg(run_dir):
    return yaml.safe_load((run_dir / "config.yaml").read_text())


def step_type(cfg):
    """'<architecture>:<regime>', e.g. 'fno:hybrid' or 'deeponet_grid:physics'."""
    return f"{arch_of(cfg)}:{cfg.get('regime', 'data')}"


def arch_of(cfg):
    """deeponet, deeponet_grid (DeepONet with the residual on the grid) or fno."""
    arch = cfg.get("architecture", "deeponet")
    if arch == "deeponet" and cfg.get("residual", "autograd") == "grid":
        return "deeponet_grid"
    return arch


# Key of the FLOP count in cost_model.json per step type. Both DeepONet hybrid
# variants do the same FLOPs per step.
FLOP_KEYS = {"deeponet:data": "data", "deeponet:physics": "physics",
             "deeponet:hybrid": "hybrid_all_fields", "fno:data": "fno_data",
             "fno:physics": "fno_physics", "fno:hybrid": "fno_hybrid",
             "deeponet_grid:physics": "physics_grid",
             "deeponet_grid:hybrid": "hybrid_grid"}


def run_cost(cfg, steps, cost_model, unit):
    """Total cost after `steps` training steps, in 'seconds' or 'flops'."""
    fem = cost_model["fem"]
    kind = step_type(cfg)
    if unit == "seconds":
        per_sample = fem["seconds_per_sample_median"]
        per_step = cost_model["step_seconds"][kind]
    else:
        per_sample = fem["flops_per_sample"]
        per_step = cost_model["training"][FLOP_KEYS[kind]]["flops_per_step"]
    n_fem = 0 if cfg.get("regime") == "physics" else cfg["n_train"]
    return n_fem * per_sample + np.asarray(steps) * per_step


def measured_step_seconds():
    """Seconds per training step from the real runs, per step type.

    Pools the 2000-step intervals of all valid runs of a step type (without
    the first interval, warmup) and returns
    {step type: {"value": STEP_PERCENTILE-th percentile, "min", "median",
    "n_runs", "n_intervals"}}.
    """
    intervals, n_runs = {}, {}
    for run_dir, cfg, _ in valid_runs():
        history = json.loads((run_dir / "history.json").read_text())
        steps = np.array(history["step"])
        t = np.array(history.get("train_time", []))
        if len(t) < 3:
            continue
        per_step = np.diff(t) / np.diff(steps)
        kind = step_type(cfg)
        intervals.setdefault(kind, []).extend(per_step[1:].tolist())
        n_runs[kind] = n_runs.get(kind, 0) + 1
    result = {}
    for kind, values in intervals.items():
        v = np.array(values)
        result[kind] = {"value": float(np.percentile(v, STEP_PERCENTILE)),
                        "min": float(v.min()), "median": float(np.median(v)),
                        "n_runs": n_runs[kind], "n_intervals": len(v)}
    return result


def converged_step(run_dir):
    """First evaluated step at which the run is within TOL of its best val error.

    With a fixed step count, every run of a regime costs the same, so the cost
    of the final settings would only differ by the small FEM share. This step
    is a fairer measure: the cost a run actually needed to get (close to) its
    result. The test error is the one at the end of training; stopping at this
    step would give an error at most about TOL higher.
    """
    history = json.loads((run_dir / "history.json").read_text())
    steps, val = np.array(history["step"]), np.array(history["val_error"])
    return int(steps[np.nonzero(val <= (1 + TOL) * val.min())[0][0]])


def final_points(cost_model, followup=False):
    """Mean test error over seeds for every final setting.

    followup: FNO data only and physics only for n <= 128 from the *_e200
    re-runs, plus the PINO hybrid with the physics term on the labeled fields.
    """
    fno_data, fno_physics = dict(FNO_DATA), dict(FNO_PHYSICS)
    if followup:
        for n in FOLLOWUP_BUDGETS:
            fno_data[n] = f"pino_data_n{n}{FOLLOWUP_TAG}"
            fno_physics[n] = f"pino_physics_n{n}{FOLLOWUP_TAG}"
    groups = [("deeponet", "data", n, data_only_name(n)) for n in BUDGETS]
    groups += [("deeponet", "hybrid", n, HYBRID[n]) for n in BUDGETS]
    groups += [("deeponet", "physics", n, base) for n, base in PHYSICS.items()]
    groups += [("fno", "data", n, fno_data[n]) for n in BUDGETS]
    groups += [("fno", "hybrid", n, base) for n, base in FNO_HYBRID.items()]
    groups += [("fno", "physics", n, base) for n, base in fno_physics.items()]
    if followup:
        groups += [("fno", "hybrid_matched", n, base) for n, base in FOLLOWUP_MATCHED.items()]
    groups += [("deeponet_grid", "hybrid", n, base) for n, base in DGRID_HYBRID.items()]
    groups += [("deeponet_grid", "physics", n, base) for n, base in DGRID_PHYSICS.items()]
    points = []
    for arch, regime, n, base in groups:
        tests, vals, cfg, used, conv_steps = [], [], None, [], []
        for name in seed_names(base):
            path = RESULTS / name / "metrics.json"
            if not path.exists():
                continue
            metrics = json.loads(path.read_text())
            tests.append(metrics["test_error"])
            vals.append(metrics["val_error"])
            cfg = load_cfg(RESULTS / name)
            used.append(name)
            conv_steps.append(converged_step(RESULTS / name))
        if not tests:
            print(f"skipping {base}: no finished run")
            continue
        points.append({
            "arch": arch, "regime": regime, "n_train": n, "runs": used,
            "test_mean": float(np.mean(tests)), "test_min": float(np.min(tests)),
            "test_max": float(np.max(tests)), "val_mean": float(np.mean(vals)),
            "converged_step": float(np.mean(conv_steps)),
            "seconds": float(np.mean(run_cost(cfg, conv_steps, cost_model, "seconds"))),
            "flops": float(np.mean(run_cost(cfg, conv_steps, cost_model, "flops"))),
            "seconds_100k": float(run_cost(cfg, cfg["n_steps"], cost_model, "seconds")),
            "flops_100k": float(run_cost(cfg, cfg["n_steps"], cost_model, "flops")),
            "fem_seconds": float(run_cost(cfg, 0, cost_model, "seconds")),
        })
    return points


def valid_runs():
    """All runs that count for the any-time envelopes and the step times.

    DeepONet: sensor_stride 8, boundary rule lambda_bc = max(1, lambda_pde).
    FNO: runs named pino_*, width 16 (the width-32 test run is left out).
    Yields (run_dir, cfg, regime).
    """
    patterns = ["budget_data_n*", "ablation_sensors_stride8*", "ablation_kappa_physics_n*",
                "physics_lambda_*", "tune_lambda_*", "diag_nkappa_*", "seed_*", "pino_*",
                "dgrid_*"]
    seen = set()
    for pattern in patterns:
        for run_dir in sorted(RESULTS.glob(pattern)):
            if (run_dir.name in seen or run_dir.name in EXCLUDED_RUNS
                    or FOLLOWUP_TAG in run_dir.name
                    or not (run_dir / "history.json").exists()
                    or not (run_dir / "config.yaml").exists()):
                continue
            seen.add(run_dir.name)
            cfg = load_cfg(run_dir)
            if cfg.get("architecture", "deeponet") == "fno":
                if cfg["model"].get("width") != 16:
                    continue
            elif cfg.get("sensor_stride", 1) != 8:
                continue
            regime = cfg.get("regime", "data")
            lam = float(cfg.get("lambda_pde", 1.0))
            if regime == "hybrid" and float(cfg.get("lambda_bc", 1.0)) != max(1.0, lam):
                continue  # superseded: boundary term too weak
            yield run_dir, cfg, regime


def lower_envelope(cost, err):
    """Pareto front: points sorted by cost, keeping only new error minima."""
    order = np.argsort(cost)
    cost, err = np.asarray(cost)[order], np.asarray(err)[order]
    keep_c, keep_e, best = [], [], np.inf
    for c, e in zip(cost, err):
        if e < best:
            keep_c.append(c)
            keep_e.append(e)
            best = e
    return np.array(keep_c), np.array(keep_e)


def last_quarter_gain(history, n_steps):
    steps, val = np.array(history["step"]), np.array(history["val_error"])
    early = val[steps <= 0.75 * n_steps].min()
    return float(1.0 - val.min() / early)


def style(ax, unit):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Total cost [s]" if unit == "seconds" else "Total cost [FLOP]")
    ax.grid(True, which="major")


def main(out_dir, cost_model_path, followup=False):
    if not cost_model_path.exists():
        raise SystemExit(f"{cost_model_path} missing: run src/benchmark_cost.py first")
    cost_model = json.loads(cost_model_path.read_text())
    # Only the step types that have runs need a FLOP count.
    needed = {FLOP_KEYS[step_type(cfg)] for _, cfg, _ in valid_runs()}
    missing = sorted(k for k in needed if k not in cost_model["training"])
    if missing:
        raise SystemExit(f"no FLOP count for {missing} in {cost_model_path}: "
                         "run src/benchmark_cost.py again")
    # Training seconds from the real runs (see module docstring).
    step_seconds = measured_step_seconds()
    cost_model["step_seconds"] = {k: v["value"] for k, v in step_seconds.items()}
    print(f"Seconds per training step, real runs ({STEP_PERCENTILE}th percentile; "
          "min, median; runs, intervals) and GFLOP per step:")
    for kind in sorted(step_seconds):
        v = step_seconds[kind]
        gflop = cost_model["training"][FLOP_KEYS[kind]]["flops_per_step"] / 1e9
        print(f"  {kind:<17} {1e3 * v['value']:6.1f} ms  ({1e3 * v['min']:.1f}, "
              f"{1e3 * v['median']:.1f}; {v['n_runs']}, {v['n_intervals']})  {gflop:6.2f}")
    print()
    points = final_points(cost_model, followup)
    regimes = REGIMES + (("hybrid_matched",) if followup else ())
    suffix = "_followup" if followup else ""

    figstyle.apply()
    regime_h = {r: Line2D([], [], color=COLORS[r], marker=MARKERS[r], lw=1.2,
                          label=LABELS[r]) for r in regimes}
    arch_h = {a: Line2D([], [], color=MUTED, marker="o", ls=LINESTYLES[a], lw=1.2,
                        mfc="white" if a == "fno" else MUTED, label=ARCH_LABELS[a])
              for a in ARCHS}
    front_h = Line2D([], [], color=FRONT, lw=2.2, alpha=0.6, label="Pareto front")
    # Filled column by column: first row regimes, second row architectures.
    handles = [regime_h["data"], arch_h["deeponet"], regime_h["hybrid"],
               arch_h["deeponet_grid"], regime_h["physics"], arch_h["fno"], front_h]
    if followup:
        handles.append(regime_h["hybrid_matched"])

    # Final settings: one figure per unit (seconds for the main text, FLOPs
    # for the appendix), large enough to label every point.
    for unit, name in (("seconds", "cost_accuracy" + suffix),
                       ("flops", "cost_accuracy_flops" + suffix)):
        fig, ax = plt.subplots(figsize=(figstyle.FULL, 3.9))
        front_c, front_e = lower_envelope([p[unit] for p in points],
                                          [p["test_mean"] for p in points])
        ax.step(front_c, front_e, where="post", color=FRONT, lw=2.2, zorder=1, alpha=0.6)
        for arch in ARCHS:
            for regime in regimes:
                sel = sorted((p for p in points
                              if p["arch"] == arch and p["regime"] == regime),
                             key=lambda p: p["n_train"])
                if not sel:
                    continue
                x = [p[unit] for p in sel]
                y = [p["test_mean"] for p in sel]
                yerr = [[p["test_mean"] - p["test_min"] for p in sel],
                        [p["test_max"] - p["test_mean"] for p in sel]]
                ax.errorbar(x, y, yerr=yerr, color=COLORS[regime], marker=MARKERS[regime],
                            lw=1.2, ls=LINESTYLES[arch] if len(sel) > 1 else "none",
                            mfc="white" if arch == "fno" else COLORS[regime],
                            elinewidth=0.8, zorder=3)
        ax.set_ylabel("Test error (relative $L^2$)")
        style(ax, unit)
        fig.legend(handles=handles, loc="outside upper center", ncol=4)
        # Freeze the layout, then put the budget (data, hybrid) or the number
        # of fields (physics) next to every point; data only first.
        fig.canvas.draw()
        fig.set_layout_engine("none")
        items = [(p[unit], p["test_mean"], str(p["n_train"]),
                  MUTED if p["regime"] == "data" else COLORS[p["regime"]],
                  (p["arch"], p["regime"]))
                 for regime in ("data", "physics", "hybrid", "hybrid_matched")
                 for p in sorted(points, key=lambda q: (q["arch"], q["n_train"]))
                 if p["regime"] == regime]
        figstyle.place_labels(fig, ax, items)
        figstyle.save(fig, out_dir, name)

    if followup:
        (out_dir / "cost_accuracy_followup.json").write_text(json.dumps({
            "cost_model": cost_model, "step_seconds_real_runs": step_seconds,
            "final_points": points, "plotting_commit": git_hash()}, indent=2))
        print(f"Wrote {out_dir / 'cost_accuracy_followup.pdf'}, "
              "cost_accuracy_flops_followup.pdf, .png and .json")
        return

    # Any time during training: best validation error reachable for a given cost.
    fig, axes = plt.subplots(1, 2, figsize=(figstyle.FULL, 2.9))
    curves = {(a, r): ([], []) for a in ARCHS for r in REGIMES}
    convergence = []
    for run_dir, cfg, regime in valid_runs():
        history = json.loads((run_dir / "history.json").read_text())
        steps = np.array(history["step"]) + 1
        best_so_far = np.minimum.accumulate(np.array(history["val_error"]))
        key = (arch_of(cfg), regime)
        for unit_idx, unit in enumerate(("seconds", "flops")):
            curves[key][unit_idx].append((run_cost(cfg, steps, cost_model, unit),
                                          best_so_far))
    for col, unit in enumerate(("seconds", "flops")):
        ax = axes[col]
        for (arch, regime), both in curves.items():
            runs = both[col]
            if not runs:
                continue
            for c, e in runs:
                ax.plot(c, e, color=COLORS[regime], lw=0.4, alpha=0.12,
                        ls=LINESTYLES[arch], zorder=1)
            env_c, env_e = lower_envelope(np.concatenate([c for c, _ in runs]),
                                          np.concatenate([e for _, e in runs]))
            ax.step(env_c, env_e, where="post", color=COLORS[regime], lw=1.5,
                    ls=LINESTYLES[arch], zorder=3)
        ax.set_ylabel("Best validation error so far" if col == 0 else "")
        figstyle.panel_label(ax, f"({'ab'[col]})")
        style(ax, unit)
    fig.legend(handles=handles[:6], loc="outside upper center", ncol=3)
    figstyle.save(fig, out_dir, "cost_anytime")

    # Final runs: improvement in the last quarter.
    for p in points:
        for name in p["runs"]:
            history = json.loads((RESULTS / name / "history.json").read_text())
            cfg = load_cfg(RESULTS / name)
            convergence.append({"run": name, "arch": p["arch"], "regime": p["regime"],
                                "n_train": p["n_train"],
                                "last_quarter_gain": last_quarter_gain(history, cfg["n_steps"])})

    # Cost breakdown in seconds for all final settings, with the same cost as
    # in cost_accuracy: training until within 5 % of the own best, plus FEM.
    rows = sorted(points, key=lambda p: (p["n_train"], ARCHS.index(p["arch"]),
                                         ("data", "hybrid", "physics").index(p["regime"])))
    fig2, ax = plt.subplots(figsize=(figstyle.FULL, 0.9 + 0.15 * len(rows)))
    labels = [f"{ARCH_LABELS[p['arch']]}, {LABELS[p['regime']].split(' (')[0]}, "
              + (f"n = {p['n_train']}" if p["regime"] != "physics"
                 else f"{p['n_train']} fields")
              for p in rows]
    fem_s = np.array([p["fem_seconds"] for p in rows])
    train_s = np.array([p["seconds"] for p in rows]) - fem_s
    y = np.arange(len(rows))[::-1]
    for yi, t, p in zip(y, train_s, rows):  # FNO bars hatched
        ax.barh(yi, t, color=COLORS[p["regime"]], height=0.7,
                hatch="////" if p["arch"] == "fno" else None, edgecolor="white", lw=0)
    ax.barh(y, fem_s, left=train_s, color=figstyle.FEM, height=0.7, label="FEM data")
    for yi, f, t in zip(y, fem_s, train_s):
        share = 100 * f / (f + t)
        text = ("no FEM data" if f == 0 else
                "FEM $<$ 0.1 %" if share < 0.05 else f"FEM {share:.1f} %")
        ax.text(f + t, yi, f"  {text}", va="center", fontsize=figstyle.TINY, color=MUTED)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=figstyle.TINY)
    ax.set_xlabel("Cost [s] (training until within 5 % of own best + FEM data)")
    ax.grid(True, axis="x")
    ax.legend(handles=[Line2D([], [], color=figstyle.FEM, lw=5, label="FEM data generation"),
                       Line2D([], [], color=MUTED, lw=5,
                              label="training (color = regime, hatched = FNO)")],
              loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    ax.set_xlim(0, 1.2 * max(fem_s + train_s))
    figstyle.save(fig2, out_dir, "cost_breakdown")

    print(f"{'arch':<14}{'regime':<8} {'n_train':>7} {'test mean':>10} {'min-max':>16} "
          f"{'seconds':>9} {'GFLOP':>10} {'FEM share':>9}  seeds")
    print("(seconds and GFLOP until within 5 % of the best val error; "
          "FEM share of these seconds)")
    for p in sorted(points, key=lambda p: (p["arch"], p["regime"], p["n_train"])):
        print(f"{p['arch']:<14}{p['regime']:<8} {p['n_train']:>7} {p['test_mean']:>10.4f} "
              f"{p['test_min']:.4f}-{p['test_max']:.4f} {p['seconds']:>9.0f} "
              f"{p['flops'] / 1e9:>10.0f} {100 * p['fem_seconds'] / p['seconds']:>8.1f}%"
              f"  {len(p['runs'])}")
    print("\nImprovement of the best validation error in the last quarter (75k-100k):")
    for arch in ARCHS:
        for regime in REGIMES:
            gains = [c["last_quarter_gain"] for c in convergence
                     if c["arch"] == arch and c["regime"] == regime]
            if gains:
                print(f"  {arch:<14}{regime:<8} mean {100 * np.mean(gains):4.1f} %, "
                      f"max {100 * np.max(gains):4.1f} % ({len(gains)} runs)")

    (out_dir / "cost_accuracy.json").write_text(json.dumps({
        "cost_model": cost_model,
        "step_seconds_real_runs": step_seconds,
        "final_points": points,
        "last_quarter_gain": convergence,
        "plotting_commit": git_hash(),
    }, indent=2))
    print(f"\nWrote {out_dir / 'cost_accuracy.pdf'}, cost_accuracy_flops.pdf, "
          "cost_anytime.pdf, cost_breakdown.pdf, .png and .json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=RESULTS / "figures")
    parser.add_argument("--cost-model", type=Path, default=COST_MODEL)
    parser.add_argument("--followup", action="store_true",
                        help="front with the follow-up runs (*_e200), see docstring")
    args = parser.parse_args()
    main(args.out, args.cost_model, args.followup)
