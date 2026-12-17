"""Follow-up after the seminar project: can the PINO hybrid with the physics
term only on the labeled fields (n_kappa = n_train) reach the Pareto front?

Test error over total cost for FNO/PINO: data only, physics only and the
hybrid with matched fields, all re-run with validation every 200 steps for
n <= 128 (n = 512 and 2048 from the main study). Each hybrid point is linked
to physics only on the same n fields, which is cheaper and at least as
accurate at every budget.

Reads results/figures/followup_matched_front.json and
results/figures/cost_accuracy.json. Run from the repository root:
    python src/plot_followup_matched.py
"""
import json
import matplotlib.pyplot as plt

import figstyle as fs

fs.apply()
new = json.load(open("results/figures/followup_matched_front.json"))
old = json.load(open("results/figures/cost_accuracy.json"))

points = {"data": {}, "physics": {}, "matched": {}}
for p in new["new_points"]:
    key = "matched" if p["regime"] == "hybrid-matched" else p["regime"]
    points[key][p["n"]] = (p["seconds"], p["test_mean"])
for p in old["final_points"]:
    if p["arch"] == "fno" and p["regime"] in ("data", "physics") and p["n_train"] >= 512:
        points[p["regime"]][p["n_train"]] = (p["seconds"], p["test_mean"])
hyb_all = next(p for p in old["final_points"]
               if p["arch"] == "fno" and p["regime"] == "hybrid" and p["n_train"] == 2048)

style = {
    "data": dict(color=fs.REGIME_COLORS["data"], marker="o", label="data only"),
    "physics": dict(color=fs.REGIME_COLORS["physics"], marker="D",
                    label="physics only ($n$ fields)"),
    "matched": dict(color=fs.VARIANT_COLORS["matched"], marker="s",
                    label="hybrid, physics on the $n$ labeled fields"),
}

fig, ax = plt.subplots(figsize=(fs.FULL, 0.62 * fs.FULL))

# Pareto front over all FNO/PINO points shown
allp = [v for d in points.values() for v in d.values()] + [(hyb_all["seconds"], hyb_all["test_mean"])]
front, best = [], float("inf")
for c, e in sorted(allp):
    if e < best:
        front.append((c, e))
        best = e
fx, fy = zip(*front)
ax.step(fx, fy, where="post", color=fs.FRONT, lw=4, alpha=0.45, zorder=1,
        solid_capstyle="round", label="Pareto front")

# hybrid -> physics only with the same n: the hybrid is dominated
for n, (c, e) in points["matched"].items():
    pc, pe = points["physics"][n]
    ax.annotate("", xy=(pc, pe), xytext=(c, e), zorder=2,
                arrowprops=dict(arrowstyle="-|>", color=fs.VARIANT_COLORS["matched"],
                                lw=1.2, mutation_scale=9, shrinkA=5, shrinkB=5))

for key, d in points.items():
    ns = sorted(d)
    xs = [d[n][0] for n in ns]
    ys = [d[n][1] for n in ns]
    s = style[key]
    ax.scatter(xs, ys, color=s["color"], marker=s["marker"], s=28, zorder=4,
               label=s["label"], edgecolor="white", linewidth=0.5)
    for n, x, y in zip(ns, xs, ys):
        # data: below, physics: left, hybrid: right (avoids overlapping labels)
        dx, dy, ha, va = {"data": (0, -7, "center", "top"),
                          "physics": (-6, 0, "right", "center"),
                          "matched": (6, 0, "left", "center")}[key]
        if n == 2048:  # data and physics with 2048 fields lie close together
            dx, dy, ha, va = {"data": (-6, 0, "right", "center"),
                              "physics": (0, -7, "center", "top")}[key]
        ax.annotate(str(n), (x, y), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va=va, fontsize=fs.TINY, color=s["color"])

ax.scatter(hyb_all["seconds"], hyb_all["test_mean"], color=fs.REGIME_COLORS["hybrid"],
           marker="s", s=28, zorder=4, edgecolor="white", linewidth=0.5,
           label="hybrid, physics on all 2048 fields")
ax.annotate("2048", (hyb_all["seconds"], hyb_all["test_mean"]), xytext=(5, -1),
            textcoords="offset points", va="center", fontsize=fs.TINY,
            color=fs.REGIME_COLORS["hybrid"])

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Total cost [s] (FEM solutions + training until within 5 % of best)")
ax.set_ylabel(r"Test error (relative $L^2$)")
ax.grid(True, which="major")
ax.set_title("PINO: physics on the labeled fields only never reaches the Pareto front;\n"
             "physics only on the same fields is cheaper and at least as accurate (arrows)",
             loc="left", fontsize=fs.FONT_SIZE, color=fs.INK)
ax.legend(loc="lower left", fontsize=fs.SMALL, frameon=False)
ax.text(0.99, 0.98, "mean over 3 seeds; $n \\leq 128$: validation every 200 steps,\n"
        "$n \\geq 512$: main study (every 2000 steps); labels give $n$",
        transform=ax.transAxes, ha="right", va="top", fontsize=fs.TINY, color=fs.MUTED)
fig.tight_layout()
fs.save(fig, "results/figures", "followup_matched_front")
