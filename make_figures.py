"""Make the report figures from results/*.csv (run after run_experiments.py)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

BLUE, ORANGE = "#1f3a5f", "#c2185b"  # navy + raspberry pink
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight",
})

A = pd.read_csv(os.path.join(RES, "A_seeds.csv"))
B = pd.read_csv(os.path.join(RES, "B_samples.csv"))
C = pd.read_csv(os.path.join(RES, "C_width.csv"))

# Optional: draw Figures 1-3 from a saved summary (e.g. another machine's run) so the
# charts match the numbers reported in the paper:  SUMMARY=results/summary_mac.json
SUMMARY = os.environ.get("SUMMARY")
if SUMMARY:
    import json
    S = json.load(open(os.path.join(HERE, SUMMARY)))
    A = pd.DataFrame([dict(model=m, jaccard=S["A_seeds"][m]["jaccard"],
                           n_distinct_top1=2 if i < round(20 * S["A_share_chips_top1_changes"][m]) else 1)
                      for m in S["A_seeds"] for i in range(20)])
    B = pd.DataFrame([dict(n_samples=int(k), **v) for k, v in S["B_samples"].items()])
    C = pd.DataFrame([dict(width_mult=float(k), **v) for k, v in S["C_width"].items()])
    print("Figures 1-3 drawn from", SUMMARY)
runs = pd.read_csv(os.path.join(RES, "all_runs.csv"))
NICE = {"random_forest": "Random forest", "logistic_regression": "Logistic regression"}


# 1. Experiment A: only the random seed changes
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
models = ["random_forest", "logistic_regression"]
colors = [BLUE, ORANGE]
vals_j = [A[A.model == m].jaccard.mean() for m in models]
vals_c = [(A[A.model == m].n_distinct_top1 > 1).mean() * 100 for m in models]
for ax, vals, title, fmt, lim in [
        (axes[0], vals_j, "Top-5 sensor overlap between runs\n(1.0 = identical answer)", "{:.2f}", 1),
        (axes[1], vals_c, "Chips whose #1 sensor changed\nacross 10 seeds (%)", "{:.0f}%", 100)]:
    bars = ax.bar([NICE[m] for m in models], vals, color=colors, width=0.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + lim * 0.02, fmt.format(v),
                ha="center", va="bottom", color=INK)
    ax.set_ylim(0, lim * 1.12)
    ax.set_title(title, fontsize=11, loc="left")
    ax.grid(axis="x", visible=False)
fig.suptitle("A. Same chip, same settings, only the random seed changes", x=0.01,
             ha="left", fontweight="bold")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig1_seed_instability.png"))


# 2/3. Experiments B and C: sweep one setting (random forest)
def sweep(df, col, xlabel, title, fname, logx=False):
    g = df.groupby(col)[["jaccard", "top1_agree", "r2"]].mean()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axes[0]
    ax.plot(g.index, g.jaccard, "-o", color=BLUE, lw=2, ms=7)
    ax.plot(g.index, g.top1_agree, "-s", color=ORANGE, lw=2, ms=7)
    ax.text(g.index[-1], g.jaccard.iloc[-1], "  top-5 overlap", color=INK, va="center")
    ax.text(g.index[-1], g.top1_agree.iloc[-1], "  #1 sensor agreement", color=INK, va="center")
    ax.set_ylim(0, 1.05)
    ax.set_title("Agreement across 5 seeds (1.0 = always same)", fontsize=11, loc="left")
    axes[1].plot(g.index, g.r2, "-o", color=BLUE, lw=2, ms=7)
    axes[1].set_ylim(0, max(0.3, g.r2.max() * 1.2))
    axes[1].set_title("How well LIME's simple model fits (R²)", fontsize=11, loc="left")
    for ax in axes:
        ax.set_xlabel(xlabel)
        if logx:
            ax.set_xscale("log")
        ax.set_xticks(list(g.index))
        ax.set_xticklabels([str(x) for x in g.index])
        ax.minorticks_off()
    axes[0].set_xlim(right=g.index[-1] * (3 if logx else 1.9))
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname))


sweep(B, "n_samples", "Number of perturbed samples LIME draws",
      "B. Does asking LIME to try harder (more samples) help?", "fig2_num_samples.png", logx=True)
sweep(C, "width_mult", "Kernel width (× LIME default)",
      "C. Does the 'neighbourhood size' setting matter?", "fig3_kernel_width.png", logx=True)


# 4. One example chip: which sensors show up in the top 5, run by run
rf = runs[(runs.exp == "A") & (runs.model == "random_forest")].copy()
rf["top"] = rf.top.str.split(";")
A_csv = pd.read_csv(os.path.join(RES, "A_seeds.csv"))
chip_scores = A_csv[A_csv.model == "random_forest"].sort_values("jaccard")
chip = int(chip_scores.iloc[len(chip_scores) // 2].chip)  # a typical (median) chip
sub = rf[rf.chip == chip].sort_values("seed")
sensors = pd.Series([s for t in sub.top for s in t]).value_counts().index.tolist()
grid = np.zeros((len(sensors), len(sub)))
for j, t in enumerate(sub.top):
    for rank, s in enumerate(t):
        grid[sensors.index(s), j] = 5 - rank  # 5 = ranked #1
fig, ax = plt.subplots(figsize=(8, 0.32 * len(sensors) + 1.5))
cmap = matplotlib.colors.ListedColormap(["#ffffff", "#fce4ec", "#f8bbd0", "#f06292", "#c2185b", "#880e4f"])
ax.imshow(grid, cmap=cmap, vmin=0, vmax=5, aspect="auto")
for i in range(len(sensors)):
    for j in range(len(sub)):
        if grid[i, j]:
            ax.text(j, i, f"#{int(6 - grid[i, j])}", ha="center", va="center", fontsize=8,
                    color="white" if grid[i, j] >= 4 else INK)
ax.set_yticks(range(len(sensors)))
ax.set_yticklabels([s.replace("sensor_", "Sensor ") for s in sensors], fontsize=9)
ax.set_xticks(range(len(sub)))
ax.set_xticklabels([f"Run {s + 1}" for s in sub.seed], fontsize=9, rotation=0)
ax.grid(False)
ax.set_xticks(np.arange(-0.5, len(sub)), minor=True)
ax.set_yticks(np.arange(-0.5, len(sensors)), minor=True)
ax.grid(which="minor", color="white", linewidth=2)
ax.tick_params(which="minor", length=0)
ax.set_title(f"Same chip, different story: the top-5 'blamed' sensors for test chip {chip}\n"
             f"across 10 identical LIME runs (only the random seed differs). "
             f"{len(sensors)} different sensors appear.", fontsize=10, loc="left")
fig.savefig(os.path.join(FIG, "fig4_example_chip.png"))
print("figures written to", FIG)
