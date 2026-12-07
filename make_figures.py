"""
Figures 1-4 from the results of run_experiments.py (takes seconds).

  python make_figures.py                                    # use results/*.csv
  python make_figures.py --summary results/summary_mac.json # Figures 1-3 from a saved summary

The --summary option draws Figures 1-3 from another machine's summary.json (the paper
uses the Mac run). Figure 4 always comes from results/all_runs.csv.
Error bars / bands are 95% bootstrap intervals over chips (none when drawn from a summary,
which only holds averages).
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from common import (GREY, HERE, INK, MODEL_COLORS, MODEL_NAMES, NAVY, NICE_NAMES, PINK,
                    PINK_SHADES, RESULTS, TOP_K, bootstrap_ci, load_lime_runs, pyplot, savefig)

plt = pyplot("wide")


# ------------------------------------------------------------------ inputs
def load_tables(summary_path=None):
    """Per-chip tables for experiments A, B and C (from CSVs, or rebuilt from a summary)."""
    if not summary_path:
        return [pd.read_csv(os.path.join(RESULTS, f)) for f in
                ("A_seeds.csv", "B_samples.csv", "C_width.csv")]
    with open(os.path.join(HERE, summary_path)) as f:
        S = json.load(f)
    n = S.get("chips_explained", 20)
    # Figure 1 only needs the mean overlap and the share of chips whose #1 changed
    A = pd.DataFrame([dict(model=m, jaccard=S["A_seeds"][m]["jaccard"],
                           n_distinct_top1=2 if i < round(n * S["A_share_chips_top1_changes"][m]) else 1)
                      for m in S["A_seeds"] for i in range(n)])
    def averages(d):   # drop the *_ci95 entries newer summaries carry
        return {k: v for k, v in d.items() if not k.endswith("_ci95")}
    B = pd.DataFrame([dict(n_samples=int(k), **averages(v)) for k, v in S["B_samples"].items()])
    C = pd.DataFrame([dict(width_mult=float(k), **averages(v)) for k, v in S["C_width"].items()])
    print("Figures 1-3 drawn from", summary_path)
    return A, B, C


# ------------------------------------------------------------------ Figure 1
def fig_seed_instability(A):
    """Experiment A: only the random seed changes."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    per_model = [A[A.model == m] for m in MODEL_NAMES]
    J = [g.jaccard.values for g in per_model]
    changed = [(g.n_distinct_top1.values > 1) * 100.0 for g in per_model]
    for ax, samples, title, fmt, lim in [
            (axes[0], J, "Top-5 sensor overlap between runs\n(1.0 = identical answer)", "{:.2f}", 1),
            (axes[1], changed, "Chips whose #1 sensor changed\nacross 10 seeds (%)", "{:.0f}%", 100)]:
        vals = [x.mean() for x in samples]
        cis = [bootstrap_ci(x) for x in samples]
        err = np.array([[v - lo, hi - v] for v, (lo, hi) in zip(vals, cis)]).T
        bars = ax.bar([NICE_NAMES[m] for m in MODEL_NAMES], vals,
                      color=[MODEL_COLORS[m] for m in MODEL_NAMES], width=0.5,
                      yerr=err, error_kw=dict(ecolor=GREY, lw=1.2, capsize=4))
        for b, v, (_, hi) in zip(bars, vals, cis):
            ax.text(b.get_x() + b.get_width() / 2, hi + lim * 0.02, fmt.format(v),
                    ha="center", va="bottom", color=INK)
        ax.set_ylim(0, lim * 1.12)
        ax.set_title(title, fontsize=11, loc="left")
        ax.grid(axis="x", visible=False)
    fig.suptitle("A. Same chip, same settings, only the random seed changes", x=0.01,
                 ha="left", fontweight="bold")
    fig.tight_layout()
    savefig(fig, "fig1_seed_instability.png")


# ------------------------------------------------------------------ Figures 2 and 3
def fig_sweep(df, col, xlabel, title, fname):
    """Experiments B and C: sweep one LIME setting (random forest, log x-axis)."""
    g = df.groupby(col)[["jaccard", "top1_agree", "r2"]].mean()
    ci = {c: np.array([bootstrap_ci(df[df[col] == x][c]) for x in g.index])
          for c in ["jaccard", "top1_agree", "r2"]}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axes[0]
    ax.plot(g.index, g.jaccard, "-o", color=NAVY, lw=2, ms=7)
    ax.plot(g.index, g.top1_agree, "-s", color=PINK, lw=2, ms=7)
    for c, color in [("jaccard", NAVY), ("top1_agree", PINK)]:
        ax.fill_between(g.index, ci[c][:, 0], ci[c][:, 1], color=color, alpha=0.15, lw=0)
    ax.text(g.index[-1], g.jaccard.iloc[-1], "  top-5 overlap", color=INK, va="center")
    ax.text(g.index[-1], g.top1_agree.iloc[-1], "  #1 sensor agreement", color=INK, va="center")
    ax.set_ylim(0, 1.05)
    ax.set_title("Agreement across 5 seeds (1.0 = always same)", fontsize=11, loc="left")
    axes[1].plot(g.index, g.r2, "-o", color=NAVY, lw=2, ms=7)
    axes[1].fill_between(g.index, ci["r2"][:, 0], ci["r2"][:, 1], color=NAVY, alpha=0.15, lw=0)
    axes[1].set_ylim(0, max(0.3, ci["r2"].max() * 1.2))
    # LIME scores its surrogate on the same samples it was fit on
    axes[1].set_title("How well LIME's simple model fits (in-sample R²)", fontsize=11, loc="left")
    for ax in axes:
        ax.set_xlabel(xlabel)
        ax.set_xscale("log")
        ax.set_xticks(list(g.index))
        ax.set_xticklabels([str(x) for x in g.index])
        ax.minorticks_off()
    axes[0].set_xlim(right=g.index[-1] * 3)   # room for the line labels
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    savefig(fig, fname)


# ------------------------------------------------------------------ Figure 4
def fig_example_chip():
    """One typical chip: which sensors land in the top 5, run by run."""
    from matplotlib.colors import ListedColormap
    rf = load_lime_runs("A").query("model == 'random_forest'")
    scores = pd.read_csv(os.path.join(RESULTS, "A_seeds.csv"))
    scores = scores[scores.model == "random_forest"].sort_values("jaccard")
    chip = int(scores.iloc[len(scores) // 2].chip)          # the median-stability chip
    sub = rf[rf.chip == chip].sort_values("seed")
    sensors = pd.Series([s for t in sub.top for s in t]).value_counts().index.tolist()
    grid = np.zeros((len(sensors), len(sub)))                # TOP_K = ranked #1, 0 = absent
    for j, top in enumerate(sub.top):
        for rank, s in enumerate(top):
            grid[sensors.index(s), j] = TOP_K - rank

    fig, ax = plt.subplots(figsize=(8, 0.32 * len(sensors) + 1.5))
    ax.imshow(grid, cmap=ListedColormap(PINK_SHADES), vmin=0, vmax=TOP_K, aspect="auto")
    for i in range(len(sensors)):
        for j in range(len(sub)):
            if grid[i, j]:
                ax.text(j, i, f"#{int(TOP_K + 1 - grid[i, j])}", ha="center", va="center",
                        fontsize=8, color="white" if grid[i, j] >= 4 else INK)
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
    savefig(fig, "fig4_example_chip.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--summary", default=os.environ.get("SUMMARY"),
                        help="draw Figures 1-3 from this summary JSON instead of results/*.csv")
    args = parser.parse_args()

    A, B, C = load_tables(args.summary)
    fig_seed_instability(A)
    fig_sweep(B, "n_samples", "Number of perturbed samples LIME draws",
              "B. Does asking LIME to try harder (more samples) help?", "fig2_num_samples.png")
    fig_sweep(C, "width_mult", "Kernel width (× LIME default)",
              "C. Does the 'neighbourhood size' setting matter?", "fig3_kernel_width.png")
    fig_example_chip()


if __name__ == "__main__":
    main()
