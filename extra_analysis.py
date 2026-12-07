"""
Extra analyses on the experiment-A LIME runs (no new LIME runs, takes seconds).

  1. Combining runs: merge m LIME runs into one answer (the 5 sensors picked most
     often) and check how stable that merged answer is, using disjoint groups of seeds.
  2. Per-chip spread of stability, and FAIL vs PASS chips.

Writes results/extra_summary.json and figures/fig5_aggregation.png.
"""
import itertools
import json
import os

import numpy as np
import pandas as pd

from common import (INK, MODEL_COLORS, NICE_NAMES, RESULTS, aggregate, jaccard,
                    load_lime_runs, pyplot, savefig, test_labels)

RUNS_COMBINED = [1, 2, 3, 5]


def aggregation_stability(runs):
    """Mean overlap between merged answers built from disjoint groups of m seeds.

    m = 1 is the plain single-run overlap. With 10 seeds, m = 5 gives two groups.
    """
    out = {}
    for model, g in runs.groupby("model"):
        out[model] = {}
        for m in RUNS_COMBINED:
            vals = []
            for _, gc in g.groupby("chip"):
                tops = list(gc.sort_values("seed").top)
                merged = [aggregate(tops[i:i + m]) for i in range(0, len(tops) - m + 1, m)]
                vals.append(np.mean([jaccard(a, b) for a, b in itertools.combinations(merged, 2)]))
            out[model][m] = float(np.mean(vals))
    return out


def per_chip_spread():
    A = pd.read_csv(os.path.join(RESULTS, "A_seeds.csv"))
    A["label"] = np.where(test_labels()[A.chip.values] == 1, "FAIL", "PASS")
    out = {}
    for model, g in A.groupby("model"):
        fail, ok = g[g.label == "FAIL"], g[g.label == "PASS"]
        out[model] = dict(
            J_mean=float(g.jaccard.mean()), J_std=float(g.jaccard.std()),
            J_min=float(g.jaccard.min()), J_max=float(g.jaccard.max()),
            J_fail=float(fail.jaccard.mean()), J_pass=float(ok.jaccard.mean()),
            A_fail=float(fail.top1_agree.mean()), A_pass=float(ok.top1_agree.mean()),
        )
    return out


def fig_aggregation(agg):
    plt = pyplot("compact")
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for model in ["random_forest", "logistic_regression"]:
        ms = sorted(agg[model])
        vals = [agg[model][m] for m in ms]
        ax.plot(ms, vals, "-o", color=MODEL_COLORS[model], lw=2, ms=7)
        dy = 0.03 if model == "random_forest" else -0.03      # keep the labels apart
        ax.text(ms[-1] + 0.15, vals[-1] + dy, NICE_NAMES[model], color=INK, va="center", fontsize=9)
    ax.set_xticks(RUNS_COMBINED)
    ax.set_xlim(0.7, 7.6)
    ax.set_ylim(0, 1)
    ax.set_xlabel("LIME runs combined (m)")
    ax.set_ylabel("Top-5 overlap between\nindependent answers")
    fig.tight_layout()
    savefig(fig, "fig5_aggregation.png", dpi=200, bbox_inches="tight")


def main():
    agg = aggregation_stability(load_lime_runs("A"))
    out = dict(aggregation_jaccard=agg, per_chip=per_chip_spread())
    with open(os.path.join(RESULTS, "extra_summary.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    fig_aggregation(agg)


if __name__ == "__main__":
    main()
