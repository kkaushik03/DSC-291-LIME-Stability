"""
Extra analyses on the experiment-A LIME runs (no new LIME runs, takes seconds).

  1. Combining runs: merge m LIME runs into one answer (the 5 sensors picked most
     often) and check how stable that merged answer is, using disjoint groups of seeds.
     Fair baseline (same compute): a single LIME run with m x 5000 samples
     (experiment E in run_experiments.py).
  2. Per-chip spread of stability, and FAIL vs PASS chips ("FAIL" = true label).

Writes results/extra_summary.json and figures/fig5_aggregation.png.
"""
import itertools
import json
import os

import numpy as np
import pandas as pd

from common import (GREY, MODEL_COLORS, NICE_NAMES, RESULTS, aggregate, bootstrap_ci,
                    jaccard, load_lime_runs, pyplot, savefig, test_labels)

RUNS_COMBINED = [1, 2, 3, 5]
DEFAULT_SAMPLES = 5000
N_SEEDS_A = 10


def aggregation_stability(runs):
    """Mean overlap between merged answers built from disjoint groups of m seeds.

    m = 1 is the plain single-run overlap. With 10 seeds the number of pairs per chip
    shrinks fast (m = 1: 45, 2: 10, 3: 3, 5: 1), so larger m is noisier per chip.
    """
    out = {}
    for model, g in runs.groupby("model"):
        out[model] = {}
        for m in RUNS_COMBINED:
            vals = []
            for _, gc in g.groupby("chip"):
                tops = list(gc.sort_values("seed").top)
                # disjoint seed groups, so two merged answers never share a LIME run
                # (sharing runs would make them agree for free)
                merged = [aggregate(tops[i:i + m]) for i in range(0, len(tops) - m + 1, m)]
                vals.append(np.mean([jaccard(a, b) for a, b in itertools.combinations(merged, 2)]))
            n_groups = N_SEEDS_A // m
            out[model][m] = dict(J=float(np.mean(vals)), J_ci95=bootstrap_ci(vals),
                                 pairs_per_chip=n_groups * (n_groups - 1) // 2)
    return out


def equal_compute_baseline():
    """Overlap of single LIME runs that use m x 5000 samples (same cost as m runs)."""
    A = pd.read_csv(os.path.join(RESULTS, "A_seeds.csv"))
    E = pd.read_csv(os.path.join(RESULTS, "E_equal_compute.csv"))
    out = {}
    for model in A.model.unique():
        out[model] = {1: dict(J=float(A[A.model == model].jaccard.mean()),
                              J_ci95=bootstrap_ci(A[A.model == model].jaccard))}
        for n, g in E[E.model == model].groupby("n_samples"):
            out[model][int(n) // DEFAULT_SAMPLES] = dict(J=float(g.jaccard.mean()),
                                                        J_ci95=bootstrap_ci(g.jaccard))
    return out


def per_chip_spread():
    """How much stability varies between chips, and FAIL vs PASS chips (true labels)."""
    A = pd.read_csv(os.path.join(RESULTS, "A_seeds.csv"))
    A["label"] = np.where(test_labels()[A.chip.values] == 1, "FAIL", "PASS")
    out = {}
    for model, g in A.groupby("model"):
        fail, ok = g[g.label == "FAIL"], g[g.label == "PASS"]
        out[model] = dict(
            J_mean=float(g.jaccard.mean()), J_ci95=bootstrap_ci(g.jaccard),
            J_std=float(g.jaccard.std()),
            J_min=float(g.jaccard.min()), J_max=float(g.jaccard.max()),
            J_fail=float(fail.jaccard.mean()), J_pass=float(ok.jaccard.mean()),
            A_fail=float(fail.top1_agree.mean()), A_pass=float(ok.top1_agree.mean()),
        )
    return out


def fig_aggregation(agg, baseline):
    """Solid: m runs combined. Dashed: one run with m x 5000 samples. Bars: 95% intervals."""
    plt = pyplot("compact")
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for model in ["random_forest", "logistic_regression"]:
        color = MODEL_COLORS[model]
        for d, style, off in [(agg[model], "-o", -0.06), (baseline[model], "--s", 0.06)]:
            ms = sorted(d)
            vals = np.array([d[m]["J"] for m in ms])
            err = np.array([[d[m]["J"] - d[m]["J_ci95"][0], d[m]["J_ci95"][1] - d[m]["J"]]
                            for m in ms]).T
            ax.errorbar(np.array(ms) + off, vals, yerr=err, fmt=style, color=color, lw=2 if
                        style == "-o" else 1.3, ms=6, ecolor=color, elinewidth=0.8, capsize=2,
                        alpha=1 if style == "-o" else 0.8)
        last = agg[model][max(agg[model])]["J"]
        dy = 0.04 if model == "random_forest" else -0.04      # keep the labels apart
        ax.text(5.35, last + dy, NICE_NAMES[model], color=color, va="center", fontsize=9)
    ax.plot([], [], "-o", color=GREY, label="m runs combined")
    ax.plot([], [], "--s", color=GREY, label="one run, m × 5000 samples")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_xticks(RUNS_COMBINED)
    ax.set_xlim(0.7, 7.9)
    ax.set_ylim(0, 1)
    ax.set_xlabel("LIME runs combined (m)  /  compute in units of one run")
    ax.set_ylabel("Top-5 overlap between\nindependent answers")
    fig.tight_layout()
    savefig(fig, "fig5_aggregation.png", dpi=200, bbox_inches="tight")


def main():
    agg = aggregation_stability(load_lime_runs("A"))
    baseline = equal_compute_baseline()
    out = dict(aggregation_jaccard=agg, equal_compute_single_run_jaccard=baseline,
               per_chip=per_chip_spread())
    with open(os.path.join(RESULTS, "extra_summary.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    fig_aggregation(agg, baseline)


if __name__ == "__main__":
    main()
