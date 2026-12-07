"""
Extra analyses on results/all_runs.csv (no new LIME runs needed, takes seconds):
  1. Aggregation fix: combine m LIME runs (keep the K sensors selected most often)
     and measure how stable the *aggregated* answer is, using disjoint groups of seeds.
  2. Per-chip spread of stability, and FAIL vs PASS chips.
"""
import itertools
import json
import os
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
K = 5

runs = pd.read_csv(os.path.join(RES, "all_runs.csv"))
runs = runs[runs.exp == "A"].copy()
runs["top"] = runs.top.str.split(";")


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)


def aggregate(tops):
    """Top-K sensors by selection frequency; ties broken by mean rank."""
    freq, ranks = Counter(), {}
    for t in tops:
        for r, s in enumerate(t):
            freq[s] += 1
            ranks.setdefault(s, []).append(r)
    order = sorted(freq, key=lambda s: (-freq[s], np.mean(ranks[s])))
    return order[:K]


# 1. aggregation: split the 10 seeds into disjoint groups of size m, aggregate each
#    group, and compare groups (m=1 is the plain single-run Jaccard)
agg = {}
for model, g in runs.groupby("model"):
    agg[model] = {}
    for m in [1, 2, 3, 5]:
        vals = []
        for chip, gc in g.groupby("chip"):
            tops = list(gc.sort_values("seed").top)
            groups = [tops[i:i + m] for i in range(0, len(tops) - m + 1, m)]
            aggs = [aggregate(gr) for gr in groups]
            vals.append(np.mean([jaccard(a, b) for a, b in itertools.combinations(aggs, 2)]))
        agg[model][m] = float(np.mean(vals))

# 2. per-chip spread, FAIL vs PASS
A = pd.read_csv(os.path.join(RES, "A_seeds.csv"))
X = pd.read_csv(os.path.join(HERE, "data", "secom.data"), sep=r"\s+", header=None)
y = pd.read_csv(os.path.join(HERE, "data", "secom_labels.data"), sep=" ", header=None, usecols=[0])[0]
y = (y == 1).astype(int).values
_, _, _, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
A["label"] = np.where(y_te[A.chip.values] == 1, "FAIL", "PASS")
spread = {}
for model, g in A.groupby("model"):
    spread[model] = dict(
        J_mean=float(g.jaccard.mean()), J_std=float(g.jaccard.std()),
        J_min=float(g.jaccard.min()), J_max=float(g.jaccard.max()),
        J_fail=float(g[g.label == "FAIL"].jaccard.mean()),
        J_pass=float(g[g.label == "PASS"].jaccard.mean()),
        A_fail=float(g[g.label == "FAIL"].top1_agree.mean()),
        A_pass=float(g[g.label == "PASS"].top1_agree.mean()),
    )

out = dict(aggregation_jaccard=agg, per_chip=spread)
with open(os.path.join(RES, "extra_summary.json"), "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))

# figure: aggregated stability vs number of runs combined
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True,
                     "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666"})
fig, ax = plt.subplots(figsize=(4.2, 3.0))
for model, color, name in [("random_forest", "#1f3a5f", "Random forest"),
                           ("logistic_regression", "#c2185b", "Logistic regression")]:
    ms = sorted(agg[model]); vals = [agg[model][m] for m in ms]
    ax.plot(ms, vals, "-o", color=color, lw=2, ms=7)
    dy = 0.03 if model == "random_forest" else -0.03
    ax.text(ms[-1] + 0.15, vals[-1] + dy, name, color="#191919", va="center", fontsize=9)
ax.set_xticks([1, 2, 3, 5]); ax.set_xlim(0.7, 7.6); ax.set_ylim(0, 1)
ax.set_xlabel("LIME runs combined (m)")
ax.set_ylabel("Top-5 overlap between\nindependent answers")
fig.tight_layout()
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
fig.savefig(os.path.join(HERE, "figures", "fig5_aggregation.png"), dpi=200, bbox_inches="tight")
print("saved figures/fig5_aggregation.png")
