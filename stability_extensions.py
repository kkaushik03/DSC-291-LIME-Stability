"""
Two extensions to the LIME stability study (run after run_experiments.py):

  1. GROUPED SENSORS: many SECOM sensors measure almost the same thing. Does LIME
     only flip between such "twin" sensors? We cluster sensors by correlation and
     re-measure LIME's stability at the group level (re-using the Exp. A LIME runs).

  2. SHAP: compare LIME with
       - TreeSHAP / linear SHAP (exact, no randomness) -> do LIME and SHAP agree?
       - KernelSHAP (sampling-based, like LIME)         -> is SHAP more stable?

Writes results/extensions_summary.json and figures/fig6_*.png, fig7_*.png
"""
import itertools
import json
import os
import time
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

# re-use the exact data split, models and chips from the main experiment
import run_experiments as R

HERE = R.HERE
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
K = R.TOP_K
FEATURES = R.FEATURES
KSHAP_SEEDS = list(range(5))
KSHAP_NSAMPLES = int(os.environ.get("KSHAP_NSAMPLES", 5000))
THRESHOLDS = [0.9, 0.8, 0.7, 0.5]  # |Spearman r| needed to put sensors in one group


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a | b) else 1.0


def top1_agree(firsts):
    return Counter(firsts).most_common(1)[0][1] / len(firsts)


def mean_pairwise(lists):
    return float(np.mean([jaccard(a, b) for a, b in itertools.combinations(lists, 2)]))


# ------------------------------------------------------------------ LIME runs (Exp. A)
runs = pd.read_csv(os.path.join(RES, "all_runs.csv"))
runs = runs[runs.exp == "A"].copy()
runs["top"] = runs.top.str.split(";")
CHIPS = sorted(runs.chip.unique())


# ------------------------------------------------------------------ 1. grouped sensors
def sensor_groups():
    rho = spearmanr(R.X_tr.values).correlation
    rho = np.nan_to_num(np.abs(rho), nan=0.0)
    np.fill_diagonal(rho, 1.0)
    dist = np.clip(1 - rho, 0, None)
    Z = linkage(squareform(dist, checks=False), method="average")
    out = {}
    for t in THRESHOLDS:
        labels = fcluster(Z, t=1 - t, criterion="distance")
        out[t] = dict(zip(FEATURES, labels))
    return out


def group_analysis(groups):
    rng = np.random.RandomState(0)
    res = {}
    for t, g in groups.items():
        n_groups = len(set(g.values()))
        sizes = Counter(g.values())
        # chance level: two random top-5 sensor sets, mapped to groups
        chance = np.mean([jaccard({g[s] for s in rng.choice(FEATURES, K, replace=False)},
                                  {g[s] for s in rng.choice(FEATURES, K, replace=False)})
                          for _ in range(20000)])
        per_model = {}
        for model, gm in runs.groupby("model"):
            Js, As, Jsens = [], [], []
            for chip, gc in gm.groupby("chip"):
                tops = list(gc.top)
                gtops = [[g[s] for s in t_] for t_ in tops]
                Js.append(mean_pairwise(gtops))
                As.append(top1_agree([gt[0] for gt in gtops]))
                Jsens.append(mean_pairwise(tops))
            per_model[model] = dict(J_sensor=float(np.mean(Jsens)), J_group=float(np.mean(Js)),
                                    A_group=float(np.mean(As)))
        res[str(t)] = dict(n_groups=n_groups, largest_group=int(max(sizes.values())),
                           singletons=int(sum(1 for v in sizes.values() if v == 1)),
                           chance_J_group=float(chance), models=per_model)
    return res


# ------------------------------------------------------------------ 2. SHAP
def exact_shap_tops():
    """Deterministic SHAP top-K per chip: TreeSHAP for RF, linear SHAP for LR."""
    import shap
    tops = {"random_forest": {}, "logistic_regression": {}}
    rf = R.MODELS["random_forest"]
    expl = shap.TreeExplainer(rf)  # path-dependent TreeSHAP, explains P(FAIL)
    sv = expl.shap_values(R.X_te.values[CHIPS])
    sv = sv[1] if isinstance(sv, list) else (sv[..., 1] if sv.ndim == 3 else sv)
    for i, chip in enumerate(CHIPS):
        order = np.argsort(-np.abs(sv[i]))[:K]
        tops["random_forest"][chip] = [FEATURES[j] for j in order]
    # linear SHAP on the logit scale: phi_j = beta_j * (x_j - mean_j) in standardised units
    scaler, lr = R.MODELS["logistic_regression"].steps[0][1], R.MODELS["logistic_regression"].steps[1][1]
    Zte = scaler.transform(R.X_te.values[CHIPS])  # training mean is 0 after scaling
    phi = Zte * lr.coef_[0]
    for i, chip in enumerate(CHIPS):
        order = np.argsort(-np.abs(phi[i]))[:K]
        tops["logistic_regression"][chip] = [FEATURES[j] for j in order]
    return tops


def _kshap_job(args):
    chip, seed = args
    import shap
    rf = R.MODELS["random_forest"]
    background = shap.kmeans(R.X_tr.values, 10)
    f = lambda X: rf.predict_proba(X)[:, 1]
    np.random.seed(seed)
    expl = shap.KernelExplainer(f, background)
    phi = expl.shap_values(R.X_te.values[chip], nsamples=KSHAP_NSAMPLES, l1_reg=False, silent=True)
    phi = np.asarray(phi).ravel()
    return chip, seed, [FEATURES[j] for j in np.argsort(-np.abs(phi))[:K]]


def kernel_shap_tops():
    jobs = [(c, s) for c in CHIPS for s in KSHAP_SEEDS]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        out = list(pool.map(_kshap_job, jobs))
    print(f"  KernelSHAP: {len(jobs)} runs in {time.time() - t0:.0f}s", flush=True)
    tops = {}
    for chip, seed, t in out:
        tops.setdefault(chip, {})[seed] = t
    return tops


def shap_analysis(exact, kshap):
    res = {}
    # (a) LIME vs exact SHAP agreement
    for model, gm in runs.groupby("model"):
        J, top1, any_top1 = [], [], []
        for chip, gc in gm.groupby("chip"):
            s_top = exact[model][chip]
            J.append(np.mean([jaccard(t_, s_top) for t_ in gc.top]))
            top1.append(np.mean([t_[0] == s_top[0] for t_ in gc.top]))
            any_top1.append(np.mean([s_top[0] in t_ for t_ in gc.top]))
        res[f"LIME_vs_exactSHAP_{model}"] = dict(
            J=float(np.mean(J)), same_top1=float(np.mean(top1)),
            shap_top1_in_lime_top5=float(np.mean(any_top1)))
    # (b) KernelSHAP stability across seeds (RF), and agreement with TreeSHAP
    Jk, Ak, Mk, Jkt = [], [], [], []
    for chip, d in kshap.items():
        tops = [d[s] for s in sorted(d)]
        Jk.append(mean_pairwise(tops))
        Ak.append(top1_agree([t_[0] for t_ in tops]))
        Mk.append(len({t_[0] for t_ in tops}))
        Jkt.append(np.mean([jaccard(t_, exact["random_forest"][chip]) for t_ in tops]))
    res["KernelSHAP_RF_stability"] = dict(
        J=float(np.mean(Jk)), A=float(np.mean(Ak)), M=float(np.mean(Mk)),
        share_top1_changes=float(np.mean(np.array(Mk) > 1)), nsamples=KSHAP_NSAMPLES,
        seeds=len(KSHAP_SEEDS))
    res["KernelSHAP_vs_TreeSHAP_RF"] = dict(J=float(np.mean(Jkt)))
    # LIME RF stability with the same number of seeds (first 5) for a fair comparison
    lime5 = runs[(runs.model == "random_forest") & (runs.seed < len(KSHAP_SEEDS))]
    Jl, Al, Ml = [], [], []
    for chip, gc in lime5.groupby("chip"):
        tops = list(gc.top)
        Jl.append(mean_pairwise(tops)); Al.append(top1_agree([t_[0] for t_ in tops]))
        Ml.append(len({t_[0] for t_ in tops}))
    res["LIME_RF_stability_5seeds"] = dict(J=float(np.mean(Jl)), A=float(np.mean(Al)),
                                           M=float(np.mean(Ml)),
                                           share_top1_changes=float(np.mean(np.array(Ml) > 1)))
    return res


# ------------------------------------------------------------------ figures
def figures(gres, sres):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True,
                         "axes.edgecolor": "#666666", "xtick.color": "#666666",
                         "ytick.color": "#666666"})
    BLUE, ORANGE, GREY = "#1f3a5f", "#c2185b", "#9e9e9e"  # navy + raspberry pink

    # fig6: sensor-level vs group-level stability, with chance
    labels = ["single\nsensors"] + [f"groups\n|r|≥{t}" for t in THRESHOLDS]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for model, color, dx, name in [("random_forest", BLUE, -0.2, "Random forest"),
                                   ("logistic_regression", ORANGE, 0.2, "Logistic regression")]:
        vals = [gres[str(THRESHOLDS[0])]["models"][model]["J_sensor"]] + \
               [gres[str(t)]["models"][model]["J_group"] for t in THRESHOLDS]
        ax.bar(x + dx, vals, width=0.38, color=color, label=name)
    chance = [0.006] + [gres[str(t)]["chance_J_group"] for t in THRESHOLDS]
    ax.plot(x, chance, "_", color=GREY, ms=28, mew=2.5, label="random guessing")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(0, 1); ax.set_ylabel("Top-5 overlap between runs")
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig6_grouped_sensors.png"), dpi=200)

    # fig7: stability of LIME vs KernelSHAP (RF, 5 seeds) and LIME-SHAP agreement
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    L, KS = sres["LIME_RF_stability_5seeds"], sres["KernelSHAP_RF_stability"]
    ax = axes[0]
    names = ["top-5 overlap", "#1 agreement"]
    for i, (v1, v2) in enumerate([(L["J"], KS["J"]), (L["A"], KS["A"])]):
        h1 = ax.bar(i - 0.2, v1, 0.38, color=BLUE); h2 = ax.bar(i + 0.2, v2, 0.38, color=ORANGE)
        ax.text(i - 0.2, v1 + 0.02, f"{v1:.2f}", ha="center", fontsize=8)
        ax.text(i + 0.2, v2 + 0.02, f"{v2:.2f}", ha="center", fontsize=8)
    ax.set_xticks([0, 1]); ax.set_xticklabels(names); ax.set_ylim(0, 1.3)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_title("Stability across 5 seeds (RF)", fontsize=10, loc="left")
    ax.legend([h1, h2], ["LIME", "KernelSHAP"], frameon=False, fontsize=8, loc="upper left", ncol=2)
    ax = axes[1]
    vals = [sres["LIME_vs_exactSHAP_random_forest"]["J"],
            sres["LIME_vs_exactSHAP_logistic_regression"]["J"],
            sres["KernelSHAP_vs_TreeSHAP_RF"]["J"]]
    names = ["LIME vs\nTreeSHAP (RF)", "LIME vs\nlinear SHAP (LR)", "KernelSHAP vs\nTreeSHAP (RF)"]
    cols = [BLUE, "#6b88b0", ORANGE]
    for i, v in enumerate(vals):
        ax.bar(i, v, 0.55, color=cols[i]); ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(3)); ax.set_xticklabels(names, fontsize=8); ax.set_ylim(0, 1.1)
    ax.set_title("Do the methods agree? (top-5 overlap)", fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig7_lime_vs_shap.png"), dpi=200)


if __name__ == "__main__":
    print("1. Grouped sensors")
    gres = group_analysis(sensor_groups())
    print(json.dumps(gres, indent=2))
    print("\n2. SHAP")
    exact = exact_shap_tops()
    kshap = kernel_shap_tops()
    sres = shap_analysis(exact, kshap)
    print(json.dumps(sres, indent=2))
    with open(os.path.join(RES, "extensions_summary.json"), "w") as f:
        json.dump(dict(grouped_sensors=gres, shap=sres), f, indent=2)
    figures(gres, sres)
    print("saved results/extensions_summary.json, figures/fig6_grouped_sensors.png, figures/fig7_lime_vs_shap.png")
