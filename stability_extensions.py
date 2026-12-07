"""
Two extensions to the LIME stability study (run after run_experiments.py, ~6 minutes).

  1. GROUPED SENSORS: many SECOM sensors measure almost the same thing. Does LIME
     only flip between such "twin" sensors? We cluster sensors by correlation and
     re-measure LIME's stability at the group level (re-using the experiment-A runs).

  2. SHAP: compare LIME with
       - TreeSHAP / linear SHAP (exact, no randomness): do LIME and SHAP agree?
       - KernelSHAP (sampling-based, like LIME):        is SHAP more stable?

Writes results/extensions_summary.json, figures/fig6_grouped_sensors.png and
figures/fig7_lime_vs_shap.png.

  python stability_extensions.py                 # full run
  python stability_extensions.py --figures-only  # redraw Figures 6-7 from the saved JSON
"""
import argparse
import json
import os
import time
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from common import (GREY, MODEL_COLORS, NAVY, NICE_NAMES, PINK, RESULTS, SOFT_BLUE, TOP_K,
                    get_setup, jaccard, load_lime_runs, mean_pairwise_jaccard, pyplot,
                    savefig, top1_agreement)

warnings.filterwarnings("ignore")

THRESHOLDS = [0.9, 0.8, 0.7, 0.5]   # |Spearman r| needed to put sensors in one group
KSHAP_SEEDS = list(range(5))
KSHAP_NSAMPLES = int(os.environ.get("KSHAP_NSAMPLES", 5000))
CHANCE_J_SENSOR = 0.006             # two random top-5 sets out of 446 sensors
SUMMARY_FILE = os.path.join(RESULTS, "extensions_summary.json")


def first_items(tops):
    return [t[0] for t in tops]


# ------------------------------------------------------------------ 1. grouped sensors
def sensor_groups():
    """Group label of every sensor at each correlation threshold."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    from scipy.stats import spearmanr
    S = get_setup()
    rho = np.nan_to_num(np.abs(spearmanr(S.X_tr.values).correlation), nan=0.0)
    np.fill_diagonal(rho, 1.0)
    Z = linkage(squareform(np.clip(1 - rho, 0, None), checks=False), method="average")
    return {t: dict(zip(S.features, fcluster(Z, t=1 - t, criterion="distance")))
            for t in THRESHOLDS}


def group_analysis(groups, runs):
    features = get_setup().features
    rng = np.random.RandomState(0)
    res = {}
    for t, g in groups.items():
        sizes = Counter(g.values())
        # chance level: two random top-5 sensor sets, mapped to groups
        chance = np.mean([jaccard({g[s] for s in rng.choice(features, TOP_K, replace=False)},
                                  {g[s] for s in rng.choice(features, TOP_K, replace=False)})
                          for _ in range(20000)])
        per_model = {}
        for model, gm in runs.groupby("model"):
            J_group, A_group, J_sensor = [], [], []
            for _, gc in gm.groupby("chip"):
                tops = list(gc.top)
                gtops = [[g[s] for s in top] for top in tops]
                J_group.append(mean_pairwise_jaccard(gtops))
                A_group.append(top1_agreement(first_items(gtops)))
                J_sensor.append(mean_pairwise_jaccard(tops))
            per_model[model] = dict(J_sensor=float(np.mean(J_sensor)),
                                    J_group=float(np.mean(J_group)),
                                    A_group=float(np.mean(A_group)))
        res[str(t)] = dict(n_groups=len(sizes), largest_group=int(max(sizes.values())),
                           singletons=int(sum(1 for v in sizes.values() if v == 1)),
                           chance_J_group=float(chance), models=per_model)
    return res


# ------------------------------------------------------------------ 2. SHAP
def top_k_names(values):
    features = get_setup().features
    return [features[j] for j in np.argsort(-np.abs(values))[:TOP_K]]


def exact_shap_tops(chips):
    """Deterministic SHAP top-5 per chip: TreeSHAP for RF, linear SHAP for LR."""
    import shap
    S = get_setup()
    X = S.X_te.values[chips]
    # path-dependent TreeSHAP, explaining P(FAIL)
    sv = shap.TreeExplainer(S.models["random_forest"]).shap_values(X)
    sv = sv[1] if isinstance(sv, list) else (sv[..., 1] if sv.ndim == 3 else sv)
    # linear SHAP on the logit scale: phi_j = beta_j * z_j (training mean is 0 after scaling)
    scaler, lr = [step for _, step in S.models["logistic_regression"].steps]
    phi = scaler.transform(X) * lr.coef_[0]
    return {"random_forest": {c: top_k_names(sv[i]) for i, c in enumerate(chips)},
            "logistic_regression": {c: top_k_names(phi[i]) for i, c in enumerate(chips)}}


def _kernel_shap_job(job):
    import shap
    chip, seed = job
    S = get_setup()
    rf = S.models["random_forest"]
    background = shap.kmeans(S.X_tr.values, 10)
    np.random.seed(seed)
    explainer = shap.KernelExplainer(lambda X: rf.predict_proba(X)[:, 1], background)
    phi = explainer.shap_values(S.X_te.values[chip], nsamples=KSHAP_NSAMPLES,
                                l1_reg=False, silent=True)
    return chip, seed, top_k_names(np.asarray(phi).ravel())


def kernel_shap_tops(chips):
    """KernelSHAP top-5 for the random forest: {chip: {seed: [sensors]}}."""
    get_setup()   # train before the worker pool starts, so workers inherit it
    jobs = [(c, s) for c in chips for s in KSHAP_SEEDS]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        out = list(pool.map(_kernel_shap_job, jobs))
    print(f"  KernelSHAP: {len(jobs)} runs in {time.time() - t0:.0f}s", flush=True)
    tops = {}
    for chip, seed, top in out:
        tops.setdefault(chip, {})[seed] = top
    return tops


def stability_of(per_chip_tops):
    """Mean overlap J, #1 agreement A, distinct #1 count M and share of chips with M > 1."""
    J = [mean_pairwise_jaccard(t) for t in per_chip_tops]
    A = [top1_agreement(first_items(t)) for t in per_chip_tops]
    M = np.array([len(set(first_items(t))) for t in per_chip_tops])
    return dict(J=float(np.mean(J)), A=float(np.mean(A)), M=float(np.mean(M)),
                share_top1_changes=float(np.mean(M > 1)))


def shap_analysis(exact, kshap, runs):
    res = {}
    # (a) does LIME agree with exact SHAP?
    for model, gm in runs.groupby("model"):
        J, same_top1, shap_top1_in_lime = [], [], []
        for chip, gc in gm.groupby("chip"):
            s_top = exact[model][chip]
            J.append(np.mean([jaccard(t, s_top) for t in gc.top]))
            same_top1.append(np.mean([t[0] == s_top[0] for t in gc.top]))
            shap_top1_in_lime.append(np.mean([s_top[0] in t for t in gc.top]))
        res[f"LIME_vs_exactSHAP_{model}"] = dict(
            J=float(np.mean(J)), same_top1=float(np.mean(same_top1)),
            shap_top1_in_lime_top5=float(np.mean(shap_top1_in_lime)))
    # (b) KernelSHAP stability across seeds (RF), and its agreement with TreeSHAP
    kshap_tops = {chip: [d[s] for s in sorted(d)] for chip, d in kshap.items()}
    res["KernelSHAP_RF_stability"] = dict(**stability_of(list(kshap_tops.values())),
                                          nsamples=KSHAP_NSAMPLES, seeds=len(KSHAP_SEEDS))
    res["KernelSHAP_vs_TreeSHAP_RF"] = dict(J=float(np.mean(
        [np.mean([jaccard(t, exact["random_forest"][chip]) for t in tops])
         for chip, tops in kshap_tops.items()])))
    # (c) LIME RF stability over the same number of seeds, for a fair comparison
    lime = runs[(runs.model == "random_forest") & (runs.seed < len(KSHAP_SEEDS))]
    res["LIME_RF_stability_5seeds"] = stability_of([list(gc.top) for _, gc in lime.groupby("chip")])
    return res


# ------------------------------------------------------------------ figures
def bar_label(ax, x, v):
    ax.text(x, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)


def fig_grouped_sensors(gres, plt):
    """Sensor-level vs group-level stability, with the chance level."""
    labels = ["single\nsensors"] + [f"groups\n|r|≥{t}" for t in THRESHOLDS]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for model, dx in [("random_forest", -0.2), ("logistic_regression", 0.2)]:
        vals = [gres[str(THRESHOLDS[0])]["models"][model]["J_sensor"]] + \
               [gres[str(t)]["models"][model]["J_group"] for t in THRESHOLDS]
        ax.bar(x + dx, vals, width=0.38, color=MODEL_COLORS[model], label=NICE_NAMES[model])
    chance = [CHANCE_J_SENSOR] + [gres[str(t)]["chance_J_group"] for t in THRESHOLDS]
    ax.plot(x, chance, "_", color=GREY, ms=28, mew=2.5, label="random guessing")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Top-5 overlap between runs")
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=3)
    fig.tight_layout()
    savefig(fig, "fig6_grouped_sensors.png", dpi=200)


def fig_lime_vs_shap(sres, plt):
    """Left: LIME vs KernelSHAP stability (RF, 5 seeds). Right: LIME-SHAP agreement."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    L, KS = sres["LIME_RF_stability_5seeds"], sres["KernelSHAP_RF_stability"]
    ax = axes[0]
    for i, key in enumerate(["J", "A"]):
        h_lime = ax.bar(i - 0.2, L[key], 0.38, color=NAVY)
        h_kshap = ax.bar(i + 0.2, KS[key], 0.38, color=PINK)
        bar_label(ax, i - 0.2, L[key])
        bar_label(ax, i + 0.2, KS[key])
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["top-5 overlap", "#1 agreement"])
    ax.set_ylim(0, 1.3)                       # headroom for the legend
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_title("Stability across 5 seeds (RF)", fontsize=10, loc="left")
    ax.legend([h_lime, h_kshap], ["LIME", "KernelSHAP"], frameon=False, fontsize=8,
              loc="upper left", ncol=2)

    ax = axes[1]
    bars = [("LIME vs\nTreeSHAP (RF)", sres["LIME_vs_exactSHAP_random_forest"]["J"], NAVY),
            ("LIME vs\nlinear SHAP (LR)", sres["LIME_vs_exactSHAP_logistic_regression"]["J"], SOFT_BLUE),
            ("KernelSHAP vs\nTreeSHAP (RF)", sres["KernelSHAP_vs_TreeSHAP_RF"]["J"], PINK)]
    for i, (_, v, color) in enumerate(bars):
        ax.bar(i, v, 0.55, color=color)
        bar_label(ax, i, v)
    ax.set_xticks(range(len(bars)))
    ax.set_xticklabels([name for name, _, _ in bars], fontsize=8)
    ax.set_ylim(0, 1.1)
    ax.set_title("Do the methods agree? (top-5 overlap)", fontsize=10, loc="left")
    fig.tight_layout()
    savefig(fig, "fig7_lime_vs_shap.png", dpi=200)


def figures(gres, sres):
    plt = pyplot("compact")
    fig_grouped_sensors(gres, plt)
    fig_lime_vs_shap(sres, plt)


def main():
    parser = argparse.ArgumentParser(description="Grouped-sensor and SHAP extensions.")
    parser.add_argument("--figures-only", action="store_true",
                        help="redraw Figures 6-7 from results/extensions_summary.json")
    args = parser.parse_args()
    if args.figures_only:
        with open(SUMMARY_FILE) as f:
            saved = json.load(f)
        figures(saved["grouped_sensors"], saved["shap"])
        return

    runs = load_lime_runs("A")
    chips = sorted(runs.chip.unique())
    print("1. Grouped sensors")
    gres = group_analysis(sensor_groups(), runs)
    print(json.dumps(gres, indent=2))
    print("\n2. SHAP")
    sres = shap_analysis(exact_shap_tops(chips), kernel_shap_tops(chips), runs)
    print(json.dumps(sres, indent=2))
    with open(SUMMARY_FILE, "w") as f:
        json.dump(dict(grouped_sensors=gres, shap=sres), f, indent=2)
    figures(gres, sres)


if __name__ == "__main__":
    main()
