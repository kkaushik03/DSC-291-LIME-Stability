"""
Main LIME stability experiments on SECOM (about 20-30 minutes on a laptop).

Question: if we ask LIME "which sensor made the model predict FAIL?" several
times for the same chip, do we get the same answer?

Each LIME run explains one test chip and keeps its top-5 sensors.
  A. Random seed only      same settings, 10 seeds, both models
  B. Number of samples     500 ... 10000 perturbations, 5 seeds each (random forest)
  C. Kernel width          0.25x ... 2x the default, 5 seeds each (random forest)
  D. Across widths         seed fixed, only the width changes (re-uses C)
  E. Equal compute         one run with m x 5000 samples (m = 2, 3, 5), 5 seeds, both
                           models; the fair baseline for "combine m runs" in extra_analysis

"r2" is LIME's own score: the weighted R^2 of its linear surrogate on the same perturbed
samples it was fit on (in-sample), so it is an optimistic measure of local fidelity.

Writes results/{A_seeds,B_samples,C_width,D_across_widths,E_equal_compute,all_runs}.csv
and summary.json (means with 95% bootstrap intervals over chips).
Set N_CHIPS=4 for a quick test run.
"""
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from common import RESULTS, TOP_K, bootstrap_ci, get_setup, stability_scores

SEEDS_A = list(range(10))
SEEDS_BC = list(range(5))
SAMPLE_SIZES = [500, 1000, 2500, 5000, 10000]
WIDTH_MULTS = [0.25, 0.5, 1.0, 2.0]
DEFAULT_SAMPLES = 5000
SEEDS_E = list(range(5))
RUNS_COMBINED = [2, 3, 5]            # E uses m x DEFAULT_SAMPLES samples in one run


def default_kernel_width(n_features):
    """LIME's default kernel width for tabular data, 0.75 * sqrt(number of features)."""
    return np.sqrt(n_features) * 0.75   # LIME's own default


# ------------------------------------------------------------------ one LIME run
def explain(job):
    """job = (model_name, chip, seed, n_samples, width_mult) -> top-5 sensors and R^2."""
    from lime.lime_tabular import LimeTabularExplainer
    model_name, chip, seed, n_samples, width_mult = job
    S = get_setup()
    explainer = LimeTabularExplainer(
        S.X_tr.values, feature_names=S.features, class_names=["PASS", "FAIL"],
        mode="classification", random_state=seed,
        kernel_width=default_kernel_width(len(S.features)) * width_mult)
    exp = explainer.explain_instance(S.X_te.values[chip], S.models[model_name].predict_proba,
                                     num_features=TOP_K, num_samples=n_samples, labels=(1,))
    top = [S.features[i] for i, _ in exp.as_map()[1]]   # feature index -> sensor name
    return dict(model=model_name, chip=int(chip), seed=seed, n_samples=n_samples,
                width_mult=width_mult, top=top, r2=float(exp.score))


def run_grid(jobs, label):
    """Run many LIME jobs in parallel processes and return one row per run.

    Each job carries its own seed, so the result does not depend on the number of cores.
    """
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        rows = list(pool.map(explain, jobs, chunksize=4))
    print(f"  {label}: {len(jobs)} LIME runs in {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ per-chip scores
def per_chip(runs, by=()):
    """Stability of the top-5 lists for each chip (and each value of the `by` columns)."""
    def score(group):
        return pd.Series(dict(**stability_scores(list(group["top"])), r2=group["r2"].mean()))
    return runs.groupby(list(by) + ["chip"]).apply(score, include_groups=False).reset_index()


def auc_ci(y, p, n_boot=2000, seed=0):
    """95% bootstrap interval for the test AUC (resamples without a FAIL chip are skipped)."""
    from sklearn.metrics import roc_auc_score
    rng = np.random.RandomState(seed)
    aucs = []
    for _ in range(n_boot):
        i = rng.randint(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            aucs.append(roc_auc_score(y[i], p[i]))
    return [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))]


def model_performance(S):
    """Test AUC (with a bootstrap interval) and balanced accuracy for each model.

    AUC is the main number because SECOM is heavily imbalanced: plain accuracy would
    reward a model that predicts PASS for every chip.
    """
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    perf = {}
    for name, model in S.models.items():
        p = model.predict_proba(S.X_te.values)[:, 1]
        perf[name] = dict(test_auc=roc_auc_score(S.y_te, p), test_auc_ci95=auc_ci(S.y_te, p),
                          balanced_acc=balanced_accuracy_score(S.y_te, model.predict(S.X_te.values)),
                          explained_chips_predicted_fail=int((p[S.chips] > 0.5).sum()))
        print(f"  {name}: AUC={perf[name]['test_auc']:.3f} {np.round(perf[name]['test_auc_ci95'], 3)}  "
              f"balanced acc={perf[name]['balanced_acc']:.3f}")
    return perf


def means_with_ci(df, by, cols):
    """{group: {col: mean, col_ci95: [lo, hi]}} with intervals over chips."""
    out = {}
    for key, g in df.groupby(by):
        key = key.item() if hasattr(key, "item") else key   # numpy -> plain number for JSON
        out[key] = {}
        for c in cols:
            out[key][c] = float(g[c].mean())
            out[key][f"{c}_ci95"] = bootstrap_ci(g[c])
    return out


def main():
    S = get_setup()   # trained before the worker pool starts, so workers inherit it
    y, chips = S.y, S.chips
    print(f"Data: {len(y)} chips, {len(S.features)} usable sensors, "
          f"{y.sum()} fails ({y.mean():.1%})")
    perf = model_performance(S)
    print(f"Explaining {len(chips)} test chips ({S.y_te[chips].sum()} FAIL), "
          f"top-{TOP_K} sensors\n")

    rawA = run_grid([(m, c, s, DEFAULT_SAMPLES, 1.0)
                     for m in S.models for c in chips for s in SEEDS_A], "A seeds")
    rawB = run_grid([("random_forest", c, s, n, 1.0)
                     for c in chips for n in SAMPLE_SIZES for s in SEEDS_BC], "B samples")
    rawC = run_grid([("random_forest", c, s, DEFAULT_SAMPLES, w)
                     for c in chips for w in WIDTH_MULTS for s in SEEDS_BC], "C width")
    rawE = run_grid([(m, c, s, k * DEFAULT_SAMPLES, 1.0)
                     for m in S.models for c in chips for k in RUNS_COMBINED for s in SEEDS_E],
                    "E equal compute")
    A, B, C = per_chip(rawA, ["model"]), per_chip(rawB, ["n_samples"]), per_chip(rawC, ["width_mult"])
    D = per_chip(rawC[rawC.seed == 0])
    E = per_chip(rawE, ["model", "n_samples"])

    os.makedirs(RESULTS, exist_ok=True)
    tables = dict(A_seeds=A, B_samples=B, C_width=C, D_across_widths=D, E_equal_compute=E)
    for name, df in tables.items():
        df.to_csv(os.path.join(RESULTS, f"{name}.csv"), index=False)
    (pd.concat([rawA.assign(exp="A"), rawB.assign(exp="B"), rawC.assign(exp="C"),
                rawE.assign(exp="E")])
       .assign(top=lambda d: d["top"].map(";".join))
       .to_csv(os.path.join(RESULTS, "all_runs.csv"), index=False))

    summary = dict(
        n_chips=int(len(y)), n_sensors=len(S.features), fail_rate=float(y.mean()),
        chips_explained=len(chips), top_k=TOP_K, model_performance=perf,
        note_r2="LIME's weighted R^2 on its own perturbation samples (in-sample fit)",
        A_seeds=means_with_ci(A, "model", ["jaccard", "top1_agree", "n_distinct_top1", "r2"]),
        A_share_chips_top1_changes=A.groupby("model")["n_distinct_top1"].apply(lambda s: float((s > 1).mean())).to_dict(),
        B_samples=means_with_ci(B, "n_samples", ["jaccard", "top1_agree", "r2"]),
        C_width=means_with_ci(C, "width_mult", ["jaccard", "top1_agree", "r2"]),
        D_across_widths=means_with_ci(D.assign(all=0), "all", ["jaccard", "top1_agree", "n_distinct_top1"])[0],
        E_equal_compute={m: means_with_ci(g, "n_samples", ["jaccard", "top1_agree"])
                         for m, g in E.groupby("model")},
    )
    with open(os.path.join(RESULTS, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
