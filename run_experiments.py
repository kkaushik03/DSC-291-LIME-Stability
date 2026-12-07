"""
Main LIME stability experiments on SECOM (about 20-30 minutes on a laptop).

Question: if we ask LIME "which sensor made the model predict FAIL?" several
times for the same chip, do we get the same answer?

Each LIME run explains one test chip and keeps its top-5 sensors.
  A. Random seed only      same settings, 10 seeds, both models
  B. Number of samples     500 ... 10000 perturbations, 5 seeds each (random forest)
  C. Kernel width          0.25x ... 2x the default, 5 seeds each (random forest)
  D. Across widths         seed fixed, only the width changes (re-uses C)

Writes results/{A_seeds,B_samples,C_width,D_across_widths,all_runs}.csv and summary.json.
Set N_CHIPS=4 for a quick test run.
"""
import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from common import RESULTS, TOP_K, get_setup, stability_scores

warnings.filterwarnings("ignore")

SEEDS_A = list(range(10))
SEEDS_BC = list(range(5))
SAMPLE_SIZES = [500, 1000, 2500, 5000, 10000]
WIDTH_MULTS = [0.25, 0.5, 1.0, 2.0]
DEFAULT_SAMPLES = 5000


def default_kernel_width(n_features):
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


def model_performance(S):
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    perf = {}
    for name, model in S.models.items():
        p = model.predict_proba(S.X_te.values)[:, 1]
        perf[name] = dict(test_auc=roc_auc_score(S.y_te, p),
                          balanced_acc=balanced_accuracy_score(S.y_te, model.predict(S.X_te.values)))
        print(f"  {name}: AUC={perf[name]['test_auc']:.3f}  "
              f"balanced acc={perf[name]['balanced_acc']:.3f}")
    return perf


def main():
    S = get_setup()   # trained before the worker pool starts, so workers inherit it
    X, y, chips = S.X, S.y, S.chips
    print(f"Data: {X.shape[0]} chips, {X.shape[1]} usable sensors, "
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
    A, B, C = per_chip(rawA, ["model"]), per_chip(rawB, ["n_samples"]), per_chip(rawC, ["width_mult"])
    D = per_chip(rawC[rawC.seed == 0])

    os.makedirs(RESULTS, exist_ok=True)
    for name, df in dict(A_seeds=A, B_samples=B, C_width=C, D_across_widths=D).items():
        df.to_csv(os.path.join(RESULTS, f"{name}.csv"), index=False)
    (pd.concat([rawA.assign(exp="A"), rawB.assign(exp="B"), rawC.assign(exp="C")])
       .assign(top=lambda d: d["top"].map(";".join))
       .to_csv(os.path.join(RESULTS, "all_runs.csv"), index=False))

    summary = dict(
        n_chips=int(X.shape[0]), n_sensors=int(X.shape[1]), fail_rate=float(y.mean()),
        chips_explained=len(chips), top_k=TOP_K, model_performance=perf,
        A_seeds=A.groupby("model")[["jaccard", "top1_agree", "n_distinct_top1", "r2"]].mean().to_dict("index"),
        A_share_chips_top1_changes=A.groupby("model")["n_distinct_top1"].apply(lambda s: float((s > 1).mean())).to_dict(),
        B_samples=B.groupby("n_samples")[["jaccard", "top1_agree", "r2"]].mean().to_dict("index"),
        C_width=C.groupby("width_mult")[["jaccard", "top1_agree", "r2"]].mean().to_dict("index"),
        D_across_widths=D[["jaccard", "top1_agree", "n_distinct_top1"]].mean().to_dict(),
    )
    with open(os.path.join(RESULTS, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
