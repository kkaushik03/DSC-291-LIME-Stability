"""
LIME stability "report card" on SECOM (semiconductor chip testing).

Question: if we ask LIME "which sensor made the model predict FAIL?" several
times, do we get the same answer?

Experiments (each LIME call explains one test chip, top-K features):
  A. Random seed only      -> same settings, 10 seeds
  B. Number of samples     -> 500 ... 10000 perturbations, 5 seeds each
  C. Kernel width (sigma)  -> 0.25x ... 2x the default, 5 seeds each
Metrics:
  - pairwise Jaccard overlap of top-K sensor sets across runs (1 = identical)
  - top-1 agreement: share of runs whose #1 sensor equals the most common #1
  - number of distinct #1 sensors across runs
  - LIME local fit R^2 (exp.score)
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
from lime.lime_tabular import LimeTabularExplainer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)

TOP_K = 5
N_CHIPS = int(os.environ.get("N_CHIPS", 20))
SEEDS_A = list(range(10))
SEEDS_BC = list(range(5))
SAMPLE_SIZES = [500, 1000, 2500, 5000, 10000]
WIDTH_MULTS = [0.25, 0.5, 1.0, 2.0]
DEFAULT_SAMPLES = 5000


# ---------------------------------------------------------------- data
def load_secom():
    X = pd.read_csv(os.path.join(HERE, "data", "secom.data"), sep=r"\s+", header=None)
    X.columns = [f"sensor_{i}" for i in range(X.shape[1])]
    y = pd.read_csv(os.path.join(HERE, "data", "secom_labels.data"), sep=" ",
                    header=None, usecols=[0])[0]
    y = (y == 1).astype(int).values  # 1 = FAIL, 0 = PASS
    # clean: drop mostly-missing and constant sensors, fill the rest with the median
    X = X.loc[:, X.isna().mean() < 0.5]
    X = X.fillna(X.median())
    X = X.loc[:, X.std() > 1e-8]
    return X, y


X, y = load_secom()
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)

MODELS = {
    "random_forest": RandomForestClassifier(n_estimators=150, min_samples_leaf=3,
                                            class_weight="balanced_subsample",
                                            n_jobs=1, random_state=0),
    "logistic_regression": make_pipeline(StandardScaler(),
                                         LogisticRegression(C=0.01, class_weight="balanced",
                                                            max_iter=5000)),
}
for m in MODELS.values():
    m.fit(X_tr.values, y_tr)

# chips to explain: every test FAIL chip (up to half) + PASS chips, fixed seed
rng = np.random.RandomState(0)
fail_idx = np.where(y_te == 1)[0]
pass_idx = np.where(y_te == 0)[0]
n_fail = min(len(fail_idx), N_CHIPS // 2)
CHIPS = np.concatenate([rng.choice(fail_idx, n_fail, replace=False),
                        rng.choice(pass_idx, N_CHIPS - n_fail, replace=False)])

FEATURES = list(X.columns)
DEFAULT_WIDTH = np.sqrt(X.shape[1]) * 0.75  # LIME's default kernel width


# ---------------------------------------------------------------- one LIME run
def explain(args):
    model_name, chip, seed, n_samples, width_mult = args
    model = MODELS[model_name]
    explainer = LimeTabularExplainer(
        X_tr.values, feature_names=FEATURES, class_names=["PASS", "FAIL"],
        mode="classification", kernel_width=DEFAULT_WIDTH * width_mult,
        random_state=seed)
    exp = explainer.explain_instance(X_te.values[chip], model.predict_proba,
                                     num_features=TOP_K, num_samples=n_samples, labels=(1,))
    # map back to raw sensor ids (LIME returns feature index + weight)
    top = [FEATURES[i] for i, _ in exp.as_map()[1]]
    return dict(model=model_name, chip=int(chip), seed=seed, n_samples=n_samples,
                width_mult=width_mult, top=top, r2=float(exp.score))


def run_grid(jobs, label):
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        rows = list(pool.map(explain, jobs, chunksize=4))
    print(f"  {label}: {len(jobs)} LIME runs in {time.time() - t0:.0f}s", flush=True)
    return rows


# ---------------------------------------------------------------- metrics
def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)


def stability(group):
    tops = list(group["top"])
    pairs = [jaccard(a, b) for a, b in itertools.combinations(tops, 2)]
    firsts = [t[0] for t in tops]
    mode_count = Counter(firsts).most_common(1)[0][1]
    return pd.Series(dict(jaccard=np.mean(pairs),
                          top1_agree=mode_count / len(firsts),
                          n_distinct_top1=len(set(firsts)),
                          r2=group["r2"].mean()))


def summarise(rows, by):
    df = pd.DataFrame(rows)
    per_chip = df.groupby(by + ["chip"]).apply(stability, include_groups=False).reset_index()
    return df, per_chip


if __name__ == "__main__":
    print(f"Data: {X.shape[0]} chips, {X.shape[1]} usable sensors, "
          f"{y.sum()} fails ({y.mean():.1%})")
    perf = {}
    for name, m in MODELS.items():
        p = m.predict_proba(X_te.values)[:, 1]
        perf[name] = dict(test_auc=roc_auc_score(y_te, p),
                          balanced_acc=balanced_accuracy_score(y_te, m.predict(X_te.values)))
        print(f"  {name}: AUC={perf[name]['test_auc']:.3f}  "
              f"balanced acc={perf[name]['balanced_acc']:.3f}")
    print(f"Explaining {len(CHIPS)} test chips ({n_fail} FAIL), top-{TOP_K} sensors\n")

    # A: seed only, both models
    jobs = [(m, c, s, DEFAULT_SAMPLES, 1.0) for m in MODELS for c in CHIPS for s in SEEDS_A]
    rawA, A = summarise(run_grid(jobs, "A seeds"), ["model"])
    # B: number of perturbation samples (random forest)
    jobs = [("random_forest", c, s, n, 1.0) for c in CHIPS for n in SAMPLE_SIZES for s in SEEDS_BC]
    rawB, B = summarise(run_grid(jobs, "B samples"), ["n_samples"])
    # C: kernel width (random forest)
    jobs = [("random_forest", c, s, DEFAULT_SAMPLES, w) for c in CHIPS for w in WIDTH_MULTS for s in SEEDS_BC]
    rawC, C = summarise(run_grid(jobs, "C width"), ["width_mult"])
    # D: does the answer change with the setting itself? (seed fixed, width varies)
    D = (rawC[rawC.seed == 0].groupby("chip").apply(stability, include_groups=False)
         .reset_index())

    for name, df in dict(A_seeds=A, B_samples=B, C_width=C, D_across_widths=D).items():
        df.to_csv(os.path.join(OUT, f"{name}.csv"), index=False)
    pd.concat([rawA.assign(exp="A"), rawB.assign(exp="B"), rawC.assign(exp="C")]) \
        .assign(top=lambda d: d["top"].map(";".join)) \
        .to_csv(os.path.join(OUT, "all_runs.csv"), index=False)

    summary = dict(
        n_chips=int(X.shape[0]), n_sensors=int(X.shape[1]), fail_rate=float(y.mean()),
        chips_explained=len(CHIPS), top_k=TOP_K, model_performance=perf,
        A_seeds=A.groupby("model")[["jaccard", "top1_agree", "n_distinct_top1", "r2"]].mean().to_dict("index"),
        A_share_chips_top1_changes=A.groupby("model")["n_distinct_top1"].apply(lambda s: float((s > 1).mean())).to_dict(),
        B_samples=B.groupby("n_samples")[["jaccard", "top1_agree", "r2"]].mean().to_dict("index"),
        C_width=C.groupby("width_mult")[["jaccard", "top1_agree", "r2"]].mean().to_dict("index"),
        D_across_widths=D[["jaccard", "top1_agree", "n_distinct_top1"]].mean().to_dict(),
    )
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(json.dumps(summary, indent=2, default=float))
