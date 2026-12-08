"""Shared pieces used by every script: paths, data, models, metrics and chart style.

Keeping these in one place guarantees that all analyses use exactly the same data
split, models and test chips.
"""
import itertools
import os
from collections import Counter
from functools import lru_cache

import numpy as np
import pandas as pd

# ------------------------------------------------------------------ paths
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
RESULTS = os.environ.get("RESULTS_DIR", os.path.join(HERE, "results"))
FIGURES = os.environ.get("FIGURES_DIR", os.path.join(HERE, "figures"))

# ------------------------------------------------------------------ settings
TOP_K = 5              # number of sensors in each explanation
SPLIT_SEED = 0         # train/test split and chip selection
TEST_SIZE = 0.3
MODEL_NAMES = ["random_forest", "logistic_regression"]
NICE_NAMES = {"random_forest": "Random forest", "logistic_regression": "Logistic regression"}

# ------------------------------------------------------------------ chart style
NAVY, PINK = "#1f3a5f", "#c2185b"          # random forest / LIME  vs  logistic regression / SHAP
SOFT_BLUE, GREY = "#6b88b0", "#9e9e9e"
INK, INK_LIGHT, GRID = "#191919", "#666666", "#e6e6e6"
PINK_SHADES = ["#ffffff", "#fce4ec", "#f8bbd0", "#f06292", "#c2185b", "#880e4f"]
MODEL_COLORS = {"random_forest": NAVY, "logistic_regression": PINK}


_CLEAN = {"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
          "grid.color": GRID, "axes.axisbelow": True, "axes.edgecolor": INK_LIGHT,
          "xtick.color": INK_LIGHT, "ytick.color": INK_LIGHT}
STYLES = {
    # wide two-panel charts (Figures 1-4)
    "wide": {**_CLEAN, "font.size": 11, "axes.labelcolor": INK, "text.color": INK,
             "grid.linewidth": 0.8, "figure.dpi": 150, "savefig.bbox": "tight"},
    # small single-column charts (Figures 5-7)
    "compact": {**_CLEAN, "font.size": 10},
}


def pyplot(style="wide"):
    """Return matplotlib.pyplot configured with one of the project's chart styles."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update(STYLES[style])
    os.makedirs(FIGURES, exist_ok=True)
    return plt


def savefig(fig, name, **kwargs):
    """Save a figure into figures/ (or FIGURES_DIR) and print where it went."""
    path = os.path.join(FIGURES, name)
    fig.savefig(path, **kwargs)
    print("saved", os.path.relpath(path, HERE))


# ------------------------------------------------------------------ data
def load_raw():
    """Raw SECOM sensors (590 columns, with gaps) and labels (1 = FAIL, 0 = PASS)."""
    X = pd.read_csv(os.path.join(DATA, "secom.data"), sep=r"\s+", header=None)
    X.columns = [f"sensor_{i}" for i in range(X.shape[1])]
    y = pd.read_csv(os.path.join(DATA, "secom_labels.data"), sep=" ",
                    header=None, usecols=[0])[0]
    return X, (y == 1).astype(int).values


def split(X, y):
    """70/30 train/test split, stratified so both sets keep the 6.6% fail rate."""
    from sklearn.model_selection import train_test_split
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SPLIT_SEED)


def clean(X_tr, X_te):
    """Cleaning rules learned on the training chips only, then applied to both sets.

    Drops sensors missing in >= half the training chips, fills the remaining gaps with
    the training median, and drops sensors that never change in the training chips.
    Deciding these on all chips would let the test set leak into the pipeline.
    """
    keep = X_tr.columns[X_tr.isna().mean() < 0.5]
    median = X_tr[keep].median()
    X_tr, X_te = X_tr[keep].fillna(median), X_te[keep].fillna(median)
    keep = X_tr.columns[X_tr.std() > 1e-8]
    return X_tr[keep], X_te[keep]


def build_models():
    """The two (unfitted) models we explain.

    Class weights compensate for the 14:1 PASS/FAIL imbalance. The logistic regression is
    strongly regularised (C=0.01) because 450 correlated sensors would otherwise overfit.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return {
        "random_forest": RandomForestClassifier(
            n_estimators=150, min_samples_leaf=3, class_weight="balanced_subsample",
            n_jobs=1, random_state=0),
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.01, class_weight="balanced", max_iter=5000)),
    }


def pick_chips(y_te, n_chips):
    """Half FAIL and half PASS test chips (indices into the test set), fixed seed."""
    rng = np.random.RandomState(SPLIT_SEED)
    fail_idx, pass_idx = np.where(y_te == 1)[0], np.where(y_te == 0)[0]
    n_fail = min(len(fail_idx), n_chips // 2)
    return np.concatenate([rng.choice(fail_idx, n_fail, replace=False),
                           rng.choice(pass_idx, n_chips - n_fail, replace=False)])


class Setup:
    """Data split, fitted models and chips to explain."""

    def __init__(self, n_chips):
        X_raw, self.y = load_raw()
        X_tr, X_te, self.y_tr, self.y_te = split(X_raw, self.y)
        self.X_tr, self.X_te = clean(X_tr, X_te)
        self.features = list(self.X_tr.columns)
        self.models = build_models()
        for model in self.models.values():
            model.fit(self.X_tr.values, self.y_tr)
        self.chips = pick_chips(self.y_te, n_chips)


@lru_cache(maxsize=None)
def get_setup(n_chips=None):
    """Build the setup once per process (models are trained on first use)."""
    if n_chips is None:
        n_chips = int(os.environ.get("N_CHIPS", 20))
    return Setup(n_chips)


def test_labels():
    """Test-set labels only (no model training)."""
    X, y = load_raw()
    return split(X, y)[3]


def load_lime_runs(experiment="A"):
    """LIME runs from results/all_runs.csv, with 'top' as a list of sensor names."""
    runs = pd.read_csv(os.path.join(RESULTS, "all_runs.csv"))
    runs = runs[runs.exp == experiment].copy()
    runs["top"] = runs.top.str.split(";")
    return runs


# ------------------------------------------------------------------ metrics
def jaccard(a, b):
    """Overlap of two lists: shared items / all distinct items (1 = identical)."""
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a | b) else 1.0


def mean_pairwise_jaccard(lists):
    """Average Jaccard over every pair of runs for one chip (the stability score J)."""
    return float(np.mean([jaccard(a, b) for a, b in itertools.combinations(lists, 2)]))


def top1_agreement(firsts):
    """Share of runs that agree with the most common #1 item."""
    return Counter(firsts).most_common(1)[0][1] / len(firsts)


def stability_scores(tops):
    """Overlap J, #1 agreement A and number of different #1 sensors M for one chip."""
    firsts = [t[0] for t in tops]
    return dict(jaccard=mean_pairwise_jaccard(tops), top1_agree=top1_agreement(firsts),
                n_distinct_top1=len(set(firsts)))


def chance_jaccard(n_features, k=TOP_K):
    """Expected overlap J of two random top-k sets out of n_features (exact, hypergeometric)."""
    from scipy.stats import hypergeom
    shared = np.arange(k + 1)
    p = hypergeom(n_features, k, k).pmf(shared)
    return float(np.sum(p * shared / (2 * k - shared)))


def bootstrap_ci(values, n_boot=5000, level=0.95, seed=0):
    """Percentile bootstrap interval for the mean (resampling chips)."""
    values = np.asarray(values, dtype=float)
    rng = np.random.RandomState(seed)
    means = values[rng.randint(0, len(values), (n_boot, len(values)))].mean(axis=1)
    tail = (1 - level) / 2 * 100
    return [float(np.percentile(means, tail)), float(np.percentile(means, 100 - tail))]


def aggregate(tops, k=TOP_K):
    """Combine several top-K lists: most frequently selected first, ties by mean rank."""
    freq, ranks = Counter(), {}
    for t in tops:
        for rank, s in enumerate(t):
            freq[s] += 1
            ranks.setdefault(s, []).append(rank)
    return sorted(freq, key=lambda s: (-freq[s], np.mean(ranks[s])))[:k]
