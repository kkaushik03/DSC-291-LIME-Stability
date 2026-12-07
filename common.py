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
RESULTS = os.path.join(HERE, "results")
FIGURES = os.path.join(HERE, "figures")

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
    path = os.path.join(FIGURES, name)
    fig.savefig(path, **kwargs)
    print("saved", os.path.relpath(path, HERE))


# ------------------------------------------------------------------ data
def load_secom():
    """SECOM sensors (cleaned) and labels (1 = FAIL, 0 = PASS)."""
    X = pd.read_csv(os.path.join(DATA, "secom.data"), sep=r"\s+", header=None)
    X.columns = [f"sensor_{i}" for i in range(X.shape[1])]
    y = pd.read_csv(os.path.join(DATA, "secom_labels.data"), sep=" ",
                    header=None, usecols=[0])[0]
    y = (y == 1).astype(int).values
    X = X.loc[:, X.isna().mean() < 0.5]   # drop sensors missing in >= half the chips
    X = X.fillna(X.median())              # fill remaining gaps with the median
    X = X.loc[:, X.std() > 1e-8]          # drop sensors that never change
    return X, y


def split(X, y):
    from sklearn.model_selection import train_test_split
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SPLIT_SEED)


def build_models():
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
        self.X, self.y = load_secom()
        self.X_tr, self.X_te, self.y_tr, self.y_te = split(self.X, self.y)
        self.features = list(self.X.columns)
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
    X, y = load_secom()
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
    return float(np.mean([jaccard(a, b) for a, b in itertools.combinations(lists, 2)]))


def top1_agreement(firsts):
    """Share of runs that agree with the most common #1 item."""
    return Counter(firsts).most_common(1)[0][1] / len(firsts)


def stability_scores(tops):
    """Overlap J, #1 agreement A and number of different #1 sensors M for one chip."""
    firsts = [t[0] for t in tops]
    return dict(jaccard=mean_pairwise_jaccard(tops), top1_agree=top1_agreement(firsts),
                n_distinct_top1=len(set(firsts)))


def aggregate(tops, k=TOP_K):
    """Combine several top-K lists: most frequently selected first, ties by mean rank."""
    freq, ranks = Counter(), {}
    for t in tops:
        for rank, s in enumerate(t):
            freq[s] += 1
            ranks.setdefault(s, []).append(rank)
    return sorted(freq, key=lambda s: (-freq[s], np.mean(ranks[s])))[:k]
