"""Quick checks that the pipeline and metrics behave as the results assume.

  python -m pytest tests/      (or: python tests/test_pipeline.py)

Uses the saved results in results/, so run run_experiments.py first.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common import (RESULTS, aggregate, chance_jaccard, get_setup, jaccard,  # noqa: E402
                    load_lime_runs, stability_scores)


def test_cleaning_keeps_450_sensors():
    assert len(get_setup(20).features) == 450


def test_chips_match_saved_results():
    saved = set(pd.read_csv(os.path.join(RESULTS, "A_seeds.csv")).chip)
    S = get_setup(20)
    assert set(S.chips.tolist()) == saved
    assert S.y_te[S.chips].sum() == 10          # 10 FAIL and 10 PASS chips


def test_jaccard_known_values():
    assert jaccard("abcde", "abcde") == 1.0
    assert jaccard("abcde", "fghij") == 0.0
    assert jaccard("abcde", "abcdf") == 4 / 6


def test_chance_jaccard():
    assert abs(chance_jaccard(450) - 0.0057) < 1e-3
    assert chance_jaccard(5) == 1.0              # only one possible top-5 set


def test_stability_scores():
    s = stability_scores([list("abcde"), list("abcde"), list("fbcde")])
    assert s["n_distinct_top1"] == 2
    assert abs(s["top1_agree"] - 2 / 3) < 1e-12


def test_aggregate_tie_break_by_mean_rank():
    # every sensor appears once, so the order falls back to rank
    assert aggregate([list("abcde"), list("fghij")], k=3) == ["a", "f", "b"]
    # frequency beats rank
    assert aggregate([list("abcde"), list("zbcde")], k=2) == ["b", "c"]


def test_one_lime_run_reproduces_saved_row():
    from run_experiments import explain
    row = load_lime_runs("A").query("model == 'random_forest' and seed == 0").iloc[0]
    out = explain(("random_forest", int(row.chip), 0, 5000, 1.0))
    assert out["top"] == row.top
    assert np.isclose(out["r2"], row.r2)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
