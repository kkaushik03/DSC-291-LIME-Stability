# Architecture

This page shows how the code is laid out, how data moves through it, and which script makes which file.

## Pipeline

```
data/secom*.data
      │
      ▼
common.py ── load raw data, train/test split, clean (rules learned on train only),
             train 2 models, pick 20 test chips
      │
      ▼
run_experiments.py ──► results/all_runs.csv            (every LIME run: chip, seed, settings, top-5, R²)
   (~60-80 min)        results/A_seeds.csv ... E_equal_compute.csv   (per-chip stability scores)
                       results/summary.json            (averages + 95% intervals)
      │
      ├──► make_figures.py ─────────► figures/fig1-fig4
      │       (seconds)
      ├──► extra_analysis.py ───────► results/extra_summary.json, figures/fig5
      │       (seconds)
      └──► stability_extensions.py ─► results/extensions_summary.json, figures/fig6-fig7
              (~6 min, KernelSHAP)
                                              │
                                              ▼
                                  paper/icml/  (figures copied in, main.tex → main.pdf)
```

`run_experiments.py` is the only slow step that runs LIME. The other three scripts read its saved runs. `stability_extensions.py` also runs SHAP.

## Modules

| File | What it does |
|---|---|
| `common.py` | Shared code: paths, settings (`TOP_K = 5`), data loading, the train/test split, cleaning learned on the training chips only (590 → 450 sensors), the two models, chip selection, the stability metrics, the chance level, bootstrap intervals and the chart styles. `get_setup()` trains the models once per process and caches them, so importing a module doesn't trigger training. |
| `run_experiments.py` | `explain(job)` runs LIME once. `run_grid()` runs many LIME jobs in parallel processes. `per_chip()` turns the runs into per-chip stability scores. `main()` runs experiments A–E and writes `results/`, including test AUC with a bootstrap interval. |
| `make_figures.py` | Figures 1–4. `--summary results/summary_mac.json` draws Figures 1–3 from a saved summary. The paper uses this to show the Mac run. |
| `extra_analysis.py` | Combines m LIME runs into one answer and compares it with one run that has m × 5,000 samples, which costs the same (Figure 5). Also writes the per-chip spread and the FAIL vs PASS comparison (true labels). |
| `stability_extensions.py` | Measures stability on grouped "twin" sensors (Figure 6) and compares LIME with TreeSHAP, linear SHAP and KernelSHAP (Figure 7). `--figures-only` redraws the figures from the saved JSON. |

### Which SHAP is compared with what

| Comparison | Reference | Why |
|---|---|---|
| LIME vs SHAP (random forest) | path-dependent TreeSHAP | the standard exact SHAP for trees, no background needed |
| LIME vs SHAP (logistic regression) | linear SHAP, β·z on the log-odds | exact for linear models with independent features |
| KernelSHAP accuracy | interventional TreeSHAP on the same weighted k-means background | KernelSHAP estimates this exact quantity. SHAP is linear in the background, so the weighted background is a weighted sum of 10 single-centre explanations. |
| Two exact versions | path-dependent vs interventional TreeSHAP | shows how much the definition of SHAP alone changes the top 5 |

## Stability metrics (`common.py`)

| Function | Meaning |
|---|---|
| `jaccard(a, b)` | Overlap of two top-5 lists: 1 = same sensors, 0 = no sensors in common |
| `mean_pairwise_jaccard(lists)` | Average overlap over every pair of runs for one chip (**J** in the paper) |
| `top1_agreement(firsts)` | Share of runs whose #1 sensor is the most common #1 (**A**) |
| `stability_scores(tops)` | J, A and the number of different #1 sensors (**M**) for one chip |
| `aggregate(tops)` | Merges several runs: sensors picked most often come first, ties are broken by average rank |
| `chance_jaccard(d)` | Expected J of two random top-5 sets out of d sensors (exact, hypergeometric) |
| `bootstrap_ci(values)` | 95% percentile bootstrap interval for a mean, resampling chips |

LIME's `r2` is its own score: the weighted R² of its surrogate on the same perturbed samples it was fit on. That makes it an **in-sample**, optimistic measure of fidelity.

## Experiments

| | What changes | Model | Runs |
|---|---|---|---|
| A | random seed only (10 seeds) | both | 20 chips × 10 seeds × 2 models |
| B | number of samples 500 → 10,000 | random forest | 20 × 5 sizes × 5 seeds |
| C | kernel width 0.25× → 2× default | random forest | 20 × 4 widths × 5 seeds |
| D | width only, seed fixed (reuses C) | random forest | |
| E | one run with m × 5,000 samples (m = 2, 3, 5) | both | 20 × 3 sizes × 5 seeds × 2 models |

## Reproducibility

- Every random choice uses a fixed seed: the split and chip selection use seed 0, the models use `random_state=0`, and each LIME and KernelSHAP run uses its own seed.
- `requirements.txt` pins the exact library versions. Other versions can change random streams inside LIME, SHAP and scikit-learn, and so the exact numbers.
- Cleaning rules (which sensors to drop, fill values) are learned on the training chips only, so the test chips don't leak into the pipeline.
- `N_CHIPS=4 python run_experiments.py` does a quick test run. `KSHAP_NSAMPLES` changes the KernelSHAP budget. `RESULTS_DIR` and `FIGURES_DIR` send outputs somewhere else, for example for a test run.
- No warnings are silenced globally.
- Parallel workers rebuild the same setup or inherit it, so the results don't depend on how many CPU cores you have.
- `results/summary_mac.json` comes from the author's MacBook run of the earlier code version (446 sensors, cleaning on all chips). The submitted paper's Figures 1–3 use it. Everything in `results/` and `figures/` now comes from the current code.

## Known limitations (not changed in code)

- SECOM is in time order, and the failure rate drifts (13.5% in the first quarter vs 3–6% later). The split is random and stratified, not time-based.
- The random forest predicts no explained chip as FAIL at the 0.5 threshold. We explain P(FAIL), so stability is still measured, but "FAIL chip" means the true label.
- Top-5 lists rank sensors by absolute weight, so the sign (toward FAIL or PASS) is ignored.
- LIME (logistic regression) explains a probability, while linear SHAP explains log-odds.

## Paper

`paper/icml/main.tex` is the submitted ICML paper. Its numbers come from the earlier code version, before the audit fixes. The figures in `figures/` are newer and are not copied into `paper/icml/`. `paper/main.tex` and `paper/main_icml_before_simplify.tex` are older drafts.
