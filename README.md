# Same Chip, Different Story: How Stable Are LIME Explanations in Semiconductor Fail Prediction?

**Project type:** Demonstrating a failure mode for an explainability technique (LIME, Ribeiro et al. 2016)

## The idea in plain words
A chip factory uses AI to predict "this chip will FAIL its test" from hundreds of machine sensor readings.
Engineers ask LIME **"which sensor caused this?"** so they know which machine to fix.
We ask LIME the *same question about the same chip* several times and check whether the answer changes.

## Data and models
- **SECOM** (UCI): 1,567 chips, 590 sensors → **450 usable** after dropping sensors that are mostly missing or constant. Only 6.6% of chips fail. Cleaning rules are learned on the training chips only.
- 70/30 stratified train/test split. Two models (test AUC with 95% bootstrap interval):
  - Random forest: **0.70** [0.60, 0.78]
  - Logistic regression: **0.66** [0.57, 0.75]
- We explain **20 test chips** (10 that fail, 10 that pass). For each one we look at LIME's **top-5 sensors**.

## Experiments
| | What changes | Runs |
|---|---|---|
| A | Only the random seed (default settings) | 10 seeds × 20 chips × 2 models |
| B | Number of perturbed samples (500 → 10,000) | 5 seeds each (random forest) |
| C | Kernel width (0.25× → 2× the default) | 5 seeds each (random forest) |
| D | Kernel width only, seed fixed | reuses C |
| E | One run with 2×, 3×, 5× the samples (equal-compute baseline) | 5 seeds each, both models |

**Metrics:**
- **Top-5 overlap (J):** average pairwise Jaccard between runs, where 1 means the same five sensors every time.
- **#1 agreement (A):** how often each run's #1 sensor matches the #1 sensor that came up most often.
- **LIME's local fit (R²):** LIME's own in-sample score, so it is an optimistic measure.

All averages are over 20 chips; brackets are 95% bootstrap intervals over chips.

## Results
| Finding | Random forest | Logistic regression |
|---|---|---|
| Top-5 overlap when only the seed changes | **0.42** [0.35, 0.49] | **0.39** [0.34, 0.44] |
| #1 agreement across 10 seeds | 0.85 | 0.62 |
| Chips whose **#1 sensor changed** across 10 seeds | **55%** | **100%** |
| Different #1 sensors per chip, on average | 2.2 | 3.5 |
| LIME's in-sample R² at default settings | 0.05 | 0.07 |

| Setting (random forest) | Top-5 overlap |
|---|---|
| 500 → 10,000 samples | **0.08 → 0.57** |
| Kernel width 0.25× → 2× (5 seeds each) | 0.44 → 0.41 |
| Across kernel widths, same seed | 0.63 |
| Chance level (two random top-5 sets of 450 sensors) | 0.006 |

| Is it fixable? | Random forest | Logistic regression |
|---|---|---|
| Combine 5 runs (vote) | 0.59 | 0.60 |
| **One run with 5× the samples (same compute)** | **0.68** | **0.66** |
| Count "twin" sensors as one (groups, abs Spearman r ≥ 0.5) | 0.47 | 0.41 |

| LIME vs SHAP (random forest, 5 seeds) | LIME | KernelSHAP |
|---|---|---|
| Top-5 overlap across seeds | 0.41 | **0.84** |
| #1 agreement | 0.90 | 0.95 |

| Do methods agree? (top-5 overlap) | |
|---|---|
| LIME vs TreeSHAP (random forest) | 0.15 |
| LIME vs linear SHAP (logistic regression) | 0.19 |
| KernelSHAP vs its exact target (interventional TreeSHAP, same background) | **0.87** |
| Path-dependent vs interventional TreeSHAP (two exact SHAP definitions) | 0.40 |

![](figures/fig1_seed_instability.png)
![](figures/fig4_example_chip.png)
![](figures/fig2_num_samples.png)
![](figures/fig3_kernel_width.png)
![](figures/fig5_aggregation.png)
![](figures/fig6_grouped_sensors.png)
![](figures/fig7_lime_vs_shap.png)

## Takeaways (the "report card")
1. **The random seed alone changes the answer.** Fewer than half of the top-5 sensors repeat between identical runs. For a typical chip, 15 different sensors appear in the top 5 across 10 runs.
2. **The #1 sensor is the most trustworthy part, but only for the random forest.** With logistic regression, the #1 sensor changed for every chip.
3. **It is not just "twin" sensors.** Counting highly correlated sensors as one group barely raises the overlap (0.42 → 0.47).
4. **More samples beat voting.** At the same compute, one LIME run with 5× the samples is more stable than combining 5 default runs.
5. **KernelSHAP is much more stable than LIME** and closely matches the exact SHAP value it estimates (0.87). LIME and SHAP still rarely agree on the top 5, partly because they define "importance" differently. Even the two exact SHAP definitions only overlap 0.40.
6. **Low R² is a warning sign.** LIME's simple model explains about 5% of the model's local behaviour, even when scored on its own samples.
7. **Advice for engineers:** don't trust one LIME run; use at least 10,000 samples (more beats voting), report only sensors that keep showing up, check R², and say which explainer and which SHAP definition you used.

## Limitations
- We explained 20 chips per setting because of compute time, so the intervals above are fairly wide.
- Both models are weak (AUC around 0.66–0.70, typical for SECOM). At the 0.5 threshold, the random forest predicts every explained chip as PASS. We explain the model's FAIL probability, so stability is still measured, but "FAIL chip" means the true label.
- SECOM is in time order and the failure rate drifts (13.5% in the first quarter vs 3–6% later). The split is random, not time-based.
- Top-5 lists rank sensors by absolute weight, so the sign (toward FAIL or PASS) is ignored.
- We used LIME's default quartile discretisation, which is why kernel widths of 1× and 2× behave almost the same.

## How to run
```bash
pip install -r requirements.txt
python run_experiments.py        # main LIME experiments A-E (~75 min on 4 cores) -> results/
python make_figures.py           # Figures 1-4 (seconds)
python extra_analysis.py         # combining runs + per-chip spread, Figure 5 (seconds)
python stability_extensions.py   # grouped sensors + SHAP comparison, Figures 6-7 (~3 min)
```
To draw Figures 1-3 from a saved summary instead (e.g. the earlier Mac run):
`python make_figures.py --summary results/summary_mac.json`

To redraw Figures 6-7 without re-running SHAP: `python stability_extensions.py --figures-only`.
For a quick test of the whole pipeline: `N_CHIPS=4 python run_experiments.py`.

See [ARCHITECTURE.md](ARCHITECTURE.md) for how the code fits together.

