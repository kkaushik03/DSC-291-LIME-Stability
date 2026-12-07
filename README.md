# Same Chip, Different Story: How Stable Are LIME Explanations in Semiconductor Fail Prediction?

**Project type:** Demonstrating a failure mode for an explainability technique (LIME, Ribeiro et al. 2016)

## The idea in plain words
A chip factory uses AI to predict "this chip will FAIL its test" from hundreds of machine sensor readings.
Engineers ask LIME **"which sensor caused this?"** so they know which machine to fix.
We ask LIME the *same question about the same chip* several times and check whether the answer changes.

## Data and models
- **SECOM** (UCI): 1,567 chips, 590 sensors → **446 usable** after dropping sensors that are mostly missing or constant. Only 6.6% of chips fail.
- 70/30 train/test split. Two models:
  - Random forest: test AUC **0.69**
  - Logistic regression: test AUC **0.65**
- We explain **20 test chips** (10 that fail, 10 that pass). For each one we look at LIME's **top-5 sensors**.

## Experiments
| | What changes | Runs |
|---|---|---|
| A | Only the random seed (default settings) | 10 seeds × 20 chips × 2 models |
| B | Number of perturbed samples (500 → 10,000) | 5 seeds each |
| C | Kernel width (0.25× → 2× the default) | 5 seeds each |

**Metrics:**
- **Top-5 overlap:** average pairwise Jaccard between runs, where 1 means the same five sensors every time.
- **#1 agreement:** how often each run's #1 sensor matches the #1 sensor that came up most often.
- **LIME's local fit (R²).**

## Results
| Finding | Number |
|---|---|
| Top-5 overlap when only the seed changes (RF / LR) | **0.42 / 0.44** (fewer than half the sensors repeat) |
| Chips whose **#1 sensor changed** across 10 seeds (RF / LR) | **30% / 85%** |
| Different #1 sensors per chip, on average (LR) | **3.5** |
| Top-5 overlap at 500 samples vs. 10,000 samples | **0.08 → 0.55** |
| LIME's local fit (R²) at default settings | **≈ 0.05** (the simple surrogate barely matches the model) |
| Top-5 overlap across kernel widths (same seed) | **0.65** (the "right" answer depends on a setting) |

![](figures/fig1_seed_instability.png)
![](figures/fig4_example_chip.png)
![](figures/fig2_num_samples.png)
![](figures/fig3_kernel_width.png)

## Takeaways (the "report card")
1. **The random seed alone changes the answer.** For a typical chip, about 13 different sensors appear in the top 5 across 10 identical runs.
2. **More samples help, but even LIME's default isn't enough.** Overlap is still only about 0.4 at the 5,000-sample default and about 0.55 at 10,000.
3. **The #1 sensor is the most trustworthy part, but only for the random forest.** With logistic regression, the #1 sensor flips for most chips.
4. **Low R² is a warning sign.** With 446 sensors, LIME's simple linear model explains about 5% of the model's local behaviour, so its "reasons" are weakly grounded.
5. **Advice for engineers:** run LIME several times, report only sensors that keep showing up, use at least 10,000 samples, and check R² before trusting an explanation.

## Limitations
- We explained 20 chips per setting because of compute time. More chips would narrow the uncertainty.
- Both models are weak (AUC around 0.65–0.69, typical for SECOM). At the 0.5 threshold, the random forest predicts every chip as PASS (balanced accuracy 0.50). We explain the model's FAIL probability, so this doesn't affect the stability test.
- We used LIME's default quartile discretisation, which is why kernel widths of 1× and 2× behave almost the same.

## How to run
```bash
pip install -r requirements.txt
python run_experiments.py        # main LIME experiments A-D (~20-30 min) -> results/
python make_figures.py           # Figures 1-4 (seconds)
python extra_analysis.py         # combining runs + per-chip spread, Figure 5 (seconds)
python stability_extensions.py   # grouped sensors + SHAP comparison, Figures 6-7 (~6 min)
```
To draw Figures 1-3 from a saved summary instead (e.g. the Mac run used in the paper):
`python make_figures.py --summary results/summary_mac.json`

To redraw Figures 6-7 without re-running SHAP: `python stability_extensions.py --figures-only`.
For a quick test of the whole pipeline: `N_CHIPS=4 python run_experiments.py`.

See [ARCHITECTURE.md](ARCHITECTURE.md) for how the code fits together.

The final paper (ICML format) is in `paper/icml/` (`main.tex`, `main.pdf`).
`paper/icml_overleaf.zip` can be uploaded directly to Overleaf.
Older drafts: `paper/main.tex` (first article-style draft) and `paper/main_icml_before_simplify.tex`.
