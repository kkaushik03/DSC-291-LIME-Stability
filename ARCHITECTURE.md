# Architecture

This page shows how the code is laid out, how data moves through it, and which script makes which file.

## Pipeline

```
data/secom*.data
      │
      ▼
common.py ── load + clean data, train/test split, train 2 models, pick 20 test chips
      │
      ▼
run_experiments.py ──► results/all_runs.csv            (every LIME run: chip, seed, settings, top-5, R²)
   (~20-30 min)        results/A_seeds.csv ... D_across_widths.csv   (per-chip stability scores)
                       results/summary.json            (averages used in the paper)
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
| `common.py` | Shared code: paths, settings (`TOP_K = 5`), data loading and cleaning (590 → 446 sensors), the train/test split, the two models, chip selection, the stability metrics and the chart styles. `get_setup()` trains the models once per process and caches them, so importing a module doesn't trigger training. |
| `run_experiments.py` | `explain(job)` runs LIME once. `run_grid()` runs many LIME jobs in parallel processes. `per_chip()` turns the runs into per-chip stability scores. `main()` runs experiments A–D and writes `results/`. |
| `make_figures.py` | Figures 1–4. `--summary results/summary_mac.json` draws Figures 1–3 from a saved summary. The paper uses this to show the Mac run. |
| `extra_analysis.py` | Combines m LIME runs into one answer (Figure 5). Also writes the per-chip spread and the FAIL vs PASS comparison. |
| `stability_extensions.py` | Measures stability on grouped "twin" sensors (Figure 6) and compares LIME with TreeSHAP, linear SHAP and KernelSHAP (Figure 7). `--figures-only` redraws the figures from the saved JSON. |

## Stability metrics (`common.py`)

| Function | Meaning |
|---|---|
| `jaccard(a, b)` | Overlap of two top-5 lists: 1 = same sensors, 0 = no sensors in common |
| `mean_pairwise_jaccard(lists)` | Average overlap over every pair of runs for one chip (**J** in the paper) |
| `top1_agreement(firsts)` | Share of runs whose #1 sensor is the most common #1 (**A**) |
| `stability_scores(tops)` | J, A and the number of different #1 sensors (**M**) for one chip |
| `aggregate(tops)` | Merges several runs: sensors picked most often come first, ties are broken by average rank |

## Experiments

| | What changes | Model | Runs |
|---|---|---|---|
| A | random seed only (10 seeds) | both | 20 chips × 10 seeds × 2 models |
| B | number of samples 500 → 10,000 | random forest | 20 × 5 sizes × 5 seeds |
| C | kernel width 0.25× → 2× default | random forest | 20 × 4 widths × 5 seeds |
| D | width only, seed fixed (reuses C) | random forest | |

## Reproducibility

- Every random choice uses a fixed seed: the split and chip selection use seed 0, the models use `random_state=0`, and each LIME and KernelSHAP run uses its own seed.
- `N_CHIPS=4 python run_experiments.py` does a quick test run. `KSHAP_NSAMPLES` changes the KernelSHAP budget.
- Parallel workers rebuild the same setup or inherit it, so the results don't depend on how many CPU cores you have.
- `results/summary_mac.json` comes from the author's MacBook run. The paper's numbers for Figures 1–3 come from it. Everything else comes from the files in `results/`.

## Paper

`paper/icml/main.tex` is the final ICML paper. Copy updated figures into `paper/icml/` before you compile it. `paper/main.tex` and `paper/main_icml_before_simplify.tex` are older drafts.
