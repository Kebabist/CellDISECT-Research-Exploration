# Statistical methods note: uncertainty for model-vs-baseline gaps

Status: 2026-12-22. Uses only the existing full-run tables in `results/tables/runs/full/`. No training and no new inference.

## Script and inputs

Run:

```bash
python scripts/stats_uncertainty.py
```

Inputs: `notebook03_combined_per_perturbation.csv`, `notebook03_baselines_wide.csv`, `notebook03_effect_size.csv`.

Outputs:

- `notebook03_stats_model_vs_baseline_gaps.csv`: paired gaps for the model against B0, B1, B2 and B3.
- `notebook03_stats_model_vs_b3_gaps.csv`: model-vs-B3 gaps on combos only.
- `notebook03_stats_win_counts.csv`: win counts with intervals and tests.
- `notebook03_stats_combo_correlations.csv`: combo correlations with intervals and a permutation test.

## Paired gap and bootstrap interval

For each baseline, group and metric, pair the model and the baseline on the same perturbation. The gap is `model metric - baseline metric`. **A positive gap is better for `pearson_delta` and `top20_de_cosine`; a negative gap is better for `mse`.** *(Corrected 2026-12-23: an earlier revision inverted this sentence.)*

The 95% confidence interval is a percentile bootstrap interval for the mean gap. Resampling unit = perturbation (10,000 resamples, seed 0). B0 `pearson_delta` is NaN (zero delta), so it has no gap rows. B3 covers combos only (17 perturbations: 12 seen, 5 unseen).

## Paired test

The paired test is a two-sided Wilcoxon signed-rank test on the per-perturbation gaps. For win counts, the script also gives an exact two-sided sign test and a 95% Wilson interval.

## Post-hoc status and limits

- **Post-hoc exploratory addition:** The pre-run protocol (`docs/experiment_protocol.md` section 7) specified descriptive reporting without significance tests because unseen groups have `n=5`. `scripts/stats_uncertainty.py` was added *after* the full runs to quantify descriptive uncertainty on the fixed evaluation set; its p-values are exploratory and descriptive, **not** confirmatory hypothesis tests.
- **No multiple-comparison correction in the CSV outputs:** Across the 71 rows in `notebook03_stats_model_vs_baseline_gaps.csv`, **6 pairs (12 rows) are exact duplicates for `B3_additive`** (`seen` = `seen_combo`, `unseen` = `unseen_combo`), leaving **65 unique tests**. Applying Benjamini-Hochberg or Holm adjustments changes some borderline results (for example `B0 mse`), while the main losses vs `B1` (`pearson_delta`, `mse`) and `B3` (all 3 metrics) remain below `0.05` after Holm correction.
- **Shared-gene non-independence:** The 30 evaluated perturbations share genes and form **20 connected components**; the 17 combos form **12 components**; the 5 unseen combos form **4 components** (`FOXL2` appears in `FOXL2`, `FOXA3+FOXL2`, and `FOXA1+FOXL2`). Nominal perturbation-level tests therefore slightly overstate effective sample size (collapsing the 17 combos to 12 components still decisively favors `B3`).
- **Small-sample interval & symmetry limits:** With `n=5` in unseen groups, the smallest possible two-sided Wilcoxon/sign-test p-value is `0.0625`. Percentile bootstrap CIs under-cover at small `n`, and several gap distributions are skewed. For `B2_random_delta(mean_of_5)` on `top20_de_cosine`, alternative BCa intervals cross zero, and averaging 5 draws hides per-draw variance (mean wins across single draws `19.0/30` vs `22/30` for `mean_of_5`).
- **Single training seed and split:** These intervals capture only perturbation-set variation for one `seed=42` split and one training run — zero training-seed or split variance is represented.
