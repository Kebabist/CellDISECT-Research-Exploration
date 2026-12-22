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

For each baseline, group and metric, pair the model and the baseline on the same perturbation. The gap is `model metric - baseline metric`. A negative gap is better for `pearson_delta` and `top20_de_cosine`; a positive gap is better for `mse`.

The 95% confidence interval is a percentile bootstrap interval for the mean gap. Resampling unit = perturbation (10,000 resamples, seed 0). B0 `pearson_delta` is NaN (zero delta), so it has no gap rows. B3 covers combos only (17 perturbations: 12 seen, 5 unseen).

## Paired test

The paired test is a two-sided Wilcoxon signed-rank test on the per-perturbation gaps. For win counts, the script also gives an exact two-sided sign test and a 95% Wilson interval.

## Limits

No multiple-comparison correction. The evaluated perturbations are a fixed set, not a random sample. Intervals and p-values describe this set; treat them as descriptive. With n=5 in unseen groups, the smallest possible two-sided Wilcoxon p-value is 0.0625.
