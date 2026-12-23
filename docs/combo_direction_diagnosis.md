# Combo direction diagnosis (inference only)

Status: DONE (2026-12-22; checkpoint inference on the Linux GPU machine, commit `c02ff74`; gene-level follow-up added in commit `a2fb7ff`). Related files: `scripts/diagnose_combo_direction.py`, `scripts/gene_followup.py`, outputs in `results/tables/runs/full/combo_direction_diagnosis*` and `combo_diagnosis_gene_followup.csv`, summary figure `reports/fig_combo_direction.png`.

## Purpose

Explain why CellDISECT's combination predictions have weak direction accuracy compared with the additive single-gene baseline B3, and which genes drive the direction errors. The analysis uses inference only (no training) and the saved full-run checkpoint `checkpoints/full/notebook02_norman/model.pt` (about 0.9 GB, not tracked by git). It also tests whether model combos behave like simple sums of the model's own single-gene predictions.

## Method

- Scope: the 17 evaluated combinations (12 seen, 5 unseen) and the component single genes.
- Model predictions come from `predict_perturbations` with the notebook 02 control anchor (500 sampled control cells, seed 0). B3 is recomputed from training single-gene deltas with the same anchor (the B3 definition in `src/evaluation.py`; unseen components use the mean training single delta).
- True combo deltas are the held-out data deltas (`adata` minus the control anchor), as in notebook 03.
- Per combo, the script computes: model and B3 `pearson_delta`; top-20 DE overlap with the true delta; counts of missed true top-20 genes, false-positive genes (model top-20 genes that are not true top-20) and wrong-sign genes; and metrics of the model prediction against the sum of the model's own component single-gene deltas (relative norm and cosine).
- Gene-level tables: top 25 genes by squared error across combos (with false-positive and wrong-sign counts). `scripts/gene_followup.py` adds control expression, fraction of expressing control cells, CV, expression rank and a housekeeping-like flag for those genes.
- The script does not write a full per-gene ranking, to keep the outputs small.

## Consistency check against the committed notebook 03 tables

From `combo_direction_diagnosis_summary.json`: `max_abs_diff_pd_B3_vs_committed` = `0.0`; `max_abs_diff_pd_model_vs_committed` = `0.00960293` (`0.0096`). The B3 anchor agrees **exactly**, and `control_profile_max_abs_diff` = `0.0` (the 500 sampled control cells are identical). The model residual is **not** caused by control-cell sampling; it arises because `scvi/nn/_base_components.py:290` unconditionally calls `dist.rsample()` during `eval()` mode and upstream `predict_perturbation()` seeds only Python `random`, never PyTorch's RNG (see `docs/model_explanation.md` section 6). Per-combo diagnosis values can differ from the notebook 03 table by up to this residual; the per-perturbation tables quoted in the reports use notebook 03 values.

## How to rerun (Linux GPU machine, checkpoint present)

```bash
cd celldisect-baseline-audit
source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate celldisect
export CELLDISECT_RUN_TAG=full
python -m pytest tests -q
python scripts/diagnose_combo_direction.py
python scripts/gene_followup.py
```

The scripts cap PyTorch GPU memory at 50%, keep JAX on CPU and use 4 CPU threads. Runtime: a few minutes (data load plus inference for 17 combos and their component singles).

## Outputs (under `results/tables/runs/full/`)

- `combo_direction_diagnosis.csv`: 17 rows, one per combo (direction metrics, model vs B3, model vs sum of own singles, top-20 wrong-sign/missed/false-positive counts, missed and false-positive gene lists). About 10 KB.
- `combo_direction_diagnosis_top_genes.csv`: 25 rows, top genes by squared error across combos, with false-positive and wrong-sign counts. About 3 KB.
- `combo_direction_diagnosis_summary.json`: group means for seen/unseen/all combos, pairwise cosines between combo deltas, top error/false-positive/wrong-sign genes, and the consistency check against the committed full-run tables. About 15 KB.
- `combo_diagnosis_gene_followup.csv`: gene-level follow-up table for the top diagnosis genes.

Because `results/` is in `.gitignore`, the full-run outputs are added explicitly with `git add -f`.

## Main findings

See `reports/final_research_summary.md` section 8d and `reports/technical_report.md` section 9.5b for the tables and figures.

- Combo directions: the model's combo predictions are far from the true combo direction (full-gene cosine `0.3889` vs `0.9255` for B3; oracle `top20_de_cosine` is `0.8311` vs `0.9684`, `+0.4422` higher because genes are chosen by `|true delta|`) and overlap about 5 (`4.71`) of the 20 true top-20 DE genes (vs `13.35` for B3).
- Model vs its own additive sum: the model's combo prediction has a relative norm of about 0.44 of the sum of its own component single-gene deltas, and model combo predictions are more similar to each other (pairwise cosine 0.64) than true combos are (0.58).
- Gene errors: 12 of the top 25 error genes are false positives and 3 are wrong-sign genes (`HBZ` overlaps both). Of the 12 false-positive genes, 9 are low-expression, sparse and noisy and 3 are high-expression (`HBZ`, `HIST1H1C`, `HBG2`). `HBZ`, `HBG2`, and `HBE1` are authentic K562 erythroid markers rather than silent ectopic hallucinations, and `scripts/gene_followup.py:9,41` reads log-normalized `A.X` rather than raw counts (biasing CV and the heuristic "housekeeping-like" flag). Wrong-sign errors (15 events across 8 genes) are dominated by the S-phase histone gene `HIST1H4C` (`ENSG00000197061`: 8 wrong signs in the 14 combos where it is a true top-20 gene).
- Limits: inference-only diagnosis on one checkpoint and one split. The sparse-gene FP spikes are *consistent with* (but not yet causally re-scored on) upstream `celldisect==0.1.7` returning `px_cf.mu` instead of `px_cf.mean = (1 - pi) * mu` (`docs/model_explanation.md` section 6). All gene-level patterns are statistical associations, not demonstrated biological mechanisms.
