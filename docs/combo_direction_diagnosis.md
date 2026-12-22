# Combo direction diagnosis (inference only)

Status: DONE (2026-12-22). The combo direction diagnosis ran on the Linux GPU machine and the results were pushed to `origin/main` as commit `c78c6e8` (`Add full-run combo direction diagnosis results`): 3 output files under `results/tables/runs/full/`. The checkpoint `checkpoints/full/notebook02_norman/model.pt` exists only on the Linux GPU machine (about 0.9 GB, not tracked by git). The Windows laptop has only about 2.4 GB free RAM, too little for the checkpoint and data, so the run itself is not re-run here.

Consistency check against the committed full-run tables (from `combo_direction_diagnosis_summary.json`): `max_abs_diff_pd_B3_vs_committed` = 0.0; `max_abs_diff_pd_model_vs_committed` = 0.0096 (small residual from inference sampling; the model's `predict_perturbations` uses 500 sampled control cells and is not bitwise deterministic across runs). The anchor is correct; the model residual is sampling noise, not an anchor error.

Purpose: explain why CellDISECT combo predictions have weak direction accuracy compared with the additive baseline B3, and which genes drive the direction errors. The script uses inference only (no training) and the saved full-run checkpoint. It also tests whether model combos behave like simple sums of the model's own single-gene predictions.

## Run on the Linux GPU machine

First pull the commit that adds this script, then run:

```bash
cd ~/work/CellDISECT-Research-Exploration
git pull --ff-only origin main
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate celldisect
export CELLDISECT_RUN_TAG=full
ls -l checkpoints/full/notebook02_norman/model.pt
mkdir -p logs
python scripts/diagnose_combo_direction.py 2>&1 | tee logs/combo_direction_diagnosis.log
```

The script caps PyTorch GPU memory at 50% (same default as the notebooks), keeps JAX on CPU and uses 4 CPU threads. Expected time: a few minutes (data load plus inference for 17 combos and their component singles).

## Outputs (under `results/tables/runs/full/`, gitignored)

All outputs are small:

- `combo_direction_diagnosis.csv`: 17 rows, one per combo (direction metrics, model vs B3, model vs sum of own singles, top-20 wrong-sign/missed/false-positive counts, missed and false-positive gene lists). About 10 KB.
- `combo_direction_diagnosis_top_genes.csv`: 25 rows, top genes by squared error across combos, with false-positive and wrong-sign counts. About 3 KB.
- `combo_direction_diagnosis_summary.json`: group means for seen/unseen/all combos, pairwise cosine values between combo deltas, top error/false-positive/wrong-sign genes, and the consistency check against the committed full-run tables. About 15 KB.

The script does not write a per-gene file or a full gene ranking, to keep the outputs small.

## Send the result back

Paste the block between `=== BEGIN PASTE BLOCK ===` and `=== END PASTE BLOCK ===` from the log, or copy the three small output files to Windows. The numbers then go into `reports/final_research_summary.md`, `reports/technical_report.md` and `reports/implementation_report.md`.

## Consistency check

- `max_abs_diff_pd_model_vs_committed` should be close to 0. If it is not, stop and report the value: checkpoint inference differs from the notebook 03 run.
- `max_abs_diff_pd_B3_vs_committed` should be close to 0 only if notebook 03 was re-run after the baseline control anchor fix. If the committed table still uses the old all-control anchor, a difference of up to about 0.02 is expected.
