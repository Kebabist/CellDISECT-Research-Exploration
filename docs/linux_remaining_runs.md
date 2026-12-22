# Remaining Linux runs before conclusion

Status: 2026-12-22. These are the runs that are still needed on the Linux GPU machine after the control-anchor fix (`7cf2cb0`) and the stats/report commits (`cd36acf`, `1a0b4e9`).

The full training runs (notebook 02, notebook 01) are done and stay valid. The anchor fix changes only how baselines are computed in `src/evaluation.py`. It does not change the trained model. So only inference and analysis steps remain.

## A. Needed runs (do these in order)

| # | Step | Needs training? | Time | Why |
|---|---|---|---|---|
| 1 | Pull `main`, back up notebooks, run tests | no | seconds | Get the anchor fix and the new scripts. |
| 2 | Re-run notebook 03 with tag `full` | no (loads saved checkpoint) | a few minutes | The anchor fix changes B1/B2/B3 and effect-size numbers. The committed tables still use the old anchor. |
| 3 | Run `scripts/stats_uncertainty.py` | no | seconds | Rebuild the stats tables from the new notebook 03 tables. |
| 4 | Run `scripts/diagnose_combo_direction.py` | no (loads saved checkpoint) | a few minutes | Combo failure diagnosis: direction error, top wrong genes, model vs sum of own singles. |
| 5 | Pack the outputs and send them back | no | seconds | Tables, notebook, figure and the paste block go back to Windows. |

### Copy-paste block

```bash
cd ~/work/CellDISECT-Research-Exploration
mkdir -p ~/pilot_backup
cp notebooks/02_perturbation_prediction_tutorial.ipynb notebooks/03_independent_analysis.ipynb ~/pilot_backup/
git status --short --branch
git pull --ff-only origin main
git log --oneline -3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate celldisect
export CELLDISECT_RUN_TAG=full
ls -l checkpoints/full/notebook02_norman/model.pt
mkdir -p logs
python -m pytest tests -q
```

Expected: top commit `1a0b4e9`, checkpoint present, 18 tests pass.

Notebook 03 rerun (step 2):

```bash
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=86400 notebooks/03_independent_analysis.ipynb 2>&1 | tee logs/full_notebook03_anchor_rerun.log
```

Stats tables (step 3):

```bash
python scripts/stats_uncertainty.py 2>&1 | tee logs/stats_uncertainty.log
```

Pack outputs (step 5):

```bash
tar -czf ~/notebook03_anchor_rerun.tar.gz \
  results/tables/runs/full/notebook03_baselines_long.csv \
  results/tables/runs/full/notebook03_baselines_wide.csv \
  results/tables/runs/full/notebook03_combined_per_perturbation.csv \
  results/tables/runs/full/notebook03_win_counts.csv \
  results/tables/runs/full/notebook03_method_comparison.csv \
  results/tables/runs/full/notebook03_model_grouped.csv \
  results/tables/runs/full/notebook03_effect_size.csv \
  results/tables/runs/full/notebook03_failure_analysis.csv \
  results/tables/runs/full/notebook03_summary.json \
  results/tables/runs/full/notebook03_stats_*.csv \
  notebooks/03_independent_analysis.ipynb \
  results/figures/runs/full/notebook03_effect_size_ratio.png
ls -lh ~/notebook03_anchor_rerun.tar.gz
```

Combo direction diagnosis (step 4):

```bash
python scripts/diagnose_combo_direction.py 2>&1 | tee logs/combo_direction_diagnosis.log
```

Then copy the block between `=== BEGIN PASTE BLOCK ===` and `=== END PASTE BLOCK ===` from `logs/combo_direction_diagnosis.log`. Send back the block and `~/notebook03_anchor_rerun.tar.gz`.

Consistency check in the paste block:

- `max_abs_diff_pd_model_vs_committed` must be close to 0. If it is not, stop and report the value.
- `max_abs_diff_pd_B3_vs_committed` must be close to 0 after the notebook 03 rerun. Before the rerun, a gap of up to about 0.02 is expected.

## B. Runs that are NOT needed

- Notebook 02 full training: not needed. The anchor fix does not change the model or the checkpoint.
- Notebook 01 Kang: not needed. Kang has no baseline anchor change.
- New pilot run: not needed. The full run already recorded the resource caps.

## C. Optional (not needed for conclusion)

- Clean-environment run of `scripts/setup_linux.sh` (still UNVERIFIED).
- Extra follow-ups: more random splits, more seen perturbations, B1/B3 baselines for Kang, a second cell line.

## D. After the Linux outputs come back (on Windows)

1. Copy the unpacked files into the same paths in `D:/Disect/CellDISECT-Research-Exploration`.
2. Run `tools/envs/celldisect/python.exe scripts/stats_uncertainty.py` if the stats tables were not sent back.
3. Update the numbers in the reports from the new tables: `reports/final_research_summary.md` (sections 8, 8b, 8c), `reports/technical_report.md` (sections 9.1-9.7), `reports/implementation_report.md` (sections 8.3, 11b), `README.md` and `docs/limitations.md`. Keep Kang unchanged.
4. Add the combo diagnosis results to the reports.
5. Commit and push. Rebuild and verify the bundle.
