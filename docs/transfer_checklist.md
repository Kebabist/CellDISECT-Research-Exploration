# Transfer Checklist — Linux GPU Handoff

This file documents how to move this project to the Linux GPU machine and back.
The bundle that carries the repository is:

`D:\Disect\CellDISECT-Research-Exploration.bundle` (108 KB, git bundle, branch `main`)

## 1. Copy the bundle to the Linux machine

Copy only the bundle file. Do not copy `data/`, `tools/`, `checkpoints/`, `results/` or `tmp/`.

## 2. Clone and verify

```bash
git clone CellDISECT-Research-Exploration.bundle CellDISECT-Research-Exploration
cd CellDISECT-Research-Exploration
bash scripts/setup_linux.sh
python tools/verify_env.py
python src/download_data.py --data-dir data
python src/data_inspection.py
python -m pytest tests -q
```

Expected: verify script exit 0, data inspection all 17 checks match, 18 tests pass.

## 3. Pilot run (10 epochs)

```bash
export CELLDISECT_RUN_TAG=pilot CELLDISECT_MAX_EPOCHS=10
jupyter nbconvert --to notebook --execute --inplace notebooks/02_perturbation_prediction_tutorial.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_independent_analysis.ipynb
```

Check `results/tables/runs/pilot/notebook02_train_info.json` for `saved: true` and `seconds_per_epoch`.
Report the projected full-run time. Ask the user for authorization if it exceeds 2 hours.

## 4. Full run (only after authorization)

```bash
export CELLDISECT_RUN_TAG=full CELLDISECT_MAX_EPOCHS=1000
jupyter nbconvert --to notebook --execute --inplace notebooks/02_perturbation_prediction_tutorial.ipynb
export CELLDISECT_RUN_TAG=full
jupyter nbconvert --to notebook --execute --inplace notebooks/03_independent_analysis.ipynb
```

## 5. Optional Kang notebook 01

```bash
python src/download_data.py --data-dir data --kang
jupyter nbconvert --to notebook --execute --inplace notebooks/01_basic_counterfactual_tutorial.ipynb
```

If the Kang file is not reachable, mark notebook 01 as UNVERIFIED/BLOCKED.

## 6. Output-copy rules (Linux to Windows)

Copy back only small files:

- CSV and JSON tables under `results/tables/runs/<tag>/`
- PNG figures under `results/figures/runs/<tag>/`
- Executed notebooks under `notebooks/`

Do NOT copy back: `data/`, `tools/`, `checkpoints/` (model.pt is about 0.9 GB), `results/` raw logs, or the environment. Update `reports/technical_report.md`, `reports/final_research_summary.md`, `docs/limitations.md` and `README.md` with the real numbers, then commit and recreate the bundle.
