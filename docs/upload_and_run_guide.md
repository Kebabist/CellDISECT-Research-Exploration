# Upload and Run Guide

This guide shows how to move this project to the Linux GPU machine and run it.
It also shows how to run it on the Windows laptop.
Use simple English. One step at a time.

## 0. What you need

- Windows laptop with the project at `D:\Disect\CellDISECT-Research-Exploration`.
- Linux GPU machine with NVIDIA driver and CUDA 12 support.
- Miniconda3 or Anaconda on the Linux machine.
- About 10 GB free disk on the Linux machine.
- The bundle file: `D:\Disect\CellDISECT-Research-Exploration.bundle`.

The project uses no remote repository. The bundle file is the upload package.

## 1. Check the local state (Windows)

Open a terminal in the project folder.

```bash
cd D:/Disect/CellDISECT-Research-Exploration
git status
git log --oneline -3
```

Expected: clean working tree, or only files you expect to be untracked.
If you see unexpected changes, stop and review them first.

## 2. Create the upload bundle (Windows)

Run this only if you changed code or docs and need a fresh bundle.

```bash
cd D:/Disect
git -C CellDISECT-Research-Exploration bundle create CellDISECT-Research-Exploration.bundle --branches --tags
```

Verify the bundle.

```bash
cd D:/Disect
git bundle verify CellDISECT-Research-Exploration.bundle
```

Expected: "The bundle contains these 1 ref(s)" and "The bundle records a complete history."

Do not copy `data/`, `tools/`, `checkpoints/`, `results/`, or `tmp/`.
These folders are large and are not in the bundle.

## 3. Copy the bundle to the Linux machine

Copy only this one file:

`D:\Disect\CellDISECT-Research-Exploration.bundle`

Use your normal file transfer tool (scp, rsync, USB, cloud drive).
Put it in a clean folder on the Linux machine, for example `~/work/`.

## 4. Clone the project on Linux

```bash
cd ~/work
git clone CellDISECT-Research-Exploration.bundle CellDISECT-Research-Exploration
cd CellDISECT-Research-Exploration
git log --oneline -3
```

Expected: the same 3 commits as on Windows.

## 5. Set up the environment on Linux

```bash
bash scripts/setup_linux.sh
```

This script does these things:
- Creates a conda env named `celldisect` with Python 3.10.
- Installs torch 2.1.2 with CUDA 12.1.
- Installs the locked Python packages.
- Installs CUDA JAX (optional; falls back to CPU if it fails).
- Runs `tools/verify_env.py`.

Activate the env for the next steps.

```bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate celldisect
```

Check the environment.

```bash
python tools/verify_env.py
```

Expected: exit code 0. Read the printed JSON. Confirm torch CUDA is available.

## 6. Download and verify the data on Linux

```bash
python src/download_data.py --data-dir data
python src/data_inspection.py --data-dir data
```

Expected from data inspection: all 17 checks match.
Expected files:
- `data/norman.h5ad` (about 2.2 GB)
- `data/genePT.pkl` (about 0.46 GB)

## 7. Run the tests on Linux

```bash
python -m pytest tests -q
```

Expected: 18 tests pass.

## 8. Run on Windows (smoke, optional)

On the Windows laptop, use the project Python, not the system Python.

```bash
tools/envs/celldisect/python.exe tools/verify_env.py
tools/envs/celldisect/python.exe src/data_inspection.py
tools/envs/celldisect/python.exe -m pytest tests -q
```

Smoke run of notebook 02 (2 epochs). This takes a few minutes.

```bash
set CELLDISECT_RUN_TAG=smoke
set CELLDISECT_MAX_EPOCHS=2
set CELLDISECT_SAVE_MODEL=0
tools/envs/celldisect/python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=2400 notebooks/02_perturbation_prediction_tutorial.ipynb
```

Smoke run of notebook 03.

```bash
set CELLDISECT_RUN_TAG=smoke
tools/envs/celldisect/python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=2400 notebooks/03_independent_analysis.ipynb
```

Note: on Windows, `model.save()` fails with MemoryError. Use `CELLDISECT_SAVE_MODEL=0`.

## 9. Pilot run on Linux (10 epochs)

```bash
export CELLDISECT_RUN_TAG=pilot
export CELLDISECT_MAX_EPOCHS=10
jupyter nbconvert --to notebook --execute --inplace notebooks/02_perturbation_prediction_tutorial.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_independent_analysis.ipynb
```

Check the training info.

```bash
cat results/tables/runs/pilot/notebook02_train_info.json
```

Look for:
- `saved`: true
- `seconds_per_epoch`: a number

Compute the full-run time estimate: seconds_per_epoch times 1000.
If the estimate is more than 2 hours, stop and ask the user for authorization before the full run.

## 10. Full run on Linux (only after authorization)

```bash
export CELLDISECT_RUN_TAG=full
export CELLDISECT_MAX_EPOCHS=1000
jupyter nbconvert --to notebook --execute --inplace notebooks/02_perturbation_prediction_tutorial.ipynb
export CELLDISECT_RUN_TAG=full
jupyter nbconvert --to notebook --execute --inplace notebooks/03_independent_analysis.ipynb
```

This run can take hours. Keep the terminal open or use a background process.

## 11. Optional Kang notebook 01

```bash
python src/download_data.py --data-dir data --kang
jupyter nbconvert --to notebook --execute --inplace notebooks/01_basic_counterfactual_tutorial.ipynb
```

If the Kang file is not reachable, mark notebook 01 as UNVERIFIED or BLOCKED.

## 12. Copy outputs back to Windows

Copy only small files. Do not copy `data/`, `tools/`, `checkpoints/`, or raw logs.

Copy these:
- CSV and JSON tables under `results/tables/runs/<tag>/`
- PNG figures under `results/figures/runs/<tag>/`
- Executed notebooks under `notebooks/`

Put them in the same paths on the Windows project.

## 13. Update reports on Windows

Edit these files with the real numbers from the run:
- `reports/technical_report.md`
- `reports/final_research_summary.md`
- `docs/limitations.md`
- `README.md`

## 14. Commit and rebuild the bundle (Windows)

Only do this if the user asks for a commit.

```bash
cd D:/Disect/CellDISECT-Research-Exploration
git add -A
git commit -m "Add full-run results and updated reports"
cd D:/Disect
git -C CellDISECT-Research-Exploration bundle create CellDISECT-Research-Exploration.bundle --branches --tags
git -C CellDISECT-Research-Exploration bundle verify CellDISECT-Research-Exploration.bundle
```

## 15. Optional: upload to GitHub

Do not do this without asking the user first.
If the user approves, create a private repository, then:

```bash
cd D:/Disect/CellDISECT-Research-Exploration
git remote add origin https://github.com/<user>/<repo>.git
git push -u origin main
```

Never push data, models, or the environment. Check `.gitignore` first.

## Evidence labels

Use these labels in all reports:
- PASSED: seen in our own run.
- FAILED: seen to fail in our own run.
- UNVERIFIED: not run or not checked.
- BLOCKED: cannot run now.

Numbers from the paper or from the authors' tutorial output are "author-reported".
They are not our evidence.

## Common problems

- `model.save()` MemoryError on Windows: use `CELLDISECT_SAVE_MODEL=0`. Test save on Linux.
- JAX CUDA install fails: CellDISECT still runs; JAX uses CPU.
- scipy or torch version mismatch: use `requirements-lock.txt`.
- Notebook timeout: raise `--ExecutePreprocessor.timeout`.
- Missing GenePT file: re-run `src/download_data.py`.
