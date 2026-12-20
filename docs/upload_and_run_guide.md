# Upload and Run Guide

This guide shows how to move this project to the Linux GPU machine and run it.
It also shows how to run it on the Windows laptop.
Use simple English. One step at a time.

The project is on GitHub (private repository):

`https://github.com/Kebabist/CellDISECT-Research-Exploration`

Use GitHub to pull the code on Linux. The bundle file is an offline alternative.

## 0. What you need

- Windows laptop with the project at `D:\Disect\CellDISECT-Research-Exploration`.
- Linux GPU machine with NVIDIA driver and CUDA 12 support.
- Miniconda3 or Anaconda on the Linux machine.
- About 10 GB free disk on the Linux machine.
- Your GitHub account (user `Kebabist`) with access to the private repository.
- Optional offline file: `D:\Disect\CellDISECT-Research-Exploration.bundle`.

## 1. Pull the project on Linux from GitHub

Pick one way to log in to GitHub. HTTPS with a token is the easiest.

### Option A: HTTPS with a token

1. In GitHub, open Settings > Developer settings > Personal access tokens.
   Create a token that can read the repository contents.
   For a fine-grained token, give it read access to `Kebabist/CellDISECT-Research-Exploration`.
   For a classic token, use the `repo` scope.
2. On Linux, run:

```bash
mkdir -p ~/work
cd ~/work
git clone https://github.com/Kebabist/CellDISECT-Research-Exploration.git
```

3. When git asks for "Username", type `Kebabist`.
4. When git asks for "Password", paste the token. The text does not show.
5. Go into the folder and check the history:

```bash
cd CellDISECT-Research-Exploration
git log --oneline -3
```

Expected: `e805296 Link upload and run guide from README` as the top commit.

### Option B: SSH key

```bash
ssh-keygen -t ed25519 -C "you@example.com"
cat ~/.ssh/id_ed25519.pub
```

Add the public key in GitHub: Settings > SSH and GPG keys > New SSH key.
Then run:

```bash
mkdir -p ~/work
cd ~/work
git clone git@github.com:Kebabist/CellDISECT-Research-Exploration.git
cd CellDISECT-Research-Exploration
git log --oneline -3
```

## 2. Alternative: pull the project from the bundle (offline)

Use this only if the Linux machine has no GitHub access.

```bash
cd ~/work
git clone /path/to/CellDISECT-Research-Exploration.bundle CellDISECT-Research-Exploration
cd CellDISECT-Research-Exploration
git log --oneline -3
```

To make a fresh bundle on Windows (only if you changed the repo):

```bash
git -C D:/Disect/CellDISECT-Research-Exploration bundle create D:/Disect/CellDISECT-Research-Exploration.bundle --branches --tags
git bundle verify D:/Disect/CellDISECT-Research-Exploration.bundle
```

Do not copy `data/`, `tools/`, `checkpoints/`, `results/`, or `tmp/`.
These folders are large and are not in git.

## 3. Set up the environment on Linux

Run this from the repository root:

```bash
bash scripts/setup_linux.sh
```

This script does these things:
- Creates a conda env named `celldisect` with Python 3.10.
- Installs torch 2.1.2 with CUDA 12.1.
- Installs the locked Python packages.
- Installs CUDA JAX (optional; falls back to CPU if it fails).
- Runs `tools/verify_env.py`.

Activate the env for the next steps:

```bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate celldisect
```

Check the environment:

```bash
python tools/verify_env.py
```

Expected: exit code 0. Read the printed JSON. Confirm torch CUDA is available.

## 4. Download and verify the data on Linux

```bash
python src/download_data.py --data-dir data
python src/data_inspection.py --data-dir data
```

Expected from data inspection: all 17 checks match.
Expected files:
- `data/norman.h5ad` (about 2.2 GB)
- `data/genePT.pkl` (about 0.46 GB)

## 5. Run the tests on Linux

```bash
python -m pytest tests -q
```

Expected: 18 tests pass.

## 6. Run on Windows (smoke, optional)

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

Smoke run of notebook 03:

```bash
set CELLDISECT_RUN_TAG=smoke
tools/envs/celldisect/python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=2400 notebooks/03_independent_analysis.ipynb
```

Note: on Windows, `model.save()` fails with MemoryError. Use `CELLDISECT_SAVE_MODEL=0`.

## 7. Pilot run on Linux (10 epochs)

```bash
export CELLDISECT_RUN_TAG=pilot
export CELLDISECT_MAX_EPOCHS=10
jupyter nbconvert --to notebook --execute --inplace notebooks/02_perturbation_prediction_tutorial.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_independent_analysis.ipynb
```

Check the training info:

```bash
cat results/tables/runs/pilot/notebook02_train_info.json
```

Look for:
- `saved`: true
- `seconds_per_epoch`: a number

Compute the full-run time estimate: seconds_per_epoch times 1000.
If the estimate is more than 2 hours, stop and ask the user for authorization before the full run.

## 8. Full run on Linux (only after authorization)

```bash
export CELLDISECT_RUN_TAG=full
export CELLDISECT_MAX_EPOCHS=1000
jupyter nbconvert --to notebook --execute --inplace notebooks/02_perturbation_prediction_tutorial.ipynb
export CELLDISECT_RUN_TAG=full
jupyter nbconvert --to notebook --execute --inplace notebooks/03_independent_analysis.ipynb
```

This run can take hours. Keep the terminal open or use a background process.

## 9. Optional Kang notebook 01

```bash
python src/download_data.py --data-dir data --kang
jupyter nbconvert --to notebook --execute --inplace notebooks/01_basic_counterfactual_tutorial.ipynb
```

If the Kang file is not reachable, mark notebook 01 as UNVERIFIED or BLOCKED.

## 10. Copy outputs back to Windows

Copy only small files. Do not copy `data/`, `tools/`, `checkpoints/`, or raw logs.

Copy these:
- CSV and JSON tables under `results/tables/runs/<tag>/`
- PNG figures under `results/figures/runs/<tag>/`
- Executed notebooks under `notebooks/`

Put them in the same paths on the Windows project.

## 11. Update reports on Windows

Edit these files with the real numbers from the run:
- `reports/technical_report.md`
- `reports/final_research_summary.md`
- `docs/limitations.md`
- `README.md`

## 12. Commit and push changes

Push changes to GitHub so the Linux machine can pull them:

```bash
cd D:/Disect/CellDISECT-Research-Exploration
git add -A
git commit -m "Add full-run results and updated reports"
git push
```

On Linux, pull the new commits:

```bash
cd ~/work/CellDISECT-Research-Exploration
git pull
```

You can also rebuild the bundle on Windows:

```bash
git -C D:/Disect/CellDISECT-Research-Exploration bundle create D:/Disect/CellDISECT-Research-Exploration.bundle --branches --tags
git bundle verify D:/Disect/CellDISECT-Research-Exploration.bundle
```

## Evidence labels

Use these labels in all reports:
- PASSED: seen in our own run.
- FAILED: seen to fail in our own run.
- UNVERIFIED: not run or not checked.
- BLOCKED: cannot run now.

Numbers from the paper or from the authors' tutorial output are "author-reported".
They are not our evidence.

## Common problems

- Clone asks for a password and rejects it: use a token, not your GitHub password.
- `Permission denied (publickey)`: add the SSH public key to GitHub, or use HTTPS.
- Repo not found: the repo is private. Make sure you are logged in as `Kebabist`.
- `model.save()` MemoryError on Windows: use `CELLDISECT_SAVE_MODEL=0`. Test save on Linux.
- JAX CUDA install fails: CellDISECT still runs; JAX uses CPU.
- scipy or torch version mismatch: use `requirements-lock.txt`.
- Notebook timeout: raise `--ExecutePreprocessor.timeout`.
- Missing GenePT file: re-run `src/download_data.py`.
