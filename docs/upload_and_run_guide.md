# Upload and Run Guide

This guide shows how to move this project to the Linux GPU machine and run it.
It also shows how to run it on the Windows laptop.
Use simple English. One step at a time.

Status (2026-12-22): the full runs (notebooks 02, 03 and 01, tag `full`) are done on the Linux machine, and the results are committed in the repository. This guide stays valid for a rerun or a new machine.

The project is on GitHub (private repository):

`https://github.com/Kebabist/CellDISECT-Research-Exploration`

Use GitHub to pull the code on Linux. The bundle file is an offline alternative.

## 0. What you need

- Windows laptop with the project at `D:\Disect\CellDISECT-Research-Exploration`.
- Linux GPU machine with NVIDIA driver and CUDA 12 support.
- Miniconda3 or Anaconda on the Linux machine.
- About 15 GB free disk on the Linux machine (environment, data, checkpoint).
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

Expected: a list of commits. The top line is the newest commit on `main` (for example
`Describe the bundle without a size and commit the Kang plan`).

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

## 1b. Update an existing clone on Linux

If the Linux machine already has an old clone, update it first. The old notebooks contain the local executed outputs.
The back-up step keeps them. Do not reset the notebooks (`git checkout -- notebooks/` or `git reset --hard`).
`checkpoints/` is not tracked by git, so the pull does not touch it.

```bash
cd ~/work/CellDISECT-Research-Exploration
mkdir -p ~/pilot_backup
cp notebooks/02_perturbation_prediction_tutorial.ipynb notebooks/03_independent_analysis.ipynb ~/pilot_backup/
git status --short --branch
git fetch origin main
git log --oneline HEAD..origin/main
git pull --ff-only origin main
git log --oneline -3
git rev-parse --short HEAD origin/main
ls tools/verify_env.py
```

Expected: `HEAD` and `origin/main` print the same short hash, at least `da562cf` (Update reports and docs with full-run results), and `tools/verify_env.py` exists.
Commit `da562cf` changes only reports, docs, `README.md` and `src/download_data.py`. It changes no notebook, so the local notebook outputs stay.
If `git pull --ff-only` fails, do not reset the notebooks. Run `git status --short` and check which file has local changes.
If the clone came from the bundle, set GitHub as `origin` first (section 2).

## 2. Alternative: pull the project from the bundle (offline)

Use this only if the Linux machine has no GitHub access.

The bundle must include `HEAD`. A bundle made without `HEAD` clones as an empty
folder with this warning: `remote HEAD refers to nonexistent ref`.
Make the bundle on Windows with the `HEAD` argument shown below.

Copy the bundle file to the Linux machine, then run:

```bash
mkdir -p ~/work
cd ~/work
git clone /path/to/CellDISECT-Research-Exploration.bundle CellDISECT-Research-Exploration
cd CellDISECT-Research-Exploration
git log --oneline -3
git status
```

Expected: the top commit is the newest one, and `git status` shows no changes.
A clone from a bundle sets `origin` to the bundle file.
To pull new commits from GitHub later, point `origin` to GitHub:

```bash
git remote set-url origin https://github.com/Kebabist/CellDISECT-Research-Exploration.git
```

To make a fresh bundle on Windows (only if you changed the repo):

```bash
git -C D:/Disect/CellDISECT-Research-Exploration bundle create D:/Disect/CellDISECT-Research-Exploration.bundle HEAD --branches --tags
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
- Creates a conda env named `celldisect` with Python 3.10 (or reuses it if it exists).
- Installs torch 2.1.2 with CUDA 12.1.
- Installs the locked Python packages (includes Jupyter, nbconvert, pytest, gdown, and jax 0.4.23 on CPU).
- Keeps JAX on CPU. CellDISECT does not run JAX compute, so CUDA JAX is not needed.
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

Expected: exit code 0, `"ok": true`, and `"torch_cuda_available": true`.
Read the printed JSON. `jax_devices` shows the CPU (for example `TFRT_CPU_0`). This is expected.

Then check the package versions:

```bash
python -m pip check
python -c "import numpy, scipy; print(numpy.__version__, scipy.__version__)"
```

Expected: `No broken requirements found.` and `1.26.4 1.12.0`.
If the old environment has numpy 2.x or scipy 1.15 (from the old CUDA JAX install), run `bash scripts/setup_linux.sh` again.
It reuses the env and reinstalls the locked packages.

Note on JAX: the old command `pip install -U "jax[cuda12_pip]==0.4.23"` is wrong for this lock.
pip reads the extra as `cuda12-pip` (jax 0.4.23 defines `cuda12_pip`), so the extra can be skipped.
`-U` then upgrades numpy to 2.x and scipy to 1.15, and installs cuDNN 9 with a jaxlib built for cuDNN 8.9.
That breaks the pinned environment (numpy 1.26.4, scipy 1.12.0, anndata 0.10.8).
Do not run it. `scripts/setup_linux.sh` does not install CUDA JAX.

## 3b. Protect the Linux desktop (shared GPU)

The GPU can also drive the desktop. A process that takes all GPU memory can freeze the desktop,
and a remote desktop connection can drop. The notebooks now limit their own resource use:

- PyTorch GPU memory is capped at 50% of total VRAM (`CELLDISECT_GPU_MEMORY_FRACTION`, default `0.5`).
- JAX runs on CPU (`JAX_PLATFORMS=cpu`) and does not preallocate GPU memory.
- PyTorch uses at most 4 CPU threads (`CELLDISECT_CPU_THREADS`, default `4`).
- `tools/verify_env.py` runs only tiny checks (a few MB of VRAM).

Before a run, open a second terminal or SSH session and check the free memory:

```bash
nvidia-smi
free -h
```

Rules:
- Run the pilot first. Do not start the full run until the pilot finishes and the user authorizes it.
- Keep about 2 GB VRAM and 8 GB RAM free for the desktop.
- Run long jobs in `tmux` or with `nohup`, so a disconnect does not stop them.
- To watch GPU use during a run: `nvidia-smi --query-gpu=memory.used,memory.total --format=csv -l 5`.
- If training stops with CUDA out of memory, check `nvidia-smi` for other GPU apps and close them.
  Raise the cap only if the desktop has enough free VRAM (for example `export CELLDISECT_GPU_MEMORY_FRACTION=0.7`).
- These limits lower the risk. They do not give a guarantee. Test with the pilot first.

## 4. Download and verify the data on Linux

```bash
python src/download_data.py --data-dir data
python src/data_inspection.py --data-dir data
```

Expected from data inspection: all 17 checks match.
Expected files after download and unpack:
- `data/norman/perturb_processed.h5ad` (about 2.2 GB)
- `data/GenePT_gene_embedding_ada_text.pickle` (about 0.46 GB)
- `data/norman.zip`, `data/GenePT_emebdding_v2.zip` (the downloaded archives)

## 5. Run the tests on Linux

```bash
python -m pytest tests -q
```

Expected: 18 tests pass.

## 6. Run on Windows (smoke, optional)

On the Windows laptop, use the project Python, not the system Python.
These commands are for Git Bash. In cmd.exe, use `set NAME=value` instead of `export`.

```bash
tools/envs/celldisect/python.exe tools/verify_env.py
tools/envs/celldisect/python.exe src/data_inspection.py
tools/envs/celldisect/python.exe -m pytest tests -q
```

Smoke run of notebook 02 (2 epochs). This takes a few minutes.

```bash
export CELLDISECT_RUN_TAG=smoke
export CELLDISECT_MAX_EPOCHS=2
export CELLDISECT_SAVE_MODEL=0
tools/envs/celldisect/python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=2400 notebooks/02_perturbation_prediction_tutorial.ipynb
```

Smoke run of notebook 03:

```bash
export CELLDISECT_RUN_TAG=smoke
tools/envs/celldisect/python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=2400 notebooks/03_independent_analysis.ipynb
```

Notes:
- On Windows, `model.save()` fails with MemoryError. Use `CELLDISECT_SAVE_MODEL=0`.
- Without a saved checkpoint, notebook 03 skips the effect-size check and prints a message.

## 7. Pilot run on Linux (10 epochs)

```bash
export CELLDISECT_RUN_TAG=pilot
export CELLDISECT_MAX_EPOCHS=10
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=86400 notebooks/02_perturbation_prediction_tutorial.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=86400 notebooks/03_independent_analysis.ipynb
```

Check the training info:

```bash
cat results/tables/runs/pilot/notebook02_train_info.json
```

Look for:
- `saved`: true
- `seconds_per_epoch`: a number
- `gpu_memory_fraction`: 0.5 (new notebooks only; absent in the first pilot)
- `jax_platform`: `cpu` (new notebooks only; absent in the first pilot)

Notebook 03 loads the saved checkpoint for the effect-size check.
If `results/tables/runs/pilot/notebook03_effect_size.csv` exists, model save and load worked.
Check with `ls results/tables/runs/pilot/`.

Compute the full-run time estimate: seconds_per_epoch times 1000.
This is an upper bound; early stopping can stop before 1000 epochs.
If the estimate is more than 2 hours, stop and ask the user for authorization before the full run.

First pilot result (2026-12-21, old clone without caps, already done):
- 10 epochs in 79.8 s (7.9769 s per epoch) on a GTX 1080 Ti (11.7 GB VRAM).
- `saved: true`, `reloaded: false`. Notebook 03 ran; `notebook03_effect_size.csv` is not confirmed yet.
- Full-run projection: 2 h 13 min upper bound; about 1 h 16 min if early stopping at epoch 568.
- The user authorized the full run. Full run result (2026-12-21, caps active): early stop at epoch 570, 4,579.95 s, 8.03 s/epoch, `saved: true`, `gpu_memory_fraction: 0.5`, `jax_platform: "cpu"`.

## 8. Full run on Linux in tmux (done 2026-12-21; use for a rerun)

### 8.1 Check the code, env and memory (outside tmux)

```bash
cd ~/work/CellDISECT-Research-Exploration
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate celldisect
git log --oneline -1                      # expect the newest commit on main
which python                              # expect .../envs/celldisect/bin/python
python tools/verify_env.py                # expect "ok": true
nvidia-smi                                # check free VRAM
free -h                                   # check free RAM
```

Keep about 2 GB VRAM and 8 GB RAM free for the desktop.

Notebook 02 loads an old checkpoint instead of training. Check for one:

```bash
ls checkpoints/full/notebook02_norman 2>/dev/null && echo "OLD CHECKPOINT FOUND" || echo "no old full checkpoint"
```

If you see `OLD CHECKPOINT FOUND` and it holds an old or incomplete model, remove it:
`rm -rf checkpoints/full/notebook02_norman`.

### 8.2 Start the full run in tmux

```bash
tmux new -s celldisect_full
```

Inside tmux:

```bash
cd ~/work/CellDISECT-Research-Exploration
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate celldisect
export CELLDISECT_RUN_TAG=full
export CELLDISECT_MAX_EPOCHS=1000
export CELLDISECT_GPU_MEMORY_FRACTION=0.5
export CELLDISECT_CPU_THREADS=4
mkdir -p logs
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=86400 notebooks/02_perturbation_prediction_tutorial.ipynb 2>&1 | tee logs/full_notebook02.log
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=86400 notebooks/03_independent_analysis.ipynb 2>&1 | tee logs/full_notebook03.log
```

- `0.5` and `4` are the default caps. You can omit those two lines.
- Notebook 03 needs the model and metrics from notebook 02. Run it only after notebook 02 finishes.

Detach from tmux: press `Ctrl+B`, then `D`. The run keeps going.
Reattach: `tmux attach -t celldisect_full`.

### 8.3 Monitor in a second terminal (or SSH session)

GPU memory and use, every 5 s:

```bash
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv -l 5
```

Or `watch -n 5 nvidia-smi`.

CPU and RAM:

```bash
watch -n 5 free -h
top -u "$USER"          # press q to quit
```

Python processes (CPU %, memory %, elapsed time):

```bash
watch -n 5 "ps -o pid,pcpu,pmem,etime,cmd -C python"
```

Run progress:

```bash
ls -l logs/full_notebook02.log      # grows while it runs
tail -n 20 logs/full_notebook02.log
```

Expected memory use: about 50% of VRAM at most (about 5.8 GB on the 11.7 GB GTX 1080 Ti).
Keep about 2 GB VRAM free for the desktop.

### 8.4 After the run

```bash
tmux attach -t celldisect_full
cat results/tables/runs/full/notebook02_train_info.json
ls results/tables/runs/full/ results/figures/runs/full/
```

Look for `epochs_run`, `elapsed_seconds`, `seconds_per_epoch`, `saved: true`,
`gpu_memory_fraction: 0.5`, `jax_platform: "cpu"`.
Check that `results/tables/runs/full/notebook03_effect_size.csv` exists.

If training stops with CUDA out of memory: close other GPU apps. If the desktop has enough free VRAM, raise the cap and rerun:

```bash
export CELLDISECT_GPU_MEMORY_FRACTION=0.7
```

If notebook 02 must retrain, delete `checkpoints/full/notebook02_norman` first.

## 9. Optional Kang notebook 01

### 9.1 Check the Kang file before notebook 01

The Kang file is Google Drive id `1z8gGKQ6oDoi2blCU2IVihKA38h5fORRp`. The target is `data/kang_normalized_hvg.h5ad`.

Quick reachability check. Look for HTTP 200. An HTML page with `Quota exceeded` or `Sign in` means the file is not reachable.

```bash
curl -sIL "https://drive.google.com/uc?export=download&id=1z8gGKQ6oDoi2blCU2IVihKA38h5fORRp" | head -n 20
```

Download with the project script (uses `gdown` from the lock) and validate the file:

```bash
python src/download_data.py --data-dir data --kang
ls -lh data/kang_normalized_hvg.h5ad
python -c "import h5py; f=h5py.File('data/kang_normalized_hvg.h5ad','r'); print(list(f.keys()))"
python -c "import anndata as ad; a=ad.read_h5ad('data/kang_normalized_hvg.h5ad', backed='r'); print(a.shape); print(list(a.obs.columns)); print(list(a.layers.keys()))"
```

Expected: `present: data/kang_normalized_hvg.h5ad`; shape about 13,576 cells x 5,000 genes; `cell_type` and `condition` in `obs`; a `split_CD14 Mono` column; `counts` in `layers`.

### 9.2 Record the result

Result on 2026-12-21: `gdown --kang` failed with `download() got an unexpected keyword argument 'fuzzy'` (gdown 7.0.0).
The Kang file was obtained by a separate download and checked: `kang_normalized_hvg.h5ad`, 544,912,376 bytes,
SHA256 `f04d4d31cc5ff56588e34cb305cdf52b3eddaad273192857a95dd7f5bea1c437`. It is recorded in `data/CHECKSUMS.md`.
The script now retries `gdown.download` without `fuzzy` on `TypeError` (fix UNVERIFIED on Linux).
If the curl check returns an error page, the script prints `Kang file NOT available`, or the file fails the h5ad checks: record notebook 01 as BLOCKED with the exact message, command and date in `docs/environment_report.md` and the evidence ledgers. Do not swap in a different Kang file from another source without recording it as a deviation in `docs/reproducibility.md` section 5.

### 9.3 Run notebook 01

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=86400 notebooks/01_basic_counterfactual_tutorial.ipynb
```

Start with tag `pilot` (10 epochs). Use tag `full` only after the time estimate and user approval.
Notebook 01 also reads `CELLDISECT_RUN_TAG` and `CELLDISECT_MAX_EPOCHS`.
Export them if the shell does not keep them from step 8.
If the Kang file is not reachable, mark notebook 01 as UNVERIFIED or BLOCKED.

## 10. Copy outputs back to Windows

Copy only small files. Do not copy `data/`, `tools/`, `checkpoints/`, or raw logs.

Copy these:
- CSV and JSON tables under `results/tables/runs/<tag>/`
- PNG figures under `results/figures/runs/<tag>/`
- Executed notebooks under `notebooks/`

Put them in the same paths on the Windows project.
Note: `results/` is in `.gitignore`. Git does not track these files by default (see step 12).

## 11. Update reports on Windows

Done on 2026-12-22: the full-run numbers are in these files. Update them again after a new run:
- `reports/technical_report.md`
- `reports/final_research_summary.md`
- `reports/implementation_report.md`
- `docs/limitations.md`
- `README.md`

## 12. Commit and push changes

Push changes to GitHub so the Linux machine can pull them:

```bash
cd D:/Disect/CellDISECT-Research-Exploration
git add -A
git status
git commit -m "Add full-run results and updated reports"
git push
```

`git add -A` adds the executed notebooks and your report edits.
It does not add files under `results/`, because `results/` is in `.gitignore`.
To also push the small result tables and figures from the full run:

```bash
git add -f results/tables/runs/full results/figures/runs/full
```

Never add checkpoints or data files to git.

On Linux, pull the new commits:

```bash
cd ~/work/CellDISECT-Research-Exploration
git pull --ff-only origin main
```

If the Linux repo was cloned from the bundle, set the GitHub remote once first
(see section 2):

```bash
git remote set-url origin https://github.com/Kebabist/CellDISECT-Research-Exploration.git
```

You can also rebuild the bundle on Windows (must include `HEAD`):

```bash
git -C D:/Disect/CellDISECT-Research-Exploration bundle create D:/Disect/CellDISECT-Research-Exploration.bundle HEAD --branches --tags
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
- Bundle clone gives an empty folder (`remote HEAD refers to nonexistent ref`):
  rebuild the bundle with `HEAD` (section 2) and clone again.
- `git pull` on Linux fails after a bundle clone: `origin` points to the bundle file.
  Run `git remote set-url origin https://github.com/Kebabist/CellDISECT-Research-Exploration.git`.
- `model.save()` MemoryError on Windows: use `CELLDISECT_SAVE_MODEL=0`. Test save on Linux.
- JAX install warning or CUDA JAX error: not needed. The lock keeps `jax==0.4.23` on CPU; CellDISECT runs no JAX compute. Do not install `jax[cuda12_pip]`.
- `can't open file .../tools/verify_env.py`: the clone is old (this file was not tracked before). Back up the notebooks, then run `git pull --ff-only origin main` (section 1b).
- `git pull --ff-only` fails because of local changes: save the notebooks, run `git status --short`, and check which file has local changes. Do not reset the notebooks (section 1b).
- `pip check` reports numpy or scipy conflicts: the old CUDA JAX install changed the versions. Run `bash scripts/setup_linux.sh` again to reinstall the locked packages.
- `verify_env.py` prints `"ok": false`: read the `problems` list in the output.
- CUDA out of memory during training: check `nvidia-smi` for other GPU apps. The default cap is 0.5 of total VRAM. Raise it only if the desktop has enough free VRAM.
- scipy or torch version mismatch: use `requirements-lock.txt`.
- Notebook cell timeout: raise `--ExecutePreprocessor.timeout`.
- Missing GenePT file: re-run `src/download_data.py`.
