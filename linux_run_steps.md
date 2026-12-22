# Linux GPU machine: all run steps and commands

Status: dated snapshot (2026-12-21, updated 2026-12-22). This is the one-file command list for the Linux GPU machine.
Done on the Linux machine on 2026-12-21: full run of notebooks 02 and 03 (tag `full`: early stop at epoch 570, 4,579.95 s, 8.03 s/epoch, caps active) and notebook 01 (tag `full`: early stop at epoch 390, 865.11 s, 2.22 s/epoch). Results are committed. Remaining steps below are for a rerun or a new machine.
It covers all scenarios: update or first clone, environment setup and repair, data, tests,
notebooks 01, 02 and 03 (smoke, pilot, full), monitoring, outputs and common problems.
The longer guide `docs/upload_and_run_guide.md` has more background. Other short files:
`full_run_commands.md` (tmux full run only), `kang_notebook01_plan.md` (notebook 01 plan).
If a file differs from this one, use `docs/upload_and_run_guide.md`.

Repo: `https://github.com/Kebabist/CellDISECT-Research-Exploration` (private, branch `main`).
Rule: run the full run only after the pilot and after the user approves it (2 h budget rule).
Evidence labels: PASSED (seen in our run) / FAILED / UNVERIFIED / BLOCKED.

## 1. Go to the project and turn on the environment

Run this at the start of every Linux session:

```bash
cd ~/work/CellDISECT-Research-Exploration
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate celldisect
```

## 2. Update an existing clone (the Linux machine already has one)

The clone contains executed notebooks with local outputs. Save them first, then pull with fast-forward only.
Do not run `git checkout -- notebooks/` or `git reset --hard`. `checkpoints/` is not tracked by git, so the pull does not touch it.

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

Expected: the top commit is the newest commit on `main` (at least `da562cf`, Update reports and docs with full-run results).
`HEAD` and `origin/main` print the same short hash, and `tools/verify_env.py` exists.
Commit `da562cf` changes only reports, docs, `README.md` and `src/download_data.py`. It changes no notebook, so the local notebook outputs stay.
If `git pull --ff-only` fails, do not reset the notebooks. Run `git status --short` and check which file has local changes.
If the clone came from the bundle, set GitHub as `origin` first:
`git remote set-url origin https://github.com/Kebabist/CellDISECT-Research-Exploration.git`.
If git asks for a password, type `Kebabist` and paste the token. The text does not show.

## 3. First clone (only for a new machine)

### Option A: HTTPS with a token

Make a token in GitHub: Settings > Developer settings > Personal access tokens.
For a fine-grained token, give it read access to `Kebabist/CellDISECT-Research-Exploration`.
For a classic token, use the `repo` scope.

```bash
mkdir -p ~/work && cd ~/work
git clone https://github.com/Kebabist/CellDISECT-Research-Exploration.git
cd CellDISECT-Research-Exploration
git log --oneline -3
```

### Option B: SSH key

```bash
ssh-keygen -t ed25519 -C "you@example.com"
cat ~/.ssh/id_ed25519.pub
```

Add the public key in GitHub: Settings > SSH and GPG keys > New SSH key.

```bash
mkdir -p ~/work && cd ~/work
git clone git@github.com:Kebabist/CellDISECT-Research-Exploration.git
cd CellDISECT-Research-Exploration
git log --oneline -3
```

### Option C: bundle (offline only)

The bundle must include `HEAD`. A bundle made without `HEAD` clones as an empty folder with the warning
`remote HEAD refers to nonexistent ref`.

```bash
mkdir -p ~/work && cd ~/work
git clone /path/to/CellDISECT-Research-Exploration.bundle CellDISECT-Research-Exploration
cd CellDISECT-Research-Exploration
git log --oneline -3
git status
git remote set-url origin https://github.com/Kebabist/CellDISECT-Research-Exploration.git
```

To make a fresh bundle on Windows (must include `HEAD`):

```bash
git -C D:/Disect/CellDISECT-Research-Exploration bundle create D:/Disect/CellDISECT-Research-Exploration.bundle HEAD --branches --tags
git bundle verify D:/Disect/CellDISECT-Research-Exploration.bundle
```

## 4. Environment: set up, repair or check

`setup_linux.sh` creates the conda env `celldisect` (or reuses it), installs torch 2.1.2 + CUDA 12.1 and the
locked packages, keeps JAX on CPU, and runs `tools/verify_env.py`.
Run it again to repair an old env (for example numpy 2.x from the old CUDA JAX install).

```bash
bash scripts/setup_linux.sh
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate celldisect
python tools/verify_env.py
python -m pip check
python -c "import numpy, scipy; print(numpy.__version__, scipy.__version__)"
nvidia-smi
free -h
```

Expected:
- `verify_env.py` exit code 0, `"ok": true`, `"torch_cuda_available": true`, and a CPU device in `jax_devices`.
  It writes `results/tables/environment_verify.json`.
- `pip check`: `No broken requirements found.`
- numpy/scipy: `1.26.4 1.12.0`.
- Free VRAM about 2 GB or more, free RAM about 8 GB or more, for the desktop.

Do not install `jax[cuda12_pip]`: CellDISECT runs no JAX compute, and that command breaks the lock.
The notebooks cap PyTorch GPU memory at 50% of VRAM (`CELLDISECT_GPU_MEMORY_FRACTION`, default `0.5`),
keep JAX on CPU, and use at most 4 CPU threads (`CELLDISECT_CPU_THREADS`, default `4`).

## 5. Data download and checks

```bash
python src/download_data.py --data-dir data              # Norman + GenePT
python src/download_data.py --data-dir data --kang       # also try the Kang file (Google Drive)
python src/data_inspection.py --data-dir data            # Norman split vs tutorial
```

Expected files: `data/norman/perturb_processed.h5ad`, `data/GenePT_gene_embedding_ada_text.pickle`,
and after `--kang`: `data/kang_normalized_hvg.h5ad`.
Expected from `data_inspection.py`: all 17 checks match.
The download script writes sizes and SHA256 into `data/CHECKSUMS.md`.
Note: on gdown 7.0.0 `--kang` failed with `download() got an unexpected keyword argument 'fuzzy'`.
The Kang file was obtained by a separate download and checked (544,912,376 bytes, SHA256 `f04d4d31...`).
The script now retries `gdown.download` without `fuzzy` on `TypeError` (fix UNVERIFIED on Linux).

## 6. Tests

```bash
python -m pytest tests -q
```

Expected: 18 tests pass.

## 7. Run settings (all notebooks)

| Variable | Values | Meaning |
|---|---|---|
| `CELLDISECT_RUN_TAG` | `smoke`, `pilot`, `full` | output folder `results/.../runs/<tag>/` and `checkpoints/<tag>/` |
| `CELLDISECT_MAX_EPOCHS` | 2 (smoke), 10 (pilot), 1000 (full) | training epochs |
| `CELLDISECT_GPU_MEMORY_FRACTION` | default `0.5` | max share of VRAM for PyTorch |
| `CELLDISECT_CPU_THREADS` | default `4` | max CPU threads for PyTorch |
| `CELLDISECT_SAVE_MODEL` | `1` (default) or `0` | `0` skips `model.save()` (use on low-RAM machines) |

- `smoke` = smoke test only. `pilot` = modified pilot. `full` = tutorial-config run (only with early stopping).
- Notebook 03 needs the outputs and the saved checkpoint of notebook 02 with the same tag.
- If `checkpoints/<tag>/notebook02_norman/model.pt` exists, notebook 02 loads it instead of training.
  Delete the folder to retrain.
- Notebook 01 has its own checkpoint folder: `checkpoints/<tag>/notebook01_kang`.
- Notebook command form: `python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=86400 notebooks/<file>.ipynb`

## 8. Notebook 02 + 03: smoke run (optional on Linux, a few minutes)

```bash
export CELLDISECT_RUN_TAG=smoke
export CELLDISECT_MAX_EPOCHS=2
export CELLDISECT_SAVE_MODEL=0
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=86400 notebooks/02_perturbation_prediction_tutorial.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=86400 notebooks/03_independent_analysis.ipynb
unset CELLDISECT_SAVE_MODEL
```

Smoke numbers are pipeline checks only and never called a reproduction.

## 9. Notebook 02 + 03: pilot run (10 epochs, in tmux)

Do this before the full run. It measures seconds per epoch and checks model save/load.

```bash
tmux new -s celldisect_pilot
```

Inside tmux:

```bash
cd ~/work/CellDISECT-Research-Exploration
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate celldisect
export CELLDISECT_RUN_TAG=pilot
export CELLDISECT_MAX_EPOCHS=10
export CELLDISECT_GPU_MEMORY_FRACTION=0.5
export CELLDISECT_CPU_THREADS=4
mkdir -p logs
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=86400 notebooks/02_perturbation_prediction_tutorial.ipynb 2>&1 | tee logs/pilot_notebook02.log
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=86400 notebooks/03_independent_analysis.ipynb 2>&1 | tee logs/pilot_notebook03.log
cat results/tables/runs/pilot/notebook02_train_info.json
ls results/tables/runs/pilot/
```

Check `notebook02_train_info.json` for:
- `saved: true`, `seconds_per_epoch`, `gpu_memory_fraction: 0.5`, `jax_platform: "cpu"`.
- `notebook03_effect_size.csv` exists: model save and load worked.

First pilot result (2026-12-21, old clone without caps, already done):
- 10 epochs in 79.8 s (7.9769 s per epoch) on a GTX 1080 Ti (11.7 GB VRAM); `saved: true`, `reloaded: false`.
- Full-run projection: 7.9769 x 1000 = 2 h 13 min upper bound; about 1 h 16 min if early stopping at epoch 568.
- The user authorized the full run. It is done (section 10): early stop at epoch 570, 4,579.95 s, 8.03 s/epoch, `saved: true`, `gpu_memory_fraction: 0.5`, `jax_platform: "cpu"`. A separate capped pilot rerun is not needed.

Detach from tmux: press `Ctrl+B`, then `D`. Reattach: `tmux attach -t celldisect_pilot`.

## 10. Notebook 02 + 03: full run (done 2026-12-21; use for a rerun, in tmux)

### 10.1 Check the code, env and memory (outside tmux)

```bash
cd ~/work/CellDISECT-Research-Exploration
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate celldisect
git log --oneline -1                      # expect the newest commit on main
which python                              # expect .../envs/celldisect/bin/python
python tools/verify_env.py                # expect "ok": true
nvidia-smi
free -h
ls checkpoints/full/notebook02_norman 2>/dev/null && echo "OLD CHECKPOINT FOUND" || echo "no old full checkpoint"
```

If `OLD CHECKPOINT FOUND` and the checkpoint is old or incomplete: `rm -rf checkpoints/full/notebook02_norman`.

### 10.2 Start inside tmux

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
- Detach: `Ctrl+B`, then `D`. Reattach: `tmux attach -t celldisect_full`.

### 10.3 Monitor in a second terminal (or SSH session)

```bash
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv -l 5   # or: watch -n 5 nvidia-smi
watch -n 5 free -h
top -u "$USER"                                                              # press q to quit
watch -n 5 "ps -o pid,pcpu,pmem,etime,cmd -C python"
ls -l logs/full_notebook02.log                                               # grows while it runs
tail -n 20 logs/full_notebook02.log
```

Expected memory use: at most 50% of VRAM (about 5.8 GB on the 11.7 GB GTX 1080 Ti). Keep about 2 GB VRAM free for the desktop.

### 10.4 After the run

```bash
tmux attach -t celldisect_full
cat results/tables/runs/full/notebook02_train_info.json
ls results/tables/runs/full/ results/figures/runs/full/
```

Look for `epochs_run`, `elapsed_seconds`, `seconds_per_epoch`, `saved: true`, `gpu_memory_fraction: 0.5`, `jax_platform: "cpu"`.
Check that `results/tables/runs/full/notebook03_effect_size.csv` exists.

If training stops with CUDA out of memory: close other GPU apps; if the desktop has enough free VRAM, raise the cap and rerun:

```bash
export CELLDISECT_GPU_MEMORY_FRACTION=0.7
```

If notebook 02 must retrain, delete `checkpoints/full/notebook02_norman` first.

## 11. Notebook 01 (Kang): check the file, then run

### 11.1 Check the Kang Google Drive file before notebook 01

The file is Google Drive id `1z8gGKQ6oDoi2blCU2IVihKA38h5fORRp`. The target is `data/kang_normalized_hvg.h5ad`.

```bash
curl -sIL "https://drive.google.com/uc?export=download&id=1z8gGKQ6oDoi2blCU2IVihKA38h5fORRp" | head -n 20
python src/download_data.py --data-dir data --kang
ls -lh data/kang_normalized_hvg.h5ad
python -c "import h5py; f=h5py.File('data/kang_normalized_hvg.h5ad','r'); print(list(f.keys()))"
python -c "import anndata as ad; a=ad.read_h5ad('data/kang_normalized_hvg.h5ad', backed='r'); print(a.shape); print(list(a.obs.columns)); print(list(a.layers.keys()))"
```

Expected: HTTP 200; `present: data/kang_normalized_hvg.h5ad`; shape about 13,576 cells x 5,000 genes;
`cell_type` and `condition` in `obs`; a `split_CD14 Mono` column; `counts` in `layers`.
An HTML page with `Quota exceeded` or `Sign in` means the file is not reachable.
Pass: record Kang as PASSED in `docs/environment_report.md`, `data/CHECKSUMS.md` and the evidence ledgers, with the date.
Fail: record notebook 01 as BLOCKED with the exact message, command and date. Do not swap in a different Kang file
without recording it as a deviation in `docs/reproducibility.md` section 5.

### 11.2 Notebook 01: pilot (10 epochs, in tmux)

Notebook 01 trains from scratch with the Kang tutorial config (`weighted_classifier=True`,
`cell_type_included=True`, split `split_CD14 Mono`, up to 1000 epochs, early stopping patience 6).
Measure seconds per epoch first.

```bash
tmux new -s celldisect_kang
```

Inside tmux:

```bash
cd ~/work/CellDISECT-Research-Exploration
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate celldisect
export CELLDISECT_RUN_TAG=pilot
export CELLDISECT_MAX_EPOCHS=10
export CELLDISECT_GPU_MEMORY_FRACTION=0.5
export CELLDISECT_CPU_THREADS=4
mkdir -p logs
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=86400 notebooks/01_basic_counterfactual_tutorial.ipynb 2>&1 | tee logs/pilot_notebook01.log
cat results/tables/runs/pilot/notebook01_train_info.json
```

Monitor with the same commands as section 10.3. Compute `seconds_per_epoch x 1000`. If it is more than 2 h, ask for approval before the full run.

### 11.3 Notebook 01: full run (only after approval)

Same command as section 11.2 with:

```bash
export CELLDISECT_RUN_TAG=full
export CELLDISECT_MAX_EPOCHS=1000
```

The first save tells you whether `checkpoints/pilot/notebook01_kang/model.pt` works.
Delete a checkpoint folder before rerunning if it holds an old or incomplete model.

Result on 2026-12-21 (tag `full`): early stop at epoch 390, 865.11 s, 2.22 s/epoch, `saved: true`;
Kang metrics CellDISECT all genes pearson 0.9286 / delta 0.8268, top-20 DE 0.7904 / 0.8934; B0 control 0.7539 / -0.2106.

Outputs for notebook 01 under `results/tables/runs/<tag>/`: `notebook01_train_info.json`,
`notebook01_kang_metrics.csv` (CellDISECT and B0 no-change, all genes and top-20 DE by |true delta|), and
`results/figures/runs/<tag>/notebook01_kang_counterfactual.png`.

## 12. Copy outputs back to Windows and push

Copy only small files: CSV and JSON tables under `results/tables/runs/<tag>/`, PNG figures under
`results/figures/runs/<tag>/`, and executed notebooks under `notebooks/`.
Do not copy `data/`, `tools/`, `checkpoints/` or raw logs.

On Windows, `results/` is in `.gitignore`, so `git add -A` does not add result tables and figures.
To also push the small result files:

```bash
git add -f results/tables/runs/full results/figures/runs/full
```

Never add checkpoints or data files to git.

On Linux, pull new commits with `git pull --ff-only origin main` (set `origin` to GitHub first if you cloned from the bundle).

## 13. Update the reports with real numbers

- `reports/technical_report.md`
- `reports/final_research_summary.md`
- `reports/implementation_report.md`
- `docs/limitations.md`
- `README.md`
- `docs/environment_report.md` (environment and Kang data rows, evidence ledger)

Use the labels PASSED / FAILED / UNVERIFIED / BLOCKED. Author-reported numbers are not our evidence.
A pilot is a "modified pilot"; only tag `full` with early stopping is a tutorial-config run. It does not reproduce the paper.

## 14. Common problems

- Clone asks for a password and rejects it: use a token, not your GitHub password.
- `Permission denied (publickey)`: add the SSH key to GitHub, or use HTTPS.
- Repo not found: the repo is private. Log in as `Kebabist`.
- Bundle clone gives an empty folder (`remote HEAD refers to nonexistent ref`): rebuild the bundle with `HEAD` (section 3) and clone again.
- `git pull` fails after a bundle clone: `origin` points to the bundle file. Run `git remote set-url origin https://github.com/Kebabist/CellDISECT-Research-Exploration.git`.
- `git pull --ff-only` fails because of local changes: save the notebooks, run `git status --short`, and check which file has local changes. Do not reset the notebooks (section 2).
- `can't open file .../tools/verify_env.py`: the clone is old. Run section 2.
- `pip check` reports numpy or scipy conflicts: the old CUDA JAX install changed the versions. Run `bash scripts/setup_linux.sh` again.
- `verify_env.py` prints `"ok": false`: read the `problems` list.
- `model.save()` MemoryError on Windows: use `CELLDISECT_SAVE_MODEL=0`. Save passed on the Linux pilot.
- CUDA out of memory during training: check `nvidia-smi` for other GPU apps. Raise the cap only if the desktop has enough free VRAM (section 10.4).
- Notebook cell timeout: raise `--ExecutePreprocessor.timeout`.
- Missing GenePT or Kang file: re-run `src/download_data.py` (section 5).
- `verify_env.py` or `setup_linux.sh` missing after pull: check `git log --oneline -1`; you are on an old commit.
