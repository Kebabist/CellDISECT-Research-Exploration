# Linux GPU machine: pull, run and test steps

Status: dated snapshot (2026-12-21), updated after the first pilot run, matched to `docs/upload_and_run_guide.md`.
If the two files differ, use `docs/upload_and_run_guide.md`.

Repo: `https://github.com/Kebabist/CellDISECT-Research-Exploration` (private, branch `main`).
Newest code: the newest commit on `main` (at least `aeff26e`; includes tmux full-run commands, CPU JAX, tracked `tools/verify_env.py`, resource caps, Kang check steps).

## 1. Update an existing clone (do this first on the Linux machine)

The Linux machine has an old clone. The old notebooks contain the pilot outputs.
Run this on Linux:

```bash
cd ~/work/CellDISECT-Research-Exploration
mkdir -p ~/pilot_backup
cp notebooks/02_perturbation_prediction_tutorial.ipynb notebooks/03_independent_analysis.ipynb ~/pilot_backup/
git checkout -- notebooks/
git pull origin main
git log --oneline -3
ls tools/verify_env.py
```

Expected: the top commit is the newest one on `main` (for example the Kang check steps commit).
Expected: `tools/verify_env.py` exists.
If `git pull` fails because local changes would be overwritten, run `git checkout -- notebooks/` first.
If the clone came from the bundle, set GitHub as `origin` first:
`git remote set-url origin https://github.com/Kebabist/CellDISECT-Research-Exploration.git`.
If git asks for a password, type `Kebabist` and paste the token. The text does not show.

## 2. First clone (only for a new machine)

The repo is private. Log in as `Kebabist` with a token or an SSH key.

### Option A: HTTPS with a token (easiest)

Make a token in GitHub: Settings > Developer settings > Personal access tokens.
For a fine-grained token, give it read access to `Kebabist/CellDISECT-Research-Exploration`.
For a classic token, use the `repo` scope.

```bash
mkdir -p ~/work
cd ~/work
git clone https://github.com/Kebabist/CellDISECT-Research-Exploration.git
cd CellDISECT-Research-Exploration
git log --oneline -3
```

When git asks for "Username", type `Kebabist`.
When git asks for "Password", paste the token. The text does not show.

### Option B: SSH key

```bash
ssh-keygen -t ed25519 -C "you@example.com"
cat ~/.ssh/id_ed25519.pub
```

Add the public key in GitHub: Settings > SSH and GPG keys > New SSH key.

```bash
mkdir -p ~/work
cd ~/work
git clone git@github.com:Kebabist/CellDISECT-Research-Exploration.git
cd CellDISECT-Research-Exploration
git log --oneline -3
```

Expected: a list of commits. The top line is the newest commit on `main`.

### Offline option: clone from the bundle

Use this only if the Linux machine has no GitHub access.
The bundle must include `HEAD`. A bundle made without `HEAD` clones as an empty folder with the warning `remote HEAD refers to nonexistent ref`.

Copy the bundle to the Linux machine, then run:

```bash
mkdir -p ~/work
cd ~/work
git clone /path/to/CellDISECT-Research-Exploration.bundle CellDISECT-Research-Exploration
cd CellDISECT-Research-Exploration
git log --oneline -3
git status
```

A clone from a bundle sets `origin` to the bundle file. To pull new commits from GitHub later, point `origin` to GitHub:

```bash
git remote set-url origin https://github.com/Kebabist/CellDISECT-Research-Exploration.git
```

To make a fresh bundle on Windows (must include `HEAD`):

```bash
git -C D:/Disect/CellDISECT-Research-Exploration bundle create D:/Disect/CellDISECT-Research-Exploration.bundle HEAD --branches --tags
git bundle verify D:/Disect/CellDISECT-Research-Exploration.bundle
```

## 3. Set up or check the environment

`setup_linux.sh` reuses the existing `celldisect` env and reinstalls the locked packages.
Run it again after the update to repair an old env (for example numpy 2.x from the old CUDA JAX install):

```bash
bash scripts/setup_linux.sh
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate celldisect
python tools/verify_env.py
python -m pip check
python -c "import numpy, scipy; print(numpy.__version__, scipy.__version__)"
```

Expected: `verify_env.py` exit code 0, `"ok": true`, and `"torch_cuda_available": true`.
Expected: `No broken requirements found.` and `1.26.4 1.12.0`.
JAX stays on CPU (`jax_devices` shows a CPU device). CellDISECT runs no JAX compute.
Do not install `jax[cuda12_pip]`: it upgrades numpy and scipy and breaks the lock.

The notebooks cap PyTorch GPU memory at 50% of total VRAM (`CELLDISECT_GPU_MEMORY_FRACTION`, default `0.5`),
keep JAX on CPU, and use at most 4 CPU threads (`CELLDISECT_CPU_THREADS`, default `4`).
Before a run, check `nvidia-smi` and `free -h` in a second terminal.
Keep about 2 GB VRAM and 8 GB RAM free for the desktop. Use `tmux` for long runs.

## 4. Download and check the data

```bash
python src/download_data.py --data-dir data
python src/data_inspection.py --data-dir data
```

Expected: all 17 checks match.
Expected files: `data/norman/perturb_processed.h5ad` and `data/GenePT_gene_embedding_ada_text.pickle`.

## 5. Run the tests

```bash
python -m pytest tests -q
```

Expected: 18 tests pass.

## 6. Pilot run (10 epochs)

```bash
export CELLDISECT_RUN_TAG=pilot
export CELLDISECT_MAX_EPOCHS=10
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=86400 notebooks/02_perturbation_prediction_tutorial.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=86400 notebooks/03_independent_analysis.ipynb
cat results/tables/runs/pilot/notebook02_train_info.json
ls results/tables/runs/pilot/
```

Look for:
- `saved`: true
- `seconds_per_epoch`: a number
- `gpu_memory_fraction`: 0.5 (new notebooks only; absent in the first pilot)
- `jax_platform`: `cpu` (new notebooks only; absent in the first pilot)

Multiply `seconds_per_epoch` by 1000 (an upper bound; early stopping can stop before 1000 epochs). If the result is more than 2 hours, stop and ask for authorization before the full run.

If `results/tables/runs/pilot/notebook03_effect_size.csv` exists, model save and load worked.

First pilot result (2026-12-21, old clone without caps, already done):
- 10 epochs in 79.8 s (7.9769 s per epoch) on a GTX 1080 Ti (11.7 GB VRAM).
- `saved: true`, `reloaded: false`. Notebook 03 ran; `notebook03_effect_size.csv` is not confirmed yet.
- Full-run projection: 2 h 13 min upper bound; about 1 h 16 min if early stopping at epoch 568.
- The full run waits for user authorization.
- Run a short pilot again after the update to confirm the resource caps and the CPU JAX default.

## 7. Full run in tmux (only after authorization)

### 7.1 Check the code, env and memory (outside tmux)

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

### 7.2 Start the full run in tmux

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

### 7.3 Monitor in a second terminal (or SSH session)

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

### 7.4 After the run

```bash
tmux attach -t celldisect_full
cat results/tables/runs/full/notebook02_train_info.json
ls results/tables/runs/full/ results/figures/runs/full/
```

Look for `epochs_run`, `elapsed_seconds`, `seconds_per_epoch`, `saved: true`, `gpu_memory_fraction: 0.5`, `jax_platform: "cpu"`.
Check that `results/tables/runs/full/notebook03_effect_size.csv` exists.

If training stops with CUDA out of memory: close other GPU apps. If the desktop has enough free VRAM, raise the cap and rerun:

```bash
export CELLDISECT_GPU_MEMORY_FRACTION=0.7
```

If notebook 02 must retrain, delete `checkpoints/full/notebook02_norman` first.

## 8. Copy outputs back and push

Copy only small files: CSV and JSON tables under `results/tables/runs/<tag>/`, PNG figures under `results/figures/runs/<tag>/`, and executed notebooks under `notebooks/`. Do not copy `data/`, `tools/`, or `checkpoints/`.

`results/` is in `.gitignore`, so `git add -A` on Windows does not add the result tables and figures. To also push the small full-run results:

```bash
git add -f results/tables/runs/full results/figures/runs/full
```

Never add checkpoints or data files to git.
On Linux, pull new commits with `git pull origin main` (set `origin` to GitHub first if you cloned from the bundle).

## 9. Optional: check the Kang file before notebook 01

The Kang file is Google Drive id `1z8gGKQ6oDoi2blCU2IVihKA38h5fORRp`. The target is `data/kang_normalized_hvg.h5ad`.

```bash
curl -sIL "https://drive.google.com/uc?export=download&id=1z8gGKQ6oDoi2blCU2IVihKA38h5fORRp" | head -n 20
python src/download_data.py --data-dir data --kang
ls -lh data/kang_normalized_hvg.h5ad
python -c "import h5py; f=h5py.File('data/kang_normalized_hvg.h5ad','r'); print(list(f.keys()))"
python -c "import anndata as ad; a=ad.read_h5ad('data/kang_normalized_hvg.h5ad', backed='r'); print(a.shape); print(list(a.obs.columns)); print(list(a.layers.keys()))"
```

Expected: HTTP 200; `present: data/kang_normalized_hvg.h5ad`; shape about 13,576 cells x 5,000 genes; `cell_type` and `condition` in `obs`; a `split_CD14 Mono` column; `counts` in `layers`. An HTML page with `Quota exceeded` or `Sign in` means the file is not reachable.

Record the result:
- Success: record Kang as PASSED in `docs/environment_report.md`, in `data/CHECKSUMS.md` (written by the script) and in the report evidence ledgers. Add the download date.
- Failure: record notebook 01 as BLOCKED with the exact message, command and date in `docs/environment_report.md` and the evidence ledgers. Do not swap in a different Kang file from another source without recording it as a deviation in `docs/reproducibility.md` section 5.

Then run notebook 01 with tag `pilot` (10 epochs). Use tag `full` only after the time estimate and approval. `kang_notebook01_plan.md` has the exact tmux commands.

The full guide (`docs/upload_and_run_guide.md`) has more details, including all common problems.
