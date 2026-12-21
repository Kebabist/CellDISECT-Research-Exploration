# Linux GPU machine: pull, run and test steps

Status: dated snapshot (2026-12-21), updated after the first pilot run, matched to `docs/upload_and_run_guide.md`.
If the two files differ, use `docs/upload_and_run_guide.md`.

Repo: `https://github.com/Kebabist/CellDISECT-Research-Exploration` (private, branch `main`).
Newest code: commit `3a0bab6` (CPU JAX, tracked `tools/verify_env.py`, resource caps).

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

Expected: the top commit is `3a0bab6 Use CPU JAX on Linux, add verify script, cap GPU and CPU use` or a newer one.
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

Expected: a list of commits. The top line is `3a0bab6 Use CPU JAX on Linux, add verify script, cap GPU and CPU use` or a newer one.

### Offline option: clone from the bundle

Use this only if the Linux machine has no GitHub access.
The bundle must include `HEAD`. A bundle made without `HEAD` clones as an empty folder with the warning `remote HEAD refers to nonexistent ref`.

Copy the bundle (138,855 bytes, commit `3a0bab6`) to the Linux machine, then run:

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

## 7. Full run (only after authorization)

```bash
export CELLDISECT_RUN_TAG=full
export CELLDISECT_MAX_EPOCHS=1000
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=86400 notebooks/02_perturbation_prediction_tutorial.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=86400 notebooks/03_independent_analysis.ipynb
```

If `checkpoints/full/notebook02_norman/model.pt` already exists, notebook 02 loads it instead of training. Delete `checkpoints/full/notebook02_norman` before the full run if it holds an old or incomplete model.

Watch the GPU while the job runs in a second terminal:
`nvidia-smi --query-gpu=memory.used,memory.total --format=csv -l 5`.
If training stops with CUDA out of memory, close other GPU apps; raise the cap only if free VRAM allows.

## 8. Copy outputs back and push

Copy only small files: CSV and JSON tables under `results/tables/runs/<tag>/`, PNG figures under `results/figures/runs/<tag>/`, and executed notebooks under `notebooks/`. Do not copy `data/`, `tools/`, or `checkpoints/`.

`results/` is in `.gitignore`, so `git add -A` on Windows does not add the result tables and figures. To also push the small full-run results:

```bash
git add -f results/tables/runs/full results/figures/runs/full
```

Never add checkpoints or data files to git.
On Linux, pull new commits with `git pull origin main` (set `origin` to GitHub first if you cloned from the bundle).

The full guide (`docs/upload_and_run_guide.md`) has more details, including all common problems.
