# Linux GPU machine: pull, run and test steps

Status: dated snapshot (2026-12-21), updated to match `docs/upload_and_run_guide.md`.
If the two files differ, use `docs/upload_and_run_guide.md`.

Repo: `https://github.com/Kebabist/CellDISECT-Research-Exploration` (private, branch `main`).

## 1. Get the code from GitHub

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

Expected: a list of commits. The top line is the newest commit (for example `047521a Fix outdated and wrong steps in upload and run guide`).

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

## 2. Set up the environment

```bash
bash scripts/setup_linux.sh
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate celldisect
python tools/verify_env.py
```

Expected: exit code 0, `"ok": true`, and `"torch_cuda_available": true`.
JAX stays on CPU (`jax_devices` shows a CPU device). CellDISECT runs no JAX compute.
Do not install `jax[cuda12_pip]`: it upgrades numpy and scipy and breaks the lock.

The notebooks cap PyTorch GPU memory at 50% of total VRAM (`CELLDISECT_GPU_MEMORY_FRACTION`, default `0.5`),
keep JAX on CPU, and use at most 4 CPU threads (`CELLDISECT_CPU_THREADS`, default `4`).
Before a run, check `nvidia-smi` and `free -h` in a second terminal.
Keep about 2 GB VRAM and 8 GB RAM free for the desktop. Use `tmux` for long runs.

## 3. Download and check the data

```bash
python src/download_data.py --data-dir data
python src/data_inspection.py --data-dir data
```

Expected: all 17 checks match.
Expected files: `data/norman/perturb_processed.h5ad` and `data/GenePT_gene_embedding_ada_text.pickle`.

## 4. Run the tests

```bash
python -m pytest tests -q
```

Expected: 18 tests pass.

## 5. Pilot run (10 epochs)

```bash
export CELLDISECT_RUN_TAG=pilot
export CELLDISECT_MAX_EPOCHS=10
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=86400 notebooks/02_perturbation_prediction_tutorial.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=86400 notebooks/03_independent_analysis.ipynb
cat results/tables/runs/pilot/notebook02_train_info.json
```

Look for `saved: true` and `seconds_per_epoch`. Multiply `seconds_per_epoch` by 1000 (an upper bound; early stopping can stop before 1000 epochs). If the result is more than 2 hours, stop and ask for authorization before the full run.

If `results/tables/runs/pilot/notebook03_effect_size.csv` exists, model save and load worked.

## 6. Full run (only after authorization)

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

## 7. Copy outputs back and push

Copy only small files: CSV and JSON tables under `results/tables/runs/<tag>/`, PNG figures under `results/figures/runs/<tag>/`, and executed notebooks under `notebooks/`. Do not copy `data/`, `tools/`, or `checkpoints/`.

`results/` is in `.gitignore`, so `git add -A` on Windows does not add the result tables and figures. To also push the small full-run results:

```bash
git add -f results/tables/runs/full results/figures/runs/full
```

Never add checkpoints or data files to git.
On Linux, pull new commits with `git pull origin main` (set `origin` to GitHub first if you cloned from the bundle).

The full guide (`docs/upload_and_run_guide.md`) has more details, including all common problems.
