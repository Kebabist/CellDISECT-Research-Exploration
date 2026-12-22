# Transfer Checklist — Linux GPU Handoff

Status: the transfer and the Linux runs are done (2026-12-21; full results committed in `f7008bb` and described in the reports). Keep this file for a rerun or a new machine.

This file documents how to move this project to the Linux GPU machine and back.
Preferred transport: the private GitHub repository `https://github.com/Kebabist/CellDISECT-Research-Exploration` (branch `main`). Log in as `Kebabist` with a token or an SSH key.

Offline alternative: the bundle `D:\Disect\CellDISECT-Research-Exploration.bundle` (git bundle with `HEAD` and branch `main` at the newest commit). Rebuild it with `HEAD` (`git bundle create <file> HEAD --branches --tags`); without `HEAD` a clone gives an empty folder.

## 1. Copy the bundle to the Linux machine

Copy only the bundle file. Do not copy `data/`, `tools/`, `checkpoints/`, `results/` or `tmp/`.

## 2. Clone, update and verify

From GitHub:

```bash
mkdir -p ~/work && cd ~/work
git clone https://github.com/Kebabist/CellDISECT-Research-Exploration.git
cd CellDISECT-Research-Exploration
```

From the bundle (offline):

```bash
git clone CellDISECT-Research-Exploration.bundle CellDISECT-Research-Exploration
cd CellDISECT-Research-Exploration
```

An existing clone can be outdated. Back up the executed notebooks, then pull with fast-forward only.
Do not reset the notebooks (`git checkout -- notebooks/` or `git reset --hard`). `checkpoints/` is not tracked by git, so the pull does not touch it.

```bash
cd ~/work/CellDISECT-Research-Exploration
mkdir -p ~/pilot_backup && cp notebooks/02_*.ipynb notebooks/03_*.ipynb ~/pilot_backup/
git status --short --branch
git fetch origin main
git log --oneline HEAD..origin/main
git pull --ff-only origin main
git log --oneline -3
git rev-parse --short HEAD origin/main
```

Expected: `HEAD` and `origin/main` print the same short hash, at least `da562cf` (Update reports and docs with full-run results). That commit changes only reports, docs, `README.md` and `src/download_data.py`, so the local notebook outputs stay. If `git pull --ff-only` fails, do not reset the notebooks: run `git status --short` and check which file has local changes.

Then set up or check the environment:

```bash
bash scripts/setup_linux.sh     # reuses an existing env; no CUDA JAX; runs verify_env
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate celldisect
python tools/verify_env.py
python -m pip check
python src/download_data.py --data-dir data
python src/data_inspection.py
python -m pytest tests -q
```

Expected: `tools/verify_env.py` exits 0 with `"ok": true` and `torch_cuda_available: true`; `pip check` reports no broken requirements; data inspection all 17 checks match; 18 tests pass. JAX stays on CPU: CellDISECT does not run JAX compute, and the old `jax[cuda12_pip]` install command is no longer used (it upgrades numpy and scipy and breaks the lock).

## 3. Pilot run (10 epochs)

```bash
export CELLDISECT_RUN_TAG=pilot CELLDISECT_MAX_EPOCHS=10
jupyter nbconvert --to notebook --execute --inplace notebooks/02_perturbation_prediction_tutorial.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_independent_analysis.ipynb
```

Check `results/tables/runs/pilot/notebook02_train_info.json` for `saved: true`, `seconds_per_epoch`, `gpu_memory_fraction` and `jax_platform`.
The notebooks limit resource use on the shared desktop: PyTorch takes at most 50% of GPU memory (`CELLDISECT_GPU_MEMORY_FRACTION`), JAX stays on CPU, and PyTorch uses at most 4 CPU threads (`CELLDISECT_CPU_THREADS`). Check `nvidia-smi` and `free -h` before a run.

First Linux pilot (2026-12-21, old clone without caps): 10 epochs in 79.8 s (7.98 s/epoch) on a GTX 1080 Ti, `saved: true`. Projected full run: 2 h 13 min upper bound (about 1 h 16 min with early stopping at epoch 568).

Full run result (2026-12-21, authorized, caps active): notebook 02 early stop at epoch 570, 4,579.95 s, 8.03 s/epoch, `saved: true`, `gpu_memory_fraction: 0.5`, `jax_platform: "cpu"`; notebook 03 loaded the checkpoint and wrote the effect-size table.

## 4. Full run (only after authorization)

```bash
export CELLDISECT_RUN_TAG=full CELLDISECT_MAX_EPOCHS=1000
jupyter nbconvert --to notebook --execute --inplace notebooks/02_perturbation_prediction_tutorial.ipynb
export CELLDISECT_RUN_TAG=full
jupyter nbconvert --to notebook --execute --inplace notebooks/03_independent_analysis.ipynb
```

## 5. Kang notebook 01 (done 2026-12-21)

```bash
python src/download_data.py --data-dir data --kang
jupyter nbconvert --to notebook --execute --inplace notebooks/01_basic_counterfactual_tutorial.ipynb
```

On gdown 7.0.0 the `--kang` download failed (`download() got an unexpected keyword argument 'fuzzy'`). The Kang file was obtained by a separate download and checked by size and SHA256 (544,912,376 bytes; `f04d4d31...`). Notebook 01 ran on tag `full`: early stop at epoch 390, 865.11 s, 2.22 s/epoch, `saved: true`. The script now retries without `fuzzy`; that fix is UNVERIFIED on Linux.

## 6. Output-copy rules (Linux to Windows)

Copy back only small files:

- CSV and JSON tables under `results/tables/runs/<tag>/`
- PNG figures under `results/figures/runs/<tag>/`
- Executed notebooks under `notebooks/`

Do NOT copy back: `data/`, `tools/`, `checkpoints/` (model.pt is about 0.9 GB), `results/` raw logs, or the environment. The full-run numbers are already in `reports/technical_report.md`, `reports/final_research_summary.md`, `reports/implementation_report.md`, `docs/limitations.md` and `README.md`, and the bundle was rebuilt (2026-12-22). After a new run, update these files again, then commit and recreate the bundle.
