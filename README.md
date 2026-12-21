# CellDISECT Research Exploration

Independent, reproducible exploration of **CellDISECT** (Lotfollahi-lab) for a research application to the MEGA Research Group, Medical University of Vienna.

> Paper: Megas et al., "Integrating multi-covariate disentanglement with counterfactual analysis on synthetic data enables cell type discovery and counterfactual predictions", bioRxiv 2025.06.03.657578. **Preprint, not peer reviewed.**
> Code: `Lotfollahi-lab/CellDISECT` (BSD-3-Clause), installed as `celldisect==0.1.7`.

This repository is not affiliated with or endorsed by the CellDISECT authors.

## Research question

How does CellDISECT's counterfactual prediction performance vary across seen, unseen single-gene, and unseen combinatorial perturbations, and what limitations become visible when predictions are compared with simple reference baselines?

## Two-machine setup

| Machine | Role |
|---|---|
| Windows laptop (this workspace): RTX 3050 Ti 4 GB, 15.6 GB RAM, everything on `D:` | Code, environment, data inspection, tests, smoke tests, docs |
| Linux GPU machine | Pilot and full training runs, final model metrics (see `scripts/setup_linux.sh`) |

Plan and phase map: `docs/implementation_plan.md`. Protocol: `docs/experiment_protocol.md`.

## Repository layout

```
docs/        implementation_plan.md, phase0_audit.md, research_background.md, model_explanation.md,
             experiment_protocol.md, environment_report.md, limitations.md, reproducibility.md
notebooks/   01_basic_counterfactual_tutorial.ipynb   (Kang PBMC, adapted official tutorial)
             02_perturbation_prediction_tutorial.ipynb (Norman + GenePT, adapted official tutorial)
             03_independent_analysis.ipynb            (baselines, failure analysis, effect size)
src/         data_prep.py, data_inspection.py, download_data.py, evaluation.py, visualization.py
configs/     experiment.yaml
scripts/     install_miniconda.ps1, setup_windows.sh, setup_linux.sh, build_notebooks.py
tools/       verify_env.py (environment and resource check; the rest of tools/ is not committed)
tests/       test_data_integrity.py, test_metrics.py
results/     tables/, figures/  (results/tables/runs/<tag>/ holds per-run outputs)
reports/     technical_report.md, final_research_summary.md
```

Data (`data/`), models (`checkpoints/`) and the local environment (`tools/`, except `tools/verify_env.py`) are **not committed** (see `.gitignore`).

## Environment (this Windows machine)

- Project-local Miniconda: `tools/miniconda3`; environment: `tools/envs/celldisect` (Python 3.10.22).
- `celldisect 0.1.7`, `torch 2.1.2+cu121`, `scvi-tools 0.20.3`, `anndata 0.10.8`, `scanpy 1.11.5`.
- Details and checks: `docs/environment_report.md`, `environment.yml`, `requirements-lock.txt`.

Run Python from the environment explicitly (do not use the system Python 3.12):

```bash
tools/envs/celldisect/python.exe tools/verify_env.py
tools/envs/celldisect/python.exe src/download_data.py --data-dir data
tools/envs/celldisect/python.exe src/data_inspection.py
tools/envs/celldisect/python.exe -m pytest tests -q
```

## Linux GPU machine

Step-by-step guide: `docs/upload_and_run_guide.md` (short steps: `linux_run_steps.md`).

1. Pull the project (private repository; log in as `Kebabist` with a token or an SSH key):

```bash
mkdir -p ~/work && cd ~/work
git clone https://github.com/Kebabist/CellDISECT-Research-Exploration.git
cd CellDISECT-Research-Exploration
```

Offline alternative: clone `CellDISECT-Research-Exploration.bundle`. The bundle must be built with `HEAD` (see the guide, section 2).

2. Set up the environment and check it:

```bash
bash scripts/setup_linux.sh          # conda env, torch cu121, locked packages, CPU JAX, verify
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate celldisect
python tools/verify_env.py
```

Expected: exit code 0 and `"ok": true`. JAX stays on CPU: CellDISECT does not run JAX compute. The old `jax[cuda12_pip]` install command is not used because it upgrades numpy and scipy and breaks the lock.

The notebooks limit their own resource use on a shared desktop: PyTorch takes at most 50% of GPU memory (`CELLDISECT_GPU_MEMORY_FRACTION`, default `0.5`), JAX stays on CPU, and PyTorch uses at most 4 CPU threads (`CELLDISECT_CPU_THREADS`, default `4`). Check `nvidia-smi` and `free -h` before a run, and run the pilot before the full run.

3. Download and check the data. Expected: all 17 checks match. Files: `data/norman/perturb_processed.h5ad` and `data/GenePT_gene_embedding_ada_text.pickle`.

```bash
python src/download_data.py --data-dir data
python src/data_inspection.py --data-dir data
python -m pytest tests -q            # expected: 18 tests pass
```

4. Run notebooks from the repository root (the notebooks use `Path.cwd()` or the notebooks folder):

```bash
# pilot (10 epochs, modified pilot)
export CELLDISECT_RUN_TAG=pilot CELLDISECT_MAX_EPOCHS=10
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=86400 notebooks/02_perturbation_prediction_tutorial.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=86400 notebooks/03_independent_analysis.ipynb
# full run (only after the pilot time estimate is reported and authorized):
export CELLDISECT_RUN_TAG=full CELLDISECT_MAX_EPOCHS=1000
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=86400 notebooks/02_perturbation_prediction_tutorial.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=86400 notebooks/03_independent_analysis.ipynb
```

Run tags and labels: `smoke` = smoke test only; `pilot` = modified pilot; `full` = tutorial-config run. If the full run needs more than 2 h GPU time, stop and ask the user first.

`results/` is in `.gitignore`, so `git add -A` does not add copied result tables and figures. To push small full-run results, use `git add -f results/tables/runs/full results/figures/runs/full`. Never add checkpoints or data files.

## Evidence rules

Every claim in the reports carries one label: **PASSED** (seen in our own run), **FAILED**, **UNVERIFIED** (not run or not checked), **BLOCKED**. Numbers from the paper or from the authors' tutorial output are marked "author-reported" and are not our evidence.

## Status (2026-12-21)

- Phase 0-3 done: audit, environment, background/model/protocol docs, data downloaded and verified (all 17 tutorial split checks match).
- Windows smoke test passed: notebook 02 (2 epochs, 15.7 s/epoch on the laptop GPU) and notebook 03 (baselines B0-B3) run end-to-end on the real data. Metrics from the smoke run are plumbing checks only.
- Linux pilot passed (modified pilot, 10 epochs): notebook 02 trained in 79.8 s (7.98 s/epoch) on a GeForce GTX 1080 Ti (11.7 GB VRAM), 18 tests passed, the checkpoint saved (`saved: true`), and notebook 03 executed. The pilot ran on the old clone before the CPU JAX and resource-cap fixes. It is timing and pipeline evidence only, not a full run.
- Pending on the Linux GPU machine: pull the newest commit on `main`, run `tools/verify_env.py`, short capped pilot rerun, authorized full run (projected upper bound 2 h 13 min), final notebook 03 results, Kang notebook 01 (data not yet available).
- On this laptop `model.save()` fails with MemoryError (scvi `save()` pickles the full GenePT dict; 0.88 GB pickle, checkpoint about 0.9 GB). Use `CELLDISECT_SAVE_MODEL=0` for smoke runs. Save passed on the Linux pilot; reload and the effect-size check are still UNVERIFIED.

See `reports/final_research_summary.md` (interim) and `docs/phase0_audit.md` for details and next steps.
