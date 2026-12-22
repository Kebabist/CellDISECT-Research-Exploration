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
| Linux GPU machine | Pilot and full training runs, final model metrics (done 2026-12-21; see `scripts/setup_linux.sh`) |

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

## Status (2026-12-22) — final

- Phase 0-3 done: audit, environment, background/model/protocol docs, data downloaded and verified (all 17 tutorial split checks match). Norman, GenePT and Kang files have recorded sizes and SHA256.
- Windows smoke test passed (2 epochs, 15.7 s/epoch on the laptop GPU): notebook 02 and notebook 03 (baselines B0-B3) run end-to-end on the real data. Smoke metrics are plumbing checks only.
- Linux pilot passed (modified pilot, 10 epochs, 79.8 s, 7.98 s/epoch on a GTX 1080 Ti); 18 tests passed.
- Linux full run passed (tag `full`, max 1000 epochs with early stopping, resource caps active: `gpu_memory_fraction: 0.5`, `jax_platform: "cpu"`):
  - Notebook 02 (Norman): early stop at epoch 570, 4,579.95 s (1 h 16 min 20 s), 8.03 s/epoch, `saved: true`.
  - Notebook 03: loaded the saved checkpoint; all tables and 4 figures; `notebook03_effect_size.csv` present. Re-run after the control-anchor fix (`492e0c5`); `scripts/stats_uncertainty.py` re-run on the new tables.
- Combo direction diagnosis: ran on Linux, pushed as `c78c6e8`; gene-level direction errors, top wrong genes and model-vs-sum-of-own-singles metrics in `results/tables/runs/full/combo_direction_diagnosis*.csv` and `*_summary.json`.
  - Notebook 01 (Kang): early stop at epoch 390, 865.11 s (14 min 25 s), 2.22 s/epoch, `saved: true`.
- Results are committed under `results/tables/runs/full/`, `results/figures/runs/full/` and in the executed notebooks.

### Key results (full run, our own runs; not a reproduction of the paper)

- CellDISECT (notebook 02, 30 perturbations) beats the no-change baseline B0 on the top-20 DE direction in 28/30 perturbations (93%) and beats the random-delta baseline B2 on that metric in 22/30 (73%).
- Seen vs unseen: `pearson_delta` 0.416 vs 0.200; `top20_de_cosine` 0.727 vs 0.616. Unseen single-gene perturbations are the weakest group (`pearson_delta` 0.084, `top20_de_cosine` 0.444).
- CellDISECT does not beat the mean-delta baseline B1 overall: wins on `pearson_delta` 6/30 (20%), `mse` 4/30 (13%), `top20_de_cosine` 16/30 (53%).
- The additive single-gene baseline B3 is stronger on combinations: CellDISECT wins on `pearson_delta` 0/17, `mse` 0/17, `top20_de_cosine` 1/17 (6%). B3 uses only training single-gene deltas (no leakage); if a combo has a single gene without a measured training single delta, B3 uses the mean training single delta for that gene.
- Combo direction diagnosis (inference only): the model's combo predictions are far from the true combo direction (cosine 0.39 vs 0.93 for B3) and overlap only about 5 of the 20 true top-20 DE genes. Systematic false-positive genes appear in the model top-20 in all 17 combos, and one gene (ENSG00000197061) has the wrong sign in 8 of 14 combos where it is a true top-20 DE gene. The model is not a simple average of its own single-gene predictions in magnitude (relative norm about 0.44 of the additive sum) and its combo predictions are more similar to each other than the true combos are (pairwise cosine 0.64 vs 0.58).
- Gene-level follow-up (analysis only, commit `81ec770`): the false-positive genes (12 of the top 25) are mostly low-expression, sparse and noisy genes (mean control expression 0.50, mean CV 12.0, median rank 1,188 of 5,045), while the wrong-sign errors (3 of 25) are dominated by the histone gene HIST1H4C (`ENSG00000197061`; 8 wrong signs, control expression 3.14, CV 0.41, rank 25). Table: `results/tables/runs/full/combo_diagnosis_gene_followup.csv`.
- `pearson_mean` is high for every method (0.97-0.99), including B0; it cannot separate a model from a no-change baseline. B0 `pearson_delta` is NaN (zero delta).
- Kang (notebook 01): CellDISECT all-gene pearson 0.9286, delta pearson 0.8268; top-20 DE pearson 0.7904, delta pearson 0.8934; B0 control 0.7539 and -0.2106.
- On this laptop `model.save()` fails with MemoryError (scvi `save()` pickles the full GenePT dict; 0.88 GB pickle, checkpoint about 0.9 GB). Use `CELLDISECT_SAVE_MODEL=0` for smoke runs. Save and load passed on Linux.
- `gdown --kang` failed on gdown 7.0.0 (`fuzzy` argument); the Kang file was obtained by a manual download and checked by size and SHA256.

See `reports/final_research_summary.md` (final), `reports/technical_report.md` and `docs/limitations.md` for all numbers, tables and limits.
