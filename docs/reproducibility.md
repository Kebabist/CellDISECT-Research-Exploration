# Reproducibility

This document records how to rebuild the environment, get the data, and rerun every result. All commands assume the repository root as working directory.

## 0. Current reproduction status summary (2026-12-23)

We distinguish five distinct reproduction categories rather than treating them as interchangeable:

| Category | Components |
|---|---|
| **Successfully reproduced** | `scripts/stats_uncertainty.py` outputs (4/4 `notebook03_stats_*.csv` SHA256 byte-identical in an isolated rerun); local Norman & GenePT dataset SHA256 checksums (4/4 files matching `data/CHECKSUMS.md`). |
| **Independently verified** | Installed `celldisect==0.1.7` matches upstream `Lotfollahi-lab/CellDISECT` `main` (`a86f9f3`) byte-for-byte; `notebooks/01..03.ipynb` match `scripts/build_notebooks.py` source cells (15/15, 19/19, 21/21); all 71 gap rows and 11 win-count rows recomputed (`max \|err\| = 1.11e-16`); `tests/test_metrics.py` passes (11/11); `norman/perturb_processed.h5ad` metadata verified via `h5py` (91,205 × 5,045). |
| **Partially reproduced** | Preprocessing & split verification (17/17 checks recorded in `results/tables/data_inspection.json`; full `prepare_norman` rerun requires ~4–5 GB free RAM, skipped when low RAM); `pytest tests -v -rs` (14/20 data-free tests run locally and in CPU CI; 6 Norman-data tests skipped cleanly when data is absent). |
| **Not reproduced** | Full GPU training (NB02 570 epochs, NB01 390 epochs); full checkpoint inference / `diagnose_combo_direction.py` rerun (trained `.pt` checkpoints are not committed or archived locally); clean-environment Linux install (`scripts/setup_linux.sh`). |
| **Not independently verifiable** | `data/kang_normalized_hvg.h5ad` checksum/split (file absent on Windows machine); Harvard Dataverse Norman license terms (HTTP 403 on 2026-12-23); causal SSE impact of `px_cf.mean` vs `px_cf.mu` without the Linux checkpoint. |

> **Script overwrite warning:** `tools/verify_env.py`, `src/data_inspection.py`, `scripts/stats_uncertainty.py`, `scripts/gene_followup.py`, and `scripts/build_notebooks.py` currently write directly to canonical paths in `results/` or `notebooks/` (no `--out` flag). Back up or run in an isolated copy/worktree before re-executing them.

## 1. Pinned software

- Python 3.10.22 (conda-forge), PyTorch 2.1.2 + CUDA 12.1, torchvision 0.16.2.
- `celldisect==0.1.7` (PyPI; branch `main` of `Lotfollahi-lab/CellDISECT`), `scvi-tools==0.20.3`, `anndata==0.10.8`, `scanpy==1.11.5`, `numpy==1.26.4`, `jax==0.4.23`, `jaxlib==0.4.23`, `lightning==2.2.5`, `ray==2.9.3`.
- Notebook stack: `ipython==8.12.3`, `ipykernel==6.25.0`, `nbconvert==7.17.2`, `nbformat`, `jupyter`.
- `setuptools==80.10.2` (must be < 81: scvi-tools 0.20.3 imports `pkg_resources`).
- Full list: `requirements-lock.txt` (261 lines total = 8 comment lines + 253 pinned packages). `tools/pip-freeze.txt` is a local freeze of the Windows environment and is not committed.

### Windows (project-local conda under `tools/`)

```bash
bash scripts/setup_windows.sh
# or manually:
#   tools/miniconda3/Scripts/conda.exe create -y -p tools/envs/celldisect --override-channels -c conda-forge python=3.10 pip setuptools=80
#   tools/envs/celldisect/python.exe -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
#   tools/envs/celldisect/python.exe -m pip install celldisect==0.1.7
#   tools/envs/celldisect/python.exe -m pip install jupyter "ipykernel==6.25.0" "ipython==8.12.3" nbconvert nbformat pytest "setuptools<81"
tools/envs/celldisect/python.exe tools/verify_env.py
```

### Linux GPU machine

```bash
bash scripts/setup_linux.sh      # conda env celldisect, torch cu121, requirements-lock.txt, CPU JAX, verify
```

Alternatively `conda env create -f environment.yml` (installs `torch==2.1.2+cu121` from the cu121 index and `-r requirements-lock.txt`).
The Linux full runs used the existing `celldisect` env (18 tests passed, `jax_platform: "cpu"`, `gpu_memory_fraction: 0.5`). A clean-environment run of `scripts/setup_linux.sh` or `environment.yml` on the Linux machine is UNVERIFIED.

## 2. Data

```bash
python src/download_data.py --data-dir data        # Norman + GenePT; add --kang for Kang (Google Drive)
python src/data_inspection.py
```

- Norman: `https://dataverse.harvard.edu/api/access/datafile/6154020` -> `data/norman.zip` -> `data/norman/perturb_processed.h5ad` (2,228,610,012 bytes).
- GenePT: `https://zenodo.org/records/10833191/files/GenePT_emebdding_v2.zip?download=1` -> `data/GenePT_gene_embedding_ada_text.pickle` (460,797,248 bytes).
- `src/download_data.py` verifies trusted expected SHA256 constants from `data/CHECKSUMS.md` for Norman and GenePT **before** extracting archives or accepting an existing file, and `src/data_prep.py:load_gene_embeddings()` verifies the trusted GenePT SHA256 **before** calling `pickle.load()`. Kang remains unverified by pinned hash because it is distributed via Google Drive without an official checksum manifest (the locally observed SHA256 is recorded in `data/CHECKSUMS.md`).
- Kang: Google Drive file id `1z8gGKQ6oDoi2blCU2IVihKA38h5fORRp` -> `data/kang_normalized_hvg.h5ad` (544,912,376 bytes, SHA256 `f04d4d31cc5ff56588e34cb305cdf52b3eddaad273192857a95dd7f5bea1c437`). Downloaded manually on the Linux machine on 2026-12-21 because `gdown --kang` failed on gdown 7.0.0 (`download() got an unexpected keyword argument 'fuzzy'`); see deviation 11.

`src/data_inspection.py` reproduces the tutorial split and compares all 17 items with the authors' tutorial output (`results/tables/data_inspection.json`). Our last run: all match, including the holdout lists in exact order.

## 3. Seeds and determinism

- `scvi.settings.seed = 42` (before model creation), `torch.set_float32_matmul_precision("medium")`.
- Split seed 42 (`np.random.seed(42)`; 5 held-out single, 5 held-out combo; then again seed 42 for the 20 seen evaluation perturbations).
- `predict_perturbations(..., seed=0)` (API default; the official tutorial does not pass a seed). Sampling of 500 control cells uses Python `random.seed(0)` + `random.sample`; `src/evaluation.py` repeats this sampling for the baselines.
- B2 random-delta draws use `np.random.default_rng([seed, perturbation_index, draw])` with `seed=0`, `draw` in 0..4: deterministic and per perturbation.
- Limits: GPU kernels are not bitwise deterministic; identical numbers on another GPU or driver are not expected. A rerun with the same hardware/software should give close values, not identical floats.

## 4. Running the notebooks

Each notebook reads two environment variables:

| Variable | Values | Meaning |
|---|---|---|
| `CELLDISECT_RUN_TAG` | `smoke`, `pilot`, `full` | output folder `results/.../runs/<tag>/` and `checkpoints/<tag>/` |
| `CELLDISECT_MAX_EPOCHS` | integer | default 2 (smoke), 10 (pilot), 1000 (full) |
| `CELLDISECT_SAVE_MODEL` | `1` (default) or `0` | `0` skips `model.save()` (use on low-RAM machines; see the note on checkpoints below) |

```bash
# Notebook 02 (Norman perturbation) - main analysis
export CELLDISECT_RUN_TAG=smoke CELLDISECT_MAX_EPOCHS=2
jupyter nbconvert --to notebook --execute --inplace notebooks/02_perturbation_prediction_tutorial.ipynb

# On the Linux GPU machine (done 2026-12-21): pilot, then full after the time estimate was reported and authorized
export CELLDISECT_RUN_TAG=pilot CELLDISECT_MAX_EPOCHS=10
jupyter nbconvert --to notebook --execute --inplace notebooks/02_perturbation_prediction_tutorial.ipynb
export CELLDISECT_RUN_TAG=full CELLDISECT_MAX_EPOCHS=1000
jupyter nbconvert --to notebook --execute --inplace notebooks/02_perturbation_prediction_tutorial.ipynb
# full run result: early stop at epoch 570, 4,579.95 s, 8.03 s/epoch, saved: true

# Notebook 03 (independent analysis) uses the metrics and model of the same tag
CELLDISECT_RUN_TAG=full jupyter nbconvert --to notebook --execute --inplace notebooks/03_independent_analysis.ipynb

# Notebook 01 (Kang) - needs the Kang file
CELLDISECT_RUN_TAG=full jupyter nbconvert --to notebook --execute --inplace notebooks/01_basic_counterfactual_tutorial.ipynb
```

If `checkpoints/<tag>/notebook02_norman` exists, notebook 02 loads the model instead of training. Delete that folder (or use a new tag) to retrain.

The notebooks were generated by `scripts/build_notebooks.py`; edit that file and rebuild if a code change is needed in both the source and the notebook.

## 5. Deviations from the official notebooks (complete list)

| # | Official notebook | Here | Reason |
|---|---|---|---|
| 1 | Colab cells, `google.colab.drive`, Google Drive paths | removed; local paths under the repo | run on own machines |
| 2 | Kang pretrained model loaded from Google Drive | train from scratch with the tutorial config; local save | own-run evidence only; the pretrained file may not be reachable |
| 3 | `wget` for data in notebook 02 | `src/download_data.py` (urllib, checksum record) | resume, checksums, Windows support |
| 4 | dense `adata.X = adata.layers['counts'].copy()` | chunked h5py read of the dense `counts` layer (4096 rows at a time) into sparse CSR | full dense layer needs 1.71 GB RAM (`read_h5ad(backed='r')` also loads it); free RAM here was ~2.7 GB. Values are identical; split matches exactly |
| 5 | `model.train(..., train_plan_experimental=False)` in the Kang notebook | not passed | `train()` does not accept this argument in 0.1.7 (it would go to trainer kwargs and fail) |
| 6 | `%load_ext autoreload`, `%autoreload 2` | removed | no autoreload in batch runs |
| 7 | Kang top-20 DEGs from Wilcoxon `rank_genes_groups` | top-20 by true delta \|mean log1p difference\| | consistent with `perturbation_metrics`; avoids a large DE step in smoke runs |
| 8 | `model.history_` assumed to be a DataFrame | handles dict or DataFrame | scvi-tools 0.20.3 returns a dict |
| 9 | tutorial prints only | also writes CSV/JSON tables, figures, train info JSON, and a data-check table | evidence traceability |
| 10 | notebook 02 tutorial prints `perturbation_metrics` in a loop | notebook 03 adds baselines B0-B3, failure analysis and effect-size check; an independent metric implementation is cross-checked against the official function in tests | research question |
| 11 | Kang notebook downloads `data/kang_normalized_hvg.h5ad` with gdown | on Linux the script download failed on gdown 7.0.0 (`fuzzy` keyword); the file was obtained by a manual download and checked by size and SHA256 (544,912,376 bytes; `f04d4d31...`) | gdown API change; the file content is the same tutorial file |

Tutorial configuration values (architecture, losses, optimizer, epochs, batch size, split) are unchanged. Notebook 01 uses the Kang tutorial's `weighted_classifier=True`; notebook 02 uses the perturbation tutorial's `weighted_classifier=False`.

### Note on checkpoints (large files, RAM during save)

In `celldisect 0.1.7`, `model.save()` (inherited from scvi-tools 0.20.3) serialises `init_params_`, and `init_params_` contains `model_kwargs['predefined_pert_embeddings']` = the full GenePT dict of 93,801 genes x 1,536 floats. Measured pickle size of `init_params_` alone: 877,504,448 bytes (about 0.88 GB). Consequences:

- A saved `model.pt` is about 0.9 GB. Checkpoints are never committed (see `.gitignore`).
- On this Windows laptop (about 2.7-6.6 GB free RAM) `model.save()` raised `MemoryError` twice (once with 2.7 GB and once with about 6.6 GB free RAM) during `torch.save`. With `CELLDISECT_SAVE_MODEL=0` the notebook skips the save and continues; with the default `1` the save is wrapped in `try/except MemoryError` and logs `saved=false` + `save_error=MemoryError` in `notebook02_train_info.json`.
- Save therefore **FAILED on Windows** (MemoryError) and **PASSED on Linux** (`saved: true` in the pilot and the full runs, 2026-12-21). Notebook 03 loaded `checkpoints/full/notebook02_norman/model.pt` and wrote `notebook03_effect_size.csv` (load PASSED). Notebooks 02 and 01 themselves did not reload the model (`reloaded: false`). Notebook 03 skips the effect-size check when `model.pt` is absent and prints a message.

## 6. Tests

```bash
tools/envs/celldisect/python.exe -m pytest tests -q
```

- `tests/test_metrics.py`: independent metric code vs official `perturbation_metrics` on random data (all five metrics, rtol 1e-9), perfect prediction, no-change baseline (NaN pearson_delta, cosine 0, high pearson_mean), scale-insensitivity of Pearson-delta and cosine, manual MSE.
- `tests/test_data_integrity.py`: label normalisation, integer counts, non-empty cells, split sizes and holdout lists vs the tutorial, no holdout leakage into training, embeddings present for all atomic genes, zero control embedding.
- A small toy-dataset block in `tests/test_metrics.py` checks the tutorial comparison helper, the baseline definitions (control sampling matches the model, B3 combos only and equal to the additive delta, B2 deterministic draws), and the figure helpers in `src/visualization.py`. B3 audit note: B3 uses only training single-gene deltas (no leakage); unseen single genes use the mean training single delta.
- Resource note: `tests/test_data_integrity.py` loads the full Norman h5ad (2.2 GB) and the GenePT embeddings in one Python process. It needs roughly 4-5 GB of free RAM. On a laptop with little free memory it can fail with `MemoryError` when other applications are open; close applications or run the file alone (`pytest tests/test_data_integrity.py -q`). Expected result: 18 passed.

## 7. Running on another machine

The repository contains the source code, notebooks, configurations, tests and the small full-run tables and figures. Data, checkpoints and the local environment are not tracked. To rerun on a Linux GPU machine:

```bash
git clone https://github.com/Kebabist/celldisect-baseline-audit.git
cd celldisect-baseline-audit
bash scripts/setup_linux.sh
source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate celldisect
python src/download_data.py --data-dir data          # add --kang for the Kang file
python src/data_inspection.py --data-dir data
python -m pytest tests -q
# then run the notebooks as in section 4
```

Notebook 03, `scripts/diagnose_combo_direction.py` and `scripts/gene_followup.py` need `checkpoints/full/notebook02_norman/model.pt` (about 0.9 GB). If the checkpoint is absent, notebook 02 trains it first (full run: about 1 h 16 min on a GTX 1080 Ti). Never commit data or checkpoints.

### Note on the baseline control-anchor fix (commit `9c3f5d1`)

The first full-run tables anchored the baselines B1/B2/B3 to the mean of all control cells, while the model and B1's delta metric use 500 sampled control cells. After the fix in `src/evaluation.py` (commit `02baac3`), all baselines use the same sampled anchor as the model. Notebook 03 was re-run on the checkpoint (commit `9c3f5d1`) and `scripts/stats_uncertainty.py` was re-run on the new tables. Model rows are identical between the old full-run tables (`2ad9e52`) and `9c3f5d1`; the largest `pearson_delta` change is 0.0205 for B3, 0.0393 for B1 and 0.0643 for B2. The trained model and checkpoint are unchanged.

## 8. Output map

```
results/tables/environment_verify.json      package versions, CUDA/JAX checks, API checks
results/tables/data_inspection.json         raw file info + 17 tutorial comparison checks
results/tables/runs/<tag>/
    notebook02_data_summary.json            split sizes, holdout lists, seen-eval list (notebook 02)
    notebook02_train_info.json              epochs run, elapsed seconds, seconds/epoch, GPU info
    notebook02_metrics_model.csv            per-perturbation model metrics (notebook 02)
    notebook02_metrics_grouped*.csv         grouped summaries (notebook 02)
    notebook02_metrics_by_split_model.csv   seen/unseen means with authors' reference printed (notebook 02)
    notebook03_model_grouped.csv            model metrics by group (notebook 03)
    notebook03_baselines_long.csv           B0, B1, B2 (all 5 draws), B3 (combos only), all metrics (notebook 03)
    notebook03_baselines_wide.csv           B0, B1, B3 (combos only) and B2 mean over 5 draws (notebook 03)
    notebook03_combined_per_perturbation.csv model + baselines, one row per pert/method (notebook 03)
    notebook03_method_comparison.csv        means per method and group (notebook 03)
    notebook03_win_counts.csv               model better than baseline counts (notebook 03)
    notebook03_failure_analysis.csv         per-perturbation characteristics and gaps (notebook 03)
    notebook03_effect_size.csv              predicted/true delta norm ratios (notebook 03)
    notebook03_summary.json                 machine-readable summary for the report (notebook 03)
    notebook03_stats_win_counts.csv         win rates with bootstrap and Wilson intervals (scripts/stats_uncertainty.py)
    notebook03_stats_model_vs_baseline_gaps.csv  paired gaps and sign/Wilcoxon tests vs B1, B2 (scripts/stats_uncertainty.py)
    notebook03_stats_model_vs_b3_gaps.csv   paired gaps and tests vs B3, combos only (scripts/stats_uncertainty.py)
    notebook03_stats_combo_correlations.csv Spearman correlations across combos with permutation p (scripts/stats_uncertainty.py)
    combo_direction_diagnosis.csv           17 combo rows: direction metrics, model vs B3, model vs own additive sum, gene error counts (scripts/diagnose_combo_direction.py)
    combo_direction_diagnosis_top_genes.csv top 25 genes by squared error across combos (scripts/diagnose_combo_direction.py)
    combo_direction_diagnosis_summary.json  group means, pairwise cosines, top genes, consistency check (scripts/diagnose_combo_direction.py)
    combo_diagnosis_gene_followup.csv       control expression, CV, rank and housekeeping flag for top diagnosis genes (scripts/gene_followup.py)
results/figures/runs/<tag>/*.png            figures
reports/fig_combo_direction.png             summary figure of the combo direction diagnosis
```

The `notebook03_stats_*.csv` tables are generated by `scripts/stats_uncertainty.py` from the notebook 03 tables and are tracked in git (`results/` is ignored, so they were added with `git add -f`). A rerun on the committed notebook 03 tables on 2026-12-23 reproduced all four files byte-identically.

Only the `full` tag with early stopping and `CELLDISECT_MAX_EPOCHS=1000` is a tutorial-config run. `smoke` is a smoke test only. `pilot` is a modified pilot.
