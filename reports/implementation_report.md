# Implementation Report — CellDISECT Baseline Audit

Date: 2026-12-20, updated 2026-12-21 with the Linux pilot results, updated 2026-12-22 with the Linux full-run results. Status: final. The tutorial-config (`full`) runs of notebooks 02, 03 and 01 are done on the Linux GPU machine.

Labels used: **PASSED** (seen in our own run), **FAILED**, **UNVERIFIED** (not run or not checked), **BLOCKED**. Numbers from the paper or from the authors' tutorial output are "author-reported" and are not our evidence. The paper is a preprint (bioRxiv 2025.06.03.657578, not peer reviewed).

## 1. Objective and research question

- Build an independent, reproducible exploration of CellDISECT (Lotfollahi-lab, BSD-3-Clause, installed as `celldisect==0.1.7`).
- Answer: how does CellDISECT's counterfactual prediction performance vary across seen, unseen single-gene, and unseen combinatorial perturbations, and what limitations appear when predictions are compared with simple reference baselines?
- Target: a research application to the MEGA Research Group, Medical University of Vienna.

## 2. Two-machine setup

| Machine | Role | Limits |
|---|---|---|
| Windows laptop (this workspace): RTX 3050 Ti 4 GB, 15.6 GB RAM, everything on `D:` | code, environment, data inspection, tests, smoke tests, docs | no full training |
| Linux GPU machine (user-owned) | pilot and full training runs, final model metrics | needs NVIDIA GPU (>=8 GB VRAM preferred), >=16 GB RAM |

- Rule: the Windows machine holds the single source of truth (git repo, private GitHub remote `Kebabist/celldisect-baseline-audit`, branch `main`).
- Data and checkpoints are never committed.
- The Linux machine receives code from GitHub or, offline, through a git bundle (`celldisect-baseline-audit.bundle`).

## 3. Environment setup (Windows, all on D:)

### 3.1 Why a project-local Miniconda

- No admin rights, no system Python change, `C:` nearly full.
- Installed Miniconda silently to `tools/miniconda3` with `scripts/install_miniconda.ps1` (user-level, no PATH change).
- Created env `tools/envs/celldisect` with `conda create -p tools/envs/celldisect --override-channels -c conda-forge python=3.10 pip setuptools=80`.
  - Reason for conda-forge: default channels needed a Terms-of-Service acceptance; we did not change any user conda config.
- Caches and temp files: `tools/pip-cache`, `tools/conda-pkgs`, `tmp/` (all on D:).

### 3.2 Package installation

1. `pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121`
2. `pip install celldisect==0.1.7` (pulls scvi-tools 0.20.3, anndata 0.10.8, scanpy 1.11.5, jax 0.4.23 CPU on Windows, lightning, ray, scib, ...)
3. `pip install jupyter ipykernel nbconvert nbformat pytest`
4. `pip install "setuptools<81"` (80.10.2). Reason: scvi-tools 0.20.3 (via lightning_fabric) imports `pkg_resources`; setuptools >= 81 removed it.

### 3.3 Version choice

- `celldisect 0.1.7` (branch `main`) was chosen because the tutorial API functions (`predict_perturbation`, `predict_perturbations`, `perturbation_metrics`) are in that source tree and the package requires Python < 3.11.
- The beta `0.2.0b1` (branch `beta-colab`) does not contain these functions in the checked source.
- The official perturbation tutorial matches 0.1.7.

### 3.4 Other pins that matter

- Python 3.10.22, numpy 1.26.4, anndata 0.10.8, scanpy 1.11.5, scvi-tools 0.20.3, jax 0.4.23, setuptools 80.10.2, ipython 8.12.3, ipykernel 6.25.0, typing_extensions 4.5.0, nbconvert 7.17.2.
- `typing_extensions < 4.6` (celldisect pin) forces `ipython==8.12.3`; IPython 8.23 failed at startup with `ImportError: cannot import name 'TypeAliasType'`.
- `scvi-tools 0.20.3` forces `setuptools < 81` (`pkg_resources`).
- `python < 3.11`, `numpy < 1.27`.

### 3.5 Verification

- `tools/envs/celldisect/python.exe tools/verify_env.py` -> exit 0.
- `pip check` -> "No broken requirements found."
- CUDA: torch 2.1.2+cu121, `torch.cuda.is_available() == True`, RTX 3050 Ti Laptop, 4.29 GB, compute capability 8.6, matmul on GPU OK.
- JAX: `jax.devices() == ['TFRT_CPU_0']` on Windows (CUDA JAX is Linux-only).
- Metric self-test: perfect prediction gives pearson_mean 1.0, pearson_delta 1.0, mse 0.0.
- Lock files: `requirements-lock.txt` (253 lines), `environment.yml`.
- Setup scripts: `scripts/setup_windows.sh`, `scripts/setup_linux.sh`.

## 4. Data acquisition and integrity

### 4.1 Downloads

Command: `tools/envs/celldisect/python.exe src/download_data.py --data-dir data`

| File | Bytes | SHA256 |
|---|---|---|
| `norman/perturb_processed.h5ad` | 2,228,610,012 | `23ffb0fac6a847ff927cf7509d80d85052bfefbfb97610786a2dafaaefa0b6a0` |
| `norman.zip` | 168,758,985 | `c1938353f6f41829c9137f073ecb843ce4d4114528b001b48312b019f739d877` |
| `GenePT_emebdding_v2.zip` | 574,395,233 | `6193575dcbd7bbf214c8ca3eb518cb3d13272443f98ecd6c26402411a7ca745e` |
| `GenePT_gene_embedding_ada_text.pickle` | 460,797,248 | `fd297510ddd3040744033fde0b0f2cf15a40ac8b2fd2fb02f10667295e55c862` |

- Full hashes in `data/CHECKSUMS.md`.
- Resume support, retries, size checks in `download()`.
- Kang data (`--kang`): the gdown path failed on gdown 7.0.0 (`download() got an unexpected keyword argument 'fuzzy'`). The file was obtained by a separate download on Linux and checked: `kang_normalized_hvg.h5ad`, 544,912,376 bytes, SHA256 `f04d4d31cc5ff56588e34cb305cdf52b3eddaad273192857a95dd7f5bea1c437` (PASSED; recorded in `data/CHECKSUMS.md`).

### 4.2 Split reproduction

`src/data_prep.py` reproduces the tutorial steps with seed 42. `src/data_inspection.py` compares 17 items with the authors' tutorial output. Result: all 17 match, including holdout lists in exact order.

- Loaded: 91,205 cells x 5,045 genes; 284 raw conditions; 237 after label normalisation (105 single + 131 combo + ctrl); 4 perturbations removed for missing embeddings; 90,231 cells; 103 single + 129 combo + ctrl = 233.
- Train: 86,623 cells; 222 perturbations (98 single + 124 combo) + ctrl.
- Holdout single: FOXO4, FOXL2, ARRDC3, C19orf26, PTPN12.
- Holdout combo: MAP2K6+IKZF3, FEV+ISL2, FOXA3+FOXL2, LHX1+ELMSAN1, FOXA1+FOXL2.
- GenePT: 93,801 genes (incl. ctrl zero vector), dimension 1,536.
- Seen evaluation subset: 20 random training perturbations (seed 42).

### 4.3 Memory adaptation (sparse counts, chunked read)

- The h5ad stores `X` as sparse CSR (8.1% non-zero) but `layers['counts']` as a dense 91,205 x 5,045 float32 array (1.84 GB).
- The literal tutorial line `adata.X = adata.layers['counts'].copy()` plus subsetting needs about 5 GB free RAM and failed with `_ArrayMemoryError` on this laptop (about 2.7 GB free).
- `scanpy.read_h5ad(..., backed='r')` also loads the full dense layer into RAM.
- Fix: `src/data_prep.py::_read_counts_csr` reads the dense `counts` dataset with h5py in 4,096-row chunks and stores it as CSR (`sp.vstack`).
- Values are identical (counts are integers); filtered cell/perturbation counts and split lists match the tutorial exactly.
- `load_norman` filters cells before assigning `layers["counts"]`, so the sparse matrix is built once.
- scvi-tools 0.20.3 supports sparse count layers (`AnnTorchDataset` converts minibatches to dense).

### 4.4 Data inspection without loading the dense layer

- `src/data_inspection.py` reads metadata via h5py and `anndata._io.specs.registry.read_elem` (pinned anndata 0.10.8).
- Uses `compare_expected` from `data_prep.py`.
- Writes `results/tables/data_inspection.json` with all 17 checks.
- Verified byte-identical before and after code review fixes.

## 5. Data preparation code (`src/data_prep.py`)

Functions:

- `normalize_pert_label(label)`: merges `ctrl+GENE` / `GENE+ctrl` into `GENE`; keeps `GENE1+GENE2` and `ctrl`.
- `has_all_embeddings(pert, emb_dict)`: checks all atomic genes have embeddings.
- `compare_expected(observed)`: compares observed split values with `EXPECTED`; returns one row per check with match and exact-order match.
- `load_gene_embeddings(data_dir)`: loads GenePT pickle, converts to float32 arrays.
- `_read_counts_csr(h5ad, chunk_size=4096, layer="counts")`: chunked h5py read into sparse CSR.
- `load_norman(data_dir, verbose)`: applies tutorial steps 1.1-1.2, returns adata + loaded info.
- `prepare_norman(data_dir, seed=42, ...)`: full pipeline, returns adata, adata_train, adata_eval, gene_embeddings, holdout lists, train/seen/eval perturbation lists, observed dict.

Constants: `DELIMITER="+"`, `CONTROL_LABEL="ctrl"`, `PERTURBATION_KEY="perturbation"`, `N_HOLDOUT_SINGLE=5`, `N_HOLDOUT_COMBO=5`, `SPLIT_SEED=42`, `N_SEEN_EVAL=20`.

`EXPECTED` dict holds all 17 reference values, including holdout lists.

## 6. Model configuration (official tutorial, unchanged)

Architecture (notebook 02, perturbation tutorial): `n_layers=2, n_hidden=128, n_latent_shared=32, n_latent_attribute=32, dropout_rate=0.1, weighted_classifier=False`.

Notebook 01 (Kang) uses `weighted_classifier=True, cell_type_included=True` (Kang tutorial values).

Training: `max_epochs=1000, batch_size=256, recon_weight=20, cf_weight=0.8, beta=0.003, clf_weight=0.05, adv_clf_weight=0.014, adv_period=5, n_cf=1, early_stopping_patience=6, early_stopping=True, save_best=True, kappa_optimizer2=False, n_epochs_pretrain_ae=0`.

Plan: `lr=0.003, weight_decay=0.00005, ensemble_method_cf=True, lr_patience=5, lr_factor=0.5, lr_scheduler_metric='loss_validation', n_epochs_kl_warmup=10`.

Seeds: `scvi.settings.seed = 42`; split seed 42; eval seen-subset seed 42; `torch.set_float32_matmul_precision('medium')`.

`predict_perturbations`: source `ctrl`, 500 control cells sampled with Python `random.seed(0)` + `random.sample` (API default seed 0); `x_true` = all cells of the perturbation; model reads `adata.layers['counts']`.

## 7. Notebook generation (`scripts/build_notebooks.py`)

- Generates all three notebooks as `.ipynb` files from Python source.
- `md()` and `code()` helpers build cells; `notebook()` adds cell ids and metadata.
- `COMMON_HEADER` sets up imports, ROOT path, seeds, env vars (`CELLDISECT_RUN_TAG`, `CELLDISECT_MAX_EPOCHS`, `CELLDISECT_SAVE_MODEL`), output dirs, device.
- Rebuilding overwrites executed notebooks; re-run smoke to refresh outputs.
- Notebooks:
  - `01_basic_counterfactual_tutorial.ipynb`: Kang PBMC counterfactual (completed on Linux; raw `.h5ad` not committed or present on Windows).
  - `02_perturbation_prediction_tutorial.ipynb`: Norman perturbation prediction (main analysis).
  - `03_independent_analysis.ipynb`: baselines, failure analysis, effect size.

## 8. Evaluation code (`src/evaluation.py`)

### 8.1 Independent metric implementation

`independent_perturbation_metrics(pred, true, ctrl, top_n_de=20)`:

- Applies `log1p` to all inputs, takes cell means for 2-D arrays.
- `delta_pred = pred_mean - ctrl_mean`; `delta_true = true_mean - ctrl_mean`.
- Top-N DE genes = `argsort(-abs(delta_true))[:top_n_de]`.
- Returns: `pearson_mean`, `pearson_delta`, `mse`, `top{N}_de_pearson`, `top{N}_de_cosine`.
- `_pearson` returns NaN when denom is 0 (constant input).

Cross-checked against `celldisect.perturbation_metrics` on random data (rtol 1e-9). Tests pass.

### 8.2 Log-space profiles and baselines

- `perturbation_log_means(adata)`: mean of `log1p(counts)` per perturbation label. Reads sparse counts in chunks (no dense copy). Returns dict.
- `control_counts(adata_eval, n_source=500, seed=0)`: samples source control cells exactly as the model does (`random.seed(seed)` + `random.sample`). Returns count-scale array.
- `sample_true(adata_eval, pert, ...)`: all true cells of pert (count scale).
- `_to_count_scale(log_mean_pred, n_rows)`: broadcasts a log-space mean profile to n_rows and applies `expm1` (metric reapplies `log1p`).
- `metric_on_log_pred(pred_log_mean, x_ctrl, x_true, metric_fn, top_n_de)`: runs metric on a baseline prediction.

### 8.3 Baseline definitions (`baseline_predictions`)

All baselines use the same source control cells (seed 0, see `control_counts`), the same true cells, and the same metric function. Built in log1p space, passed through `expm1`.

- **B0_control**: predict no change (`x_pred = x_ctrl`). `pearson_delta` is NaN (zero delta has no correlation); `top20_de_cosine` ~ 0; `pearson_mean` high.
- **B1_mean_delta**: `x_pred = x_ctrl + mean over all training perturbations (mean_true_p - mean_ctrl)` in log1p space. A single global "average effect".
- **B2_random_delta**: `x_pred = x_ctrl + delta` of one seed-matched random training perturbation (same type: single for single, combo for combo). 5 deterministic draws per evaluated perturbation, seeds from `[seed, perturbation_index, draw]`. Report mean over 5 draws.
- **B3_additive** (combos only): for combo `A+B`, `x_pred = x_ctrl + delta_A + delta_B`, where `delta_A`, `delta_B` are the observed mean log1p deltas of single perturbations A and B if in training set, else the mean single delta. No B3 rows for single perturbations. B3 audit note: B3 uses only training single-gene deltas, so it has no leakage from evaluation or holdout perturbations; the unseen-gene fallback is the mean training single delta.

### 8.4 Summarize

`summarize_metrics(df, group_cols, model_col)`: mean, median, min, max per group. NaN values skipped and counted (`{metric}_n_nan`).

## 9. Visualization code (`src/visualization.py`)

Helpers (all save a PNG and close the figure; arrays are count-scale, functions apply log1p):

- `GROUP_ORDER`, `COLORS` (method color map).
- `plot_scatter_top_de(x_pred, x_true, x_ctrl, title, out_path, top_n_de=20)`: scatter of predicted vs true log1p mean expression, all genes (left) and top DE genes (right).
- `plot_metric_boxplots(df, out_path, method, metrics, title)`: boxplot with points per metric, grouped by (split, type). Handles tables with or without a `method` column.
- `plot_method_bars(agg, out_path, metrics, methods, title)`: bar panels of group means per method.
- `plot_effect_size(effect_df, out_path, title)`: ratio of predicted delta norm to true delta norm per perturbation (1 = correct effect size).

## 10. Tests (`tests/`)

18 tests total. Run: `tools/envs/celldisect/python.exe -m pytest tests -q` -> 18 passed (40.25 s).

`tests/test_data_integrity.py` (7 tests, skipped if data absent): label normalization, integer counts, non-empty cells, split sizes and holdouts, no holdout leakage into training, eval set has all groups, embeddings present for all atomic genes, zero control embedding.

`tests/test_metrics.py` (11 tests): keys match official; independent matches official on random data (rtol 1e-9); perfect prediction; no-change baseline (NaN pearson_delta, cosine 0, high pearson_mean); scale-insensitivity of Pearson-delta and cosine; manual MSE; `compare_expected`; control sampling matches model; baseline definitions (B0 NaN pearson_delta, B3 combos only + additive formula, B2 3 draws, determinism); visualization helpers; `summarize_metrics`.

Toy-data block checks: tutorial comparison helper, baseline definitions, figure helpers.

## 11. Smoke run (plumbing only, NOT evidence of model quality)

- Notebook 02, `CELLDISECT_RUN_TAG=smoke`, `CELLDISECT_MAX_EPOCHS=2`, GPU (RTX 3050 Ti, 4.29 GB VRAM), JAX on CPU.
- Training: 2 epochs in 31.3 s (15.7 s per epoch). `saved=false` (`CELLDISECT_SAVE_MODEL=0`).
- Predictions for 30 perturbations (5 unseen single, 5 unseen combo, 20 seen), 500 source control cells.
- Per-perturbation metrics table has 30 rows, no missing values.
- Group means (2 epochs, not meaningful for quality): seen pearson_delta 0.129 (20 perts), unseen 0.082 (10 perts). These show only that the pipeline produces finite values.
- Figures: scatter plots for 4 example perturbations, histograms, bar plot.
- Notebook 03 (same smoke metrics): B0 `pearson_delta` NaN as expected; B0 `pearson_mean` 0.973-0.994 across groups (the "pearson_mean trap" is real); B0/B1/B2 baselines computed for all 30 perturbations, B3 (combos only) for 17; win counts table saved; effect-size step skipped because `model.pt` is absent.

Baseline smoke results (plumbing only, 2 epochs):

| group (n perts) | model | B1 mean delta | B2 random delta (mean of 5) | B3 additive (combos only) |
|---|---|---|---|---|
| seen single (8) | 0.133 | 0.380 | 0.247 | - |
| seen combo (12) | 0.125 | 0.756 | 0.481 | 0.915 |
| unseen single (5) | 0.074 | 0.749 | 0.439 | - |
| unseen combo (5) | 0.089 | 0.777 | 0.385 | 0.928 |

Win counts (model better than baseline, smoke run): vs B0 on `top20_de_cosine` 23/30 and on MSE 0/30; vs B1 2/30 (`pearson_delta`), 5/30 (`top20_de_cosine`), 2/30 (MSE); vs B2 3/30, 11/30, 6/30; vs B3 (17 combos) 0/17 on all three metrics.

## 11b. Full run (Linux, tag `full`, GTX 1080 Ti 11.7 GB) — PASSED

| Run | Epochs run (max 1000) | Elapsed | Seconds per epoch | Saved | Notes |
|---|---|---|---|---|---|
| Notebook 02 (Norman, main) | 570 (early stop) | 4,579.95 s (1 h 16 min 20 s) | 8.035 | `saved: true` | `reloaded: false`; `gpu_memory_fraction: 0.5`; `jax_platform: "cpu"`; device `cuda` |
| Notebook 03 (independent analysis) | - | short | - | - | loaded `checkpoints/full/notebook02_norman/model.pt`; all tables + 4 figures; `notebook03_effect_size.csv` present |
| Notebook 01 (Kang) | 390 (early stop) | 865.11 s (14 min 25 s) | 2.218 | `saved: true` | `reloaded: false`; trained from scratch with the Kang tutorial config |

Notebook 02 by split (source: `results/tables/runs/full/notebook02_metrics_grouped_by_split.csv`):

| Split | n perts | pearson_mean | pearson_delta | mse | top20_de_pearson | top20_de_cosine |
|---|---|---|---|---|---|---|
| seen | 20 | 0.9873 | 0.4164 | 0.00825 | 0.9562 | 0.7267 |
| unseen | 10 | 0.9866 | 0.1998 | 0.00941 | 0.9477 | 0.6164 |

Authors' tutorial reference (author-reported): seen pearson_delta 0.3944, top20_de_cosine 0.7186; unseen pearson_delta 0.1521, top20_de_cosine 0.6096. Same range, not identical; not a reproduction claim.

Notebook 02 by group (also the CellDISECT rows of `notebook03_method_comparison.csv`):

| Group | n perts | pearson_mean | pearson_delta | mse | top20_de_pearson | top20_de_cosine |
|---|---|---|---|---|---|---|
| seen single | 8 | 0.9917 | 0.2917 | 0.00453 | 0.9549 | 0.5426 |
| seen combo | 12 | 0.9843 | 0.4995 | 0.01072 | 0.9571 | 0.8495 |
| unseen single | 5 | 0.9898 | 0.0840 | 0.00648 | 0.9735 | 0.4437 |
| unseen combo | 5 | 0.9834 | 0.3155 | 0.01234 | 0.9219 | 0.7890 |

Notebook 03 win counts (CellDISECT better than baseline, source: `notebook03_win_counts.csv`):

| Baseline | n compared | pearson_delta | top20_de_cosine | mse |
|---|---|---|---|---|
| B0 control | 30 | not comparable (NaN) | 28/30 (93%) | 9/30 (30%) |
| B1 mean delta | 30 | 6/30 (20%) | 16/30 (53%) | 4/30 (13%) |
| B2 random delta (mean of 5) | 30 | 13/30 (43%) | 22/30 (73%) | 13/30 (43%) |
| B3 additive (combos only) | 17 | 0/17 (0%) | 1/17 (6%) | 0/17 (0%) |

Effect size (predicted/true delta norm; 1 = correct size): CellDISECT 1.269 (seen single), 0.932 (seen combo), 1.290 (unseen single), 0.786 (unseen combo); B1 1.109, 0.580, 1.140, 0.552; B3 1.102 (seen combo), 0.867 (unseen combo).

Notebook 01 (Kang), CD14 Mono ctrl -> stimulated (source: `notebook01_kang_metrics.csv`):

| Method | Gene set | n genes | Pearson | Delta Pearson |
|---|---|---|---|---|
| CellDISECT | all genes | 5,000 | 0.9286 | 0.8268 |
| CellDISECT | top-20 DE (by \|true delta\|) | 20 | 0.7904 | 0.8934 |
| B0 control (no change) | all genes | 5,000 | 0.7539 | NaN |
| B0 control (no change) | top-20 DE (by \|true delta\|) | 20 | -0.2106 | NaN |

Key finding: CellDISECT beats the no-change baseline (top-20 DE direction 93%) and the random-delta baseline (73% on top-20 DE cosine, 22/30), but it does not beat the simple mean-delta baseline B1 overall, and the additive baseline B3 is stronger on combinations. `pearson_mean` is high for every method (0.97-0.99). *(Corrected 2026-12-23: an earlier revision printed 77% here instead of 73%.)*

Combo failure note (tables only; details in `reports/final_research_summary.md` section 8b and `reports/technical_report.md` section 9.5): both seen and unseen combos fail (0/17 wins on `pearson_delta` and `mse`, 1/17 on `top20_de_cosine`). Effect-size overstatement does not explain the loss: the model understates combos (ratio 0.932 seen, 0.786 unseen) and its size error is similar to B3. The loss is in direction. The model shrinks the largest combos most (true norm vs ratio Spearman -0.801), which can add to the MSE gap.

Uncertainty note (tables only; `scripts/stats_uncertainty.py` writes `results/tables/runs/full/notebook03_stats_*.csv`, including all-baseline gaps in `notebook03_stats_model_vs_baseline_gaps.csv`; methods note: `docs/statistical_methods.md`; details in `reports/final_research_summary.md` section 8c and `reports/technical_report.md` section 9.6): 95% bootstrap CIs and paired tests on the existing tables, no new training. Model vs B3 mean `pearson_delta` gap -0.479 (95% CI -0.567 to -0.396, Wilcoxon p=1.5e-05) across 17 combos; win rate vs B3 0/17 (Wilson 95% CI 0-18.4%). Win rate vs B1 `pearson_delta` 6/30 (bootstrap 95% CI 6.7-33.3%). Combo correlations: `pearson_delta` gap vs size gap rho -0.05 (CI -0.67 to 0.44, permutation p=0.85); true delta norm vs model ratio rho -0.80 (CI -0.94 to -0.44, p=0.0006). Numbers are from the anchor-fix rerun (commit `9c3f5d1`).

## 11c. Combo direction diagnosis (inference only, Linux, tag `full`)

Source: `scripts/diagnose_combo_direction.py` on `checkpoints/full/notebook02_norman/model.pt`, pushed as commit `c02ff74`. Outputs: `results/tables/runs/full/combo_direction_diagnosis.csv` (17 combos), `combo_direction_diagnosis_top_genes.csv` (25 genes), `combo_direction_diagnosis_summary.json`. Inference only: no training, no checkpoint change. Consistency check: `max_abs_diff_pd_B3_vs_committed` = 0.0; `control_profile_max_abs_diff` = 0.0; `max_abs_diff_pd_model_vs_committed` = 0.0096 (from unseeded `dist.rsample()` in `eval()` mode inside `scvi/nn/_base_components.py:290`, not control-cell sampling).

Key numbers:

- Group means (cosine of model prediction to true combo): seen combo 0.446, unseen combo 0.252, all 0.389. B3: seen 0.922, unseen 0.934, all 0.926.
- Top-20 DE cosine: model seen 0.848, unseen 0.790; B3 seen 0.963, unseen 0.983. Top-20 overlap: model about 5 of 20, B3 about 13-14 of 20.
- Model vs its own additive combination of singles: cosine 0.930 (seen) / 0.957 (unseen), relative norm about 0.44, cosine to mean training single 0.139 (seen) / 0.104 (unseen). The direct combo prediction beats the additive of its own singles on `pearson_delta` in all 17 combos.
- Pairwise cosine between the 17 combo delta vectors: model 0.642, B3 0.592, true 0.584.
- Gene-level: per combo the model misses about 15 of the 20 true top-20 genes and puts about 15 false-positive genes in its top-20. Top false-positive gene `ENSG00000261758` appears in the model top-20 in all 17 combos and never in the true top-20. Top wrong-sign gene `ENSG00000197061` has the wrong sign in 8 of the 14 combos where it is a true top-20 DE gene.
- Gene-level follow-up (top 25 genes; analysis only, no training, no GPU; commit `a2fb7ff`): `scripts/gene_followup.py` adds control expression, fraction of expressing control cells, noise (CV), expression rank and simple flags to the top genes; table `results/tables/runs/full/combo_diagnosis_gene_followup.csv`. False positives (12 of 25): mean control expression 0.50, mean fraction 0.26, mean CV 12.0, median rank 1,188 of 5,045, 1 of 12 housekeeping-like — mostly low-expression, sparse and noisy genes. Wrong-sign genes (3 of 25): mean control expression 2.12, mean fraction 0.95, mean CV 0.43, median rank 69 of 5,045; dominated by the histone gene `ENSG00000197061` (HIST1H4C; 8 wrong signs, control expression 3.14, CV 0.41, rank 25, housekeeping-like).
- Conclusion: the combo loss is a direction problem, not a size problem. The model uses gene-specific information (not close to the mean training single) but does not combine the two genes' effects in a way that matches the measured combo. Its combo predictions are more similar to each other than the true combos are.

## 12. Problems found and how they were handled

| Problem | Handling | Status |
|---|---|---|
| Default conda channels need Terms-of-Service acceptance | use conda-forge only | PASSED |
| `pkg_resources` missing for scvi-tools 0.20.3 | `setuptools<81` (80.10.2) | PASSED |
| Dense counts layer (1.71 GB) out-of-memory on filter; `read_h5ad(backed='r')` also loads it | chunked h5py read into sparse CSR; split values and `data_inspection.json` unchanged | PASSED |
| IPython 8.23 vs typing_extensions 4.5.0 (`TypeAliasType`) | pin ipython 8.12.3, ipykernel 6.25.0 | PASSED |
| `model.history_` is a dict, not DataFrame | notebooks handle both | PASSED |
| `model.save()` MemoryError on this laptop | scvi `save()` pickles `init_params_` incl. full GenePT dict: pickle 877,504,448 bytes; model.pt about 0.9 GB. Added `CELLDISECT_SAVE_MODEL` flag + `try/except MemoryError` guard. On Linux: pilot and full saves PASSED (`saved: true`), and notebook 03 loaded `checkpoints/full/notebook02_norman/model.pt` for the effect-size check (PASSED) | FAILED on Windows; save and load PASSED on Linux |
| `gdown --kang` failed on gdown 7.0.0 (`fuzzy` argument) | Kang file obtained by a manual download on Linux; checked by size and SHA256 (544,912,376 bytes; `f04d4d31...`) | Kang data PASSED (manual download) |
| Two novel metric tests failed | test data was wrong (narrow gene baseline range; non-linear log1p scaling); tests fixed, metrics untouched; 6/6 pass | PASSED |
| Code review fixes (baselines, data prep, visualization, notebooks) | matched control sampling; B2 5 draws; B3 combos only; chunked sparse reads; shared helpers; tests added | PASSED (18 tests, byte-identical data inspection JSON) |

## 13. Code review fixes (post-smoke)

A review pass after the smoke run changed the baseline code and regenerated the smoke outputs. Model code was not changed.

- `src/evaluation.py`: baselines now sample the same 500 control cells as the model (`random.seed(0)` + `random.sample`); B2 makes 5 deterministic draws per perturbation with seeds `[seed, perturbation_index, draw]`; B3 computed for combos only; `perturbation_log_means` reads sparse counts in chunks; `summarize_metrics` guards all-NaN metrics.
- `src/data_prep.py`: added `compare_expected`; `_read_counts_csr` reads the dense `counts` layer from disk with h5py in 4096-row chunks; `load_norman` filters cells before assigning `layers['counts']`.
- `src/data_inspection.py`: reads metadata with h5py and `anndata._io.specs.registry.read_elem`; uses `compare_expected`.
- `src/visualization.py`: fixed the `plot_metric_boxplots` method filter, the jitter helper, multi-metric `plot_method_bars`, and the `plot_effect_size` title parameter.
- `scripts/build_notebooks.py`: notebooks 02 and 03 use the shared helpers (`compare_expected`, `plot_scatter_top_de`, `plot_metric_boxplots`, `plot_method_bars`, `plot_effect_size`, `METHOD_COLORS`); removed an unused import; merged the `n_perts` column; added cell ids; updated text.
- `tests/test_metrics.py`: added tests for `compare_expected`, control-sampling match, baseline definitions, visualization helpers, and `summarize_metrics`.
- Docs and reports updated (`experiment_protocol.md`, `limitations.md`, `reproducibility.md`, `environment_report.md`, `implementation_plan.md`, `technical_report.md`, `final_research_summary.md`).

Verification after the fixes: `pytest tests -q -p no:warnings` -> 18 passed; `src/data_inspection.py` exit 0 with JSON byte-identical to the earlier run (all 17 checks match); notebooks 02 and 03 smoke re-executed successfully (exit 0, outputs refreshed).

## 14. Git, bundle, and transfer

- Private GitHub repository `https://github.com/Kebabist/celldisect-baseline-audit`, branch `main`, remote `origin`. Commit and push only when the user asks.
- Repo-local identity: `Kebabi-Dev <Kebabi-Dev@localhost>` (global was empty).
- Commits:
  - `18358e6` Initial local snapshot of the CellDISECT exploration for transfer to the Linux GPU machine.
  - `7008dc5` Update interim reports and docs with smoke baseline numbers and code review fixes.
  - `896fc4e` Add transfer checklist for Linux GPU handoff.
  - Later commits up to `5981ba8` (2026-12-21): CPU JAX on Linux, tracked `tools/verify_env.py`, GPU/CPU resource caps in the notebooks, pilot results in the reports, tmux full-run commands in the guides, the Kang plan and Kang check steps, docs updates; `5981ba8` adds the full-run results (tables, figures, executed notebooks, data/CHECKSUMS.md Kang line) from the Linux machine.
  - `9c3f5d1` (2026-12-22, Linux): notebook 03 results after the control-anchor fix (`02baac3`).
- This update (2026-12-22, Windows): full-run numbers in the reports and docs, bundle rebuilt at the newest commit on `main`.
- `.gitignore` excludes data files (allows `data/CHECKSUMS.md`), `tools/*` (except `tools/verify_env.py`), tmp/, checkpoints/, results/, logs/, scvi_log/, notebooks/scvi_log/.
- Bundle at `D:\Disect\celldisect-baseline-audit.bundle` (built with `HEAD --branches --tags` at the newest commit on `main`), `git bundle verify` OK (rebuilt after commit `5981ba8` and after the report/docs update of 2026-12-22).
- A transfer checklist document was added with bundle path, verification steps, pilot/full commands, 2-hour authorization rule, output-copy rules; it shipped inside the bundle (removed later in the public-release cleanup, 2026-12-23, after the transfer was complete).

## 15. Done on the Linux GPU machine

1. Updated the clone, ran `tools/verify_env.py`, `pip check` and `pytest` (18 passed).
2. Full run notebook 02 + notebook 03 with tag `full` and the resource caps active: early stop at epoch 570, 4,579.95 s, 8.03 s/epoch, `saved: true`; notebook 03 loaded the checkpoint and wrote all tables and figures (PASSED).
3. Kang file downloaded by a separate route (544,912,376 bytes, SHA256 recorded); notebook 01 full run: early stop at epoch 390, 865.11 s, 2.22 s/epoch, `saved: true`, metrics and figure written (PASSED).
4. Small outputs copied back and committed in `5981ba8`.
5. Reports and docs updated on Windows with the real numbers (this update); bundle rebuilt.

## 16. Key limitations (final)

- Small unseen groups (n=5 single, n=5 combo); one random split (seed 42); only 20 of 222 training perturbations evaluated as seen.
- One cell line for the main analysis (Norman K562); no cell-type covariate.
- `pearson_mean` is not a perturbation-effect metric (B0 scores 0.973-0.994 in the full run).
- `pearson_delta` is NaN for B0 (zero delta has no correlation).
- Pearson delta and cosine ignore effect size (scale-insensitive); MSE and the delta-norm ratio do not.
- Top-20 DE genes chosen with ground truth (oracle selection flatters all methods).
- CellDISECT does not beat the mean-delta baseline B1 on delta metrics overall (6/30 on `pearson_delta`, 4/30 on `mse`), and loses to the additive baseline B3 on combinations (0/17 on `pearson_delta` and `mse`, 1/17 on `top20_de_cosine`). Unseen single-gene perturbations are the weakest group (`pearson_delta` 0.084; 0/5 wins against B1).
- Effect sizes: CellDISECT is close to the true norm (0.79-1.29) but inflates single-gene effects; B1 shrinks combination effects to about half.
- Kang (notebook 01): trained from scratch with the Kang tutorial config, top-20 DE genes by |true delta| instead of Wilcoxon DEGs, `train_plan_experimental` not passed, B0 baseline only, one split and one comparison.
- `model.save()` failed on Windows (MemoryError); save and load PASSED on Linux.
- JAX runs on CPU on both machines (CellDISECT does not run JAX compute); the full run recorded `jax_platform: "cpu"` and `gpu_memory_fraction: 0.5`. The rewritten Linux setup script was not run from a clean environment (UNVERIFIED).
- Paper is a preprint; author-reported claims are not peer reviewed and not reproduced here.

## 17. Evidence ledger

- PASSED: environment build + verification; data download sizes + SHA256 (Norman, GenePT, Kang); 17/17 split checks; 18/18 tests on Windows and on Linux; notebook 02 smoke run end-to-end; notebook 03 smoke run; baseline code review fixes; metric cross-check vs official; B0 NaN pearson_delta; Linux pilot (10 epochs, 79.8 s, 7.98 s/epoch, GTX 1080 Ti); Linux full run notebook 02 (570 epochs, 4,579.95 s, 8.03 s/epoch, `saved: true`, caps active); notebook 03 full run (checkpoint load, effect-size table, 4 figures); notebook 03 anchor-fix rerun (commit `9c3f5d1`); stats script rerun on Windows on the new tables; combo direction diagnosis (commit `c02ff74`, inference only, 17 combos); notebook 01 Kang full run (file present, 390 epochs, 865.11 s, 2.22 s/epoch, `saved: true`, metrics, figure).
- UNVERIFIED: clean-environment run of the rewritten `scripts/setup_linux.sh`.
- FAILED: `model.save()` on the Windows laptop (MemoryError); old CUDA JAX install command (broken, removed); `gdown --kang` on gdown 7.0.0 (`fuzzy` argument).
- BLOCKED: none.
