# Technical Report — CellDISECT Baseline Audit

Status: final (audit-remediated 2026-12-23). Covers Phase 0-3, the Windows smoke test, the Linux pilot, the Linux tutorial-config (`full`) runs of notebooks 02, 03 and 01 on 2026-12-21. All numbers below come from our own runs. They are an independent tutorial-config re-run and baseline audit, **not** a reproduction of the paper. The paper is a preprint (not peer reviewed). See `docs/model_explanation.md` section 6 and `docs/limitations.md` for upstream `celldisect==0.1.7` behaviors and split caveats.

Labels: PASSED (seen in our own run), FAILED, UNVERIFIED, BLOCKED. Author-reported numbers are not our evidence.

## 1. Objective

Answer: *How does CellDISECT's counterfactual prediction performance vary across seen, unseen single-gene, and unseen combinatorial perturbations, and what limitations become visible when predictions are compared with simple reference baselines?*

Target: independent, reproducible exploration of CellDISECT (Megas et al., bioRxiv 2025.06.03.657578, **preprint**) for a research application to the MEGA Research Group, Medical University of Vienna.

## 2. What was done

| Phase | Result | Evidence |
|---|---|---|
| 0 Capability audit | PARTIALLY PASSED at audit; environment setup possible with a project-local Python 3.10 | `docs/phase0_audit.md` |
| 1 Environment | PASSED on Windows: Miniconda in `tools/miniconda3`, env `tools/envs/celldisect` (Python 3.10.22, torch 2.1.2+cu121, CUDA available, celldisect 0.1.7, scvi-tools 0.20.3) | `docs/environment_report.md`, `results/tables/environment_verify.json` |
| 2 Background and model docs | PASSED: research background, model explanation, protocol, implementation plan | `docs/research_background.md`, `docs/model_explanation.md`, `docs/experiment_protocol.md`, `docs/implementation_plan.md` |
| 3 Data | PASSED: Norman + GenePT downloaded on D:, checksums recorded; prepared split matches all 17 tutorial checks (same holdout lists in the same order) | `data/CHECKSUMS.md`, `results/tables/data_inspection.json` |
| 4 Smoke test (notebook 02, 2 epochs) | PASSED: executed end-to-end on GPU; 30 perturbations scored, tables and 6 figures written | `results/tables/runs/smoke/`, `results/figures/runs/smoke/` |
| 5 Smoke test (notebook 03) | PASSED for the code path: baselines B0-B3, win counts, failure table, summary JSON. Effect-size check skipped (no checkpoint; save failed on RAM, see below). | `results/tables/runs/smoke/notebook03_*` |
| Tests | PASSED: 18 tests (7 data integrity, 11 metrics/baselines/figure helpers); `pytest tests -q` on Windows and on Linux (18 passed in 16.55 s). *(Historical pre-remediation count; 2 data-free SHA256 guard tests were added on 2026-12-23, bringing the suite to 20: 14 data-free + 6 Norman-data.)* | `tests/` |
| 6 Linux pilot (notebook 02 + 03, modified pilot) | PASSED: 10 epochs on GTX 1080 Ti, 79.8 s total, 7.98 s per epoch; checkpoint saved (`saved: true`); notebook 03 executed. Ran on the old clone before the CPU JAX and resource-cap fixes. | `results/tables/runs/pilot/notebook02_train_info.json`, Linux terminal log |
| Linux full run, notebook 02 + 03 | PASSED: early stop at epoch 570 of 1000, 4,579.95 s (1 h 16 min), 8.03 s per epoch; `saved: true`; caps active (`gpu_memory_fraction: 0.5`, `jax_platform: "cpu"`); notebook 03 loaded the checkpoint and wrote the effect-size table | `results/tables/runs/full/`, `results/figures/runs/full/` |
| Kang notebook 01 (Linux, tag `full`) | PASSED: Kang file downloaded (544,912,376 bytes); early stop at epoch 390, 865.11 s (14 min 25 s), 2.22 s per epoch; `saved: true`; metrics and figure written | `results/tables/runs/full/notebook01_*`, `results/figures/runs/full/notebook01_kang_counterfactual.png` |

## 3. Environment and reproducibility (summary)

- Exact versions and checks: `docs/environment_report.md`, `docs/reproducibility.md`.
- Pins that matter: Python 3.10.22, torch 2.1.2+cu121, **celldisect 0.1.7** (main branch; this is the version with the perturbation tutorial API), scvi-tools 0.20.3, anndata 0.10.8, scanpy 1.11.5, numpy 1.26.4, jax 0.4.23 (CPU), setuptools 80.10.2 (< 81), ipython 8.12.3, ipykernel 6.25.0 (typing_extensions 4.5.0).
- `pip check`: No broken requirements found.
- Lock files: `requirements-lock.txt` (253 lines), `environment.yml`, `scripts/setup_linux.sh`, `scripts/setup_windows.sh`.
- Windows vs Linux: Windows for code, tests and smoke; Linux GPU for pilot/full training. JAX runs on CPU on both machines: CellDISECT does not run JAX compute, and the notebooks default to `JAX_PLATFORMS=cpu` (`CELLDISECT_JAX_PLATFORM` overrides it). `scripts/setup_linux.sh` does not install CUDA JAX: the old `jax[cuda12_pip]` command upgrades numpy and scipy and installs cuDNN 9 with a cuDNN 8 build. The Linux full run confirmed the CPU JAX default (`jax_platform: "cpu"` in `notebook02_train_info.json`).
- Resource caps on Linux: PyTorch GPU memory fraction 0.5 and 4 CPU threads are recorded and active in the full run; the run completed on the shared GPU without a crash.

## 4. Data integrity

Downloaded with `src/download_data.py`:

| File | Bytes | SHA256 (first 16) |
|---|---|---|
| `norman/perturb_processed.h5ad` | 2,228,610,012 | `23ffb0fac6a847ff...` |
| `norman.zip` | 168,758,985 | `c1938353f6f41829...` |
| `GenePT_emebdding_v2.zip` | 574,395,233 | `6193575dcbd7bbf2...` |
| `GenePT_gene_embedding_ada_text.pickle` | 460,797,248 | `fd297510ddd30407...` |
| `kang_normalized_hvg.h5ad` (Kang PBMC, added 2026-12-21) | 544,912,376 | `f04d4d31cc5ff565...` |

Full hashes: `data/CHECKSUMS.md`.

Split reproduction (`src/data_prep.py`, tutorial steps, seed 42) matches the authors' tutorial output on all 17 checked items (exact order):

- 91,205 cells x 5,045 genes; 284 raw conditions; 237 after label normalisation (incl. ctrl); 4 perturbations removed for missing embeddings; 90,231 cells; 103 single + 129 combo + ctrl = 233; training 86,623 cells, 222 perturbations (98 single + 124 combo) + ctrl.
- Holdout single: FOXO4, FOXL2, ARRDC3, C19orf26, PTPN12. Holdout combo: MAP2K6+IKZF3, FEV+ISL2, FOXA3+FOXL2, LHX1+ELMSAN1, FOXA1+FOXL2.
- GenePT: 93,801 genes (incl. ctrl zero vector), dimension 1,536.

Documented adaptations: chunked h5py read of the dense counts layer into sparse CSR (same values; the dense copy needed about 5 GB RAM and failed on this laptop). The Kang download with `gdown` (`--kang`) failed on gdown 7.0.0 (`download() got an unexpected keyword argument 'fuzzy'`); the file was obtained by a manual download on the Linux machine and checked by size and SHA256 (recorded as a deviation in `docs/reproducibility.md`).

## 5. Smoke run (smoke test only — NOT evidence of model quality)

- Notebook 02, `CELLDISECT_RUN_TAG=smoke`, `CELLDISECT_MAX_EPOCHS=2`, GPU (RTX 3050 Ti, 4.29 GB VRAM), JAX on CPU.
- Training: 2 epochs in 31.3 s (15.7 s per epoch). `saved=false` (`CELLDISECT_SAVE_MODEL=0`; see section 6).
- Predictions for 30 perturbations (5 unseen single, 5 unseen combo, 20 seen), 500 source control cells.
- Per-perturbation metrics table has 30 rows, no missing values. Group means (2 epochs, not meaningful for quality): seen pearson_delta 0.129 (20 perts), unseen 0.082 (10 perts); these show only that the pipeline produces finite values.
- Figures: scatter plots for 4 example perturbations, histograms, bar plot (`results/figures/runs/smoke/`).
- Notebook 03 (same smoke metrics): B0 `pearson_delta` is NaN as expected (zero delta); B0 `pearson_mean` is 0.973-0.994 across groups (the "pearson_mean trap" is real); B0/B1/B2 baselines computed for all 30 perturbations, B3 (combos only) for 17; win counts table saved; effect-size step skipped because `model.pt` is absent.

## 5b. Linux pilot run (modified pilot — NOT the full tutorial-config run)

- Notebook 02, `CELLDISECT_RUN_TAG=pilot`, `CELLDISECT_MAX_EPOCHS=10`, GPU: NVIDIA GeForce GTX 1080 Ti (11.7 GB VRAM), torch 2.1.2+cu121, device `cuda`. Source: Linux terminal log and `results/tables/runs/pilot/notebook02_train_info.json` (the file is on the Linux machine).
- Training: 10 epochs in 79.8 s (79.7687 s elapsed, 7.9769 s per epoch). Checkpoint saved (`saved: true`), so the `model.save()` path that failed on this laptop works on the Linux machine. `reloaded: false`.
- Notebook 03 executed and wrote its output notebook.
- The pilot ran on the old Linux clone (before commit `3a0bab6`), so the resource caps and the CPU JAX default were not active in this run. The pilot results are timing and pipeline evidence only; they are not model-quality results.
- Full-run projection from the measured rate: 7.9769 s/epoch x 1000 epochs = 7,977 s = 2 h 13 min upper bound (no early stopping). With early stopping at the authors' epoch 568: about 1 h 16 min. The upper bound exceeded the 2 h budget rule, so the user authorized the full run. Actual full run: 8.03 s/epoch, 570 epochs, 4,579.95 s (1 h 16 min 20 s) — within the projection.

## 6. Problems found and how they were handled

| Problem | Handling | Status |
|---|---|---|
| Default conda channels need Terms-of-Service acceptance | use conda-forge only | PASSED |
| `pkg_resources` missing for scvi-tools 0.20.3 | `setuptools<81` (80.10.2) | PASSED |
| Dense counts layer (1.71 GB) out-of-memory on filter; `read_h5ad(backed='r')` also loads it | chunked h5py read into sparse CSR; split values and `data_inspection.json` unchanged | PASSED |
| IPython 8.23 vs typing_extensions 4.5.0 (`TypeAliasType`) | pin ipython 8.12.3, ipykernel 6.25.0 | PASSED |
| `model.history_` is a dict, not DataFrame | notebooks handle both | PASSED |
| `model.save()` MemoryError on this laptop | scvi `save()` pickles `init_params_` incl. the full GenePT dict: pickle size 877,504,448 bytes; model.pt about 0.9 GB. Added `CELLDISECT_SAVE_MODEL` flag + `try/except MemoryError` guard. On Linux: pilot and full saves PASSED (`saved: true`), and notebook 03 loaded `checkpoints/full/notebook02_norman/model.pt` for the effect-size check (PASSED). | FAILED on Windows; save and load PASSED on Linux |
| Old `pip install -U "jax[cuda12_pip]==0.4.23"` broke the lock | pip reads the extra as `cuda12-pip`; `-U` upgrades numpy to 2.2.6 and scipy to 1.15.3 and installs cuDNN 9.5 for jaxlib 0.4.23 (cuDNN 8). Removed from `scripts/setup_linux.sh`; notebooks default to CPU JAX (no JAX compute in CellDISECT). | PASSED (pip `--dry-run` on Linux cp310; `jax_platform: "cpu"` in the full run) |
| Shared-desktop resource risk | Notebooks cap PyTorch GPU memory to 50% (`CELLDISECT_GPU_MEMORY_FRACTION`), CPU threads to 4 (`CELLDISECT_CPU_THREADS`), disable XLA preallocation, keep JAX on CPU. Windows smoke PASSED with the caps; Linux full run PASSED with the caps active (`gpu_memory_fraction: 0.5`, `jax_platform: "cpu"`). | PASSED on Windows and Linux |
| Two novel metric tests failed | test data was wrong; tests fixed, metrics untouched; 6/6 pass | PASSED |
| `gdown --kang` failed on gdown 7.0.0: `download() got an unexpected keyword argument 'fuzzy'` | Kang file obtained by a manual download on Linux and verified by size and SHA256 | Kang data PASSED (manual download) |

## 6.1 Code review fixes (post-smoke)

A review pass after the smoke run changed the baseline code and regenerated the smoke outputs. Fixes applied (model code not changed):

- `src/evaluation.py`: baselines now sample the same 500 control cells as the model (`random.seed(0)` + `random.sample`); B2 makes 5 deterministic draws per perturbation with seeds `[seed, perturbation_index, draw]`; B3 is computed for combos only; `perturbation_log_means` reads sparse counts in chunks; `summarize_metrics` guards all-NaN metrics.
- `src/data_prep.py`: added `compare_expected`; `_read_counts_csr` reads the dense `counts` layer from disk with h5py in 4096-row chunks (the old backed read loaded the 1.71 GB layer into RAM); `load_norman` filters cells before assigning `layers['counts']`.
- `src/data_inspection.py`: reads metadata with h5py and `anndata._io.specs.registry.read_elem`; uses `compare_expected`.
- `src/visualization.py`: fixed the `plot_metric_boxplots` method filter, the jitter helper, multi-metric `plot_method_bars`, and the `plot_effect_size` title parameter.
- `scripts/build_notebooks.py`: notebooks 02 and 03 use the shared helpers (`compare_expected`, `plot_scatter_top_de`, `plot_metric_boxplots`, `plot_method_bars`, `plot_effect_size`, `METHOD_COLORS`); removed an unused import; merged the `n_perts` column; added cell ids; updated text.
- `tests/test_metrics.py`: added tests for `compare_expected`, control-sampling match, baseline definitions (B0 NaN `pearson_delta`, B3 combos only + additive formula, B2 3 draws, determinism), visualization helpers, and `summarize_metrics`.
- Docs and reports updated.

Verification after the fixes: `pytest tests -q -p no:warnings` -> 18 passed; `src/data_inspection.py` exit 0 with JSON byte-identical to the earlier run (all 17 checks match); notebooks 02 and 03 smoke re-executed successfully (exit 0, outputs refreshed).

## 7. Full run — training and timing (tag `full`, Linux, GTX 1080 Ti 11.7 GB)

| Run | Epochs run (max 1000) | Elapsed | Seconds per epoch | Saved | Caps recorded |
|---|---|---|---|---|---|
| Notebook 02 (Norman, main) | 570 (early stop, patience 6) | 4,579.95 s = 1 h 16 min 20 s | 8.035 | `saved: true` | `gpu_memory_fraction: 0.5`, `jax_platform: "cpu"`, device `cuda` |
| Notebook 01 (Kang) | 390 (early stop, patience 6) | 865.11 s = 14 min 25 s | 2.218 | `saved: true` | (not recorded for notebook 01) |

- Total GPU training time for both full runs: about 1 h 30 min 45 s (plus the short notebook 03 run, which loaded the saved notebook 02 checkpoint).
- Source: `results/tables/runs/full/notebook02_train_info.json`, `results/tables/runs/full/notebook01_train_info.json`, executed notebooks.
- The projection from the pilot held: 8.03 s/epoch measured against 7.98 s/epoch in the pilot; early stopping at epoch 570 against the projected 568.

## 8. Full-run results — notebook 02 (Norman perturbation tutorial, 30 perturbations)

Source: `results/tables/runs/full/notebook02_metrics_model.csv`, `notebook02_metrics_grouped*.csv`, `notebook02_metrics_by_split_model.csv`.

### 8.1 Seen vs unseen (tutorial split)

| Split | n perts | pearson_mean | pearson_delta (mean / median / range) | mse | top20_de_pearson | top20_de_cosine |
|---|---|---|---|---|---|---|
| seen | 20 | 0.9873 | 0.4164 / 0.4899 / -0.2229 to 0.7917 | 0.00825 | 0.9562 | 0.7267 |
| unseen | 10 | 0.9866 | 0.1998 / 0.2146 / -0.1762 to 0.7225 | 0.00941 | 0.9477 | 0.6164 |

Authors' tutorial reference (author-reported, Colab GPU): seen pearson_delta 0.3944, top20_de_cosine 0.7186; unseen pearson_delta 0.1521, top20_de_cosine 0.6096. Our numbers are in the same range but are not identical (different hardware and a fresh run). This is an independent tutorial-config re-run, not a reproduction of the paper.

### 8.2 By group (seen/unseen x single/combo)

| Group | n perts | pearson_mean | pearson_delta | mse | top20_de_pearson | top20_de_cosine |
|---|---|---|---|---|---|---|
| seen single | 8 | 0.9917 | 0.2917 | 0.00453 | 0.9549 | 0.5426 |
| seen combo | 12 | 0.9843 | 0.4995 | 0.01072 | 0.9571 | 0.8495 |
| unseen single | 5 | 0.9898 | 0.0840 | 0.00648 | 0.9735 | 0.4437 |
| unseen combo | 5 | 0.9834 | 0.3155 | 0.01234 | 0.9219 | 0.7890 |

- Seen perturbations score better than unseen on `pearson_delta` (0.416 vs 0.200) and `top20_de_cosine` (0.727 vs 0.616).
- Combinations score better than single-gene perturbations inside both splits. Unseen single-gene perturbations are the weakest group on the effect metrics (`pearson_delta` 0.084, `top20_de_cosine` 0.444), although `top20_de_pearson` stays high (0.974).
- `pearson_mean` is high and nearly flat across all groups (0.983-0.992). It does not separate groups or methods (see section 9).
- Five of 30 perturbations have negative `pearson_delta` (STIL -0.223, ARRDC3 -0.176, BCORL1 -0.101, FOXO4 -0.086, FOXF1 -0.012).
- Figures: `results/figures/runs/full/notebook02_*.png` (4 scatter plots, histogram, bar plot of `pearson_delta`).

## 9. Full-run results — notebook 03 (independent baselines and analysis)

Source: `results/tables/runs/full/notebook03_*.csv`, `notebook03_summary.json`, `results/figures/runs/full/notebook03_*.png`. The checkpoint from notebook 02 loaded (`checkpoints/full/notebook02_norman/model.pt`) and the effect-size check ran.

### 9.1 Group means per method (full run, 30 perturbations; B3 combos only, 17 perturbations)

| Group | Method | pearson_mean | pearson_delta | mse | top20_de_pearson | top20_de_cosine |
|---|---|---|---|---|---|---|
| seen single (8) | CellDISECT | 0.992 | 0.292 | 0.0045 | 0.955 | 0.543 |
| | B0 control | 0.993 | NaN | 0.0030 | 0.831 | 0.000 |
| | B1 mean delta | 0.993 | 0.401 | 0.0037 | 0.840 | 0.383 |
| | B2 random delta | 0.984 | 0.278 | 0.0067 | 0.801 | 0.262 |
| seen combo (12) | CellDISECT | 0.984 | 0.500 | 0.0107 | 0.957 | 0.849 |
| | B0 control | 0.973 | NaN | 0.0115 | 0.642 | 0.000 |
| | B1 mean delta | 0.982 | 0.760 | 0.0059 | 0.755 | 0.821 |
| | B2 random delta | 0.968 | 0.500 | 0.0107 | 0.714 | 0.547 |
| | B3 additive | 0.994 | 0.921 | 0.0021 | 0.948 | 0.962 |
| unseen single (5) | CellDISECT | 0.990 | 0.084 | 0.0065 | 0.974 | 0.444 |
| | B0 control | 0.994 | NaN | 0.0029 | 0.924 | 0.000 |
| | B1 mean delta | 0.996 | 0.770 | 0.0014 | 0.952 | 0.838 |
| | B2 random delta | 0.988 | 0.480 | 0.0044 | 0.857 | 0.474 |
| unseen combo (5) | CellDISECT | 0.983 | 0.316 | 0.0123 | 0.922 | 0.789 |
| | B0 control | 0.978 | NaN | 0.0106 | 0.781 | 0.000 |
| | B1 mean delta | 0.987 | 0.782 | 0.0049 | 0.844 | 0.792 |
| | B2 random delta | 0.972 | 0.404 | 0.0116 | 0.839 | 0.478 |
| | B3 additive | 0.995 | 0.933 | 0.0016 | 0.989 | 0.983 |

B0 `pearson_delta` is NaN because the predicted delta is constant zero (no correlation). B3 has no rows for single-gene perturbations (definition).

B3 audit note: B3 uses only training single-gene deltas, so no evaluation or holdout deltas enter the prediction (no leakage). If a combo contains a single gene without a measured training single delta, B3 uses the mean training single delta for that gene.

### 9.2 Win counts (CellDISECT better than baseline on the same perturbation)

| Baseline | n compared | pearson_delta | top20_de_cosine | mse |
|---|---|---|---|---|
| B0 control | 30 | not comparable (B0 NaN) | 28/30 (93%) | 9/30 (30%) |
| B1 mean delta | 30 | 6/30 (20%) | 16/30 (53%) | 4/30 (13%) |
| B2 random delta (mean of 5) | 30 | 13/30 (43%) | 22/30 (73%) | 13/30 (43%) |
| B3 additive (combos only) | 17 | 0/17 (0%) | 1/17 (6%) | 0/17 (0%) |

### 9.3 Effect size (ratio of predicted delta norm to true delta norm; 1 = correct size)

| Group | CellDISECT | B1 mean delta | B3 additive |
|---|---|---|---|
| seen single | 1.269 | 1.109 | - |
| seen combo | 0.932 | 0.580 | 1.102 |
| unseen single | 1.290 | 1.140 | - |
| unseen combo | 0.786 | 0.552 | 0.867 |

CellDISECT predicts delta magnitudes in the right range (0.79-1.29 of the true norm). B1 shrinks combination effects (0.55-0.58). The model inflates single-gene effects (1.27-1.29), where its direction accuracy is also low (`pearson_delta` 0.29 seen, 0.08 unseen).

### 9.4 Failure analysis (source: `notebook03_failure_analysis.csv`)

- Worst model `pearson_delta`: STIL (-0.223, seen single; `top20_de_cosine` -0.725), ARRDC3 (-0.176, unseen single), BCORL1 (-0.101, seen single), FOXO4 (-0.086, unseen single), FOXF1 (-0.012, seen single), FOXL2 (0.036, unseen single), LHX1+ELMSAN1 (0.048, unseen combo).
- Single-gene perturbations dominate the failures: in the seen single group the model beats B1 on only 3 of 8 perturbations (MAP2K3, KLF1, TBX3) and loses to B1 in the other 5. In the unseen single group it loses to B1 on all 5.
- On combinations, CellDISECT beats B1 on `pearson_delta` in only 2 of 12 seen combos (DUSP9+KLF1, MAP2K6+SPI1) and 1 of 5 unseen combos (MAP2K6+IKZF3, 0.723 vs 0.658). It loses to B3 on `pearson_delta` and `mse` in all 17 combos, and on `top20_de_cosine` in 16 of 17.
- CellDISECT has the best `top20_de_pearson` of the non-additive methods on seen combos (0.957) and unseen singles (0.974), and the best `top20_de_cosine` of the non-additive methods in both seen groups (0.849 seen combo vs 0.821 for B1; 0.543 seen single vs 0.383 for B1). B3 is higher still on combos (0.962 and 0.983). No causal claim is made from this table.

### 9.5 Why CellDISECT loses to the additive baseline B3 on combinations

Source: `notebook03_combined_per_perturbation.csv`, `notebook03_effect_size.csv`, `notebook03_failure_analysis.csv`, `notebook03_win_counts.csv` (17 combos: 12 seen, 5 unseen). B3 adds the measured single-gene deltas; CellDISECT predicts the combo response from the sum of two GenePT embeddings.

| Combo group | n | CellDISECT `pearson_delta` | B3 `pearson_delta` | CellDISECT `mse` | B3 `mse` | CellDISECT `top20_de_cosine` | B3 `top20_de_cosine` |
|---|---|---|---|---|---|---|---|
| seen combo | 12 | 0.500 | 0.921 | 0.0107 | 0.0021 | 0.849 | 0.962 |
| unseen combo | 5 | 0.316 | 0.933 | 0.0123 | 0.0016 | 0.789 | 0.983 |

- Both combo types fail: CellDISECT wins 0/17 on `pearson_delta`, 0/17 on `mse`, 1/17 on `top20_de_cosine` (`PTPN12+UBASH3A`, 0.930 vs 0.826 — the one seen combo where `PTPN12` is held out and `B3` falls back to `mean_single`; on the 14 pure-train-component combos CellDISECT scores `0/14` on all three metrics). Unseen combos lose by more than seen combos (mean `pearson_delta` gap -0.617 vs -0.422). *(Also note: the 3/5 "unseen" singles exposed in training combos average `pearson_delta = +0.2274` vs `-0.1310` for the 2 truly unseen singles `FOXO4` and `ARRDC3`, and `B1` averages `0.7705` on unseen singles vs `0.4014` on seen singles.)*
- The per-combo ranges do not overlap. B3 `pearson_delta` 0.813-0.977 vs CellDISECT 0.048-0.792 (best combo `DUSP9+KLF1`, 0.792 vs 0.955). B3 `mse` 0.0006-0.0041 vs CellDISECT 0.0043-0.0224 (1.6 to 13.6 times higher per combo).
- Worst combos: `LHX1+ELMSAN1` (unseen) 0.048 vs 0.931; `PLK4+STIL` (seen, 66 true cells, the smallest cell count of the 30 perturbations) 0.089 vs 0.872; `FOXA3+FOXL2` 0.245 vs 0.921; `FOXA1+FOXL2` 0.266 vs 0.914; `FEV+ISL2` 0.296 vs 0.931. Four of the five unseen combos are below 0.30; `MAP2K6+IKZF3` is the best unseen combo (0.723 vs 0.966).
- The model is also close to B1 on combos: it beats B1 on `pearson_delta` in only 3/17 combos (`DUSP9+KLF1`, `MAP2K6+SPI1`, `MAP2K6+IKZF3`).
- Effect-size overstatement does not explain the loss. CellDISECT understates combinations (ratio below 1 in 12/17: 7/12 seen, 5/5 unseen; group means 0.932 seen and 0.786 unseen vs B3 1.102 and 0.867). Size accuracy is similar: closer to 1 in 7/17 combos for CellDISECT and 10/17 for B3; mean distance from 1 is 0.197 vs 0.214. In the worst combos the ratios are close (`LHX1+ELMSAN1` 0.888 vs 0.890; `FOXA1+FOXL2` 0.796 vs 0.852). The size gap has no monotone relation with the `pearson_delta` gap (Spearman -0.049). The loss is in direction.
- One size pattern remains: the model shrinks the largest combinations most (Spearman of true delta norm with model ratio -0.801; B3 -0.466). Combos with ratio below 0.9 have mean true norm 8.1 vs 6.0. Examples: `CEBPE+SPI1` true norm 12.24, model ratio 0.581 (B3 1.103); `FOSB+CEBPB` 10.77, 0.709 (B3 0.884); `FOXA3+FOXL2` 9.07, 0.609 (B3 0.767). This shrinking can explain part of the MSE gap, not the `pearson_delta` gap. These are associations from one split (17 combos); no causal claim.

### 9.5b Combo direction diagnosis (inference only, no new training)

Source: `scripts/diagnose_combo_direction.py` on the saved full-run checkpoint `checkpoints/full/notebook02_norman/model.pt` (Linux only); commit `c02ff74`. Outputs: `results/tables/runs/full/combo_direction_diagnosis.csv` (17 combos), `combo_direction_diagnosis_top_genes.csv` (25 genes), `combo_direction_diagnosis_summary.json`. Inference only: no training, no checkpoint change. It re-predicts each combo and its two component singles, then compares directions. Consistency check: `max_abs_diff_pd_B3_vs_committed` = `0.0`; `control_profile_max_abs_diff` = `0.0`; `max_abs_diff_pd_model_vs_committed` = `0.0096` (`0.00960293`). This residual is caused by unseeded `dist.rsample()` in `eval()` mode (`scvi/nn/_base_components.py:290`), **not** control-cell sampling. Per-combo diagnosis values can differ from the notebook 03 table by up to this residual; section 9.5 uses notebook 03 values.

Group means:

| Group | n | `pearson_delta` model | `pearson_delta` B3 | cosine model-true | cosine B3-true | top-20 cosine model | top-20 cosine B3 | top-20 overlap model | top-20 overlap B3 |
|---|---|---|---|---|---|---|---|---|---|
| seen combo | 12 | 0.500 | 0.921 | 0.446 | 0.922 | 0.848 | 0.963 | 5.1 | 13.1 |
| unseen combo | 5 | 0.314 | 0.933 | 0.252 | 0.934 | 0.790 | 0.983 | 3.8 | 14.0 |
| all combo | 17 | 0.445 | 0.925 | 0.389 | 0.926 | 0.831 | 0.968 | 4.7 | 13.4 |

Model vs its own additive combination of singles:

| Group | n | cosine (model vs model_a + model_b) | relative norm (model / sum) | cosine (model vs mean training single) | model beats own-additive on `pearson_delta` |
|---|---|---|---|---|---|
| seen combo | 12 | 0.930 | 0.445 | 0.139 | 12/12 |
| unseen combo | 5 | 0.957 | 0.437 | 0.104 | 5/5 |
| all combo | 17 | 0.938 | 0.442 | 0.129 | 17/17 |

Pairwise cosine between the 17 combo delta vectors: model 0.642, B3 0.592, true 0.584.

Gene-level direction errors (top-20 DE genes by ground truth):

- Per combo, the model misses about 15 of the 20 true top-20 genes and puts about 15 false-positive genes in its top-20 (overlap about 5 of 20). Mean wrong-sign count among the true top-20: 0.75 seen, 1.2 unseen.
- Top genes by squared error: `ENSG00000261758` (sse 17.50, false positive in all 17 combos, never a true top-20 gene); `ENSG00000101200` (14.96, 5 false positives); `ENSG00000197061` (14.22, true top-20 in 14 combos, wrong sign in 8 of them); `ENSG00000259687` (12.12, 16 false positives); `ENSG00000130656` (10.67, true top-20 in 8, 4 false positives, 1 wrong sign).
- False-positive genes are mostly genes never in the true top-20 of any combo but in the model top-20 in 10 or more combos (`ENSG00000261758`, `ENSG00000259687`, `ENSG00000101353`, `ENSG00000261519`, `ENSG00000232677`, `ENSG00000157150`, `ENSG00000108821`).
- Wrong-sign errors are concentrated in `ENSG00000197061` (8 wrong signs in 14 true top-20 appearances); 7 other genes have one wrong sign each.

Conclusions:

1. The combo loss is a direction problem, not a size problem: combo deltas are far from the true direction even though effect sizes are close (section 9.5). The diagnosis confirms this at gene level (about 15 of 20 true top-20 missed per combo).
2. The model does not simply average its own single-gene predictions in magnitude: direction is similar (cosine 0.94) but magnitude is about 0.44 of the additive sum. Even so, the direct combo prediction beats the additive of its own singles on `pearson_delta` in all 17 combos.
3. The model is not close to the mean training single delta (cosine 0.13), so it uses gene-specific information; it just does not combine the two genes' effects in a way that matches the measured combo.
4. The model's combo predictions are more similar to each other than the true combos are (pairwise cosine 0.64 vs 0.58), which suggests a shared component or low diversity in the predicted combo directions.
5. The false-positive and wrong-sign gene lists were the targets of the gene-level follow-up below.

Gene-level follow-up on the top 25 genes (analysis only, no training, no GPU; commit `a2fb7ff`):

- Source: `scripts/gene_followup.py` on `combo_direction_diagnosis_top_genes.csv` and the Norman control cells; output `results/tables/runs/full/combo_diagnosis_gene_followup.csv`. Columns: mean expression in control cells, fraction of control cells with expression, coefficient of variation (CV = sd/mean, a measure of noise), expression rank among all 5,045 genes, high-expression flag (top 5% of control expression) and housekeeping-like flag (fraction at least 0.95 and CV below 0.5).
- False-positive genes (12 of 25): mean control expression 0.50, mean fraction of expressing control cells 0.26, mean CV 12.0, median rank 1,188 of 5,045; 1 of 12 housekeeping-like (`ENSG00000187837`, HIST1H1C); 3 of 12 in the top 5% of control expression (HIST1H1C, `ENSG00000196565` HBG2, `ENSG00000130656` HBZ). 9 of 12 are low-expression, sparse and noisy genes, for example `ENSG00000261758` (control expression 0.005, CV 16.6, rank 1,485) and `ENSG00000157150` (0.0005, CV 38.8, rank 2,514); the other 3 are high-expression genes.
- Wrong-sign genes (3 of 25): mean control expression 2.12, mean fraction 0.95, mean CV 0.43, median rank 69 of 5,045. The main one is the histone gene `ENSG00000197061` (HIST1H4C; 8 wrong signs, control expression 3.14, CV 0.41, rank 25, housekeeping-like). `ENSG00000130656` (HBZ) and `ENSG00000166803` (KIAA0101) have one wrong sign each.
- Result: the false positives are mostly low-expression, sparse and noisy genes (9 of 12), with 3 high-expression genes (`HBZ`, `HIST1H1C`, `HBG2`). **Caveats (2026-12-23):** `scripts/gene_followup.py:9,41` reads log-normalized `A.X` (not raw counts), biasing CV and the heuristic "housekeeping-like" flag; `HBZ`/`HBG2`/`HBE1` are authentic K562 erythroid markers, and `HIST1H4C`/`HIST1H1C` are S-phase/histone genes, not constitutive housekeeping genes; `HBZ` overlaps both FP and wrong-sign subsets. The sparse-gene FP spikes are *consistent with* (not yet causally re-scored on) upstream `celldisect==0.1.7` returning `px_cf.mu` instead of `px_cf.mean` (`docs/model_explanation.md` section 6). Descriptive numbers from one split (17 combos); no causal claim.

### 9.6 Uncertainty: bootstrap intervals and paired tests

Source: `scripts/stats_uncertainty.py` on the existing full-run tables only (no new training or inference); outputs `results/tables/runs/full/notebook03_stats_win_counts.csv`, `notebook03_stats_model_vs_baseline_gaps.csv` (all baselines), `notebook03_stats_model_vs_b3_gaps.csv`, `notebook03_stats_combo_correlations.csv`. Methods note: `docs/statistical_methods.md`. Resampling unit = perturbation. 95% percentile bootstrap intervals (10,000 resamples, seed 0). Two-sided tests: exact sign test for win/loss counts, Wilcoxon signed-rank for paired differences, permutation test (10,000 permutations) for Spearman correlations. No multiple-comparison correction. The evaluated perturbations are a fixed set; treat these values as descriptive for this set.

Win counts (bootstrap 95% CI; Wilson 95% CI in brackets because the bootstrap interval is degenerate at 0%/100%; sign-test and Wilcoxon p):

| Baseline | n | Metric | Wins/n | Bootstrap 95% CI | Wilson 95% CI | Sign p | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| B0 control | 30 | `top20_de_cosine` | 28/30 | 83.3-100.0% | 78.7-98.2% | 8.7e-07 | 1.3e-07 |
| B0 control | 30 | `mse` | 9/30 | 13.3-46.7% | 16.7-47.9% | 0.043 | 0.055 |
| B1 mean delta | 30 | `pearson_delta` | 6/30 | 6.7-33.3% | 9.5-37.3% | 0.0014 | 0.00038 |
| B1 mean delta | 30 | `top20_de_cosine` | 16/30 | 36.7-70.0% | 36.1-69.8% | 0.86 | 0.92 |
| B1 mean delta | 30 | `mse` | 4/30 | 3.3-26.7% | 5.3-29.7% | 6.0e-05 | 3.0e-05 |
| B2 random delta | 30 | `pearson_delta` | 13/30 | 26.7-60.0% | 27.4-60.8% | 0.58 | 0.34 |
| B2 random delta | 30 | `top20_de_cosine` | 22/30 | 56.7-86.7% | 55.6-85.8% | 0.016 | 0.0076 |
| B2 random delta | 30 | `mse` | 13/30 | 26.7-60.0% | 27.4-60.8% | 0.58 | 0.78 |
| B3 additive | 17 | `pearson_delta` | 0/17 | 0.0-0.0% | 0.0-18.4% | 1.5e-05 | 1.5e-05 |
| B3 additive | 17 | `top20_de_cosine` | 1/17 | 0.0-17.6% | 1.0-27.0% | 0.00027 | 0.00029 |
| B3 additive | 17 | `mse` | 0/17 | 0.0-0.0% | 0.0-18.4% | 1.5e-05 | 1.5e-05 |

No ties. B0 `pearson_delta` has no rows (NaN).

Model vs B3 gaps on combos (paired difference model minus B3; negative `pearson_delta`/cosine = model worse, positive `mse` = model worse):

| Group | n | Metric | Mean gap (bootstrap 95% CI) | Wilcoxon p | Model worse / better |
|---|---|---|---|---|---|
| seen combo | 12 | `pearson_delta` | -0.4217 (-0.5060 to -0.3470) | 0.00049 | 12 / 0 |
| seen combo | 12 | `mse` | +0.0087 (+0.0061 to +0.0117) | 0.00049 | 12 / 0 |
| seen combo | 12 | `top20_de_cosine` | -0.1130 (-0.1794 to -0.0508) | 0.0068 | 11 / 1 |
| unseen combo | 5 | `pearson_delta` | -0.6172 (-0.7868 to -0.4083) | 0.0625 | 5 / 0 |
| unseen combo | 5 | `mse` | +0.0108 (+0.0070 to +0.0143) | 0.0625 | 5 / 0 |
| unseen combo | 5 | `top20_de_cosine` | -0.1935 (-0.3486 to -0.0754) | 0.0625 | 5 / 0 |
| all combos | 17 | `pearson_delta` | -0.4792 (-0.5673 to -0.3956) | 1.5e-05 | 17 / 0 |
| all combos | 17 | `mse` | +0.0093 (+0.0071 to +0.0117) | 1.5e-05 | 17 / 0 |
| all combos | 17 | `top20_de_cosine` | -0.1367 (-0.2023 to -0.0761) | 0.00029 | 16 / 1 |

Combo Spearman correlations (bootstrap 95% CI; two-sided permutation p):

| x | y | n | rho | Bootstrap 95% CI | Permutation p |
|---|---|---|---|---|---|
| `pearson_delta` gap (model - B3) | effect-size ratio gap (model - B3) | 17 | -0.049 | -0.667 to 0.443 | 0.85 |
| true delta norm | model delta-norm ratio | 17 | -0.801 | -0.943 to -0.445 | 0.0006 |
| true delta norm | B3 delta-norm ratio | 17 | -0.466 | -0.777 to 0.037 | 0.062 |

- The model-vs-B3 deficit is clear overall and in seen combos; unseen combos go the same way in 5/5 but n=5 gives a floor of 0.0625 for the two-sided Wilcoxon p.
- Win-rate intervals exclude 50% for B0 `top20_de_cosine` (83-100%), B2 `top20_de_cosine` (57-87%), B1 `pearson_delta` (7-33%) and `mse` (3-27%), and B3 `pearson_delta`/`mse` (Wilson upper 18.4%). They include 50% for B1 `top20_de_cosine` (37-70%) and B2 `pearson_delta`/`mse`.
- No clear relation between the size gap and the `pearson_delta` gap (rho -0.05, p=0.85); the model's shrinking with true delta norm is supported (rho -0.80, p=0.0006); the B3 trend is not clear (rho -0.47, p=0.062).

### 9.7 Answer to the research question

1. **CellDISECT beats the no-change baseline clearly on the direction of the top-20 DE genes** (28/30, 93% on `top20_de_cosine`; `mse` in 9/30) and beats the random-delta baseline on `top20_de_cosine` in 22/30 (73%) and on `pearson_delta` in 13/30 (43%).
2. **But it does not beat the simple mean-delta baseline B1 overall.** CellDISECT wins on `pearson_delta` in 6/30 (20%), on `mse` in 4/30 (13%), and on `top20_de_cosine` in 16/30 (53%). B1 has higher `pearson_delta` and lower `mse` in all four groups; on `top20_de_cosine` the model leads B1 in the two seen groups (0.849 vs 0.821 seen combo; 0.543 vs 0.383 seen single).
3. **The additive single-gene baseline B3 is strong on combinations.** CellDISECT loses to B3 on `pearson_delta` and `mse` in 17/17 combos, and on `top20_de_cosine` in 16/17; B3's `top20_de_cosine` is 0.962 (seen combos) and 0.983 (unseen combos) against 0.849 and 0.789 for CellDISECT.
4. **Performance falls from seen to unseen perturbations and from combinations to single genes**: `pearson_delta` 0.416 seen vs 0.200 unseen; unseen single-gene perturbations are the weakest group (0.084; 0/5 wins against B1).
5. **`pearson_mean` is high for every method (0.97-0.99)** and cannot separate CellDISECT from a no-change baseline. The visible weaknesses appear only on delta-based metrics (`pearson_delta`, `mse`, `top20_de_cosine`).
6. **Effect sizes** are close to correct for CellDISECT (0.79-1.29) but inflated for single genes; B1 shrinks combination effects (0.55-0.58).

## 10. Full-run results — notebook 01 (Kang PBMC counterfactual tutorial)

Source: `results/tables/runs/full/notebook01_kang_metrics.csv`, `notebook01_train_info.json`, `results/figures/runs/full/notebook01_kang_counterfactual.png`.

- Data: `data/kang_normalized_hvg.h5ad`, 544,912,376 bytes, SHA256 `f04d4d31cc5ff56588e34cb305cdf52b3eddaad273192857a95dd7f5bea1c437` (PASSED: file present, notebook 01 read it and ran).
- Training from scratch with the Kang tutorial config (`weighted_classifier=True`, `cell_type_included=True`), early stop at epoch 390, 865.11 s, 2.218 s/epoch, `saved: true`.

| Method | Gene set | n genes | Pearson | Delta Pearson |
|---|---|---|---|---|
| CellDISECT | all genes | 5,000 | 0.9286 | 0.8268 |
| CellDISECT | top-20 DE (by \|true delta\|) | 20 | 0.7904 | 0.8934 |
| B0 control (no change) | all genes | 5,000 | 0.7539 | NaN |
| B0 control (no change) | top-20 DE (by \|true delta\|) | 20 | -0.2106 | NaN |

- The trained model beats the no-change baseline on all reported numbers (PASSED). B0 `delta_pearson` is NaN (zero delta).
- Deviations from the official Kang notebook (documented in `docs/reproducibility.md`): trained from scratch (not the Google Drive pretrained model), top-20 DE genes by |true delta| instead of Wilcoxon DEGs, and `train_plan_experimental` not passed. These numbers are an independent adapted tutorial run, not a reproduction of the paper.
- Limits: one split (`split_CD14 Mono`), one comparison (CD14 Mono ctrl -> stimulated), and only the B0 baseline (no B1/B3 for this dataset).

## 11. Pending work

After the anchor-fix rerun (commit `9c3f5d1`, notebook 03 re-run on tag `full`) and the combo direction diagnosis (commit `c02ff74`), no inference experiment remains. `scripts/stats_uncertainty.py` was re-run on Windows on the new tables (PASSED) and the numbers in the reports are updated. No training is needed; the full training runs stay valid. Optional follow-ups (item 3 is DONE; items 1-2 are not done):

1. Short capped pilot run with the new resource caps on Linux is no longer needed: the full run recorded the caps and ran without a problem.
2. Optional extra checks: more random splits, more seen perturbations, B1/B3 baselines for Kang, and a second cell line (outside the current time budget).
3. **DONE** (commit `a2fb7ff`): gene-level follow-up on the false-positive and wrong-sign genes from the combo direction diagnosis (`scripts/gene_followup.py`, table `results/tables/runs/full/combo_diagnosis_gene_followup.csv`; analysis only, no training). Result: false positives are mostly low-expression, sparse and noisy genes, while the wrong-sign error is concentrated in highly expressed, low-noise genes, mostly the histone gene HIST1H4C (`ENSG00000197061`). Details in section 9.5b.

## 12. Evidence ledger

- PASSED: environment build + verification on Windows; data downloads + SHA256 (Norman, GenePT, Kang); 17/17 split checks; 18/18 tests on Windows and on Linux; smoke run (notebook 02 + 03); baseline code review fixes; metric cross-check vs official; B0 NaN `pearson_delta`; Linux pilot (10 epochs, 79.8 s, 7.98 s/epoch); Linux full run notebook 02 (570 epochs, 4,579.95 s, 8.03 s/epoch, `saved: true`, caps active); notebook 03 full run (checkpoint load + effect-size table + 4 figures); notebook 03 anchor-fix rerun (`9c3f5d1`); stats script rerun on Windows on the new tables; combo direction diagnosis (`c02ff74`, inference only, 17 combos); notebook 01 Kang full run (file present, 390 epochs, 865.11 s, `saved: true`, metrics + figure).
- FAILED: `model.save()` on the Windows laptop (MemoryError); old CUDA JAX install command (removed); `gdown --kang` on gdown 7.0.0 (`fuzzy` argument).
- UNVERIFIED: rerun of the rewritten `scripts/setup_linux.sh` from a clean environment (the full run used the already-working env).
- BLOCKED: none.
