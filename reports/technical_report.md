# Technical Report — CellDISECT Research Exploration (interim)

Status: draft, 2026-12-21. Covers Phase 0-3, the Windows smoke test, and the Linux pilot run (modified pilot, 10 epochs). The full tutorial-config training run and the final independent analysis await user authorization on the Linux GPU machine; this report will be updated when those results exist.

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
| Tests | PASSED: 18 tests (7 data integrity, 11 metrics/baselines/figure helpers); `pytest tests -q` on Windows and on Linux (18 passed in 17.49 s) | `tests/` |
| 6 Linux pilot (notebook 02 + 03, modified pilot) | PASSED: 10 epochs on GTX 1080 Ti, 79.8 s total, 7.98 s per epoch; checkpoint saved (`saved: true`); notebook 03 executed. Ran on the old clone before the CPU JAX and resource-cap fixes. | Linux terminal log, `results/tables/runs/pilot/notebook02_train_info.json` |
| Linux full run | UNVERIFIED: pending user authorization (projected upper bound 2 h 13 min) | - |
| Kang notebook 01 | UNVERIFIED: Kang file not downloaded | - |

## 3. Environment and reproducibility (summary)

- Exact versions and checks: `docs/environment_report.md`, `docs/reproducibility.md`.
- Pins that matter: Python 3.10.22, torch 2.1.2+cu121, **celldisect 0.1.7** (main branch; this is the version with the perturbation tutorial API), scvi-tools 0.20.3, anndata 0.10.8, scanpy 1.11.5, numpy 1.26.4, jax 0.4.23 (CPU on Windows), setuptools 80.10.2 (< 81), ipython 8.12.3, ipykernel 6.25.0 (typing_extensions 4.5.0).
- `pip check`: No broken requirements found.
- Lock files: `requirements-lock.txt` (253 lines), `environment.yml`, `scripts/setup_linux.sh`, `scripts/setup_windows.sh`.
- Windows vs Linux: Windows for code, tests and smoke; Linux GPU for pilot/full training. JAX runs on CPU on both machines: CellDISECT does not run JAX compute, and the notebooks now default to `JAX_PLATFORMS=cpu` (`CELLDISECT_JAX_PLATFORM` overrides it). `scripts/setup_linux.sh` no longer installs CUDA JAX: the old `jax[cuda12_pip]` command upgrades numpy and scipy and installs cuDNN 9 with a cuDNN 8 build. The rewritten script is UNVERIFIED on Linux until it is run there.

## 4. Data integrity

Downloaded with `src/download_data.py`:

| File | Bytes | SHA256 (first 16) |
|---|---|---|
| `norman/perturb_processed.h5ad` | 2,228,610,012 | `23ffb0fac6a847ff...` |
| `norman.zip` | 168,758,985 | `c1938353f6f41829...` |
| `GenePT_emebdding_v2.zip` | 574,395,233 | `6193575dcbd7bbf2...` |
| `GenePT_gene_embedding_ada_text.pickle` | 460,797,248 | `fd297510ddd30407...` |

Full hashes: `data/CHECKSUMS.md`.

Split reproduction (`src/data_prep.py`, tutorial steps, seed 42) matches the authors' tutorial output on all 17 checked items (exact order):

- 91,205 cells x 5,045 genes; 284 raw conditions; 237 after label normalisation (incl. ctrl); 4 perturbations removed for missing embeddings; 90,231 cells; 103 single + 129 combo + ctrl = 233; training 86,623 cells, 222 perturbations (98 single + 124 combo) + ctrl.
- Holdout single: FOXO4, FOXL2, ARRDC3, C19orf26, PTPN12. Holdout combo: MAP2K6+IKZF3, FEV+ISL2, FOXA3+FOXL2, LHX1+ELMSAN1, FOXA1+FOXL2.
- GenePT: 93,801 genes (incl. ctrl zero vector), dimension 1,536.

Documented adaptations: chunked h5py read of the dense counts layer into sparse CSR (same values; the dense copy needed about 5 GB RAM and failed on this laptop).

## 5. Smoke run (smoke test only — NOT evidence of model quality)

- Notebook 02, `CELLDISECT_RUN_TAG=smoke`, `CELLDISECT_MAX_EPOCHS=2`, GPU (RTX 3050 Ti, 4.29 GB VRAM), JAX on CPU.
- Training: 2 epochs in 31.3 s (15.7 s per epoch). `saved=false` (`CELLDISECT_SAVE_MODEL=0`; see section 6).
- Predictions for 30 perturbations (5 unseen single, 5 unseen combo, 20 seen), 500 source control cells.
- Per-perturbation metrics table has 30 rows, no missing values. Group means (2 epochs, not meaningful for quality): seen pearson_delta 0.129 (20 perts), unseen 0.082 (10 perts); these show only that the pipeline produces finite values.
- Figures: scatter plots for 4 example perturbations, histograms, bar plot (`results/figures/runs/smoke/`).
- Notebook 03 (same smoke metrics): B0 `pearson_delta` is NaN as expected (zero delta); B0 `pearson_mean` is 0.973-0.994 across groups (the "pearson_mean trap" is real); B0/B1/B2 baselines computed for all 30 perturbations, B3 (combos only) for 17; win counts table saved; effect-size step skipped because `model.pt` is absent.

Baseline smoke results (plumbing only, 2 epochs, not evidence of quality). Group means of `pearson_delta` (model vs baselines):

| group (n perts) | model | B0 control | B1 mean delta | B2 random delta (mean of 5) | B3 additive (combos only) |
|---|---|---|---|---|---|
| seen single (8) | 0.133 | NaN | 0.380 | 0.247 | - |
| seen combo (12) | 0.125 | NaN | 0.756 | 0.481 | 0.915 |
| unseen single (5) | 0.074 | NaN | 0.749 | 0.439 | - |
| unseen combo (5) | 0.089 | NaN | 0.777 | 0.385 | 0.928 |

Win counts (model better than baseline, smoke run): vs B0 on `top20_de_cosine` 23/30 and on MSE 0/30; vs B1 2/30 (`pearson_delta`), 5/30 (`top20_de_cosine`), 2/30 (MSE); vs B2 3/30, 11/30, 6/30; vs B3 (17 combos) 0/17 on all three metrics. These numbers come from an untrained 2-epoch model and only show that the pipeline runs.

## 5b. Linux pilot run (modified pilot — NOT the full tutorial-config run)

- Notebook 02, `CELLDISECT_RUN_TAG=pilot`, `CELLDISECT_MAX_EPOCHS=10`, GPU: NVIDIA GeForce GTX 1080 Ti (11.7 GB VRAM), torch 2.1.2+cu121, device `cuda`. Source: Linux terminal log and `results/tables/runs/pilot/notebook02_train_info.json` (the file is on the Linux machine).
- Training: 10 epochs in 79.8 s (79.7687 s elapsed, 7.9769 s per epoch). Checkpoint saved (`saved: true`), so the `model.save()` path that failed on this laptop works on the Linux machine. `reloaded: false`; the load path and the notebook 03 effect-size check are UNVERIFIED (the log does not show whether `notebook03_effect_size.csv` exists).
- Notebook 03 executed and wrote its output notebook. Its pilot tables and figures were not copied back yet.
- The pilot ran on the old Linux clone (before commit `3a0bab6`), so the resource caps and the CPU JAX default were not active in this run. The pilot results are timing and pipeline evidence only; they are not model-quality results.
- Full-run projection from the measured rate: 7.9769 s/epoch x 1000 epochs = 7,977 s = 2 h 13 min upper bound (no early stopping). With the authors' early stopping at epoch 568: about 1 h 16 min. The upper bound exceeds the 2 h budget rule, so the full run needs explicit user authorization.

## 6. Problems found and how they were handled

| Problem | Handling | Status |
|---|---|---|
| Default conda channels need Terms-of-Service acceptance | use conda-forge only | PASSED |
| `pkg_resources` missing for scvi-tools 0.20.3 | `setuptools<81` (80.10.2) | PASSED |
| Dense counts layer (1.71 GB) out-of-memory on filter; `read_h5ad(backed='r')` also loads it | chunked h5py read into sparse CSR; split values and `data_inspection.json` unchanged | PASSED |
| IPython 8.23 vs typing_extensions 4.5.0 (`TypeAliasType`) | pin ipython 8.12.3, ipykernel 6.25.0 | PASSED |
| `model.history_` is a dict, not DataFrame | notebooks handle both | PASSED |
| `model.save()` MemoryError on this laptop | scvi `save()` pickles `init_params_` incl. the full GenePT dict: pickle size 877,504,448 bytes; model.pt about 0.9 GB. Added `CELLDISECT_SAVE_MODEL` flag + `try/except MemoryError` guard. On the Linux pilot `saved: true` (about 0.9 GB checkpoint). | FAILED on Windows; save PASSED on Linux; load UNVERIFIED |
| Old `pip install -U "jax[cuda12_pip]==0.4.23"` broke the lock | pip reads the extra as `cuda12-pip`; `-U` upgrades numpy to 2.2.6 and scipy to 1.15.3 and installs cuDNN 9.5 for jaxlib 0.4.23 (cuDNN 8). Removed from `scripts/setup_linux.sh`; notebooks default to CPU JAX (no JAX compute in CellDISECT). | PASSED (pip `--dry-run` on Linux cp310); fixed script UNVERIFIED on Linux |
| Shared-desktop resource risk | Notebooks cap PyTorch GPU memory to 50% (`CELLDISECT_GPU_MEMORY_FRACTION`), CPU threads to 4 (`CELLDISECT_CPU_THREADS`), disable XLA preallocation, keep JAX on CPU. Windows smoke PASSED with the caps; not yet run on Linux. | PASSED on Windows; UNVERIFIED on Linux |
| Two novel metric tests failed | test data was wrong; tests fixed, metrics untouched; 6/6 pass | PASSED |

## 6.1 Code review fixes (post-smoke)

A review pass after the smoke run changed the baseline code and regenerated the smoke outputs. Fixes applied (model code not changed):

- `src/evaluation.py`: baselines now sample the same 500 control cells as the model (`random.seed(0)` + `random.sample`); B2 makes 5 deterministic draws per perturbation with seeds `[seed, perturbation_index, draw]`; B3 is computed for combos only; `perturbation_log_means` reads sparse counts in chunks; `summarize_metrics` guards all-NaN metrics.
- `src/data_prep.py`: added `compare_expected`; `_read_counts_csr` reads the dense `counts` layer from disk with h5py in 4096-row chunks (the old backed read loaded the 1.71 GB layer into RAM); `load_norman` filters cells before assigning `layers['counts']`.
- `src/data_inspection.py`: reads metadata with h5py and `anndata._io.specs.registry.read_elem`; uses `compare_expected`.
- `src/visualization.py`: fixed the `plot_metric_boxplots` method filter, the jitter helper, multi-metric `plot_method_bars`, and the `plot_effect_size` title parameter.
- `scripts/build_notebooks.py`: notebooks 02 and 03 use the shared helpers (`compare_expected`, `plot_scatter_top_de`, `plot_metric_boxplots`, `plot_method_bars`, `plot_effect_size`, `METHOD_COLORS`); removed an unused import; merged the `n_perts` column; added cell ids; updated text.
- `tests/test_metrics.py`: added tests for `compare_expected`, control-sampling match, baseline definitions (B0 NaN `pearson_delta`, B3 combos only + additive formula, B2 3 draws, determinism), visualization helpers, and `summarize_metrics`.
- Docs and reports updated (`experiment_protocol.md`, `limitations.md`, `reproducibility.md`, `environment_report.md`, `implementation_plan.md`, `reports/technical_report.md`, `reports/final_research_summary.md`).

Verification after the fixes: `pytest tests -q -p no:warnings` -> 18 passed; `src/data_inspection.py` exit 0 with JSON byte-identical to the earlier run (all 17 checks match); notebooks 02 and 03 smoke re-executed successfully (exit 0, outputs refreshed).

## 7. Full-run compute estimate from the Linux pilot (measured rate; full-run time UNVERIFIED)

- Linux pilot (measured, PASSED): 7.9769 s/epoch on an NVIDIA GeForce GTX 1080 Ti (11.7 GB VRAM).
- Upper bound: 1000 epochs x 7.9769 s = 7,977 s = 2 h 13 min (no early stopping).
- With early stopping at the authors' epoch 568: about 7,977 s x 568/1000 = 4,531 s = 1 h 16 min (author-reported stopping epoch).
- Authors' Colab run (author-reported): early stopping at epoch 568, 1 h 25 min 46 s (about 9 s/epoch).
- Windows smoke for comparison: 15.7 s/epoch on an RTX 3050 Ti laptop (4 GB), JAX on CPU.
- Because the upper bound (2 h 13 min) exceeds the 2 h budget rule, the full run needs explicit user authorization.

## 8. Pending work

1. Linux: back up the executed pilot notebooks, `git checkout -- notebooks/`, `git pull origin main` (newest commit on `main`), run `tools/verify_env.py` and `python -m pip check`. Check whether the old CUDA JAX install left numpy/scipy off the lock.
2. Run a short capped pilot rerun on Linux to confirm the resource caps and the CPU JAX default (not done yet).
3. Get user authorization for the full run (upper bound 2 h 13 min from the pilot rate).
4. Run the full notebook 02 (`full`, max 1000 epochs, early stopping) and notebook 03.
5. Copy back the small pilot/full outputs (CSV, JSON, figures) and confirm `notebook03_effect_size.csv` (load path).
6. Try the Kang file (`--kang`); run notebook 01 if available; otherwise mark UNVERIFIED/BLOCKED.
7. Update tables/figures/reports; final 12-section summary in `reports/final_research_summary.md`.
