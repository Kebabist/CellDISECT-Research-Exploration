# Environment Report — CellDISECT Exploration

Date: 2026-12-19, updated 2026-12-22 with the Linux full-run and Kang results
Machine: Windows 11 (this laptop, D: drive only; C: has ~2 GB free and is not used for installs)
Evidence labels: PASSED / FAILED / UNVERIFIED / BLOCKED.

## 1. Summary

| Item | Status | Evidence |
|---|---|---|
| Project-local Miniconda on D: | PASSED | `tools/miniconda3`, silent install, exit code 0 |
| Python 3.10 env (`tools/envs/celldisect`) | PASSED | Python 3.10.22 |
| PyTorch 2.1.2 + CUDA 12.1 wheel, CUDA visible to torch | PASSED | `torch.cuda.is_available() == True`, matmul on GPU OK, RTX 3050 Ti Laptop, 4.29 GB |
| CellDISECT 0.1.7 installed, tutorial API present | PASSED | `predict_perturbation`, `predict_perturbations`, `perturbation_metrics`, `predict_counterfactuals` present |
| Dependency consistency | PASSED | `pip check`: No broken requirements found |
| JAX on GPU (Windows) | UNVERIFIED / not supported on Windows | `jax.devices() == ['TFRT_CPU_0']`; JAX runs on CPU on both machines (CellDISECT does not run JAX compute) |
| JAX on GPU (Linux machine) | Not used | JAX stays on CPU: celldisect 0.1.7 imports `optax` only for a type hint and runs no JAX compute. The old `jax[cuda12_pip]` command was removed from `scripts/setup_linux.sh` because it upgraded numpy/scipy and broke the lock. |
| Norman data + GenePT embeddings downloaded | PASSED | sizes match, SHA256 recorded in `data/CHECKSUMS.md` |
| Prepared split matches authors' tutorial output | PASSED | all 17 checks match, including holdout lists in the exact order (`results/tables/data_inspection.json`) |
| Kang data (notebook 01) | PASSED (downloaded 2026-12-21 on Linux) | `data/kang_normalized_hvg.h5ad`, 544,912,376 bytes, SHA256 `f04d4d31cc5ff56588e34cb305cdf52b3eddaad273192857a95dd7f5bea1c437` in `data/CHECKSUMS.md`; header and shape checked by notebook 01 |
| Kang download with `gdown --kang` | FAILED on gdown 7.0.0 | `download() got an unexpected keyword argument 'fuzzy'`; file obtained by a separate download; `src/download_data.py` now retries without `fuzzy` (fix UNVERIFIED on Linux) |
| Notebook smoke test (2 epochs) | see `reports/final_research_summary.md` | results in `results/tables/runs/smoke/` |
| Linux GPU runs (pilot, then full tag `full`) | PASSED | pilot: 10 epochs, 79.8 s, 7.98 s/epoch; full: notebook 02 570 epochs, 4,579.95 s, 8.03 s/epoch, notebook 01 390 epochs, 865.11 s, 2.22 s/epoch, notebook 03 executed; results in `results/tables/runs/full/` |

## 2. Environment build (Windows)

Script: `scripts/setup_windows.sh` (log in `tools/setup_windows.log`).

1. Miniconda installed silently to `tools/miniconda3` with `scripts/install_miniconda.ps1` (user-level, no admin, no PATH change).
2. `conda create -p tools/envs/celldisect --override-channels -c conda-forge python=3.10 pip setuptools=80`.
   - Note: the default `defaults` channels require a Terms-of-Service acceptance; we used `conda-forge` only and did not change any user conda config.
3. `pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121`.
4. `pip install celldisect==0.1.7` (pulls scvi-tools 0.20.3, anndata 0.10.8, scanpy, jax 0.4.23 CPU on Windows, lightning, ray, scib, ...).
5. `pip install jupyter ipykernel nbconvert nbformat pytest`.
6. `pip install "setuptools<81"` (setuptools 80.10.2). Reason: scvi-tools 0.20.3 (via lightning_fabric) imports `pkg_resources`; setuptools >= 81 removed it.
7. Caches and temp files: `tools/pip-cache`, `tools/conda-pkgs`, `tmp/` (all on D:).

Version choice: `celldisect 0.1.7` (branch `main`) was chosen because the tutorial API functions (`predict_perturbation`, `predict_perturbations`, `perturbation_metrics`) are in that source tree and the package requires Python < 3.11. The beta `0.2.0b1` (branch `beta-colab`) does not contain these functions in the checked source. The official perturbation tutorial has matching code for 0.1.7.

## 3. Exact versions (from `tools/verify_env.py`, `results/tables/environment_verify.json`)

| Package | Version |
|---|---|
| Python | 3.10.22 |
| torch | 2.1.2+cu121 |
| torchvision | 0.16.2+cu121 |
| numpy | 1.26.4 |
| anndata | 0.10.8 |
| scanpy | 1.11.5 |
| scvi-tools | 0.20.3 |
| celldisect | 0.1.7 |
| jax / jaxlib | 0.4.23 / 0.4.23 (CPU on Windows) |
| numpyro | 0.15.0 |
| lightning | 2.2.5 |
| ray | 2.9.3 |
| scipy | 1.12.0 |
| pandas | 2.3.3 |
| scikit-learn | 1.7.2 |
| numba / llvmlite | 0.59.1 / 0.42.0 |
| setuptools | 80.10.2 |
| pytest | 9.2.0 |
| jupyter | 1.1.1 |
| ipython | 8.12.3 |
| ipykernel | 6.25.0 |
| typing_extensions | 4.5.0 |
| nbconvert | 7.17.2 |

Full list: `requirements-lock.txt` (250 pinned lines, generated with `pip freeze`; torch/torchvision excluded because they come from the CUDA 12.1 index). Conda spec: `environment.yml`.

Repro commands:

```bash
tools/envs/celldisect/python.exe tools/verify_env.py
tools/envs/celldisect/python.exe -m pip check
```

Results: `pip check` -> "No broken requirements found."; verify script exit 0; metric self-test (perfect prediction) gives pearson_mean 1.0, pearson_delta 1.0, mse 0.0; a tiny `setup_anndata` smoke with a perturbation column runs.

GPU: NVIDIA GeForce RTX 3050 Ti Laptop GPU, 4.29 GB VRAM, compute capability 8.6, CUDA matmul test passed.
JAX: devices = `['TFRT_CPU_0']` on Windows. In celldisect 0.1.7, `jax`/`optax` appear only as an optimizer type hint in `trainingplan.py`; the training and prediction code runs on PyTorch.

## 4. Linux GPU machine setup (target for training)

Script: `scripts/setup_linux.sh`.

- Requires `conda` (Miniconda3) and an NVIDIA driver with CUDA 12 support.
- Creates conda env `celldisect` (Python 3.10, conda-forge, `setuptools<81`), or reuses it if it exists.
- Installs `torch==2.1.2 torchvision==0.16.2` from the cu121 index, then `requirements-lock.txt`.
- Keeps JAX on CPU (`jax==0.4.23` from the lock). CUDA JAX is not installed. The old command `pip install -U "jax[cuda12_pip]==0.4.23"` was removed: pip reads the extra as `cuda12-pip` (jax 0.4.23 defines `cuda12_pip`), and `-U` upgrades numpy to 2.x and scipy to 1.15 and installs cuDNN 9 with a jaxlib built for cuDNN 8.9.
- Runs `tools/verify_env.py` (now tracked in git) and prints next steps.
- Resource limits in the notebooks: PyTorch takes at most 50% of GPU memory (`CELLDISECT_GPU_MEMORY_FRACTION`, default `0.5`), JAX stays on CPU, PyTorch uses at most 4 CPU threads (`CELLDISECT_CPU_THREADS`, default `4`).
- Status: the Linux full runs completed on the existing env (18 tests passed, `jax_platform: "cpu"`, `gpu_memory_fraction: 0.5`). A clean-environment run of the rewritten script is UNVERIFIED.

## 5. Data (downloaded on Windows, D: only)

Command: `tools/envs/celldisect/python.exe src/download_data.py --data-dir data`.
Log: `tools/download_data.log`. Checksums: `data/CHECKSUMS.md`.

| File | Bytes | SHA256 |
|---|---|---|
| `norman/perturb_processed.h5ad` (extracted) | 2,228,610,012 | `23ffb0fac6a847ff927cf7509d80d85052bfefbfb97610786a2dafaaefa0b6a0` |
| `norman.zip` | 168,758,985 | `c1938353f6f41829c9137f073ecb843ce4d4114528b001b48312b019f739d877` |
| `GenePT_emebdding_v2.zip` | 574,395,233 | `6193575dcbd7bbf214c8ca3eb518cb3d13272443f98ecd6c26402411a7ca745e` |
| `GenePT_gene_embedding_ada_text.pickle` | 460,797,248 | `fd297510ddd3040744033fde0b0f2cf15a40ac8b2fd2fb02f10667295e55c862` |

Data check (`results/tables/data_inspection.json`, log `tools/data_inspection.log`): all 17 comparison items match the authors' tutorial output, including the held-out perturbation lists in exact order:

- loaded 91,205 cells x 5,045 genes; 284 raw conditions; 237 after label normalisation (105 single + 131 combo + ctrl); 4 perturbations removed for missing embeddings; 90,231 cells left; 103 single + 129 combo + ctrl = 233.
- train: 86,623 cells; 222 perturbations (98 single + 124 combo) + ctrl.
- holdout single: FOXO4, FOXL2, ARRDC3, C19orf26, PTPN12.
- holdout combo: MAP2K6+IKZF3, FEV+ISL2, FOXA3+FOXL2, LHX1+ELMSAN1, FOXA1+FOXL2.
- GenePT: 93,801 genes (incl. ctrl), dimension 1,536; ctrl vector is zeros; counts sample integers 0..3,345.

### Memory adaptation (documented)

The h5ad stores `X` as sparse CSR (8.1% non-zero) but `layers['counts']` as a dense 91,205 x 5,045 float32 array (1.84 GB). The literal tutorial line `adata.X = adata.layers['counts'].copy()` plus subsetting needs about 5 GB of free RAM and failed with `_ArrayMemoryError` on this laptop (about 2.7 GB free RAM). `src/data_prep.py` therefore reads the `counts` dataset with h5py in 4,096-row chunks from disk and stores it as CSR (`scanpy.read_h5ad(..., backed='r')` still loads the full dense layer into RAM). The values are identical (counts are integers; the filtered cell/perturbation counts and the split lists match the tutorial exactly). scvi-tools 0.20.3 supports sparse count layers (`AnnTorchDataset` converts minibatches to dense).

## 6. Problems found and fixes

| Problem | Fix | Status |
|---|---|---|
| conda default channels need Terms-of-Service acceptance | use `conda-forge` with `--override-channels` | PASSED |
| `ModuleNotFoundError: pkg_resources` on `import scvi` | install `setuptools<81` (80.10.2) | PASSED |
| `_ArrayMemoryError` (1.71 GiB) while filtering the dense counts matrix | chunked h5py read of `layers['counts']` into CSR | PASSED |
| pip resolver backtracked for several minutes (numba, virtualenv, numpyro) | none needed; slow network (~0.5-1 MB/s), finished with exit 0 | PASSED |
| JAX GPU not needed / old CUDA JAX install broke the lock | JAX stays on CPU on both machines (`jax==0.4.23` from the lock); notebooks default to `JAX_PLATFORMS=cpu`; old `jax[cuda12_pip]` command removed from `scripts/setup_linux.sh` | PASSED on Windows; fixed script UNVERIFIED on Linux |
| First pytest run: 2 of 7 new metric tests failed | test data was wrong (narrow gene baseline range; non-linear log1p scaling); tests fixed, metrics unchanged | PASSED (all tests pass) |
| Notebook kernel failed at startup: `ImportError: cannot import name 'TypeAliasType' from 'typing_extensions'` (IPython 8.23 with typing_extensions 4.5.0) | pin `ipython==8.12.3`, `ipykernel==6.25.0` (typing_extensions < 4.6 is a celldisect pin) | PASSED |
| `model.save()` raised `MemoryError` on this laptop | scvi `save()` pickles `init_params_` = includes the full GenePT embedding dict (pickle 0.88 GB; `model.pt` about 0.9 GB). Added `CELLDISECT_SAVE_MODEL=0` for low-RAM smoke runs and a `try/except MemoryError` guard. Linux pilot and full runs: `saved: true`; notebook 03 loaded `checkpoints/full/notebook02_norman/model.pt` | FAILED on Windows; save and load PASSED on Linux |
| `gdown --kang` failed on gdown 7.0.0 (`fuzzy` keyword) | Kang file obtained by a separate download on Linux and checked by size and SHA256; `src/download_data.py` retries without `fuzzy` on `TypeError` | Kang data PASSED; script fix UNVERIFIED on Linux |
| Code review fixes (baselines, data prep, visualization, notebooks) | matched control sampling; B2 5 draws; B3 combos only; chunked sparse reads; shared helpers; tests added | PASSED (18 tests, byte-identical data inspection JSON) |
| `model.history_` is a dict in scvi-tools 0.20.3, not a DataFrame | notebooks handle dict or DataFrame | PASSED |

## 7. Resource footprint (measured during setup)

- `tools/miniconda3` about 1.1 GB; `tools/envs/celldisect` (torch cu121 and packages) several GB; all on D:.
- Data on D:: norman h5ad 2.23 GB, norman.zip 0.17 GB, GenePT zip 0.57 GB, GenePT pickle 0.46 GB.
- Free RAM at setup: about 1.8-2.7 GB (user applications open). Free VRAM at audit: about 1.9 GB.
- Network: downloads ran at about 0.5-1 MB/s; total data download about 25 minutes.

## 8. Evidence ledger

- PASSED: local Miniconda, Python 3.10 env, torch CUDA availability, GPU matmul, `celldisect 0.1.7` API checks, `pip check`, metric self-test, tests (18/18: 7 data integrity + 11 metrics/baselines/figure helpers), download sizes, SHA256, split reproduction, code review fixes (control sampling match, B2 5 draws, B3 combos only, chunked sparse reads, visualization helpers).
- PASSED (2026-12-21/22): Linux pilot and full runs (notebooks 02, 03, 01), 18 tests on Linux, JAX on CPU with the caps active (`jax_platform: "cpu"`, `gpu_memory_fraction: 0.5`), checkpoint save and load on Linux, Kang data downloaded and checked.
- FAILED: `gdown --kang` on gdown 7.0.0 (`fuzzy` keyword); Kang file obtained by a separate download.
- UNVERIFIED: JAX GPU is not used (not needed); clean-environment run of the rewritten Linux setup script; `gdown --kang` fallback fix on Linux.
- BLOCKED: none.
