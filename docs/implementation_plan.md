# Implementation Plan — CellDISECT Independent Research Exploration

Date: 2026-12-19, updated 2026-12-22
Status: done. Phases 0-7 are complete. The Linux full runs (tag `full`) finished on 2026-12-21; results and reports are final. See `reports/final_research_summary.md`.
Workspace: `D:\Disect\CellDISECT-Research-Exploration`

## 1. Research question

How does CellDISECT's counterfactual prediction performance vary across seen, unseen single-gene, and unseen combinatorial perturbations, and what limitations become visible when predictions are compared with simple reference baselines?

Paper: Megas et al., "CellDISECT: ...", bioRxiv 2025.06.03.657578 (PREPRINT, not peer reviewed). Code: `Lotfollahi-lab/CellDISECT` (BSD-3-Clause).

## 2. Two-machine split

| Machine | Role | Limits |
|---|---|---|
| This machine: Windows 11, i7-12700H, 15.6 GB RAM, RTX 3050 Ti Laptop 4 GB VRAM, no conda (user-level Miniconda installed under `tools/`), C: nearly full | Code, project env, unit tests, data inspection, small CPU/GPU smoke tests | No full tutorial training. Keep all files on D:. |
| Linux GPU machine (user-owned) | Full tutorial training, pilot, independent runs, final metrics | Must have an NVIDIA GPU (>=8 GB VRAM preferred) and >=16 GB RAM. Set up with `scripts/setup_linux.sh` and `environment.yml`. |

Rule: the Windows machine holds the single source of truth (git repo). Data and checkpoints are never committed. The Linux machine gets code through a git bundle or archive.

## 3. Phase plan

| Phase | Work | Outputs | Run on | Evidence |
|---|---|---|---|---|
| 0 | Capability audit | `docs/phase0_audit.md` | Windows | PASSED |
| 1 | Skeleton, project-local Miniconda (Python 3.10), CellDISECT env, version check of tutorial API, `environment.yml`, `requirements-lock.txt`, `docs/environment_report.md` | env + docs | Windows | PASSED / FAILED |
| 2 | Paper + code study: background, model explanation, protocol | `docs/research_background.md`, `docs/model_explanation.md`, `docs/experiment_protocol.md` | Windows | PASSED |
| 3 | Data download + integrity: `norman.zip`, GenePT embeddings | `src/data_inspection.py`, `tests/test_data_integrity.py`, checksums in `data/CHECKSUMS.md` | Download on Linux; inspect on both | PASSED / UNVERIFIED |
| 4 | Tutorial 01 (Kang counterfactual) and 02 (Norman perturbation) in clean kernels. Smoke test first. Reduced pilot = "modified pilot". Full training on Linux only. | `notebooks/01_*.ipynb`, `notebooks/02_*.ipynb`, saved metrics | Smoke on Windows; training on Linux | PASSED (smoke, pilot, full) |
| 5 | Independent analysis 03: seen/unseen x single/combo; control baseline and simple reference baselines; failure analysis | `notebooks/03_independent_analysis.ipynb`, `src/evaluation.py`, tables | Linux for metrics; Windows for code | PASSED (full run) |
| 6 | Tests, figures | `tests/test_metrics.py`, `results/figures/` | Windows | PASSED |
| 7 | Docs, reports, final 12-section summary | `README.md`, `docs/limitations.md`, `docs/reproducibility.md`, `reports/technical_report.md`, `reports/final_research_summary.md` | Windows | PASSED |

## 4. Environment decisions

- Project-local Miniconda at `tools/miniconda3` (no admin, no system Python change).
- Python 3.10 (works for `celldisect 0.1.7` which needs <3.11, and for beta `0.2.0b1` which needs <3.12).
- PyTorch 2.1.2 + CUDA 12.1 wheels (official docs path). CPU-only use on this laptop is expected for tests because VRAM free is small; JAX runs on CPU on Windows.
- celldisect version: pick the one whose installed source contains the tutorial API (`predict_perturbation`, `perturbation_metrics`, `pert_embeddings`). Check both before the first training run.
- All caches and temp files go to `D:` (`tmp/`, `tools/pip-cache`).

## 5. Compute budget and rules

- Max 1000 epochs with early stopping (tutorial config). Smoke test first.
- Any run with fewer epochs or smaller data is called "modified pilot", never "reproduction".
- If a full run needs more than 2 h GPU time on the Linux machine, stop and request authorization from the user with the measured seconds per epoch.
- The user asks before: publication, GitHub repo creation, cloud upload, destructive actions, cost.
- Do not edit CellDISECT model code. Keep official code and our code separate.

## 6. Planned baselines for Phase 5

Reference baselines are built from the same train/test split:
1. Control/no-change baseline: predicted profile = control profile (no perturbation effect).
2. Mean-perturbation baseline: predicted profile = control profile + mean delta of training single perturbations (or the best simple rule chosen before looking at test labels; state it in the protocol).

Metrics: same as CellDISECT tutorial (`pearson_mean`, `pearson_delta`, `mse`, `top20_de_pearson`, `top20_de_cosine`) computed with our own code, plus baseline values. Stratified by seen/unseen and single/combo.

## 7. Transfer to the Linux machine

1. Commit on Windows; push to the private GitHub repository only when the user asks (`origin`, branch `main`).
2. Offline alternative: build the bundle with `HEAD` (`git bundle create D:/Disect/CellDISECT-Research-Exploration.bundle HEAD --branches --tags`). Without `HEAD` a clone gives an empty folder.
3. Copy the bundle to the Linux machine, `git clone /path/to/CellDISECT-Research-Exploration.bundle CellDISECT-Research-Exploration` (sets `origin` to the bundle file).
4. On Linux: install Miniconda (if missing), `conda env create -f environment.yml`, `pip install -r requirements-lock.txt`.
5. Download data on Linux with the data script (not committed).
6. Run smoke test -> pilot -> (authorized) full run. Copy only small outputs (metrics CSV/JSON, figures, logs) back through git.

## 8. Evidence ledger

Each claim in reports gets one label: PASSED (seen in a run we did), FAILED, UNVERIFIED (not run or not checked), BLOCKED. Author tutorial outputs are "authors' reported output", not our evidence. Paper results are from a preprint.

## 9. Risks

- 4 GB VRAM and low free RAM on this laptop: no full training here.
- JAX runs on CPU on both machines (CellDISECT does not run JAX compute); the notebooks default to `JAX_PLATFORMS=cpu`.
- Python package conflicts between `celldisect 0.1.7` (old scvi-tools) and `0.2.0b1` (new scvi-tools): test imports before choosing.
- Kang notebook data is on Google Drive; `gdown --kang` failed on gdown 7.0.0, but the file was obtained by a separate download and notebook 01 ran (PASSED). The pretrained model is not used (training from scratch, documented deviation).
- Kernel and Colab-specific calls in tutorials need small edits (documented in the notebooks).
