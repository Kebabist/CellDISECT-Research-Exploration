# Final Research Summary — CellDISECT Independent Exploration

Status: **draft (interim)** — 2026-12-21. The Windows implementation, data checks and smoke test are done, and the modified pilot (10 epochs) has run on the Linux GPU machine. The tutorial-config (full) training run and final numbers await user authorization. Placeholders marked UNVERIFIED are not results.

Evidence labels: PASSED (seen in our own run) / FAILED / UNVERIFIED (not run or not checked) / BLOCKED. Author-reported numbers are not our evidence. Paper is a preprint (not peer reviewed).

## 1. Executive summary

- The project setup is complete and reproducible: a project-local Python 3.10 environment with `celldisect 0.1.7`, PyTorch 2.1.2 + CUDA 12.1, and scvi-tools 0.20.3 works on Windows; CUDA is available to PyTorch on the RTX 3050 Ti; JAX runs on CPU on Windows (PASSED).
- The Norman perturbation data and GenePT embeddings were downloaded with recorded checksums; the prepared train/unseen split reproduces all 17 authors' tutorial checks, including the held-out perturbation lists in exact order (PASSED).
- Notebook 02 (perturbation tutorial, adapted for local runs) and notebook 03 (independent baselines B0-B3) run end-to-end on the real data in a 2-epoch smoke test on the laptop GPU. Smoke metrics are plumbing checks only, not evidence of model quality (PASSED for the pipeline).
- The modified pilot (10 epochs) ran on the Linux GPU machine (NVIDIA GeForce GTX 1080 Ti, 11.7 GB VRAM): 79.8 s total, 7.98 s per epoch, checkpoint saved (`saved: true`), notebook 03 executed; 18 tests passed on Linux. This is timing and pipeline evidence only, not a full reproduction (PASSED, modified pilot).
- Two upstream-specific issues were found and documented: `model.save()` serialises the full GenePT dictionary (pickle 0.88 GB; `model.pt` about 0.9 GB), which fails with MemoryError on this low-RAM laptop but saved correctly on Linux (FAILED on Windows; PASSED on Linux); and the 0.1.7 pin on typing_extensions conflicts with newer IPython (workaround PASSED).
- **Answer to the research question is not available yet.** It needs the full run on the Linux machine. The smoke run shows only that baselines can be computed and that the no-change baseline's `pearson_delta` is undefined (NaN) while its `pearson_mean` is high (0.97-0.99). That metric limitation is real and independent of training length.

## 2. Research question and objectives

Research question: how does CellDISECT's counterfactual prediction performance vary across seen, unseen single-gene, and unseen combinatorial perturbations, and what limitations become visible when predictions are compared with simple reference baselines?

Objectives: (1) reproduce the official perturbation tutorial faithfully; (2) evaluate seen/unseen and single/combo groups; (3) compare against simple baselines (no-change, mean delta, random delta, additive single-gene deltas); (4) report limitations honestly; (5) build a reproducible portfolio artefact.

## 3. Background (from the preprint and code)

- CellDISECT: mixture-of-experts VAEs with one latent per categorical covariate plus one shared latent, trained with synthetic counterfactual reconstruction, KL, classifier and adversarial losses (`docs/model_explanation.md`).
- Perturbation prediction: perturbations are a categorical covariate with predefined external embeddings (GenePT here); a combo gets the sum of atomic embeddings; unseen genes are predicted from their embeddings alone.
- Tutorial: Norman CRISPR data, 5 unseen single + 5 unseen combo holdouts, 20 seen perturbations for evaluation; metrics: `pearson_mean`, `pearson_delta`, `mse`, `top20_de_pearson`, `top20_de_cosine`. Top-20 DE genes are selected by ground-truth delta.
- Paper status: bioRxiv 2025.06.03.657578, posted 2025-06-06, not peer reviewed. Code license BSD-3-Clause.

## 4. Environment and reproducibility

- Windows: `tools/miniconda3` + `tools/envs/celldisect` (Python 3.10.22, torch 2.1.2+cu121, celldisect 0.1.7, scvi-tools 0.20.3, anndata 0.10.8, scanpy 1.11.5, numpy 1.26.4, jax 0.4.23 CPU, setuptools 80.10.2, ipython 8.12.3, ipykernel 6.25.0). `pip check` clean (PASSED).
- Locks: `requirements-lock.txt`, `environment.yml`; setup scripts for Windows and Linux; details in `docs/environment_report.md` and `docs/reproducibility.md`.
- Linux GPU machine: pilot ran on the old clone (18 tests passed, torch 2.1.2+cu121, CUDA available). Setup script rewritten (reuses the conda env, no CUDA JAX, CPU JAX default); the rewritten script and `tools/verify_env.py` are UNVERIFIED on Linux until pulled and run. The notebooks now cap GPU memory (50% default), CPU threads (4 default), keep JAX on CPU, and disable XLA preallocation.

## 5. Data integrity

- Norman: `norman/perturb_processed.h5ad` 2,228,610,012 bytes; GenePT pickle 460,797,248 bytes; SHA256 in `data/CHECKSUMS.md` (PASSED).
- Split: 90,231 cells; 233 perturbations incl. ctrl; train 86,623 cells, 222 perturbations + ctrl; holdout single FOXO4, FOXL2, ARRDC3, C19orf26, PTPN12; holdout combo MAP2K6+IKZF3, FEV+ISL2, FOXA3+FOXL2, LHX1+ELMSAN1, FOXA1+FOXL2 (PASSED, matches tutorial exactly).
- Kang data: not downloaded (UNVERIFIED).

## 6. Methods

- Protocol fixed before the full run: `docs/experiment_protocol.md`; config: `configs/experiment.yaml`.
- Tutorial configuration unchanged: 2 layers, 128 hidden, latents 32+32, dropout 0.1, batch 256, up to 1000 epochs, early stopping patience 6, lr 0.003.
- Baselines: B0 no change; B1 mean training delta; B2 random same-type training delta (5 fixed draws per perturbation); B3 additive single-gene deltas for combos only (train-only singles, fallback mean single delta). Defined in log1p space, use the same 500 source control cells as the model, and pass through the official metric function.
- Run labels: `smoke` = smoke test only; `pilot` = modified pilot (10 epochs); `full` = tutorial-config run. Full run > 2 h projected triggers a request for user authorization.

## 7. Results — tutorial models

| Run | Status | Epochs | Time | Notes |
|---|---|---|---|---|
| smoke (notebook 02) | PASSED (pipeline only) | 2 | 31.3 s training (15.7 s/epoch), GPU | 30 perturbations scored; checkpoint save skipped (RAM); metrics not evidence of quality |
| pilot (Linux, modified pilot) | PASSED (timing and pipeline only) | 10 | 79.8 s total (7.9769 s/epoch), GTX 1080 Ti 11.7 GB | notebook 02 + 03 executed; `saved: true`; `reloaded: false`; ran on the old clone without resource caps; effect-size outputs not yet copied back |
| full (Linux) | UNVERIFIED | up to 1000, early stop | - | reported numbers |

Full-run projection from the pilot rate: 7.9769 s/epoch x 1000 = 2 h 13 min upper bound (no early stopping); about 1 h 16 min if early stopping at the authors' epoch 568. The upper bound exceeds 2 h, so the full run awaits user authorization.

Authors' tutorial reference (author-reported, Colab GPU): early stop at epoch 568 in 1 h 25 min 46 s; seen (n=20) pearson_delta 0.3944, top20_de_cosine 0.7186; unseen (n=10) pearson_delta 0.1521, top20_de_cosine 0.6096.

## 8. Results — independent analysis (smoke plumbing + pending full run)

On the Linux pilot, notebook 03 executed and wrote its outputs; the pilot tables were not copied back yet, so the pilot baseline numbers are UNVERIFIED here.

The smoke run (2 epochs, untrained model) now produces the full baseline comparison set and confirms the pipeline: `results/tables/runs/smoke/notebook03_*.csv/json` and 3 figures. These numbers are plumbing checks only, not evidence of model quality. Group means of `pearson_delta` (smoke):

| group (n perts) | model | B1 mean delta | B2 random delta (mean of 5) | B3 additive (combos only) |
|---|---|---|---|---|
| seen single (8) | 0.133 | 0.380 | 0.247 | - |
| seen combo (12) | 0.125 | 0.756 | 0.481 | 0.915 |
| unseen single (5) | 0.074 | 0.749 | 0.439 | - |
| unseen combo (5) | 0.089 | 0.777 | 0.385 | 0.928 |

B0 control has undefined `pearson_delta` (NaN) because its predicted delta is zero; its `pearson_mean` is high (0.973-0.994 in smoke groups). Win counts (model better than baseline, smoke run): vs B0 on `top20_de_cosine` 23/30 and on MSE 0/30; vs B1 2/30 (`pearson_delta`), 5/30 (`top20_de_cosine`), 2/30 (MSE); vs B2 3/30, 11/30, 6/30; vs B3 (17 combos) 0/17 on all three metrics. Model-vs-baseline conclusions, failure cases and effect-size ratios remain UNVERIFIED until the `full` run on Linux.

One finding already visible in the smoke run and in unit tests: B0 (no change) has undefined `pearson_delta` (NaN) because a zero delta has no correlation, while its `pearson_mean` is high (0.973-0.994 in smoke groups). Any evaluation that reports only `pearson_mean` cannot separate a model from a no-change baseline; `pearson_delta` cannot be used against B0. (PASSED for the definition; the general importance is a design-level limitation.)

## 9. Limitations

See `docs/limitations.md`: small unseen groups (n=5), one split seed, 20 seen perturbations only, one cell line, variable cells per perturbation, oracle top-20 DE selection, magnitude-insensitive correlation metrics, additive embeddings for combinations, sparse-load adaptation, Windows memory/save limitation, preprint status.

## 10. Evidence ledger

- PASSED: environment build + verification; data download sizes + SHA256; 17/17 split checks; 18/18 tests on Windows and on Linux; notebook 02 smoke run end-to-end; notebook 03 smoke run (baselines B0-B3, win counts, failure table) with effect-size step skipped; baseline code review fixes (control sampling match, B2 5 draws, B3 combos only, chunked reads, visualization helpers); metric cross-check vs official; B0 NaN pearson_delta; Linux pilot run (10 epochs, 79.8 s, 7.98 s/epoch, GTX 1080 Ti, notebook 02 + 03 executed); checkpoint save on Linux (`saved: true`).
- UNVERIFIED: rewritten Linux setup script and `tools/verify_env.py` on Linux; checkpoint load and effect-size check (`reloaded: false`; `notebook03_effect_size.csv` not confirmed); short capped pilot rerun; full run; model-vs-baseline conclusions; Kang notebook.
- FAILED: `model.save()` on the Windows laptop (MemoryError); old CUDA JAX install command (broken, removed).
- BLOCKED: none.

## 11. Reproducibility

Commands, seeds, output map and the complete list of deviations from the official notebooks: `docs/reproducibility.md`. Windows smoke reproduction: `CELLDISECT_RUN_TAG=smoke CELLDISECT_MAX_EPOCHS=2 CELLDISECT_SAVE_MODEL=0` then run notebook 02 and notebook 03 with `CELLDISECT_RUN_TAG=smoke`.

## 12. Recommended next steps (and CV recommendation)

1. Linux machine: back up the pilot notebooks (`cp notebooks/02_*.ipynb notebooks/03_*.ipynb ~/pilot_backup/`), `git checkout -- notebooks/`, `git pull origin main`; run `python tools/verify_env.py` and `python -m pip check`.
2. Short capped pilot rerun (`CELLDISECT_RUN_TAG=pilot CELLDISECT_MAX_EPOCHS=10`) to confirm the resource caps and the CPU JAX default. The full-run projection from the first pilot is 2 h 13 min upper bound (about 1 h 16 min with early stopping); ask the user for authorization.
3. Full run + notebook 03 with tag `full`; bring back small outputs (CSV/JSON/figures) only, and confirm `notebook03_effect_size.csv`.
4. Try Kang (`--kang`), run notebook 01 if the file is reachable.
5. Update tables, figures, `docs/limitations.md`, `reports/technical_report.md`, and this 12-section summary with the real numbers.
6. **CV recommendation (CV not modified):** the user may add one line under "Projects" after the full results exist: "Independent exploration of CellDISECT (bioRxiv 2025 preprint): reproducible Python/PyTorch environment, reproduced tutorial split, critical evaluation of perturbation prediction on seen, unseen single-gene and combinatorial perturbations against simple reference baselines" with the results summary numbers, one or two figures, and the code link (only after the user approves publishing the repository). Do not claim reproduction of the paper's results; describe it as an independent tutorial-config re-run and baseline audit. Mention the fit with the MEGA Research Group (computational biology / machine learning for single-cell data).
