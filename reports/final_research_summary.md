# Final Research Summary — CellDISECT Baseline Audit

Status: **final (audit-remediated 2026-12-23)** — original runs completed 2026-12-22 on the Linux GPU machine (tag `full`): notebook 02 (Norman perturbation, early stop at epoch 570), notebook 03 (independent baselines and analysis, plus the control-anchor rerun) and notebook 01 (Kang counterfactual, early stop at epoch 390). The combo direction diagnosis (inference only) also ran on Linux and was pushed as commit `c02ff74`. All numbers below come from our own runs.

> **Scope and framing note (2026-12-23):** This project is an independent technical and analytical examination of the released `celldisect==0.1.7` implementation and its official tutorial workflow — **not** an independent reproduction of the complete CellDISECT study or a validation/refutation of the proposed model. Before generalizing from any number below, note: (1) five verified upstream `celldisect==0.1.7` implementation behaviors directly affect these runs (`docs/model_explanation.md` section 6); (2) the tutorial split is **not** gene-disjoint (3/5 "unseen" singles appear in training combos; 0/5 unseen combos are double-unseen; see `docs/limitations.md` section 2); (3) `B1` alignment confounds the single-gene split (`0.7705` unseen vs `0.4014` seen; `r(B1_pd, model_pd) = -0.6621` on 13 singles); and (4) `stats_uncertainty.py` outputs are post-hoc exploratory descriptors, not confirmatory tests (`docs/statistical_methods.md`).

Evidence labels: PASSED (seen in our own run) / FAILED / UNVERIFIED (not run or not checked) / BLOCKED. Author-reported numbers are not our evidence. Paper is a preprint (not peer reviewed). This is an independent tutorial-config re-run and baseline audit, **not** a reproduction of the paper.

## 1. Executive summary

- The project setup is complete and reproducible: a project-local Python 3.10 environment with `celldisect 0.1.7`, PyTorch 2.1.2 + CUDA 12.1 and scvi-tools 0.20.3 works on Windows; CUDA is available to PyTorch; JAX runs on CPU on both machines (PASSED).
- The Norman perturbation data, GenePT embeddings and Kang PBMC data were downloaded with recorded checksums; the prepared Norman split reproduces all 17 authors' tutorial checks, including the held-out perturbation lists in exact order (PASSED).
- The tutorial-config full run (`full`, max 1000 epochs with early stopping) completed on the Linux GPU machine (NVIDIA GeForce GTX 1080 Ti, 11.7 GB VRAM) with the resource caps active (`gpu_memory_fraction: 0.5`, `jax_platform: "cpu"`):
  - Notebook 02 (Norman): early stop at epoch 570, 4,579.95 s (1 h 16 min 20 s), 8.03 s per epoch, `saved: true`.
  - Notebook 03: loaded the saved checkpoint, ran the effect-size check and wrote all tables and 4 figures.
  - Notebook 01 (Kang): early stop at epoch 390, 865.11 s (14 min 25 s), 2.22 s per epoch, `saved: true`, metrics and figure written.
- **Answer to the research question:** CellDISECT clearly beats the no-change baseline on the direction of the top-20 DE genes (28/30 perturbations, 93%) and beats the random-delta baseline on that metric in 22/30 (73%). It also shows a clear seen-to-unseen drop on the effect metrics (`pearson_delta` 0.416 seen vs 0.200 unseen) and its weakest group is unseen single-gene perturbations (`pearson_delta` 0.084; `top20_de_cosine` 0.444). But it does not beat the simple mean-delta baseline B1 overall: it wins on `pearson_delta` in 6/30 (20%), on `mse` in 4/30 (13%), and on `top20_de_cosine` in 16/30 (53%). On combinations, the additive single-gene baseline B3 is stronger: CellDISECT wins on `pearson_delta` in 0/17, `mse` in 0/17 and `top20_de_cosine` in 1/17 combos (6%). A follow-up inference-only diagnosis (section 8d) shows why: the model's combo deltas are far from the true combo direction (cosine 0.39 vs 0.93 for B3), overlap only about 5 of the 20 true top-20 DE genes, and carry systematic false-positive and wrong-sign genes. The model is not a simple average of its own single-gene predictions in magnitude (relative norm about 0.44 of the additive sum), and its combo predictions are more similar to each other than the true combos are (pairwise cosine 0.64 vs 0.58).
- `pearson_mean` is high for every method (0.97-0.99) and hides these gaps; the differences appear only on delta-based metrics.
- Two upstream-specific issues were found and documented: `model.save()` serialises the full GenePT dictionary (pickle 0.88 GB; `model.pt` about 0.9 GB), which fails with MemoryError on this low-RAM laptop but saved and loaded correctly on Linux; and the 0.1.7 pin on `typing_extensions` conflicts with newer IPython (workaround PASSED). The `gdown --kang` download path failed on gdown 7.0.0 (`fuzzy` argument); the Kang file was obtained by a separate download and checked by size and SHA256.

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
- Linux GPU machine: full runs on a GeForce GTX 1080 Ti (11.7 GB VRAM), torch 2.1.2+cu121, CUDA available, 18 tests passed. The notebooks cap PyTorch GPU memory (50%), CPU threads (4), keep JAX on CPU and disable XLA preallocation. The full run recorded `gpu_memory_fraction: 0.5` and `jax_platform: "cpu"` and completed without a crash (PASSED).
- `scripts/setup_linux.sh` was rewritten (reuses the conda env, no CUDA JAX, CPU JAX default); the full run used the working env, so a clean-environment run of the rewritten script remains UNVERIFIED.

## 5. Data integrity

- Norman: `norman/perturb_processed.h5ad` 2,228,610,012 bytes; GenePT pickle 460,797,248 bytes; SHA256 in `data/CHECKSUMS.md` (PASSED).
- Kang: `kang_normalized_hvg.h5ad` 544,912,376 bytes; SHA256 `f04d4d31cc5ff56588e34cb305cdf52b3eddaad273192857a95dd7f5bea1c437` in `data/CHECKSUMS.md` (PASSED; obtained by a separate download because `gdown --kang` failed on gdown 7.0.0, see `docs/reproducibility.md`).
- Split: 90,231 cells; 233 perturbations incl. ctrl; train 86,623 cells, 222 perturbations + ctrl; holdout single FOXO4, FOXL2, ARRDC3, C19orf26, PTPN12; holdout combo MAP2K6+IKZF3, FEV+ISL2, FOXA3+FOXL2, LHX1+ELMSAN1, FOXA1+FOXL2 (PASSED, matches tutorial exactly).

## 6. Methods

- Protocol fixed before the full run: `docs/experiment_protocol.md`; config: `configs/experiment.yaml`.
- Tutorial configuration unchanged: 2 layers, 128 hidden, latents 32+32, dropout 0.1, batch 256, up to 1000 epochs, early stopping patience 6, lr 0.003.
- Baselines: B0 no change; B1 mean training delta; B2 random same-type training delta (5 fixed draws per perturbation); B3 additive single-gene deltas for combos only (train-only singles, fallback mean single delta). Defined in log1p space, use the same 500 source control cells as the model, and pass through the official metric function.
- B3 audit note: B3 uses only training single-gene deltas, so no evaluation or holdout deltas enter the prediction (no leakage). If a combo contains a single gene without a measured training single delta, B3 uses the mean training single delta for that gene.
- Run labels: `smoke` = smoke test only; `pilot` = modified pilot (10 epochs); `full` = tutorial-config run. The full run was authorized by the user after the pilot projection (2 h 13 min upper bound).
- Kang notebook 01: trained from scratch with the Kang tutorial config (`weighted_classifier=True`, `cell_type_included=True`, split `split_CD14 Mono`); top-20 DE genes by |true delta| instead of Wilcoxon DEGs (documented deviation).

## 7. Results — tutorial models (tag `full`, Linux)

| Run | Status | Epochs run (max 1000) | Time | Notes |
|---|---|---|---|---|
| Notebook 02 (Norman, main) | PASSED | 570 (early stop) | 4,579.95 s (1 h 16 min 20 s), 8.035 s/epoch | 30 perturbations scored; `saved: true`; `reloaded: false`; `gpu_memory_fraction: 0.5`; `jax_platform: "cpu"` |
| Notebook 03 (independent analysis) | PASSED | - | short | loaded `checkpoints/full/notebook02_norman/model.pt`; all tables + 4 figures + `notebook03_effect_size.csv` |
| Notebook 01 (Kang, adapted tutorial) | PASSED | 390 (early stop) | 865.11 s (14 min 25 s), 2.218 s/epoch | `saved: true`; `reloaded: false`; metrics + figure |

Earlier runs for reference: Windows smoke (2 epochs, 15.7 s/epoch, pipeline check only) and Linux modified pilot (10 epochs, 79.8 s, 7.98 s/epoch, old clone without caps).

Notebook 02 by split (source: `notebook02_metrics_grouped_by_split.csv`):

| Split | n perts | pearson_mean | pearson_delta | mse | top20_de_pearson | top20_de_cosine |
|---|---|---|---|---|---|---|
| seen | 20 | 0.9873 | 0.4164 | 0.00825 | 0.9562 | 0.7267 |
| unseen | 10 | 0.9866 | 0.1998 | 0.00941 | 0.9477 | 0.6164 |

Authors' tutorial reference (author-reported, Colab GPU): seen pearson_delta 0.3944, top20_de_cosine 0.7186; unseen pearson_delta 0.1521, top20_de_cosine 0.6096. Same range, not identical; not a reproduction claim.

Notebook 02 by group:

| Group | n perts | pearson_mean | pearson_delta | mse | top20_de_pearson | top20_de_cosine |
|---|---|---|---|---|---|---|
| seen single | 8 | 0.9917 | 0.2917 | 0.00453 | 0.9549 | 0.5426 |
| seen combo | 12 | 0.9843 | 0.4995 | 0.01072 | 0.9571 | 0.8495 |
| unseen single | 5 | 0.9898 | 0.0840 | 0.00648 | 0.9735 | 0.4437 |
| unseen combo | 5 | 0.9834 | 0.3155 | 0.01234 | 0.9219 | 0.7890 |

Notebook 01 (Kang), CD14 Mono ctrl -> stimulated counterfactual (source: `notebook01_kang_metrics.csv`):

| Method | Gene set | n genes | Pearson | Delta Pearson |
|---|---|---|---|---|
| CellDISECT | all genes | 5,000 | 0.9286 | 0.8268 |
| CellDISECT | top-20 DE (by \|true delta\|) | 20 | 0.7904 | 0.8934 |
| B0 control (no change) | all genes | 5,000 | 0.7539 | NaN |
| B0 control (no change) | top-20 DE (by \|true delta\|) | 20 | -0.2106 | NaN |

The model beats the no-change baseline on all reported numbers. B0 `delta_pearson` is NaN (zero delta). Only the B0 baseline was computed for Kang.

## 8. Results — independent analysis (notebook 03, full run)

Group means per method (30 perturbations; B3 for 17 combos only):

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

Win counts (CellDISECT better than baseline on the same perturbation, source: `notebook03_win_counts.csv`):

| Baseline | n compared | pearson_delta | top20_de_cosine | mse |
|---|---|---|---|---|
| B0 control | 30 | not comparable (B0 NaN) | 28/30 (93%) | 9/30 (30%) |
| B1 mean delta | 30 | 6/30 (20%) | 16/30 (53%) | 4/30 (13%) |
| B2 random delta (mean of 5) | 30 | 13/30 (43%) | 22/30 (73%) | 13/30 (43%) |
| B3 additive (combos only) | 17 | 0/17 (0%) | 1/17 (6%) | 0/17 (0%) |

Effect size (ratio of predicted delta norm to true delta norm; 1 = correct size, source: `notebook03_effect_size.csv`):

| Group | CellDISECT | B1 mean delta | B3 additive |
|---|---|---|---|
| seen single | 1.269 | 1.109 | - |
| seen combo | 0.932 | 0.580 | 1.102 |
| unseen single | 1.290 | 1.140 | - |
| unseen combo | 0.786 | 0.552 | 0.867 |

Findings:

1. CellDISECT beats the no-change baseline on `top20_de_cosine` (93%) and `mse` (30%), and beats the random-delta baseline on `top20_de_cosine` (73%) and `pearson_delta` (43%).
2. CellDISECT does not beat the mean-delta baseline B1 overall (20% on `pearson_delta`, 13% on `mse`, 53% on `top20_de_cosine`). B1 has higher `pearson_delta` and lower `mse` in all four groups. On `top20_de_cosine` the model leads B1 in the two seen groups (0.849 vs 0.821 seen combo; 0.543 vs 0.383 seen single).
3. On combinations, the additive baseline B3 is stronger: CellDISECT wins 0/17 on `pearson_delta`, 0/17 on `mse`, 1/17 on `top20_de_cosine`.
4. Unseen single-gene perturbations are the weakest group (`pearson_delta` 0.084, `top20_de_cosine` 0.444, 0/5 wins against B1). Worst perturbations: STIL (-0.223, seen single), ARRDC3 (-0.176, unseen single), BCORL1 (-0.101, seen single), FOXO4 (-0.086, unseen single), FOXF1 (-0.012, seen single), FOXL2 (0.036, unseen single), LHX1+ELMSAN1 (0.048, unseen combo).
5. CellDISECT predicts delta magnitudes close to the true norm (0.79-1.29), but inflates single-gene effects (1.27-1.29) where direction accuracy is low. B1 shrinks combination effects (0.55-0.58).
6. `pearson_mean` is high for all methods (0.97-0.99), including B0 (0.973-0.994), so it cannot separate a model from a no-change baseline. B0 `pearson_delta` is NaN (zero delta); model vs B0 must use MSE or `top20_de_cosine`.
7. Figures: `results/figures/runs/full/` (11 PNGs: notebook 01 counterfactual scatter; notebook 02 bar plot, histogram, 4 scatter plots; notebook 03 effect-size ratio, model metrics by group, model vs baselines, per-perturbation `pearson_delta`).

## 8b. Why CellDISECT loses to the additive baseline B3 on combinations

Source: `notebook03_combined_per_perturbation.csv`, `notebook03_effect_size.csv`, `notebook03_failure_analysis.csv`, `notebook03_win_counts.csv` (17 combos: 12 seen, 5 unseen). B3 adds the measured single-gene deltas. CellDISECT predicts the combo response from the sum of two GenePT embeddings.

| Combo group | n | CellDISECT `pearson_delta` | B3 `pearson_delta` | CellDISECT `mse` | B3 `mse` | CellDISECT `top20_de_cosine` | B3 `top20_de_cosine` |
|---|---|---|---|---|---|---|---|
| seen combo | 12 | 0.500 | 0.921 | 0.0107 | 0.0021 | 0.849 | 0.962 |
| unseen combo | 5 | 0.316 | 0.933 | 0.0123 | 0.0016 | 0.789 | 0.983 |

**Which combos fail**

- Both combo types fail. CellDISECT wins 0/17 on `pearson_delta`, 0/17 on `mse` and 1/17 on `top20_de_cosine` (`PTPN12+UBASH3A`, 0.930 vs 0.826). Unseen combos lose by more than seen combos (mean `pearson_delta` gap -0.617 vs -0.422; overall range -0.163 to -0.884).
- The per-combo ranges do not overlap. B3 `pearson_delta` is 0.813-0.977 and CellDISECT is 0.048-0.792 (best combo `DUSP9+KLF1`, 0.792 vs 0.955). B3 `mse` is 0.0006-0.0041 and CellDISECT is 0.0043-0.0224 (1.6 to 13.6 times higher).
- Worst combos: `LHX1+ELMSAN1` (unseen) 0.048 vs 0.931; `PLK4+STIL` (seen, 66 true cells, the smallest cell count of the 30 perturbations) 0.089 vs 0.872; `FOXA3+FOXL2` 0.245 vs 0.921; `FOXA1+FOXL2` 0.266 vs 0.914; `FEV+ISL2` 0.296 vs 0.931. Four of the five unseen combos are below 0.30; `MAP2K6+IKZF3` is the best unseen combo (0.723 vs 0.966).
- The model is also close to B1 on combos: it beats B1 on `pearson_delta` in only 3/17 combos (`DUSP9+KLF1`, `MAP2K6+SPI1`, `MAP2K6+IKZF3`).

**Does effect-size overstatement explain the loss? No.**

- CellDISECT does not overstate combinations; it understates them. The predicted/true delta norm is below 1 in 12/17 combos (7/12 seen, 5/5 unseen). Group means: seen combo 0.932 (B3 1.102), unseen combo 0.786 (B3 0.867).
- Size accuracy is similar for both methods: CellDISECT is closer to 1 in 7/17 combos and B3 in 10/17; the mean distance from 1 is 0.197 vs 0.214.
- In the worst combos the ratios are close: `LHX1+ELMSAN1` 0.888 vs 0.890; `FOXA1+FOXL2` 0.796 vs 0.852; `FEV+ISL2` 0.737 vs 0.750.
- Across the 17 combos, the size gap (model ratio minus B3 ratio) has no monotone relation with the `pearson_delta` gap (Spearman -0.049). The loss is in direction: `pearson_delta` ignores scale, and the top-20 DE direction is also lower in 16/17 combos.

**One size pattern remains, and it adds to the MSE gap**

- The model shrinks the largest combinations most: the predicted ratio falls as the true delta norm rises (Spearman -0.801; B3 is -0.466). Combos with ratio below 0.9 have mean true delta norm 8.1 vs 6.0 for ratio 0.9 or more.
- Examples: `CEBPE+SPI1` true norm 12.24, model ratio 0.581 (B3 1.103), `pearson_delta` 0.558 vs 0.964; `FOSB+CEBPB` 10.77, 0.709 (B3 0.884); `FOXA3+FOXL2` 9.07, 0.609 (B3 0.767); `CBL+UBASH3B` 8.41, 0.786 (B3 0.753).
- This shrinking can explain part of the MSE gap, but not the `pearson_delta` gap. These are associations from one split (17 combos); the tables show no causal mechanism.

## 8c. Uncertainty: bootstrap intervals and paired tests

Source: `scripts/stats_uncertainty.py` on the existing full-run tables only (no new training or inference). Outputs: `results/tables/runs/full/notebook03_stats_win_counts.csv`, `notebook03_stats_model_vs_baseline_gaps.csv` (all baselines), `notebook03_stats_model_vs_b3_gaps.csv`, `notebook03_stats_combo_correlations.csv`. Methods note: `docs/statistical_methods.md`. The resampling unit is the perturbation. Intervals are 95% percentile bootstrap intervals (10,000 resamples, seed 0). Tests are two-sided: exact sign test for win/loss counts, Wilcoxon signed-rank for paired metric differences, and a permutation test (10,000 permutations) for Spearman correlations. No multiple-comparison correction. The evaluated perturbations are a fixed set, not a random sample, so these intervals and p-values describe this set; treat them as descriptive.

Win counts (win rate = wins / compared, as in section 8; bootstrap 95% CI; Wilson 95% CI, used because the bootstrap interval is degenerate at 0% and 100%):

| Baseline | n | Metric | Wins/n | Win rate (bootstrap 95% CI) | Wilson 95% CI | Sign-test p | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| B0 control | 30 | `top20_de_cosine` | 28/30 | 93.3% (83.3-100.0) | 78.7-98.2% | 8.7e-07 | 1.3e-07 |
| B0 control | 30 | `mse` | 9/30 | 30.0% (13.3-46.7) | 16.7-47.9% | 0.043 | 0.055 |
| B1 mean delta | 30 | `pearson_delta` | 6/30 | 20.0% (6.7-33.3) | 9.5-37.3% | 0.0014 | 0.00038 |
| B1 mean delta | 30 | `top20_de_cosine` | 16/30 | 53.3% (36.7-70.0) | 36.1-69.8% | 0.86 | 0.92 |
| B1 mean delta | 30 | `mse` | 4/30 | 13.3% (3.3-26.7) | 5.3-29.7% | 6.0e-05 | 3.0e-05 |
| B2 random delta | 30 | `pearson_delta` | 13/30 | 43.3% (26.7-60.0) | 27.4-60.8% | 0.58 | 0.34 |
| B2 random delta | 30 | `top20_de_cosine` | 22/30 | 73.3% (56.7-86.7) | 55.6-85.8% | 0.016 | 0.0076 |
| B2 random delta | 30 | `mse` | 13/30 | 43.3% (26.7-60.0) | 27.4-60.8% | 0.58 | 0.78 |
| B3 additive | 17 | `pearson_delta` | 0/17 | 0.0% (0.0-0.0) | 0.0-18.4% | 1.5e-05 | 1.5e-05 |
| B3 additive | 17 | `top20_de_cosine` | 1/17 | 5.9% (0.0-17.6) | 1.0-27.0% | 0.00027 | 0.00029 |
| B3 additive | 17 | `mse` | 0/17 | 0.0% (0.0-0.0) | 0.0-18.4% | 1.5e-05 | 1.5e-05 |

There are no ties. B0 `pearson_delta` has no rows (all baseline values NaN).

Model vs B3 gaps on combos (paired difference model minus B3; negative `pearson_delta` and cosine gaps mean the model is worse, positive `mse` gap means the model is worse):

*(Note: in `notebook03_stats_model_vs_baseline_gaps.csv`, the 6 `seen`/`unseen` rows for `B3_additive` duplicate `seen_combo`/`unseen_combo` (71 rows → 65 unique tests). Perturbations share genes — 30 eval perts form 20 connected components; 17 combos form 12; collapsing combos to 12 components still decisively favors `B3`. See `docs/statistical_methods.md`.)*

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

| x | y | n | Spearman rho | Bootstrap 95% CI | Permutation p |
|---|---|---|---|---|---|
| `pearson_delta` gap (model - B3) | effect-size ratio gap (model - B3) | 17 | -0.049 | -0.667 to 0.443 | 0.85 |
| true delta norm | model delta-norm ratio | 17 | -0.801 | -0.943 to -0.445 | 0.0006 |
| true delta norm | B3 delta-norm ratio | 17 | -0.466 | -0.777 to 0.037 | 0.062 |

What the intervals add:

- The model-vs-B3 loss is clear overall and in seen combos. In unseen combos all 5 differences go the same way, but with n=5 the smallest possible two-sided Wilcoxon p is 0.0625.
- Win-rate intervals exclude 50% where the claim is clear: model above the no-change baseline on `top20_de_cosine` (93%, CI 83-100%), above random delta on `top20_de_cosine` (73%, CI 57-87%), and below B1 on `pearson_delta` (20%, CI 7-33%) and `mse` (13%, CI 3-27%). Against B1 on `top20_de_cosine` (53%, CI 37-70%) and against B2 on `pearson_delta` (43%) and `mse` (43%) the interval includes 50%.
- The 0/17 win rate vs B3 has a bootstrap interval of 0-0% (every resample has no win). The Wilson interval gives the non-degenerate bound: at most 18.4% at the 95% level on this set.
- The size gap and the `pearson_delta` gap are not related in a clear way (rho -0.05, CI -0.67 to 0.44, p=0.85). The stronger shrinking of larger combos by the model is supported (rho -0.80, CI -0.94 to -0.44, p=0.0006); the B3 trend is weaker and uncertain (rho -0.47, CI -0.78 to 0.04, p=0.062).

## 8d. Combo direction diagnosis (inference only, no new training)

Source: `scripts/diagnose_combo_direction.py` on the saved full-run checkpoint `checkpoints/full/notebook02_norman/model.pt` (Linux only). Outputs: `results/tables/runs/full/combo_direction_diagnosis.csv` (17 combos), `combo_direction_diagnosis_top_genes.csv` (25 genes), `combo_direction_diagnosis_summary.json` (commit `c02ff74`). Inference only: no training, no checkpoint change. The run re-predicts each combo and its two component singles, then compares directions. Consistency check: `max_abs_diff_pd_B3_vs_committed` = `0.0`; `control_profile_max_abs_diff` = `0.0`; `max_abs_diff_pd_model_vs_committed` = `0.0096` (`0.00960293`). The residual is **not** control-cell sampling; it comes from unseeded `dist.rsample()` in `eval()` mode (`scvi/nn/_base_components.py:290`; `predict_perturbation()` seeds Python `random` only, not PyTorch RNG). Per-combo diagnosis values can differ from the notebook 03 table by up to this residual; the per-combo ranges in section 8b use notebook 03 values.

Group means (17 combos: 12 seen, 5 unseen):

| Group | n | `pearson_delta` model | `pearson_delta` B3 | cosine model-true | cosine B3-true | top-20 cosine model | top-20 cosine B3 | top-20 overlap model | top-20 overlap B3 |
|---|---|---|---|---|---|---|---|---|---|
| seen combo | 12 | 0.500 | 0.921 | 0.446 | 0.922 | 0.848 | 0.963 | 5.1 | 13.1 |
| unseen combo | 5 | 0.314 | 0.933 | 0.252 | 0.934 | 0.790 | 0.983 | 3.8 | 14.0 |
| all combo | 17 | 0.445 | 0.925 | 0.389 | 0.926 | 0.831 | 0.968 | 4.7 | 13.4 |

Model vs its own additive combination of singles:

| Group | n | cosine model vs (model_a + model_b) | relative norm (model / sum) | cosine model vs mean training single | model beats own-additive on `pearson_delta` |
|---|---|---|---|---|---|
| seen combo | 12 | 0.930 | 0.445 | 0.139 | 12/12 |
| unseen combo | 5 | 0.957 | 0.437 | 0.104 | 5/5 |
| all combo | 17 | 0.938 | 0.442 | 0.129 | 17/17 |

Pairwise cosine between the 17 combo delta vectors: model 0.642, B3 0.592, true 0.584. The model's combo predictions are more similar to each other than the true combos are.

Gene-level direction errors (top-20 DE genes chosen by ground truth):

- Per combo, the model misses about 15 of the 20 true top-20 genes and puts about 15 false-positive genes in its top-20 (overlap about 5 of 20). Median wrong sign count among the true top-20: 0 (mean 0.75 seen, 1.2 unseen).
- Top genes by squared error across the 17 combos: `ENSG00000261758` (sse 17.50, false positive in all 17 combos, never a true top-20 gene), `ENSG00000101200` (14.96, false positive in 5), `ENSG00000197061` (14.22, true top-20 in 14 combos, wrong sign in 8 of them), `ENSG00000259687` (12.12, false positive in 16), `ENSG00000130656` (10.67, true top-20 in 8, false positive in 4, wrong sign in 1).
- The false-positive genes are mostly genes that are never in the true top-20 of any combo but are in the model top-20 in 10 or more combos (`ENSG00000261758`, `ENSG00000259687`, `ENSG00000101353`, `ENSG00000261519`, `ENSG00000232677`, `ENSG00000157150`, `ENSG00000108821`).
- The wrong-sign errors are concentrated in `ENSG00000197061` (8 wrong signs across 14 true top-20 appearances); 7 other genes have one wrong sign each.

What this adds:

1. The combo loss is a direction problem, not a size problem: the model's combo deltas are far from the true direction even though effect sizes are close (section 8b). The diagnosis confirms this at gene level: about 15 of 20 true top-20 genes are missed per combo.
2. The model does not simply average its own single-gene predictions in magnitude: direction is similar (cosine 0.94) but the magnitude is about 0.44 of the additive sum. Even so, the direct combo prediction beats the additive of its own singles on `pearson_delta` in all 17 combos.
3. The model is not close to the mean training single delta (cosine 0.13), so it does use gene-specific information; it just does not combine the two genes' effects in a way that matches the measured combo.
4. The model's combo predictions are more similar to each other than the true combos are (pairwise cosine 0.64 vs 0.58), which suggests a shared component or low diversity in the predicted combo directions.
5. The false-positive and wrong-sign gene lists are targets for the gene-level follow-up below.

**Gene-level follow-up (top 25 genes).** Source: `scripts/gene_followup.py` on `combo_direction_diagnosis_top_genes.csv` and the Norman control cells (analysis only, no training, no GPU; commit `a2fb7ff`). Output: `results/tables/runs/full/combo_diagnosis_gene_followup.csv`. For each of the 25 top genes by squared error, the table gives the mean expression in control cells, the fraction of control cells where the gene is expressed, the coefficient of variation (CV = sd/mean; a measure of noise), the expression rank among all 5,045 genes, and two simple flags: "high expression" (top 5% of control expression) and "housekeeping-like" (expressed in at least 95% of control cells and CV below 0.5).

- False-positive genes (12 of the 25): mean control expression 0.50, mean fraction of expressing control cells 0.26, mean CV 12.0, median expression rank 1,188 of 5,045. 1 of 12 is housekeeping-like (`ENSG00000187837`, HIST1H1C) and 3 of 12 are in the top 5% of control expression (HIST1H1C, `ENSG00000196565` HBG2 and `ENSG00000130656` HBZ). 9 of 12 are low-expression, sparse and noisy genes, for example `ENSG00000261758` (control expression 0.005, CV 16.6, rank 1,485) and `ENSG00000157150` (control expression 0.0005, CV 38.8, rank 2,514); the other 3 are high-expression genes.
- Wrong-sign genes (3 of the 25): mean control expression 2.12, mean fraction of expressing control cells 0.95, mean CV 0.43, median expression rank 69 of 5,045. The main one is the histone gene `ENSG00000197061` (HIST1H4C; 8 wrong signs, control expression 3.14, CV 0.41, rank 25, housekeeping-like). The other two (`ENSG00000130656`, HBZ; `ENSG00000166803`, KIAA0101) have one wrong sign each.
- So the false positives come mostly from low-expression, sparse and noisy genes, while the wrong-sign error comes from a few highly expressed, low-noise genes, mostly the histone gene HIST1H4C. These are descriptive numbers from one split (17 combos); no causal claim.

## 9. Limitations

See `docs/limitations.md`: small unseen groups (n=5), one split seed, 20 seen perturbations only, one cell line for the main analysis, variable cells per perturbation, oracle top-20 DE selection, magnitude-insensitive correlation metrics, additive embeddings for combinations, sparse-load adaptation, Windows memory/save limitation, Kang deviations (from-scratch training, top-20 by true delta instead of Wilcoxon, B0 only, one split and one comparison), preprint status.

## 10. Evidence ledger

- PASSED: environment build + verification; data download sizes + SHA256 (Norman, GenePT, Kang); 17/17 split checks; 18/18 tests on Windows and on Linux; notebook 02 smoke run end-to-end; notebook 03 smoke run; baseline code review fixes; metric cross-check vs official; B0 NaN `pearson_delta`; Linux pilot (10 epochs, 79.8 s, 7.98 s/epoch); Linux full run notebook 02 (570 epochs, 4,579.95 s, 8.03 s/epoch, GTX 1080 Ti; `saved: true`; `gpu_memory_fraction: 0.5`; `jax_platform: "cpu"`); notebook 03 full run (checkpoint load, effect-size table, 4 figures); notebook 03 anchor-fix rerun (commit `9c3f5d1`, PASSED on Linux); stats script rerun on the new tables (PASSED on Windows); notebook 01 Kang full run (file present, 390 epochs, 865.11 s, 2.22 s/epoch, `saved: true`, metrics, figure); combo direction diagnosis (commit `c02ff74`, PASSED on Linux; inference only, 17 combos, consistency check B3 diff 0.0, model diff 0.0096).
- UNVERIFIED: clean-environment run of the rewritten `scripts/setup_linux.sh`.
- FAILED: `model.save()` on the Windows laptop (MemoryError); old CUDA JAX install command (removed); `gdown --kang` on gdown 7.0.0 (`fuzzy` argument).
- BLOCKED: none.

## 11. Reproducibility

Commands, seeds, output map and the complete list of deviations from the official notebooks: `docs/reproducibility.md`. Windows smoke reproduction: `CELLDISECT_RUN_TAG=smoke CELLDISECT_MAX_EPOCHS=2 CELLDISECT_SAVE_MODEL=0` then run notebook 02 and notebook 03 with `CELLDISECT_RUN_TAG=smoke`. Full-run reproduction on Linux: `CELLDISECT_RUN_TAG=full CELLDISECT_MAX_EPOCHS=1000` for notebooks 02 and 03. Notebook 01 needs `data/kang_normalized_hvg.h5ad` in place; the `gdown --kang` download failed on gdown 7.0.0, so the file must be downloaded manually from the Google Drive link. Results of the full run are committed under `results/tables/runs/full/` and `results/figures/runs/full/` and the executed notebooks under `notebooks/`.

## 12. Recommended next steps (and CV recommendation)

1. Re-run the Linux full commands only if you change code or hardware: results are sensitive to the GPU and library build at the last decimal only, and GPU kernels are not bitwise deterministic.
2. Optional follow-ups: more random splits, more seen perturbations, B1/B3 baselines for Kang, a second cell line, or a longer training budget (the run stopped at 570 of 1000 epochs by early stopping, as in the tutorial).
3. **CV recommendation (CV not modified):** the user may add one line under "Projects": "Independent exploration of CellDISECT (bioRxiv 2025 preprint): reproducible Python/PyTorch environment, reproduced tutorial split, critical evaluation of perturbation prediction on seen, unseen single-gene and combinatorial perturbations against simple reference baselines" with the results summary numbers (for example, top-20 DE direction beats no-change in 28/30 perturbations, but the mean-delta and additive baselines are stronger on delta metrics), one or two figures, and the code link (only after the user approves publishing the repository). Do not claim reproduction of the paper's results; describe it as an independent tutorial-config re-run and baseline audit. Mention the fit with the MEGA Research Group (computational biology / machine learning for single-cell data).
