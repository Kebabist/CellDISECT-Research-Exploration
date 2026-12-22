# Limitations

Status: 2026-12-22, final. Based on the Linux full runs (tag `full`): notebook 02 (Norman, early stop at epoch 570), notebook 03 (independent analysis) and notebook 01 (Kang, early stop at epoch 390). Evidence labels: PASSED / FAILED / UNVERIFIED / BLOCKED.

## 1. Evidence and scope limits

1. **One hardware run each.** The full runs ran once on a GTX 1080 Ti. GPU kernels are not bitwise deterministic; numbers can differ slightly across GPUs, drivers and library builds. The tutorial-config results are our run, not a copy of the authors' numbers: seen `pearson_delta` 0.416 (author-reported 0.394), unseen 0.200 (author-reported 0.152).
2. **The run does not reproduce the paper.** It re-runs the official tutorial configuration on Norman and an adapted Kang tutorial, plus our own simple baselines. It does not test the paper's synthetic-data claims or its comparisons with Biolord and scDisInFact.
3. **Kang setup differences.** Notebook 01 was trained from scratch (not the Google Drive pretrained model), uses top-20 DE genes by |true delta| instead of Wilcoxon DEGs, does not pass `train_plan_experimental`, computes only the B0 no-change baseline, and uses one split and one comparison (CD14 Mono ctrl -> stimulated). The `gdown --kang` download path failed on gdown 7.0.0 (`fuzzy` argument); the file was obtained by a manual download and checked by size and SHA256.
4. **Checkpoint save passes on Linux, fails on Windows.** `model.save()` raised `MemoryError` on this laptop (scvi `save()` pickles `init_params_` with the full GenePT dict, 0.88 GB pickle). On Linux the pilot and full runs saved (`saved: true`, PASSED), and notebook 03 loaded `checkpoints/full/notebook02_norman/model.pt` for the effect-size check (PASSED). Notebook 02 and 01 themselves did not reload the model (`reloaded: false`).
5. **JAX GPU is not used.** JAX runs on CPU on both machines because CellDISECT does not run JAX compute. The full run recorded `jax_platform: "cpu"` and `gpu_memory_fraction: 0.5`; the run completed on the shared GPU without a crash. The rewritten `scripts/setup_linux.sh` was not run from a clean environment (UNVERIFIED).
6. **Paper is a preprint.** Author-reported claims are not peer reviewed and were not reproduced here.

## 2. Data and protocol limits

1. **Small unseen groups.** 5 unseen single and 5 unseen combo perturbations. A group mean over 5 points is unstable: one perturbation moves it a lot. We report all perturbations and do not run significance tests.
2. **One random split.** The tutorial uses one seed-42 holdout. Other random holdouts could choose easier or harder perturbations. We do not run extra splits (time budget); this is a limit of our conclusions.
3. **Seen evaluation subset.** Only 20 of the 222 training perturbations are evaluated as "seen" (tutorial choice: `np.random.seed(42)`). Seen performance for the other 202 is not measured.
4. **One cell line.** Norman K562 cells with CRISPR perturbations; the tutorial uses one covariate (`perturbation`) only. No cell-type covariate. Results do not show transfer to other cell types or datasets.
5. **Label handling.** `ctrl+GENE` and `GENE+ctrl` are merged into `GENE` (tutorial rule). Four perturbations without GenePT embeddings are removed. These steps can merge or drop real differences.
6. **Sample size per perturbation varies a lot** (n_true_cells in the metrics table, from 66 to 1,641 cells). Group means weight perturbations equally, not cells; metric noise is larger for small perturbations.
7. **Source sampling.** `x_ctrl` and `x_pred` come from 500 sampled control cells (Python `random.seed(0)` + `random.sample`, API default seed 0); `x_true` uses all true cells. Baselines repeat the same control-cell sampling, so model and baselines see the same source cells.
8. **Baseline definitions are ours.** B0-B3 are simple rules we chose before the full run (protocol section 7). B3 uses observed training single-gene deltas and assumes additivity; it applies to combos only and is a strong-ish reference, not a neural model. Different baseline definitions would give different gaps. B3 audit note: B3 uses only training single-gene deltas, so it has no leakage from evaluation or holdout perturbations; if a combo has a single gene without a measured training single delta, B3 uses the mean training single delta for that gene.
9. **B3 covers combos only.** No additive baseline exists for single-gene perturbations; single-gene perturbations are compared with B0, B1 and B2 only. All 17 combos are compared with B3.

## 3. Metric limits (visible in code, tests and the full run)

1. **`pearson_mean` is not a perturbation-effect metric.** Every method scores it high in the full run (0.97-0.99, including B0 at 0.973-0.994) because baseline gene expression dominates. It does not separate CellDISECT from a no-change baseline.
2. **`pearson_delta` is NaN for the no-change baseline (B0).** A constant zero delta has no correlation. Model vs B0 cannot be compared on `pearson_delta`; use MSE or `top20_de_cosine`, and compare model vs B1/B3 on `pearson_delta`.
3. **Pearson delta and cosine ignore effect size.** A test shows that scaling a delta down by 100x or up by 10x keeps `pearson_delta` and `top20_de_cosine` equal. MSE and the delta-norm ratio are the checks for size. In the full run CellDISECT predicts delta norms of 0.79-1.29 times the true norm and B1 shrinks combination effects to 0.52-0.55.
4. **Top-20 DE genes are chosen with ground truth** (ranked by |true delta|). This oracle selection flatters every method, including baselines, and does not measure genome-wide ranking quality.
5. **`log1p` is applied inside `perturbation_metrics`** to all inputs. Our baselines are built in log1p space and passed through `expm1` so they go through the same transform. If the model outputs had already been transformed, the metric would differ; the tutorial passes raw outputs.
6. **Metric keys use `top{top_n_de}_de_*`** (for example `top20_de_pearson`). Tests check that `top_n_de=20` gives exactly the tutorial keys.

## 4. Model and result limits (seen in the full-run numbers; official code not modified)

1. **CellDISECT does not beat the simple mean-delta baseline B1 overall.** It wins against B1 on `pearson_delta` in 6/30 perturbations (20%), on `mse` in 4/30 (13%) and on `top20_de_cosine` in 16/30 (53%). B1 has higher `pearson_delta` and lower `mse` in all four groups.
2. **The additive single-gene baseline B3 is strong on combinations.** CellDISECT wins against B3 on 0/17 combos on `pearson_delta`, 0/17 on `mse` and 1/17 on `top20_de_cosine`; B3 scores `top20_de_cosine` 0.962 (seen combos) and 0.982 (unseen combos) against 0.849 and 0.789 for CellDISECT.
3. **Unseen single-gene perturbations are the weakest group.** `pearson_delta` 0.084, `top20_de_cosine` 0.444, and 0/5 wins against B1. Seen single-gene perturbations also score low (`pearson_delta` 0.292, 3/8 wins against B1). Worst perturbations: STIL (-0.223), ARRDC3 (-0.176), BCORL1 (-0.101), FOXO4 (-0.086).
4. **Effect direction can be negative.** Five of 30 perturbations have a negative `pearson_delta` (STIL, ARRDC3, BCORL1, FOXO4, FOXF1); for STIL the predicted top-20 DE direction is opposite to the true one (`top20_de_cosine` -0.725).
5. **Single-gene effect sizes are inflated** (delta norm ratio 1.27-1.29) while direction accuracy is low, so the model over-predicts the size of changes it places in the wrong direction.
6. **CellDISECT's clear strengths in this run:** beating B0 on `top20_de_cosine` (28/30, 93%) and `mse` (9/30), beating B2 on `top20_de_cosine` (23/30, 77%) and `pearson_delta` (14/30, 47%), and the best `top20_de_cosine` of the non-additive methods on seen combos (0.849). Results are descriptive; with n=5 to 20 per group we do not test significance.
7. **Additive embedding for combos.** Unseen combos get the sum of the atomic embeddings. Two different combos with similar summed embeddings get similar predictions.
8. **Unseen perturbations depend fully on GenePT text embeddings.** A gene with a poor or unusual embedding gets a poor prediction; GenePT knowledge is not tested here.
9. **`predict_perturbations` loops** over `predict_perturbation` (despite the tutorial note about shared encoding). Each call rebuilds the embedding mapping. This is slower than expected but not changed.
10. **`model.save()` writes about 0.9 GB per checkpoint** because the full predefined embedding dict is stored in `init_params_`. Checkpoints are excluded from git.
11. **Environment pins are narrow:** `typing_extensions < 4.6` (celldisect) forces `ipython==8.12.3`; `scvi-tools 0.20.3` forces `setuptools < 81` (`pkg_resources`); `python < 3.11`; `numpy < 1.27`. Newer packages can break imports. `gdown 7.0.0` does not accept the `fuzzy` argument used by the original Kang download code.
12. **Windows differences:** no GPU JAX on Windows; 4 GB VRAM; low free RAM. Full training is not done on this laptop by design.
13. **Memory adaptation:** `counts` is loaded as sparse CSR in chunks instead of the dense tutorial copy. Values and split match the tutorial exactly; a difference can only arise if some later library operation treats sparse and dense inputs differently.
14. **Kang tutorial deviations:** top-20 DE genes by |true delta| instead of Wilcoxon DEGs; training from scratch instead of a downloaded pretrained model; `train_plan_experimental` not passed (not accepted by `train()`).
