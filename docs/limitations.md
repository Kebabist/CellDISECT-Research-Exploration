# Limitations

Status: 2026-12-21, after Phase 0-3, the Windows smoke test, and the Linux pilot (modified pilot, 10 epochs). Model-quality limitations will be added after the Linux full run. Evidence labels: PASSED / FAILED / UNVERIFIED / BLOCKED.

## 1. Evidence and scope limits (current stage)

1. **No tutorial-config run yet.** Only a 2-epoch smoke test (Windows, RTX 3050 Ti) and a 10-epoch modified pilot (Linux, GTX 1080 Ti, 79.8 s, 7.98 s/epoch) ran. Their metrics are pipeline checks, not results. Every quality claim about CellDISECT on Norman is **UNVERIFIED** until the `full` run on the Linux machine. The full run awaits user authorization (projected upper bound 2 h 13 min). (UNVERIFIED)
2. **Checkpoint save passes on Linux, load is untested.** `model.save()` raised `MemoryError` on this laptop (scvi `save()` pickles `init_params_` with the full GenePT dict, 0.88 GB pickle). On the Linux pilot the checkpoint was saved (`saved: true`, PASSED). The pilot did not reload the model (`reloaded: false`), and the notebook 03 effect-size check on the saved checkpoint is UNVERIFIED (`notebook03_effect_size.csv` not confirmed). Notebook 03 skipped the effect-size check in the Windows smoke run. (UNVERIFIED)
3. **Kang notebook not run.** The Kang h5ad (Google Drive) was not downloaded. Its availability is UNVERIFIED. (UNVERIFIED)
4. **JAX GPU is not used.** JAX ran on CPU on Windows (no GPU JAX on Windows). The notebooks now default to `JAX_PLATFORMS=cpu` on both machines because CellDISECT does not run JAX compute. The old CUDA JAX install command in `scripts/setup_linux.sh` was broken and is removed. (PASSED for CPU JAX; the Linux fix is UNVERIFIED until run on Linux.)
5. **One hardware run each.** GPU kernels are not bitwise deterministic; numbers can differ slightly across GPUs, drivers and library builds. The Linux pilot (10 epochs) ran on the old clone before the resource caps and the CPU JAX default, so it used no cap settings; a short capped rerun is UNVERIFIED.
6. **Paper is a preprint.** Author-reported claims (for example, gains against Biolord and scDisInFact) are not peer reviewed and were not reproduced here.

## 2. Data and protocol limits

1. **Small unseen groups.** 5 unseen single and 5 unseen combo perturbations. A group mean over 5 points is unstable: one perturbation moves it a lot. We report all perturbations and do not run significance tests.
2. **One random split.** The tutorial uses one seed-42 holdout. Other random holdouts could choose easier or harder perturbations. We do not run extra splits (time budget); this is a limit of our conclusions.
3. **Seen evaluation subset.** Only 20 of the 222 training perturbations are evaluated as "seen" (tutorial choice: `np.random.seed(42)`). Seen performance for the other 202 is not measured.
4. **One cell line.** Norman K562 cells with CRISPR perturbations; the tutorial uses one covariate (`perturbation`) only. No cell-type covariate. Results do not show transfer to other cell types or datasets.
5. **Label handling.** `ctrl+GENE` and `GENE+ctrl` are merged into `GENE` (tutorial rule). Four perturbations without GenePT embeddings are removed. These steps can merge or drop real differences.
6. **Sample size per perturbation varies a lot** (n_true_cells in the metrics table). Group means weight perturbations equally, not cells; metric noise is larger for small perturbations.
7. **Source sampling.** `x_ctrl` and `x_pred` come from 500 sampled control cells (Python `random.seed(0)` + `random.sample`, API default seed 0); `x_true` uses all true cells. Baselines repeat the same control-cell sampling, so model and baselines see the same source cells.
8. **Baseline definitions are ours.** B0-B3 are simple rules we chose before the full run (protocol section 7). B3 uses observed training single-gene deltas and assumes additivity; it applies to combos only and is a strong-ish reference, not a neural model. Different baseline definitions would give different gaps.

## 3. Metric limits (visible in code and tests)

1. **`pearson_mean` is not a perturbation-effect metric.** The no-change baseline B0 scores it high in the smoke tables (about 0.97-0.99) because baseline gene expression dominates. It tests reconstruction of the expression profile, not the predicted change.
2. **`pearson_delta` is NaN for the no-change baseline (B0).** A constant zero delta has no correlation. Model vs B0 cannot be compared on `pearson_delta`; use MSE or `top20_de_cosine`, and compare model vs B1/B3 on `pearson_delta`.
3. **Pearson delta and cosine ignore effect size.** A test shows that scaling a delta down by 100x or up by 10x keeps `pearson_delta` and `top20_de_cosine` equal. MSE and the delta-norm ratio are the checks for size.
4. **Top-20 DE genes are chosen with ground truth** (ranked by |true delta|). This oracle selection flatters every method, including baselines, and does not measure genome-wide ranking quality.
5. **`log1p` is applied inside `perturbation_metrics`** to all inputs. Our baselines are built in log1p space and passed through `expm1` so they go through the same transform. If the model outputs had already been transformed, the metric would differ; the tutorial passes raw outputs.
6. **Metric keys use `top{top_n_de}_de_*`** (for example `top20_de_pearson`). Tests check that `top_n_de=20` gives exactly the tutorial keys.

## 4. Model and library limits (seen in code; official code not modified)

1. **Additive embedding for combos.** Unseen combos get the sum of the atomic embeddings. Two different combos with similar summed embeddings get similar predictions.
2. **Unseen perturbations depend fully on GenePT text embeddings.** A gene with a poor or unusual embedding gets a poor prediction; GenePT knowledge is not tested here.
3. **`predict_perturbations` loops** over `predict_perturbation` (despite the tutorial note about shared encoding). Each call rebuilds the embedding mapping. This is slower than expected but not changed.
4. **`model.save()` writes about 0.9 GB per checkpoint** because the full predefined embedding dict is stored in `init_params_`. Checkpoints are excluded from git.
5. **Environment pins are narrow:** `typing_extensions < 4.6` (celldisect) forces `ipython==8.12.3`; `scvi-tools 0.20.3` forces `setuptools < 81` (`pkg_resources`); `python < 3.11`; `numpy < 1.27`. Newer packages can break imports.
6. **Windows differences:** no GPU JAX on Windows; 4 GB VRAM; low free RAM. Full training is not done on this laptop by design.
7. **Memory adaptation:** `counts` is loaded as sparse CSR in chunks instead of the dense tutorial copy. Values and split match the tutorial exactly; a difference can only arise if some later library operation treats sparse and dense inputs differently.
8. **Kang tutorial deviations:** top-20 DE genes by |true delta| instead of Wilcoxon DEGs; training from scratch instead of a downloaded pretrained model; `train_plan_experimental` not passed (not accepted by `train()`).
