# CellDISECT Independent Exploration — One-Page Summary

## What this is

An independent re-run and baseline audit of CellDISECT, a machine learning model that predicts how single cells respond to a perturbation (a gene change). The paper is a bioRxiv preprint (2025.06.03.657578, not peer reviewed). This work follows the official tutorial setup. It is **not** a reproduction of the paper. All numbers below come from our own runs (labeled PASSED in the reports).

## Question

How does CellDISECT predict cell responses to perturbations it has seen, to new single-gene perturbations, and to new combinations of two genes? How do these predictions compare with simple baselines?

## What I did

- Built a reproducible Python 3.10 environment (`celldisect 0.1.7`, PyTorch 2.1.2) on Windows and ran training on a Linux GPU machine (NVIDIA GeForce GTX 1080 Ti, 11.7 GB).
- Downloaded the Norman, GenePT and Kang PBMC data and checked the file sizes and SHA256 hashes.
- Checked the prepared Norman split against all 17 tutorial checks: 90,231 cells, 233 perturbations, 20 seen perturbations and 10 unseen ones (5 single, 5 combos).
- Trained the tutorial model on the full data (early stop at epoch 570 of 1000, 1 h 16 min 20 s) and a second model on Kang (early stop at epoch 390, 14 min 25 s).
- Wrote an independent analysis notebook with four simple baselines: no change (B0), mean change (B1), random change (B2), and the sum of the two single-gene changes for combos (B3). All baselines use the same 500 control cells as the model.
- Ran a diagnosis of combo predictions (prediction only, no new training) and added 95% uncertainty ranges (bootstrap intervals) and paired statistical tests (sign test, Wilcoxon test).

## Key results

- The model beats the no-change baseline on the direction of the top-20 changed genes in 28/30 perturbations (93%, 95% range 83-100%) and beats the random-change baseline on that metric in 22/30 (73%, 95% range 57-87%).
- The model does worse on unseen perturbations than on seen ones: change correlation (`pearson_delta`, how well the predicted change follows the true change) is 0.416 vs 0.200; top-20 gene direction is 0.727 vs 0.616. Unseen single-gene perturbations are the weakest group (0.084 and 0.444).
- The model does **not** beat the simple mean-change baseline overall. It wins on `pearson_delta` in 6/30 perturbations (20%), on error (`mse`, lower is better) in 4/30 (13%), and on top-20 direction in 16/30 (53%).
- On combos (pairs of genes), the additive baseline B3 is stronger. The model wins in 0/17 combos on `pearson_delta`, 0/17 on `mse` and 1/17 (6%) on top-20 direction.
- The combo diagnosis shows the loss is in direction, not in size. Cosine (direction similarity, 1 = same direction) to the true combo change is 0.39 for the model vs 0.93 for B3. The model finds about 5 of the 20 true top-20 genes, and its combo predictions are more similar to each other (pairwise cosine 0.64) than the true combos are (0.58).
- The gene-level check shows that the false-positive genes (12 of the top 25) are mostly low-expression, sparse and noisy genes (mean control expression 0.50, mean noise CV 12.0, median expression rank 1,188 of 5,045). The wrong-sign errors (3 of the 25) sit in a few highly expressed, low-noise genes, mostly the histone gene HIST1H4C (`ENSG00000197061`, wrong sign in 8 of the 14 combos where it is a true top-20 gene). The model misses about 15 of the 20 true top-20 genes in each combo.
- `pearson_mean` is 0.97-0.99 for every method, including no change. It cannot tell a model from a baseline. The gaps appear only on change-based metrics.
- Kang: all-gene Pearson 0.9286 and delta Pearson 0.8268; top-20 genes 0.7904 and 0.8934; the no-change baseline gives Pearson 0.7539 (all genes) and -0.2106 (top-20 genes).

![CellDISECT vs simple baselines](../results/figures/runs/full/notebook03_model_vs_baselines.png)

*Figure 1: Mean change correlation, top-20 gene direction and error per group; the additive baseline B3 (purple) beats CellDISECT (blue) in both combo groups.*

![Combo direction similarity: CellDISECT vs additive baseline](fig_combo_direction.png)

*Figure 2: How close each method's combo prediction is to the true combo change (cosine, 1 = same direction); the additive baseline B3 is far ahead of CellDISECT in seen and unseen combos.*

## What I found about the software

- `model.save()` fails with MemoryError on a laptop with 15.6 GB RAM because it saves the full GenePT dictionary (0.88 GB pickle file). It works on the Linux machine.
- `gdown --kang` fails on gdown 7.0.0. I downloaded the Kang file by hand and checked it with SHA256.
- The `celldisect 0.1.7` package needs an old `typing_extensions`, which conflicts with newer IPython. A documented workaround passes.

## Limits

- Small unseen groups (n=5), one random split, only 20 seen perturbations, one cell line for the main analysis, and few cells for some perturbations.
- The top-20 genes are chosen from the true data, which flatters every method. The correlation metrics ignore effect size.
- The preprint is not peer reviewed. This work is one independent audit, not a test by several labs.

## Short CV bullet list

- Independent re-run and baseline audit of CellDISECT (bioRxiv 2025 preprint), a deep learning model for single-cell perturbation prediction; built a reproducible Python/PyTorch environment and ran training on a Linux GPU.
- Checked data integrity (SHA256, all 17 tutorial split checks) and trained two models with early stopping (570 epochs, 1 h 16 min; 390 epochs, 14 min 25 s).
- Compared the model with four simple baselines on seen, unseen single-gene and unseen combo perturbations: the model beats no change in 28/30 perturbations (93%) but loses to the additive single-gene baseline on combos (0/17 wins on change correlation).
- Diagnosed the combo failure at gene level and added uncertainty ranges and paired tests: the loss is in direction (cosine 0.39 vs 0.93), not in effect size.
- Documented limits, deviations and software bugs (save MemoryError, `gdown` failure) so others can repeat the work.

## Shorter CV version (two bullets)

- Independent re-run and baseline audit of CellDISECT (bioRxiv 2025 preprint), a deep learning model for single-cell perturbation prediction: built a reproducible Python/PyTorch environment, checked the data (SHA256, 17/17 tutorial checks) and trained two models on a Linux GPU.
- Compared the model with four simple baselines on seen, unseen single-gene and unseen combo perturbations: it beats no change on the top-20 gene direction in 28/30 perturbations (93%), but loses to the additive single-gene baseline on combos (0/17 wins on change correlation, 0.39 vs 0.93 direction cosine).

## Cover letter (one paragraph)

In my independent exploration of CellDISECT (bioRxiv 2025 preprint, not peer reviewed), I built a reproducible Python/PyTorch environment, re-ran the official perturbation tutorial on the Norman data and the adapted Kang tutorial, and audited the model against four simple baselines; the model beat the no-change baseline on the top-20 gene direction in 28/30 perturbations (93%), but a simple additive single-gene baseline was stronger on combinations of two genes (0/17 wins on change correlation, direction cosine 0.39 vs 0.93), and I traced this gap to wrong combo directions at gene level and documented every limit and deviation.
