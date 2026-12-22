# CellDISECT Independent Exploration — One-Page Summary

## What this is

An independent re-run and baseline audit of CellDISECT, a machine learning model for single-cell perturbation prediction. The paper is a bioRxiv preprint (2025.06.03.657578, not peer reviewed). This work is a tutorial-config re-run, **not** a reproduction of the paper. All numbers below come from our own runs (evidence label PASSED).

## Question

How does CellDISECT predict cell responses to perturbations it has seen, to new single-gene perturbations, and to new combinations of two genes? How do these predictions compare with simple baselines?

## What I did

- Built a reproducible Python 3.10 environment (`celldisect 0.1.7`, PyTorch 2.1.2) on Windows and ran training on a Linux GPU machine (NVIDIA GeForce GTX 1080 Ti, 11.7 GB).
- Downloaded Norman and GenePT data and the Kang PBMC data, and checked sizes and SHA256.
- Verified the prepared Norman split against all 17 tutorial checks: 90,231 cells, 233 perturbations, 20 seen perturbations and 10 unseen (5 single, 5 combo).
- Trained the tutorial model on the full data (early stop at epoch 570 of 1000, 1 h 16 min 20 s) and a second model on Kang (early stop at epoch 390, 14 min 25 s).
- Wrote an independent analysis notebook with four simple baselines: no change (B0), mean change (B1), random change (B2), and the sum of single-gene changes for combos (B3). All baselines use the same 500 control cells as the model.
- Ran a follow-up diagnosis of combo predictions (inference only, no new training) and added 95% bootstrap intervals, sign tests and Wilcoxon tests.

## Key results

- The model beats the no-change baseline on the direction of the top-20 changed genes in 28/30 perturbations (93%, 95% CI 83-100%) and beats the random-change baseline on that metric in 22/30 (73%, 95% CI 57-87%).
- Performance drops from seen to unseen perturbations: correlation of predicted and true change (`pearson_delta`) 0.416 vs 0.200; top-20 gene direction 0.727 vs 0.616. Unseen single-gene perturbations are the weakest group (0.084 and 0.444).
- The model does **not** beat the simple mean-change baseline overall: it wins on `pearson_delta` in 6/30 (20%), on error (`mse`) in 4/30 (13%), and on top-20 direction in 16/30 (53%).
- On combinations, the additive baseline B3 is stronger: the model wins in 0/17 on `pearson_delta`, 0/17 on `mse` and 1/17 (6%) on top-20 direction.
- The combo diagnosis shows the loss is in direction, not size: cosine to the true combo direction is 0.39 for the model vs 0.93 for B3. The model finds about 5 of the 20 true top-20 genes, and its predictions are more similar to each other (pairwise cosine 0.64) than the true combos are (0.58).
- The gene-level check shows the false-positive genes (12 of the top 25) are mostly low-expression, sparse and noisy (mean control expression 0.50, mean CV 12.0, median rank 1,188 of 5,045). The wrong-sign errors (3 of 25) are concentrated in a few highly expressed, low-noise genes, mostly the histone gene HIST1H4C (`ENSG00000197061`; wrong sign in 8 of the 14 combos where it is a true top-20 gene). The model misses about 15 of the 20 true top-20 genes per combo.
- `pearson_mean` is 0.97-0.99 for every method, including no change. It cannot tell a model from a baseline. The gaps appear only on change-based metrics.
- Kang: all-gene Pearson 0.9286 and delta Pearson 0.8268; top-20 genes 0.7904 and 0.8934; the no-change baseline gives Pearson 0.7539 (all genes) and -0.2106 (top-20 genes).

![CellDISECT vs simple baselines](../results/figures/runs/full/notebook03_model_vs_baselines.png)

*Figure 1: Mean change correlation, top-20 gene direction and error per group; the additive baseline B3 (purple) beats CellDISECT (blue) in both combo groups.*

## What I found about the software

- `model.save()` fails with MemoryError on a laptop with 16 GB RAM because it saves the full GenePT dictionary (0.88 GB pickle). It works on the Linux machine.
- `gdown --kang` fails on gdown 7.0.0. The Kang file was downloaded by hand and checked by SHA256.
- The `celldisect 0.1.7` pin on `typing_extensions` conflicts with newer IPython. A documented workaround passes.

## Limits

- Small unseen groups (n=5), one split random seed, 20 seen perturbations, one cell line for the main analysis, and few cells for some perturbations.
- Top-20 genes are chosen with the true data (oracle), and the correlation metrics ignore scale.
- The preprint is not peer reviewed. The work is one independent audit, not a multi-lab test.

## Short CV bullet list

- Independent re-run and baseline audit of CellDISECT (bioRxiv 2025 preprint), a deep learning model for single-cell perturbation prediction; built a reproducible Python/PyTorch environment and ran training on a Linux GPU.
- Checked data integrity (SHA256, all 17 tutorial split checks) and trained two models with early stopping (570 epochs, 1 h 16 min; 390 epochs, 14 min 25 s).
- Compared the model with four simple baselines on seen, unseen single-gene and unseen combo perturbations: the model beats no change in 28/30 perturbations (93%) but loses to the additive single-gene baseline on combos (0/17 wins on change correlation).
- Diagnosed the combo failure at gene level and added bootstrap intervals and paired tests: the loss is in direction (cosine 0.39 vs 0.93), not in effect size.
- Documented limits, deviations and software bugs (save MemoryError, `gdown` failure) so others can repeat the work.
