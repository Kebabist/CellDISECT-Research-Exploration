# Model Explanation — CellDISECT

Sources: preprint Methods (bioRxiv 10.1101/2025.06.03.657578v1), repository `Lotfollahi-lab/CellDISECT` branch `main` (v0.1.7), files `celldisect/_model.py`, `_module.py`, `trainingplan.py`, `utils.py`. Line references are to that branch.

## 1. Overall design

CellDISECT is a conditional generative model with a mixture-of-experts VAE design.

Inputs per cell:
- `x`: gene expression counts (G genes).
- `s = (s_1, ..., s_C)`: categorical covariates (for example, cell type and condition; in the perturbation tutorial just one: `perturbation`).

Latents:
- `z_0`: shared latent for variation not explained by the named covariates (unobserved factors). Dimension 32 in tutorials.
- `z_1 ... z_C`: one latent per covariate. Dimension 32 each.

Encoders and priors:
- `n + 1` encoders `phi_0 ... phi_n` map `(x, s)` to posterior latents `z_0 ... z_n`.
- `n` prior encoders `psi_i` map only `s_i` to the prior of `z_i`.
- The decoder `theta_k` maps latents back to gene expression with a Zero-Inflated Negative Binomial (ZINB) or Negative Binomial (NB) likelihood.

The model can "nullify" chosen covariates at inference. That gives the views used in the paper and tutorials:
- `Z_0` = shared latent (all covariates set to a null value; shared kept).
- `Z_i` = latent specific to covariate i (other covariates and shared nullified).
- `Z_not_i` = latent with everything except covariate i.
This is implemented in `get_latent_representation(nullify_cat_covs_indices=..., nullify_shared=...)`.

## 2. Loss and training (as in the preprint and `trainingplan.py`)

The training objective combines:
- reconstruction loss (`recon_weight`, tutorial 20),
- counterfactual loss (`cf_weight`, tutorial 0.8): synthetic counterfactuals are created from permuted covariates and decoded, and their loss is added,
- KL terms (`beta`, tutorial 0.003, with 10 epochs of KL warmup),
- a covariate classifier loss on latents (`clf_weight`, 0.05) and an adversarial classifier loss (`adv_clf_weight`, 0.014, applied every `adv_period` = 5 epochs) to push covariate information out of the wrong latents.

Tutorial training settings (same for both tutorials): Adam, lr 0.003, weight decay 5e-5, ReduceLROnPlateau on validation loss (patience 5, factor 0.5), 2 layers, 128 hidden units, dropout 0.1, batch size 256, up to 1000 epochs, early stopping patience 6, save best. `n_cf = 1`, `ensemble_method_cf = True`, `kappa_optimizer2 = False`.

Note: the training plan imports JAX (`optax`) for some optimization steps. The perturbation tutorial logs a JAX warning that no CUDA jaxlib is found (in the authors' Colab run, and on Windows JAX is CPU-only).

## 3. Perturbation prediction extension (the part we test)

Added in `_model.py` and `_module.py`:

- A perturbation is a categorical covariate whose categories have **predefined external embeddings** (`perturbation_embedding_key`, for example `adata.uns['pert_embeddings']` = dict gene -> vector).
- `setup_anndata(..., perturbation_key='perturbation', perturbation_embedding_key='pert_embeddings', perturbation_combination_delimiter='+')` registers them.
- A combinatorial label `GENEA+GENEB` gets the **sum** of the atomic embeddings (`PerturbationEmbedding`, utils `compute_perturbation_embeddings`-like logic in `utils.py`).
- The control category is given a zero embedding by the tutorial (`gene_embeddings['ctrl'] = np.zeros_like(...)`).
- Unseen perturbations can be predicted because the embedding is not learned: `predict_perturbation(..., new_embeddings={gene: vec})` adds categories at inference time.
- `predict_perturbation(adata, perturbation, source_perturbation, cats, perturbation_key, new_embeddings=None, n_samples_from_source=500, ...)` returns `(x_ctrl, x_true, x_pred)`:
  - `x_ctrl`: source cells (control) expression,
  - `x_true`: real cells with the target perturbation (or None if absent),
  - `x_pred`: model counterfactual for the source cells changed to the target perturbation.
- `predict_perturbations(...)` (plural) does the same for a list and shares source-cell encoding.

## 4. Metrics (`celldisect/utils.py`, `perturbation_metrics`)

Input: `pred`, `true`, `ctrl` arrays (cells x genes or 1-D means). Steps:
1. Apply `log1p` to each array.
2. Average over cells if 2-D.
3. `delta_pred = pred_mean - ctrl_mean`, `delta_true = true_mean - ctrl_mean`.
4. Return:
   - `pearson_mean`: Pearson r between predicted and true mean expression (all genes).
   - `pearson_delta`: Pearson r between predicted and true delta.
   - `mse`: mean squared error of mean expression.
   - `top20_de_pearson`: Pearson r on the top-20 DE genes, ranked by `|delta_true|`.
   - `top20_de_cosine`: cosine similarity between predicted and true delta on those same 20 genes.

Points that matter for interpretation:
- `log1p` is applied to the model outputs and the data inside the metric. If the inputs are already log-scaled, this is a second transform. The tutorial passes raw `x_pred/x_true/x_ctrl` from `predict_perturbation`, so the metric does the transform.
- The top-20 DE genes are chosen from the **ground truth** delta. This is an oracle selection: the metric asks how well the model scores on genes that are truly changing.
- `pearson_mean` is dominated by the baseline expression profile of the cell type. A "no change" prediction can score high on it. `pearson_delta`, `top20_de_cosine` and `mse` are the metrics that test the predicted effect.
- The metric does not test the size of the effect well: cosine ignores magnitude, and Pearson r ignores scale and offset. A model that predicts a tiny but correctly ranked delta can score well on `pearson_delta` and `top20_de_cosine`.

## 5. What the model can and cannot do (limits visible in code and design)

1. **Combination = sum of embeddings.** The model never sees a combination label during training unless that exact combo is in the training data. Unseen combos rely on the additive embedding rule and on the decoder's response to summed vectors.
2. **No perturbation-specific parameters for unseen genes.** All information about an unseen gene comes from its external embedding (GenePT text embedding here). Two genes with similar embeddings get similar predictions.
3. **Perturbation effect strength is not modelled explicitly** (no dose or fitness term). The tutorial Norman data are filtered to perturbations with embeddings.
4. **Class imbalance.** 233 perturbation classes, many with few cells. `weighted_classifier=False` in the perturbation tutorial.
5. **Only one covariate** in the perturbation tutorial (`perturbation`). There is no cell-type covariate. Evaluation uses the same cell line (K562).
6. **Sampling variance.** `x_ctrl` and `x_pred` come from 500 sampled source cells (`n_samples_from_source=500`), while `x_true` uses all true cells of that perturbation. A fixed seed is not passed in the tutorial call.
