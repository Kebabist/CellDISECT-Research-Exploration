# Experiment Protocol — CellDISECT Baseline Audit

Version: 1.0 (2026-12-19). Written before the first training run.
Rules: simple English; evidence labels (PASSED / FAILED / UNVERIFIED / BLOCKED); no claim without a run output.

## 1. Split of work between machines

- Windows laptop: code, environment, data inspection, unit tests, CPU or small GPU smoke tests.
- Linux GPU machine: all training that is reported as a model result (pilot and full runs).
- Both use the same pinned environment: Python 3.10, PyTorch 2.1.2 + CUDA 12.1, `celldisect==0.1.7` (see `environment.yml`, `requirements-lock.txt`).

## 2. Data

| Item | Source | Expected size | Integrity check |
|---|---|---|---|
| Norman perturbation data | Dataverse file 6154020 -> `norman.zip` -> `norman/perturb_processed.h5ad` | 168,758,985 bytes (zip) | SHA256 recorded in `data/CHECKSUMS.md`; AnnData shape and perturbation labels checked by `src/data_inspection.py` |
| GenePT embeddings | Zenodo record 10833191 -> `GenePT_emebdding_v2.zip` -> `GenePT_gene_embedding_ada_text.pickle` | 574,395,233 bytes (zip) | SHA256 recorded; embedding dimension and gene coverage checked |
| Kang PBMC data (notebook 01) | Google Drive file id 1z8gGKQ6oDoi2blCU2IVihKA38h5fORRp | 544,912,376 bytes (observed 2026-12-21; added to the protocol after download) | shape, layers, `split_CD14 Mono` counts checked; SHA256 in `data/CHECKSUMS.md` |

Data are stored in `data/` on D: (Windows) or in the project `data/` on Linux. Never committed.

## 3. Seeded data processing (from official tutorial, unchanged)

1. Rename `condition` to `perturbation`; set `adata.X = adata.layers['counts']`.
2. Remove cells with fewer than 1 count.
3. Normalise labels: strip `ctrl` from `ctrl+GENE` / `GENE+ctrl`; keep `ctrl`.
4. Keep only perturbations whose atomic genes all have GenePT embeddings.
5. Split with `np.random.seed(42)`: 5 held-out single, 5 held-out combo (from shuffled unique lists).
6. `gene_embeddings['ctrl'] = zeros`; store in `adata_train.uns['pert_embeddings']` and `adata_eval.uns['pert_embeddings']`.
7. Training set = ctrl + all non-held-out perturbations. Evaluation set = all cells (seen and unseen).

Expected check points (authors' tutorial output, to be compared with our run; a mismatch is a finding, not an error to hide): 91,205 x 5,045 loaded; 237 perturbations after label normalisation (105 single + 131 combo + ctrl); 4 perturbations removed for missing embeddings; 90,231 cells, 103 single + 129 combo + ctrl = 233; train 86,623 cells, 222 perturbations (98 single + 124 combo) + ctrl; held-out lists as written in `docs/research_background.md`.

## 4. Model configuration (official tutorial, unchanged)

- Architecture: `n_layers=2, n_hidden=128, n_latent_shared=32, n_latent_attribute=32, dropout_rate=0.1, weighted_classifier=False`.
- Training: `max_epochs=1000, batch_size=256, recon_weight=20, cf_weight=0.8, beta=0.003, clf_weight=0.05, adv_clf_weight=0.014, adv_period=5, n_cf=1, early_stopping_patience=6, early_stopping=True, save_best=True, kappa_optimizer2=False, n_epochs_pretrain_ae=0`.
- Plan: `lr=0.003, weight_decay=0.00005, ensemble_method_cf=True, lr_patience=5, lr_factor=0.5, lr_scheduler_metric='loss_validation', n_epochs_kl_warmup=10`.
- Seeds: `scvi.settings.seed = 42`; split seed 42; eval seen-subset seed 42. `torch.set_float32_matmul_precision('medium')`.

## 5. Training runs

| Run | Machine | Epochs | Purpose | Label |
|---|---|---|---|---|
| Smoke | Windows (CPU or GPU if it fits) | 2 | imports, data pipeline, save/load, one prediction | "smoke test only" (tag `smoke`) |
| Pilot | Linux GPU | 10 (same config otherwise) | measure seconds per epoch, memory, loss curve; check metric pipeline | "modified pilot" (tag `pilot`) |
| Full | Linux GPU | up to 1000 with early stopping | reported model | "tutorial-config run" (tag `full`) |

Budget rule: if the pilot shows that an early-stopped full run will probably need more than 2 h GPU time, report the estimate to the user and wait for authorization. All runs log: start/end time, device, package versions, epoch count, best validation loss, seconds per epoch (`tools/run_logs/` not committed; summary JSON in `results/tables/`).

## 6. Evaluation (notebook 02 — Norman perturbation)

Notebook map (required layout): `notebooks/01_basic_counterfactual_tutorial.ipynb` = Kang counterfactuals; `notebooks/02_perturbation_prediction_tutorial.ipynb` = Norman perturbation prediction; `notebooks/03_independent_analysis.ipynb` = independent analysis.

For each evaluated perturbation: `predict_perturbations(adata_eval, perturbations=..., source_perturbation='ctrl', cats=['perturbation'], perturbation_key='perturbation', new_embeddings=..., n_samples_from_source=500, batch_size=256)`.
- Unseen: 5 single + 5 combo (fixed list).
- Seen: random 20 perturbations, `np.random.seed(42)` (as in the tutorial; we record the exact list).
- Metrics per perturbation via `perturbation_metrics(..., top_n_de=20)`.
- Store the full per-perturbation table in `results/tables/runs/<run_tag>/notebook02_metrics_model.csv` with columns: perturbation, split (seen/unseen), type (single/combo), and the five metrics.
- Run tags: `smoke` (2 epochs), `pilot` (10 epochs), `full` (tutorial config, up to 1000 epochs with early stopping). Only the `full` run counts as a tutorial-config run; smoke and pilot are labelled "smoke test" and "modified pilot".

## 7. Independent analysis (notebook 03): baselines and extra checks

All baselines use the same source control cells as the model (500 control cells sampled with Python `random.seed(0)` + `random.sample`, exactly as `predict_perturbations` does with its default `seed=0`), the same true cells (all cells of the perturbation), and the same metric function. We use log1p(counts), matching the metric's input convention (raw counts passed to the metric). Baselines:

1. **B0 control (no change):** `x_pred = x_ctrl`. Expected: `pearson_delta` is undefined (NaN, because the predicted delta is constant zero), `top20_de_cosine` ~ 0, `pearson_mean` high.
2. **B1 mean training perturbation delta:** `x_pred = x_ctrl + mean over training perturbations (mean_true_p - mean_ctrl)` in log1p space. A single global "average effect".
3. **B2 random training perturbation delta:** `x_pred = x_ctrl + delta` of one seed-matched random training perturbation (same perturbation type, single for single, combo for combo). 5 deterministic draws per evaluated perturbation, seeds from (seed, perturbation index, draw); average the metric over the 5 draws.
4. **B3 additive single-gene baseline for combos only:** for combo `A+B`, `x_pred = x_ctrl + delta_A + delta_B`, where `delta_A`, `delta_B` are the observed mean log1p deltas of single perturbations A and B if they are in the training set (otherwise the mean training single delta). This baseline needs no neural network; it tests whether CellDISECT beats direct additivity on unseen combos. No B3 rows are made for single perturbations; compare singles with B1. B3 audit note: B3 uses only training single-gene deltas, so no evaluation or holdout deltas enter the prediction (no leakage); the unseen-gene fallback is the mean training single delta.

For each perturbation and baseline, compute all five metrics with the same code. Report means with median, min, max and per-perturbation values. With n=5 in each unseen group, report all points and do not use confirmatory significance tests. Use descriptive language only.

> **Post-run amendment (2026-12-22, clarified 2026-12-23):** After the full runs completed, `scripts/stats_uncertainty.py` was added to attach exploratory, descriptive uncertainty summaries (bootstrap percentile CIs, Wilson CIs, exact sign tests, Wilcoxon signed-rank tests, and permutation Spearman tests) to the fixed evaluation tables. Those p-values are **not** confirmatory inference; see `docs/statistical_methods.md` for limits (duplicate B3 pairs, no multiple-testing correction, shared-gene non-independence, single seed).

Extra analyses:
- Seen vs unseen gap per metric; single vs combo gap.
- Per-perturbation "winner" table: is model better than B0/B1/B3 on `pearson_delta` and `top20_de_cosine`?
- Failure cases: list worst perturbations by `pearson_delta`; check their number of cells, number of DE genes, and embedding norm. Do not claim causes without evidence.
- Effect size check: ratio of predicted delta norm to true delta norm (does the model shrink or inflate effects?).
- `pearson_mean` trap: show that B0 gets high `pearson_mean`.

## 8. Kang tutorial (notebook 01)

- Remove Colab-specific cells (`google.colab`, Google Drive paths). Download the h5ad with gdown into `data/`. Save the model under `checkpoints/<run_tag>/notebook01_kang`.
- If the pretrained model from Google Drive is not accessible: record UNVERIFIED and run training from scratch on Linux (same config) or use notebook 02's model where the comparison is internal. The pretrained model is a convenience; it is not required for the research question.
- Evaluation: CD14 Mono ctrl -> stimulated counterfactual; Pearson and delta Pearson on all genes and top-20 DEGs (top-20 by |true delta| here; the official notebook uses a Wilcoxon DEG list). Add B0 baseline for comparison.

## 9. Tests

- `tests/test_data_integrity.py`: checks shapes, label counts, held-out lists, embedding dimensions and zero control embedding.
- `tests/test_metrics.py`: checks `perturbation_metrics` against manual values (perfect prediction, no-change prediction, known small vector), key names, and that our independent reimplementation matches the official function.

## 10. Outputs and evidence

- Tables: `results/tables/` (CSV) — tutorial metrics (model), baseline metrics, grouped summaries.
- Figures: `results/figures/` (PNG/PDF).
- Reports: `reports/technical_report.md`, `reports/final_research_summary.md`.
- Each number in the reports maps to a table file; author-reported numbers are labelled "author-reported (preprint/tutorial output)".
