# Research Background — CellDISECT

Status: based on the bioRxiv preprint (v1, posted 2025-06-06) and the public code repository.
Paper status: PREPRINT, not peer reviewed. DOI: 10.1101/2025.06.03.657578.
All results below are author-reported unless a line says "our check".

## 1. Problem

Single-cell RNA-seq measurements mix several sources of variation: donor, tissue, protocol (batch), cell type, and biological condition (for example, a perturbation or a disease state). A model that separates these factors should:

1. give cell embeddings that reflect one factor at a time;
2. predict how a cell would look in a new condition (a counterfactual).

Examples: predict a control cell after interferon-beta stimulation; predict a cell under a gene knockdown it never saw.

## 2. Method in one paragraph

CellDISECT (Cell DISentangled Experts for Covariate counTerfactuals) is a mixture of expert variational autoencoders (VAEs). Each categorical covariate has its own expert latent space. One extra latent space captures unobserved variation. The model generates synthetic counterfactuals during training and scores their quality in the loss. This semi-autoencoding of counterfactuals is the main claimed novelty. See `model_explanation.md` for details.

## 3. Author-reported results (preprint)

| Claim | Detail |
|---|---|
| Disentanglement | Highest concatMIG (a new information-theoretic measure) on three datasets. Better scIB scores on Blood and Intestine. |
| Counterfactual prediction | Against Biolord and scDisInFact on Blood, Intestine and Cross-organ datasets: nearly 20% gain on top-20 DE genes and 6.5% gain on all genes against Biolord. |
| Perturbation prediction | The repository adds a tutorial on the Norman combinatorial perturbation dataset with predefined gene embeddings (GenePT, ESM). This is the part that our research question examines. |
| Biology | Discovery of a pre-natal megakaryocyte subpopulation (SPINK4+) and an erythropoiesis difference between liver and bone marrow. |

## 4. Datasets named in the paper

| Dataset | Size | Covariates | Source |
|---|---|---|---|
| Blood (Kang et al. 2018) | 13,576 PBMCs (7,217 IFN-beta stimulated, 6,359 control), 8 lupus patients, 5,000 HVGs | cell type, condition | CPA tutorials |
| Intestine (Haber et al. 2017) | 9,842 mouse epithelial cells (control 3,240; Salmonella 1,770; H. poly 3 d 2,121; 10 d 2,711), 7,000 HVGs | batch, condition, cell label | Pertpy |
| Cross-organ (Eraslan et al.) | 209,126 nuclei, 1,212 HVGs | sample ID, organ, donor sex, donor age | CELLxGENE |
| Developing immune system (Suo et al.) | 8,192 HVGs | donor, chemistry, organ | Original authors |
| Norman 2019 (K562 CRISPRa) | Tutorial: 91,205 cells × 5,045 genes (GEARS file mislabels `obs['cell_type']` as `"A549"`) | perturbation | GEARS preprocessed (Dataverse `10.7910/DVN/Q2ZV3E`, file 6154020) |

## 5. Tutorial setup (official code in `main`, version 0.1.7)

Perturbation tutorial (`CellDISECT_Perturbation.ipynb`):

- Data: `norman.zip` from Dataverse file 6154020; GenePT embeddings from Zenodo record 10833191.
- Labels: `condition` renamed to `perturbation`; `ctrl+GENE` and `GENE+ctrl` become `GENE`; `ctrl` stays.
- After filtering cells and perturbations without embeddings: 90,231 cells; 103 single + 129 combo + ctrl = 233 perturbations.
- Split (`np.random.seed(42)`): hold out 5 single and 5 combo perturbations. *(Note: this upstream tutorial split is **not** gene-disjoint — 3/5 holdout singles appear in training combos (`PTPN12`: 12, `FOXL2`: 6, `C19orf26`: 1) and 0/5 holdout combos are double-unseen; see `docs/limitations.md` section 2.)*
  - holdout single: FOXO4, FOXL2, ARRDC3, C19orf26, PTPN12
  - holdout combo: MAP2K6+IKZF3, FEV+ISL2, FOXA3+FOXL2, LHX1+ELMSAN1, FOXA1+FOXL2
- Train: 222 perturbations (98 single + 124 combo) + ctrl, 86,623 cells.
- Evaluation: 5 unseen single, 5 unseen combo, and a random subset of 20 seen perturbations (seed 42).
- Control embedding: zero vector with the GenePT dimension.
- Combination embedding: sum of atomic gene embeddings (inside CellDISECT).

Counterfactual tutorial (`CellDISECT_Counterfactual.ipynb`):

- Data: Kang PBMC h5ad on Google Drive (`kang_normalized_hvg.h5ad`).
- Covariates: `cell_type`, `condition`. Split key `split_CD14 Mono` (train/valid/ood); CD14 Mono stimulated cells are OOD.
- Pretrained model is loaded from Google Drive. The tutorial also trains from scratch.

Tutorial reference outputs (authors' run on Colab, NOT our evidence):

| Split | n | pearson_mean | pearson_delta | mse | top20_de_pearson | top20_de_cosine |
|---|---|---|---|---|---|---|
| seen | 20 | 0.9869 | 0.3944 | 0.0083 | 0.9436 | 0.7186 |
| unseen | 10 | 0.9856 | 0.1521 | 0.0096 | 0.9362 | 0.6096 |
| seen/combo | 12 | not transcribed here (see upstream notebook output) | | | | |
| seen/single | 8 | not transcribed here (see upstream notebook output) | | | | |
| unseen/combo | 5 | not transcribed here (see upstream notebook output) | | | | |
| unseen/single | 5 | not transcribed here (see upstream notebook output) | | | | |

Authors' training run: early stopping at epoch 568 (patience 6), 1 h 25 min 46 s on a Colab GPU (about 9 s per epoch).

## 6. Why this matters for our question

The tutorial reports aggregate means. Several items are not visible in those means:

1. How large the gap is between seen, unseen single, and unseen combo perturbations.
2. How a trivial baseline (predict no change, or add the mean training perturbation effect) scores on the same metrics.
3. Which perturbations fail and why (for example, genes with weak or unusual effects, or combos whose parts interact).
4. Statistical limits: only 5 unseen single and 5 unseen combo perturbations. One perturbation moves the mean a lot.

These items are the core of our independent analysis (Phase 5).
