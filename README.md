# CellDISECT Baseline Audit

An independent audit of [CellDISECT](https://github.com/Lotfollahi-lab/CellDISECT) (Megas et al., bioRxiv 2025.06.03.657578, preprint, not peer reviewed). CellDISECT is a deep learning model that predicts single-cell responses to genetic perturbations.

The work re-runs the official CellDISECT tutorial setup on the Norman CRISPR K562 data with GenePT embeddings, plus an adapted tutorial on Kang PBMC data. The tutorial models are scored on seen perturbations, unseen single-gene perturbations and unseen gene pairs, and compared with four simple baselines:

| Label | Baseline | Applies to |
|---|---|---|
| B0 | No change (control cells) | all perturbations |
| B1 | Mean training change across perturbations | all perturbations |
| B2 | Random training change of the same type | all perturbations |
| B3 | Sum of measured training single-gene changes | gene pairs only |

All metrics use the official `perturbation_metrics` function, except the independent cross-check in `tests/test_metrics.py`. This is not a reproduction of the paper's synthetic-data experiments or its comparison with other models. It is not affiliated with or endorsed by the CellDISECT authors.

![Combo direction similarity: CellDISECT vs additive baseline](reports/fig_combo_direction.png)

*Similarity of each method's predicted gene-pair response to the true response (cosine, 1 = same direction). The additive baseline B3 is far ahead of CellDISECT in seen and unseen pairs.*

## Results

The full runs were done once each on an NVIDIA GeForce GTX 1080 Ti. Every number below comes from these runs.

Norman data (notebook 02, 30 perturbations; notebook 03, 4 baselines):

| Baseline | Change correlation (`pearson_delta`) | Error (`mse`) | Top-20 direction (`top20_de_cosine`) |
|---|---|---|---|
| B0 no change | not defined (zero change) | 9/30 | 28/30 (93%) |
| B1 mean change | 6/30 (20%) | 4/30 (13%) | 16/30 (53%) |
| B2 random change | 13/30 (43%) | 13/30 (43%) | 22/30 (73%) |
| B3 additive, 17 gene pairs only | 0/17 (0%) | 0/17 (0%) | 1/17 (6%) |

Counts are perturbations where CellDISECT beats the baseline. For `mse`, lower is better.

- Seen vs unseen perturbations: `pearson_delta` 0.416 vs 0.200; `top20_de_cosine` 0.727 vs 0.616. Unseen single-gene perturbations are the weakest group (0.084 and 0.444).
- `pearson_mean` is 0.97-0.99 for every method, including B0, so it cannot separate a model from a no-change baseline.
- On gene pairs, CellDISECT predictions are far from the true direction (cosine 0.39 vs 0.93 for B3), share about 5 of the 20 true top-20 genes, and are more similar to each other (pairwise cosine 0.64) than the true pairs are (0.58). Details: `docs/combo_direction_diagnosis.md`.
- Kang data (notebook 01): all-gene Pearson 0.9286 and delta Pearson 0.8268; top-20 Pearson 0.7904 and delta Pearson 0.8934. The no-change baseline gives 0.7539 (all genes) and -0.2106 (top 20).

Full tables and limits: `reports/final_research_summary.md`, `reports/technical_report.md`, `docs/limitations.md`.

## Repository layout

```
configs/      experiment.yaml
data/         CHECKSUMS.md (raw data are not tracked)
docs/         background, model, protocol, environment, limitations, statistics,
              combo diagnosis, reproducibility, implementation plan, phase 0 audit
notebooks/    01_basic_counterfactual_tutorial.ipynb    Kang PBMC, adapted tutorial
              02_perturbation_prediction_tutorial.ipynb Norman, adapted tutorial
              03_independent_analysis.ipynb             baselines, error analysis, effect size
reports/      technical_report.md, final_research_summary.md, implementation_report.md,
              portfolio_summary.md, fig_combo_direction.png
results/      tables/ and figures/ for the full run (25 tables/JSON files under
              tables/runs/full, 11 figures under figures/runs/full) plus
              tables/data_inspection.json
scripts/      setup_windows.sh, setup_linux.sh, install_miniconda.ps1, build_notebooks.py,
              stats_uncertainty.py, diagnose_combo_direction.py, gene_followup.py
src/          download_data.py, data_prep.py, data_inspection.py, evaluation.py, visualization.py
tests/        test_data_integrity.py, test_metrics.py (18 tests)
tools/        verify_env.py
```

Data (`data/`), model checkpoints (`checkpoints/`), the local environment and `results/` outputs other than the full-run tables and figures are not tracked (see `.gitignore`).

## Quick start

Training needs a Linux GPU machine; setup, data inspection and tests also run on Windows. Use the lock files (`environment.yml`, `requirements-lock.txt`) rather than newer package versions.

```bash
git clone https://github.com/Kebabist/celldisect-baseline-audit.git
cd celldisect-baseline-audit
bash scripts/setup_linux.sh          # Windows (Git Bash): bash scripts/setup_windows.sh
source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate celldisect
python tools/verify_env.py
python src/download_data.py --data-dir data     # add --kang for the Kang PBMC file
python src/data_inspection.py --data-dir data   # expected: all 17 tutorial checks match
python -m pytest tests -q                       # expected: 18 tests pass
```

The training commands, environment variables and run tags (`smoke`, `pilot`, `full`) are in `docs/reproducibility.md`. On the GTX 1080 Ti, the full run took 1 h 16 min for notebook 02 (early stop at epoch 570) and 14 min for notebook 01 (early stop at epoch 390). On Windows, use `tools/envs/celldisect/python.exe` and start with a `smoke` run.

## Data and checksums

Raw data are not in the repository (~3.3 GB):

| File | Source |
|---|---|
| `data/norman/perturb_processed.h5ad` (2,228,610,012 bytes) | Harvard Dataverse, file 6154020 |
| `data/GenePT_gene_embedding_ada_text.pickle` (460,797,248 bytes) | Zenodo record 10833191 |
| `data/kang_normalized_hvg.h5ad` (544,912,376 bytes) | Google Drive link from the CellDISECT tutorial |

SHA256 checksums are in `data/CHECKSUMS.md`. Data terms are in `LICENSE_NOTES.md`: GenePT embeddings are CC BY 4.0; the Harvard Dataverse terms were not verified; the Kang file has no stated license. Do not redistribute raw data.

## Known software issues

- `model.save()` pickles the full GenePT dictionary (about 0.9 GB per checkpoint). It raised `MemoryError` on the 16 GB Windows laptop and worked on the Linux machine. Set `CELLDISECT_SAVE_MODEL=0` to skip saving on small machines.
- `gdown --kang` fails with gdown 7.0.0. The Kang file was downloaded manually and checked against its SHA256.
- `celldisect==0.1.7` needs `typing_extensions<4.6` (so IPython 8.12.3), and `scvi-tools==0.20.3` needs `setuptools<81`.

More detail: `docs/reproducibility.md` and `docs/limitations.md`.

## Citation and license

Citation details, BibTeX and GitHub metadata: `CITATION.md` and `CITATION.cff`. The repository is released under the BSD 3-Clause License (`LICENSE`); the upstream CellDISECT copyright notice is kept in that file. Scope, attribution and data terms: `LICENSE_NOTES.md`. Notebooks 01 and 02 are adapted from the official CellDISECT tutorials.
