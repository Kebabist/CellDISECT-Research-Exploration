# CellDISECT Baseline Audit

> This project provides an independent technical and analytical examination of the [CellDISECT](https://github.com/Lotfollahi-lab/CellDISECT) (`celldisect==0.1.7`) implementation and its official tutorial workflow. It investigates code behavior, evaluates selected experimental outputs and statistical procedures, documents reproducibility constraints, and identifies implementation and methodological limitations. **It is not an independent reproduction of the complete study or a validation of the proposed model.**

The original paper is **Megas et al. (2025), bioRxiv `10.1101/2025.06.03.657578`** — a **preprint, not peer reviewed**. This internship project is not affiliated with or endorsed by the CellDISECT authors.

![Combo direction similarity: CellDISECT vs additive baseline](reports/fig_combo_direction.png)

*Similarity of each method's predicted gene-pair response to the true response (full-gene cosine, 1 = same direction). On this single `seed=42` tutorial run, the additive baseline B3 is far ahead of CellDISECT in both seen and unseen pairs.*

## What this project does (and does not do)

- **Does:** Re-runs the official CellDISECT perturbation tutorial workflow on Norman K562 **CRISPRa** data with GenePT embeddings and an adapted counterfactual tutorial on Kang PBMC data; compares outputs against four simple baselines (`B0`–`B3`); inspects upstream `celldisect==0.1.7` source behavior; audits metrics, split design, and statistical procedures; and records reproducibility constraints honestly.
- **Does not:** Reproduce the paper's synthetic-data experiments, cell-type discovery claims, or multi-model benchmarks; tune hyperparameters; run multi-seed/multi-split retraining; validate biological mechanisms; or establish cross-dataset generalization.

## Baselines

| Label | Baseline | Applies to |
|---|---|---|
| B0 | No change (control cells) | all perturbations |
| B1 | Mean training change across perturbations (unweighted) | all perturbations |
| B2 | Random training change of the same type (5 deterministic draws, with replacement) | all perturbations |
| B3 | Sum of measured training single-gene changes (fallback: mean training single delta) | gene pairs only |

All metrics use the official `perturbation_metrics` function (operating on `log1p` of raw counts), cross-checked against an independent reimplementation in `tests/test_metrics.py`.

## Key results (single `seed=42` tutorial run)

The full runs were executed once each on an NVIDIA GeForce GTX 1080 Ti (Linux).

Norman data (notebook 02, 30 perturbations; notebook 03, 4 baselines):

| Baseline | Change correlation (`pearson_delta`) | Error (`mse`, lower better) | Top-20 direction (`top20_de_cosine`, oracle DE) |
|---|---|---|---|
| B0 no change | not defined (zero change) | 9/30 (30%) | 28/30 (93%) |
| B1 mean change | 6/30 (20%) | 4/30 (13%) | 16/30 (53%) |
| B2 random change (`mean_of_5`) | 13/30 (43%) | 13/30 (43%) | 22/30 (73%) |
| B3 additive (17 gene pairs only) | 0/17 (0%) | 0/17 (0%) | 1/17 (6%) |

Counts are perturbations where CellDISECT beats the baseline (`notebook03_win_counts.csv`).

- **Seen vs unseen:** `pearson_delta` `0.416` vs `0.200`; `top20_de_cosine` `0.727` vs `0.616`; unseen single-gene perturbations (`n=5`) are weakest (`0.084`, `0.444`).
- **Metric trap:** `pearson_mean` is `0.97–0.99` for every method including B0 (and `top20_de_pearson` is `0.9235` for B0 on unseen singles), so neither separates a model from no change. Oracle `top20_de_cosine` is also `+0.442` higher than full-gene cosine on combos (`0.831` vs `0.389`).
- **Gene pairs (17 combos):** Full-gene cosine `0.389` vs `0.926` (B3), top-20 overlap `4.71/20` vs `13.35/20` (B3), pairwise cosine `0.642` vs `0.584` (true). The sole `B3` loss (`PTPN12+UBASH3A`, `top20_de_cosine`) occurred where `PTPN12` was held out and B3 used fallback; on the 14 pure-train-component combos, CellDISECT scored `0/14` on all three metrics.
- **Kang PBMC (notebook 01, single-contrast execution check, B0 only):** all-gene Pearson `0.9286` (delta `0.8268`), top-20 `0.7904` (delta `0.8934`); B0 gives `0.7539` (all genes) and `-0.2106` (top-20). Does **not** include B1/B2 or test cross-dataset transfer.

## Critical caveats & upstream findings

Read these before interpreting any number above as evidence about the theoretical CellDISECT method:

1. **Five verified upstream `celldisect==0.1.7` behaviors** (matching `Lotfollahi-lab/CellDISECT` `main` `a86f9f3` byte-for-byte; see `docs/model_explanation.md` section 6):
   - `zs_num == 1` (`_module.py:814-815`) bypasses the attribute-specific counterfactual expert in Norman (reducing it to a single-expert adversarial CVAE).
   - `adv_period = 5` (`trainingplan.py:391-403`) skips the entire `opt1.step()` on 4/5 epochs (only 114/570 NB02 and 78/390 NB01 epochs updated VAE weights; zero reduced-LR epochs ran).
   - `predict_perturbation()` (`_model.py:1293`) returns ZINB `px_cf.mu` instead of `px_cf.mean = (1 - pi) * mu` (consistent with, though not yet causally re-scored on, sparse-gene false positives).
   - `reconst_loss_x_cf` (`_module.py:1146-1151`) averages `exp(log_prob)` over the batch before `-log(...)` without logsumexp.
   - Unseeded `dist.rsample()` in `eval()` mode (`scvi/nn/_base_components.py:290`) causes the `0.0096` inference residual (`control_profile_max_abs_diff == 0.0`), not control-cell sampling.
2. **Non-disjoint tutorial split (`seed=42`):** **3/5** "unseen" singles appear in training combos (`PTPN12`: 12, `FOXL2`: 6, `C19orf26`: 1; mean `pearson_delta` `+0.227`), leaving only **2 truly unseen singles** (`FOXO4`, `ARRDC3`; mean `-0.131`). **0/5** unseen combos are double-unseen (`3/5` have `2/2` train singles, `2/5` have `1/2`).
3. **Confounding & small samples:** `B1` averages `0.771` on unseen singles vs `0.401` on seen singles (`r(B1_pd, model_pd) = -0.662` on 13 singles); 30 evaluated perturbations form **20 connected components** (17 combos form 12; `FOXL2` repeats); single training seed/split; no learned linear baseline (e.g. GenePT Ridge); raw-count `log1p` evaluation without library-size normalization.
4. **Post-hoc exploratory uncertainty:** `scripts/stats_uncertainty.py` outputs are descriptive/exploratory only (see `docs/statistical_methods.md` for Wilson bounds, 6 duplicate `B3` pairs, Holm/BH notes, and `B2` BCa CI crossing zero).

## Reproduction status

| Status | What |
|---|---|
| **Successfully reproduced** | `scripts/stats_uncertainty.py` (4/4 CSVs SHA256 byte-identical); local Norman & GenePT SHA256s (4/4 matching `data/CHECKSUMS.md`). |
| **Independently verified** | Upstream `celldisect==0.1.7` byte-for-byte match; notebooks vs `scripts/build_notebooks.py` (15/15, 19/19, 21/21); all 71 gap rows & 11 win-count rows (`max \|err\| = 1.11e-16`); Norman `h5py` metadata (91,205 × 5,045; GEARS `"A549"` mislabel on K562). |
| **Partially reproduced** | Norman split (17/17 checks in `data_inspection.json`; full rerun needs ~4–5 GB RAM); test suite (data-free unit & integrity-guard tests run in CPU CI and locally; 6 Norman-data tests skip cleanly when data is absent). |
| **Not reproduced** | Full GPU training (NB02, NB01), checkpoint inference / combo diagnosis rerun (`.pt` checkpoints are not committed), clean Linux `setup_linux.sh` run. |
| **Not independently verifiable** | Kang `.h5ad` checksum/split (absent on Windows); Norman Dataverse license terms (HTTP 403 on 2026-12-23); causal SSE impact of `px_cf.mean` vs `px_cf.mu`. |

Full details: `docs/reproducibility.md`, `docs/limitations.md`, `docs/REMEDIATION_REPORT.md`, `docs/INDEPENDENT_VERIFICATION_REPORT.md`, `docs/GITHUB_PUBLIC_RELEASE_CHECKLIST.md`.

## Repository layout

```
.github/workflows/  tests.yml (CPU PyTorch CI, pinned Actions SHAs)
configs/            experiment.yaml
data/               CHECKSUMS.md (raw data are not tracked)
docs/               background, model & upstream behaviors, protocol, environment,
                    limitations, statistics, combo diagnosis, reproducibility,
                    implementation plan, phase 0 audit, remediation/verification/release docs
notebooks/          01_basic_counterfactual_tutorial.ipynb    Kang PBMC (adapted tutorial)
                    02_perturbation_prediction_tutorial.ipynb Norman CRISPRa (adapted tutorial)
                    03_independent_analysis.ipynb             baselines, error analysis, effect size
reports/            technical_report.md, final_research_summary.md, implementation_report.md,
                    fig_combo_direction.png
results/            tables/data_inspection.json, tables/environment_verify.json,
                    25 files under tables/runs/full, 11 PNGs under figures/runs/full
scripts/            setup_windows.sh, setup_linux.sh, install_miniconda.ps1, build_notebooks.py,
                    stats_uncertainty.py, diagnose_combo_direction.py, gene_followup.py
src/                download_data.py, data_prep.py, data_inspection.py, evaluation.py, visualization.py
tests/              test_data_integrity.py, test_metrics.py
tools/              verify_env.py
```

Raw data (`data/`), checkpoints (`checkpoints/`), pickles (`*.pickle`), local envs, and non-full `results/` outputs are ignored (`.gitignore`). Selected full-run evidence files and JSONs are force-tracked explicitly.

## Quick start

```bash
git clone https://github.com/Kebabist/celldisect-baseline-audit.git
cd celldisect-baseline-audit
bash scripts/setup_linux.sh          # Windows (Git Bash): bash scripts/setup_windows.sh
source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate celldisect
python tools/verify_env.py
python src/download_data.py --data-dir data     # verifies pinned SHA256 before extraction; add --kang for Kang
python src/data_inspection.py --data-dir data   # expected: all 17 tutorial checks match
python -m pytest tests -v -rs                   # runs data-free tests always; skips Norman tests if data absent
```

Training commands, run tags (`smoke`, `pilot`, `full`), and overwrite warnings are in `docs/reproducibility.md`. On the GTX 1080 Ti, full runs took 1 h 16 min (NB02, ep 570) and 14 min (NB01, ep 390). On Windows, use `tools/envs/celldisect/python.exe`.

## Data and known issues

Raw data are not committed (~3.3 GB):

| File | Source | License status (checked 2026-12-23) |
|---|---|---|
| `data/norman/perturb_processed.h5ad` (2,228,610,012 B) | Harvard Dataverse, DOI `10.7910/DVN/Q2ZV3E`, file `6154020` | Not verified (HTTP 403) |
| `data/GenePT_gene_embedding_ada_text.pickle` (460,797,248 B) | Zenodo record `10833191` | CC BY 4.0 (verified) |
| `data/kang_normalized_hvg.h5ad` (544,912,376 B) | Google Drive link from official CellDISECT tutorial | No stated license |

Do not redistribute raw data. `src/download_data.py` and `src/data_prep.py` enforce pinned SHA256 checks for Norman and GenePT **before** archive extraction or `pickle.load()`.

Known issues: `model.save()` pickles the full GenePT dict (~0.9 GB, `MemoryError` on 16 GB laptop — use `CELLDISECT_SAVE_MODEL=0`); `gdown --kang` fails on `gdown 7.0.0`; `celldisect==0.1.7` pins `typing_extensions<4.6` and `scvi-tools==0.20.3` needs `setuptools<81`.

## Citation and license

Citation metadata: `CITATION.cff` and `CITATION.md`. License: standard BSD 3-Clause (`LICENSE`), with upstream CellDISECT notice and third-party disclosures in `NOTICE` and `LICENSE_NOTES.md`.
