# License Notes

Date: 2026-12-23. This is an independent research exploration. It is not affiliated with or endorsed by the CellDISECT authors.

## Project license (chosen 2026-12-23)

- The repository is released under the **BSD 3-Clause License**; the full standard text is in `LICENSE` (custom derivation prose was moved to `NOTICE` on 2026-12-23 so automated SPDX detection reads `BSD-3-Clause`).
- Scope: source code (`src/`, `scripts/`, `tests/`), notebooks, documentation, figures and the small derived result tables in `results/` and `reports/`.
- Copyright holder line in `LICENSE`: `Kebabist (CellDISECT Baseline Audit)`, 2026. Change it in `LICENSE` if you publish under a different legal name.
- Reason: it is the same license as upstream CellDISECT, so the adapted tutorial notebooks and calls to the package are clearly compatible. It is short, well known, and has a warranty disclaimer.
- Third-party material keeps its own terms (below) and is not relicensed.

## CellDISECT code

- Repository: https://github.com/Lotfollahi-lab/CellDISECT
- License: BSD 3-Clause, Copyright (c) 2024, Stathis Megas, Arian Amani, Mo Lotfollahi. Upstream `LICENSE` read on 2026-12-19 and again on 2026-12-23. Its copyright notice is kept in `LICENSE`.
- We install the package from PyPI (`celldisect==0.1.7`, uploaded `2026-11-02`; matches upstream `main` `a86f9f3fc64e6aeeef294db919cefe3bfc3f85dd` byte-for-byte) and do not modify its source. Notebooks 01 and 02 are adapted from the official tutorials. Notebook 03, `src/`, `scripts/` and `tests/` are our own work. See `NOTICE` for attribution.

## Paper

- "Integrating multi-covariate disentanglement with counterfactual analysis on synthetic data enables cell type discovery and counterfactual predictions", bioRxiv 2025.06.03.657578.
- License: CC BY-NC-ND 4.0 (NonCommercial, NoDerivatives). We quote short facts and cite the paper. We do not reproduce its text or figures in our reports. Any reuse must keep attribution and must not be commercial.

## Data

No raw data are committed to this repository. The tracked result tables and figures are derived outputs and fall under the project license.

| Data | License / terms | Note |
|---|---|---|
| Norman data (GEARS preprocessed, Harvard Dataverse, dataset DOI 10.7910/DVN/Q2ZV3E) | Not verified: Harvard Dataverse was unavailable on 2026-12-23 (status page; API returned HTTP 403). Public research data; check the dataset terms before redistribution. | Raw data are not committed. |
| GenePT embeddings (Zenodo record 10833191, DOI 10.5281/zenodo.10833191) | CC BY 4.0 (checked on Zenodo on 2026-12-23). Attribution: Chen & Zou (2024); see `CITATION.md`. | Large file; not committed. Downloaded from Zenodo on demand. |
| Kang PBMC h5ad (Google Drive file id 1z8gGKQ6oDoi2blCU2IVihKA38h5fORRp) | No license is stated; the file is shared through the official CellDISECT tutorial. | Not committed. |

## Rules used here

- No raw data, model checkpoints or large pickles in git (see `.gitignore`).
- Do not redistribute the raw datasets without checking their terms.
