# License Notes

This is an independent research exploration. It is not affiliated with or endorsed by the CellDISECT authors.

## CellDISECT code

- Repository: https://github.com/Lotfollahi-lab/CellDISECT
- License: BSD 3-Clause (the repository `LICENSE` file was copied and read on 2026-12-19).
- We install the package from PyPI (`celldisect==0.1.7`). We do not modify its source.
- Our notebooks call the public API of the package. Our code in `src/`, `tests/` and `notebooks/03_independent_analysis.ipynb` is our own work and can be shared under the same permissive terms (or MIT) if the project is published. Final license choice: not made yet; ask the user before publishing.

## Paper

- "Integrating multi-covariate disentanglement with counterfactual analysis on synthetic data enables cell type discovery and counterfactual predictions", bioRxiv 2025.06.03.657578.
- License: CC BY-NC-ND 4.0 (NonCommercial, NoDerivatives). We quote short facts and cite the paper. We do not reproduce its text or figures in our reports. Any reuse must keep attribution and must not be commercial.

## Data

| Data | License / terms (check before redistribution) | Note |
|---|---|---|
| Norman data (GEARS preprocessed, Dataverse 10.7910/DVN/Q2ZV3E) | Public research data on Harvard Dataverse; check the dataset terms | Raw data are not committed to this repository. |
| GenePT embeddings (Zenodo 10833191) | See the Zenodo record | Large file; not committed. Downloaded from Zenodo on demand. |
| Kang PBMC h5ad (Google Drive) | As shared in the official CellDISECT tutorial | Not committed. |

## Rules used here

- No raw data, model checkpoints or large pickles in git (see `.gitignore`).
- Do not publish this repository or its results without explicit approval from the user.
