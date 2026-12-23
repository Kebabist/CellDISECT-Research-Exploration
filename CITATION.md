# Citation

GitHub "Cite this repository" metadata is in `CITATION.cff` (CFF 1.2.0). It gives the paper as the preferred citation and the CellDISECT code repository as a reference. The same paper and code citations are below in full.

## Paper (preprint — not peer reviewed)

Megas, S., Amani, A., Rose, A., Dufva, O., Shamsaie, K., Asadollahzadeh, H., Polanski, K., Haniffa, M., Teichmann, S. A., & Lotfollahi, M. (2025). Integrating multi-covariate disentanglement with counterfactual analysis on synthetic data enables cell type discovery and counterfactual predictions. *bioRxiv*. https://doi.org/10.1101/2025.06.03.657578

- Version read: v1, posted 2025-06-06.
- Status: PREPRINT. The bioRxiv page says "not certified by peer review". Do not call it a peer-reviewed article.
- Paper text license: CC BY-NC-ND 4.0.

```bibtex
@article{Megas2025CellDISECT,
    title={Integrating multi-covariate disentanglement with counterfactual analysis on synthetic data enables cell type discovery and counterfactual predictions},
    author={Megas, Stathis and Amani, Arian and Rose, Antony and Dufva, Olli and Shamsaie, Kian and Asadollahzadeh, Hesam and Polanski, Krzysztof and Haniffa, Muzlifah and Teichmann, Sarah Amalia and Lotfollahi, Mohammad},
    journal={bioRxiv},
    year={2025},
    doi={10.1101/2025.06.03.657578},
    elocation-id={2025.06.03.657578},
    publisher={Cold Spring Harbor Laboratory},
    URL={https://www.biorxiv.org/content/10.1101/2025.06.03.657578v1}
}
```

## Code

CellDISECT code: Lotfollahi-lab/CellDISECT, https://github.com/Lotfollahi-lab/CellDISECT, BSD 3-Clause License. Version used: `celldisect==0.1.7` (branch `main`).

This repository: BSD 3-Clause License (see `LICENSE`); scope, upstream attribution and data terms are in `LICENSE_NOTES.md`.

## Data

| Data | Source | Reference |
|---|---|---|
| Norman perturbation data (GEARS preprocessed) | Harvard Dataverse, file 6154020, dataset DOI 10.7910/DVN/Q2ZV3E | Norman, T. M. et al. (2019). Exploring genetic interaction manifolds constructed from rich single-cell phenotypes. *Science*. |
| GenePT gene embeddings | Zenodo record 10833191, https://zenodo.org/records/10833191 | Chen, Y. T., & Zou, J. (2024). GenePT: A simple but effective foundation model for genes and cells built from ChatGPT. *bioRxiv*. (See the Zenodo record for the exact citation.) |
| Kang PBMC data (tutorial 02) | Google Drive file id 1z8gGKQ6oDoi2blCU2IVihKA38h5fORRp (as linked by the tutorial) | Kang, H. M. et al. (2018). Multiplexed droplet single-cell RNA-sequencing using natural genetic variation. *Nature Biotechnology*. |

## Tools cited in the docs

- scvi-tools, scanpy, anndata, PyTorch, JAX, Jupyter, pytest. See `requirements-lock.txt` for versions.
