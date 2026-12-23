"""Data preparation for the Norman perturbation tutorial.

This module reproduces the data steps of the official CellDISECT notebook
`CellDISECT_Perturbation.ipynb` (branch main, v0.1.7) so that notebooks,
inspection and tests share the same code. Model training code is NOT here.

Tutorial steps reproduced:
  1. rename `condition` -> `perturbation`; adata.X = counts layer; filter cells (min_counts=1)
  2. strip `ctrl` from `ctrl+GENE` / `GENE+ctrl` labels
  3. keep perturbations whose atomic genes all have GenePT embeddings
  4. seed-42 split: 5 held-out single + 5 held-out combo perturbations
  5. ctrl embedding = zeros; embeddings in adata.uns['pert_embeddings']
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

DELIMITER = "+"
CONTROL_LABEL = "ctrl"
PERTURBATION_KEY = "perturbation"
N_HOLDOUT_SINGLE = 5
N_HOLDOUT_COMBO = 5
SPLIT_SEED = 42
N_SEEN_EVAL = 20

# Expected values from the authors' tutorial output. `compare_expected` compares against them;
# tests/test_data_integrity.py asserts the key split values.
EXPECTED = {
    "loaded_cells": 91205,
    "loaded_genes": 5045,
    "loaded_perts_raw": 284,
    "perts_after_norm": 237,
    "single_after_norm": 105,
    "combo_after_norm": 131,
    "removed_for_missing_embeddings": 4,
    "cells_after_filter": 90231,
    "single_after_filter": 103,
    "combo_after_filter": 129,
    "perts_after_filter_incl_ctrl": 233,
    "train_cells": 86623,
    "train_perts_incl_ctrl": 223,
    "train_single": 98,
    "train_combo": 124,
    "holdout_single": ["FOXO4", "FOXL2", "ARRDC3", "C19orf26", "PTPN12"],
    "holdout_combo": ["MAP2K6+IKZF3", "FEV+ISL2", "FOXA3+FOXL2", "LHX1+ELMSAN1", "FOXA1+FOXL2"],
}


def normalize_pert_label(label: str, ctrl: str = CONTROL_LABEL, delimiter: str = DELIMITER) -> str:
    """'ctrl+GENE' / 'GENE+ctrl' -> 'GENE'; 'GENEA+GENEB' unchanged; 'ctrl' unchanged."""
    if label == ctrl:
        return label
    parts = [p.strip() for p in label.split(delimiter)]
    gene_parts = [p for p in parts if p != ctrl]
    return delimiter.join(gene_parts)


def has_all_embeddings(pert: str, emb_dict: dict, delimiter: str = DELIMITER) -> bool:
    return all(g in emb_dict for g in pert.split(delimiter) if g != CONTROL_LABEL)


def compare_expected(observed: dict) -> list[dict]:
    """Compare observed split values with EXPECTED. Returns one row per check."""
    rows = []
    for key, exp in EXPECTED.items():
        got = observed.get(key)
        if isinstance(exp, list):
            got_list = list(map(str, got or []))
            match = sorted(got_list) == sorted(exp)
            exact = got_list == list(exp)
        else:
            match = got == exp
            exact = match
        rows.append({
            "check": key,
            "ours": ",".join(map(str, got)) if isinstance(exp, list) else got,
            "authors_tutorial": ",".join(map(str, exp)) if isinstance(exp, list) else exp,
            "match": bool(match),
            "exact_order_match": bool(exact),
        })
    return rows


def load_gene_embeddings(data_dir: str | Path, verify_checksum: bool = True) -> dict[str, np.ndarray]:
    """Load GenePT gene embeddings after verifying the trusted SHA256 digest before unpickling."""
    from download_data import GENEPT_PICKLE, GENEPT_PICKLE_SHA256, verify_sha256

    path = Path(data_dir) / GENEPT_PICKLE
    if verify_checksum:
        verify_sha256(path, GENEPT_PICKLE_SHA256, GENEPT_PICKLE)
    with open(path, "rb") as f:
        raw = pickle.load(f)
    return {k: np.asarray(v, dtype=np.float32) for k, v in raw.items()}


def _read_counts_csr(h5ad: Path, chunk_size: int = 4096, layer: str = "counts"):
    """Read the dense `layers['counts']` dataset in row chunks from disk and return an AnnData with sparse counts.

    Why: the h5ad stores X as CSR (8% non-zero) but `counts` as a dense 91,205 x 5,045 float32 array
    (1.8 GB). `scanpy.read_h5ad(..., backed='r')` still loads this dense layer fully into RAM, and the
    tutorial dense copy fails on a laptop with little free RAM. Reading row chunks with h5py and
    converting to CSR gives exactly the same values with a much smaller memory footprint.
    """
    import anndata as ad
    import h5py
    import scipy.sparse as sp
    from anndata._io.specs.registry import read_elem  # pinned anndata 0.10.8

    with h5py.File(h5ad, "r") as f:
        obs = read_elem(f["obs"])
        var = read_elem(f["var"])
        node = f["layers"][layer]
        if isinstance(node, h5py.Dataset):
            blocks = [
                sp.csr_matrix(np.asarray(node[start:start + chunk_size], dtype=np.float32))
                for start in range(0, node.shape[0], chunk_size)
            ]
            X = sp.vstack(blocks, format="csr")
            del blocks
        else:
            X = sp.csr_matrix(read_elem(node), dtype=np.float32)
    return ad.AnnData(X=X, obs=obs, var=var)


def load_norman(data_dir: str | Path, verbose: bool = True):
    """Load the Norman h5ad and apply tutorial steps 1.1-1.2 (labels normalised, counts in X).

    Values are identical to the tutorial. The only adaptation is the sparse, chunked read of the
    counts layer (see `_read_counts_csr`), which avoids a multi-GB dense copy on small-RAM machines.
    """
    import scanpy as sc

    h5ad = Path(data_dir) / "norman" / "perturb_processed.h5ad"
    adata = _read_counts_csr(h5ad)
    loaded = {"cells": int(adata.n_obs), "genes": int(adata.n_vars), "counts_nnz": int(adata.X.nnz)}
    if "condition" in adata.obs.columns and PERTURBATION_KEY not in adata.obs.columns:
        adata.obs[PERTURBATION_KEY] = adata.obs["condition"].copy()
    loaded["perts_raw"] = int(adata.obs[PERTURBATION_KEY].nunique())
    # tutorial: adata.X = adata.layers['counts'].copy(); then filter cells.
    # Here X is already the counts (sparse); filter first and keep the counts layer (same values).
    sc.pp.filter_cells(adata, min_counts=1)
    adata.layers["counts"] = adata.X.copy()
    adata.obs[PERTURBATION_KEY] = adata.obs[PERTURBATION_KEY].map(
        lambda x: normalize_pert_label(str(x), ctrl=CONTROL_LABEL, delimiter=DELIMITER)
    )
    if verbose:
        print(f"Loaded: {loaded['cells']} cells x {loaded['genes']} genes; raw perturbations {loaded['perts_raw']}; counts nnz {loaded['counts_nnz']}")
    return adata, loaded


def prepare_norman(
    data_dir: str | Path,
    seed: int = SPLIT_SEED,
    n_holdout_single: int = N_HOLDOUT_SINGLE,
    n_holdout_combo: int = N_HOLDOUT_COMBO,
    verbose: bool = True,
) -> dict:
    """Run tutorial steps 1.1-1.7 and return all objects needed for training and analysis."""
    adata, loaded = load_norman(data_dir)

    all_perts = [p for p in adata.obs[PERTURBATION_KEY].unique() if p != CONTROL_LABEL]
    after_norm = {
        # authors' tutorial value 237 includes ctrl (236 perturbations + ctrl)
        "perts": int(adata.obs[PERTURBATION_KEY].nunique()),
        "single": sum(DELIMITER not in p for p in all_perts),
        "combo": sum(DELIMITER in p for p in all_perts),
    }

    gene_embeddings = load_gene_embeddings(data_dir)
    perts_with_emb = [p for p in all_perts if has_all_embeddings(p, gene_embeddings)]
    perts_without_emb = [p for p in all_perts if not has_all_embeddings(p, gene_embeddings)]

    keep_mask = (adata.obs[PERTURBATION_KEY] == CONTROL_LABEL) | (
        adata.obs[PERTURBATION_KEY].isin(perts_with_emb)
    )
    adata = adata[keep_mask].copy()

    remaining_perts = [p for p in adata.obs[PERTURBATION_KEY].unique() if p != CONTROL_LABEL]
    remaining_single = [p for p in remaining_perts if DELIMITER not in p]
    remaining_combo = [p for p in remaining_perts if DELIMITER in p]

    np.random.seed(seed)
    holdout_single = list(
        np.random.choice(remaining_single, size=min(n_holdout_single, len(remaining_single)), replace=False)
    )
    holdout_combo = list(
        np.random.choice(remaining_combo, size=min(n_holdout_combo, len(remaining_combo)), replace=False)
    )
    holdout_perts = holdout_single + holdout_combo
    train_perts = [p for p in remaining_perts if p not in holdout_perts]
    train_single = [p for p in train_perts if DELIMITER not in p]
    train_combo = [p for p in train_perts if DELIMITER in p]

    train_mask = (adata.obs[PERTURBATION_KEY] == CONTROL_LABEL) | (
        adata.obs[PERTURBATION_KEY].isin(train_perts)
    )
    adata_train = adata[train_mask].copy()
    adata_eval = adata.copy()

    # tutorial step 1.7: control embedding is the zero vector
    first_gene = next(iter(gene_embeddings))
    gene_embeddings[CONTROL_LABEL] = np.zeros_like(gene_embeddings[first_gene])
    adata_train.uns["pert_embeddings"] = gene_embeddings
    adata_eval.uns["pert_embeddings"] = gene_embeddings

    # seen evaluation subset: exact tutorial code (seed 42, 20 random training perturbations)
    np.random.seed(seed)
    n_seen = min(N_SEEN_EVAL, len(train_perts))
    seen_eval_perts = list(np.random.choice(train_perts, size=n_seen, replace=False))
    eval_perts = list(holdout_perts) + seen_eval_perts

    observed = {
        "loaded_cells": loaded["cells"],
        "loaded_genes": loaded["genes"],
        "loaded_perts_raw": loaded["perts_raw"],
        "perts_after_norm": after_norm["perts"],
        "single_after_norm": after_norm["single"],
        "combo_after_norm": after_norm["combo"],
        "removed_for_missing_embeddings": len(perts_without_emb),
        "removed_perts": perts_without_emb,
        "cells_after_filter": int(adata.n_obs),
        "single_after_filter": len(remaining_single),
        "combo_after_filter": len(remaining_combo),
        "perts_after_filter_incl_ctrl": int(adata.obs[PERTURBATION_KEY].nunique()),
        "train_cells": int(adata_train.n_obs),
        "train_perts_incl_ctrl": int(adata_train.obs[PERTURBATION_KEY].nunique()),
        "train_single": len(train_single),
        "train_combo": len(train_combo),
        "holdout_single": list(holdout_single),
        "holdout_combo": list(holdout_combo),
        "seen_eval_perts": seen_eval_perts,
        "eval_perts": eval_perts,
        "embedding_dim": int(gene_embeddings[first_gene].shape[0]),
        "n_embedding_genes": len(gene_embeddings) - 1,
    }
    result = {
        "adata": adata,
        "adata_train": adata_train,
        "adata_eval": adata_eval,
        "gene_embeddings": gene_embeddings,
        "holdout_single": holdout_single,
        "holdout_combo": holdout_combo,
        "holdout_perts": holdout_perts,
        "train_perts": train_perts,
        "train_single": train_single,
        "train_combo": train_combo,
        "seen_eval_perts": seen_eval_perts,
        "eval_perts": eval_perts,
        "observed": observed,
    }
    if verbose:
        print(f"After filter: {observed['cells_after_filter']} cells; {observed['single_after_filter']} single + "
              f"{observed['combo_after_filter']} combo + ctrl; removed {observed['removed_for_missing_embeddings']} for missing embeddings")
        print(f"Train: {observed['train_cells']} cells; {observed['train_single']} single + {observed['train_combo']} combo + ctrl")
        print(f"Holdout single: {holdout_single}")
        print(f"Holdout combo:  {holdout_combo}")
        print(f"Seen eval (n={len(seen_eval_perts)}): {sorted(seen_eval_perts)[:5]} ...")
    return result
