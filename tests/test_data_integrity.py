"""Data integrity tests for the Norman perturbation setup (skipped when data is absent)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DATA_DIR = ROOT / "data"
H5AD = DATA_DIR / "norman" / "perturb_processed.h5ad"
PICKLE = DATA_DIR / "GenePT_gene_embedding_ada_text.pickle"

pytestmark = pytest.mark.skipif(not (H5AD.exists() and PICKLE.exists()), reason="Norman data not downloaded")


@pytest.fixture(scope="module")
def prepared():
    from data_prep import prepare_norman

    return prepare_norman(DATA_DIR, verbose=False)


def test_label_normalization():
    from data_prep import normalize_pert_label

    assert normalize_pert_label("ctrl+FOXO4") == "FOXO4"
    assert normalize_pert_label("FOXO4+ctrl") == "FOXO4"
    assert normalize_pert_label("MAP2K6+IKZF3") == "MAP2K6+IKZF3"
    assert normalize_pert_label("ctrl") == "ctrl"


def test_counts_layer_is_counts(prepared):
    ad = prepared["adata_eval"]
    X = ad.X[:200].toarray() if hasattr(ad.X, "toarray") else np.asarray(ad.X[:200])
    assert X.min() >= 0
    assert np.allclose(X, np.round(X))


def test_cells_have_counts(prepared):
    ad = prepared["adata_eval"]
    X = ad.X
    totals = np.asarray(X.sum(axis=1)).ravel()
    assert totals.min() >= 1


def test_split_sizes_and_holdouts(prepared):
    from data_prep import EXPECTED

    obs = prepared["observed"]
    assert obs["holdout_single"] == EXPECTED["holdout_single"]
    assert obs["holdout_combo"] == EXPECTED["holdout_combo"]
    assert obs["cells_after_filter"] == EXPECTED["cells_after_filter"]
    assert obs["perts_after_filter_incl_ctrl"] == EXPECTED["perts_after_filter_incl_ctrl"]
    assert obs["train_cells"] == EXPECTED["train_cells"]
    assert obs["train_perts_incl_ctrl"] == EXPECTED["train_perts_incl_ctrl"]
    assert obs["train_single"] == EXPECTED["train_single"]
    assert obs["train_combo"] == EXPECTED["train_combo"]


def test_no_holdout_in_train(prepared):
    train_labels = set(prepared["adata_train"].obs["perturbation"].astype(str))
    for p in prepared["holdout_perts"]:
        assert p not in train_labels
    for p in prepared["train_perts"]:
        assert p in train_labels


def test_eval_set_has_all_groups(prepared):
    counts = prepared["adata_eval"].obs["perturbation"].astype(str).value_counts()
    for p in prepared["eval_perts"]:
        assert counts.get(p, 0) > 0, p


def test_embeddings(prepared):
    embs = prepared["adata_eval"].uns["pert_embeddings"]
    dim = prepared["observed"]["embedding_dim"]
    assert embs["ctrl"].shape == (dim,)
    assert np.all(embs["ctrl"] == 0)
    assert embs["FOXO4"].shape == (dim,)
    assert np.isfinite(embs["FOXO4"]).all()
    for p in prepared["eval_perts"]:
        for g in p.split("+"):
            assert g in embs, (p, g)
