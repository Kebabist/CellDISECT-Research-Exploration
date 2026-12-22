"""Tests for metric code: independent implementation vs official, edge cases."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluation import METRIC_COLS, independent_perturbation_metrics  # noqa: E402

celldisect = pytest.importorskip("celldisect")


def test_keys_match_official():
    rng = np.random.default_rng(0)
    ctrl = rng.poisson(2.0, size=(30, 12)).astype(float)
    true = rng.poisson(3.0, size=(30, 12)).astype(float)
    pred = rng.poisson(2.5, size=(30, 12)).astype(float)
    m_ours = independent_perturbation_metrics(pred, true, ctrl, top_n_de=20)
    m_off = celldisect.perturbation_metrics(pred, true, ctrl, top_n_de=20)
    assert set(m_ours) == set(m_off) == set(METRIC_COLS)


def test_independent_matches_official_on_random_data():
    rng = np.random.default_rng(1)
    for _ in range(5):
        ctrl = rng.poisson(1.5, size=(40, 25)).astype(float)
        true = rng.poisson(2.5, size=(55, 25)).astype(float)
        pred = np.clip(true.mean(0) + rng.normal(0, 0.3, size=(40, 25)), 0.05, None)
        m_ours = independent_perturbation_metrics(pred, true, ctrl, top_n_de=20)
        m_off = celldisect.perturbation_metrics(pred, true, ctrl, top_n_de=20)
        for k in METRIC_COLS:
            assert np.isclose(m_ours[k], m_off[k], rtol=1e-9, atol=1e-12), (k, m_ours[k], m_off[k])


def test_perfect_prediction():
    rng = np.random.default_rng(2)
    ctrl = rng.poisson(2.0, size=(50, 30)).astype(float)
    true = rng.poisson(3.0, size=(50, 30)).astype(float)
    m = independent_perturbation_metrics(true, true, ctrl)
    assert np.isclose(m["pearson_mean"], 1.0)
    assert np.isclose(m["pearson_delta"], 1.0)
    assert np.isclose(m["mse"], 0.0)
    assert np.isclose(m["top20_de_pearson"], 1.0)
    assert np.isclose(m["top20_de_cosine"], 1.0)


def test_no_change_baseline():
    """B0 (predict no change) gives NaN pearson_delta (constant delta), 0 cosine, and a high pearson_mean."""
    rng = np.random.default_rng(3)
    # wide range of gene baseline levels, as in real expression data (so the mean profile correlates strongly)
    base_lam = np.exp(rng.normal(0.0, 0.8, size=40))
    ctrl = rng.poisson(base_lam, size=(60, 40)).astype(float)
    true = ctrl.copy()
    true[:, :5] *= 4  # strong effect in 5 genes
    m = independent_perturbation_metrics(ctrl, true, ctrl)
    assert np.isnan(m["pearson_delta"])
    assert np.isclose(m["top20_de_cosine"], 0.0, atol=1e-7)
    assert m["pearson_mean"] > 0.9
    assert m["mse"] > 0
    m_off = celldisect.perturbation_metrics(ctrl, true, ctrl)
    assert np.isnan(m_off["pearson_delta"])
    assert np.isclose(m_off["top20_de_cosine"], m["top20_de_cosine"], atol=1e-12)


def test_scale_insensitive_metrics():
    """Cosine and pearson_delta ignore the size of the effect: a scaled-down delta keeps both."""
    rng = np.random.default_rng(4)
    # build arrays so that log1p(counts) is exactly a chosen value (log1p(expm1(x)) == x)
    base = rng.uniform(0.3, 2.0, size=20)
    delta = rng.normal(0.5, 0.05, size=20)  # small compared to the base so counts stay positive
    ctrl = np.tile(np.expm1(base), (30, 1))
    true = np.tile(np.expm1(base + delta), (30, 1))
    pred_small = np.tile(np.expm1(base + 0.01 * delta), (30, 1))
    pred_big = np.tile(np.expm1(base + 10.0 * delta), (30, 1))
    ms = independent_perturbation_metrics(pred_small, true, ctrl)
    mb = independent_perturbation_metrics(pred_big, true, ctrl)
    assert np.isclose(ms["pearson_delta"], 1.0, atol=1e-6)
    assert np.isclose(mb["pearson_delta"], 1.0, atol=1e-6)
    assert np.isclose(ms["top20_de_cosine"], mb["top20_de_cosine"], atol=1e-6)
    assert ms["mse"] < mb["mse"]


def test_manual_mse():
    ctrl = np.zeros((2, 3))
    true = np.ones((2, 3))
    pred = np.full((2, 3), 2.0)
    m = independent_perturbation_metrics(pred, true, ctrl)
    expected = float(np.mean((np.log1p(2.0) - np.log1p(1.0)) ** 2))
    assert np.isclose(m["mse"], expected)


def _toy_adata():
    """Small AnnData with ctrl, train perturbations A, B, A+B and held-out C, A+C."""
    import anndata as ad
    import pandas as pd
    import scipy.sparse as sp

    rng = np.random.default_rng(0)
    n_genes = 30
    base = rng.uniform(0.5, 2.0, n_genes)
    effect = {"ctrl": np.zeros(n_genes), "A": np.linspace(0, 1, n_genes),
              "B": np.linspace(1, 0, n_genes), "C": rng.normal(0, 0.3, n_genes)}
    effect["A+B"] = effect["A"] + effect["B"]
    effect["A+C"] = effect["A"] + effect["C"]
    groups = {"ctrl": 120, "A": 25, "B": 25, "A+B": 15, "C": 12, "A+C": 10}
    blocks, labels = [], []
    for label, n in groups.items():
        lam = np.exp(base + effect[label])
        blocks.append(rng.poisson(lam, size=(n, n_genes)).astype(np.float32))
        labels += [label] * n
    X = sp.csr_matrix(np.vstack(blocks))
    adata = ad.AnnData(X=X)
    adata.layers["counts"] = X.copy()
    adata.obs["perturbation"] = pd.Categorical(labels)
    return adata


def test_compare_expected():
    from data_prep import EXPECTED, compare_expected

    observed = {k: (list(v) if isinstance(v, list) else v) for k, v in EXPECTED.items()}
    rows = compare_expected(observed)
    assert len(rows) == len(EXPECTED)
    assert all(r["match"] and r["exact_order_match"] for r in rows)
    observed["holdout_single"] = list(reversed(observed["holdout_single"]))
    row = next(r for r in compare_expected(observed) if r["check"] == "holdout_single")
    assert row["match"] and not row["exact_order_match"]


def test_control_sampling_matches_model():
    import random

    from evaluation import control_counts

    adata = _toy_adata()
    idx = np.where(adata.obs["perturbation"].astype(str).to_numpy() == "ctrl")[0]
    random.seed(0)
    expected_idx = np.array(random.sample(list(idx), 50))
    expected = adata.layers["counts"][expected_idx].toarray()
    got = control_counts(adata, n_source=50, seed=0)
    assert np.array_equal(got, expected)


def test_baseline_definitions():
    import pandas as pd

    from evaluation import (baseline_predictions, control_counts, metric_on_log_pred,
                            perturbation_log_means, sample_true)

    adata = _toy_adata()
    kwargs = dict(adata_eval=adata, holdout_perts=["C", "A+C"],
                  train_perts=["A", "B", "A+B"], eval_perts=["A", "A+B", "C", "A+C"],
                  n_source=50, seed=0, metric_fn=celldisect.perturbation_metrics,
                  n_random_draws=3)
    bl = baseline_predictions(**kwargs)

    # B3 applies to combos only
    assert set(bl.loc[bl.baseline == "B3_additive", "perturbation"]) == {"A+B", "A+C"}
    # B2 has 3 draws per perturbation
    b2 = bl[bl.baseline == "B2_random_delta"]
    assert (b2.groupby("perturbation").size() == 3).all()
    # B0 predicts no change: pearson_delta undefined, high pearson_mean
    b0 = bl[bl.baseline == "B0_control"]
    assert b0["pearson_delta"].isna().all()
    assert (b0["pearson_mean"] > 0.5).all()

    # All baseline deltas are anchored to the same 500 sampled control cells as the model
    # (log1p mean of x_ctrl), not to the mean of all control cells.
    x_ctrl = control_counts(adata, n_source=50, seed=0)
    xc_log = np.log1p(x_ctrl).mean(axis=0)
    log_means = perturbation_log_means(adata)
    assert not np.allclose(xc_log, log_means["ctrl"]), "toy data must separate sampled vs all control mean"
    delta_xc = {k: v - xc_log for k, v in log_means.items() if k != "ctrl"}
    train_perts = ["A", "B", "A+B"]
    train_single = ["A", "B"]
    mean_all_xc = np.mean([delta_xc[p] for p in train_perts], axis=0)
    mean_single_xc = np.mean([delta_xc[p] for p in train_single], axis=0)

    # B1: control profile + mean training delta (anchored to xc_log)
    for pert in ("A", "A+B", "C", "A+C"):
        expected = metric_on_log_pred(xc_log + mean_all_xc, x_ctrl, sample_true(adata, pert),
                                      celldisect.perturbation_metrics, top_n_de=20)
        row = bl[(bl.baseline == "B1_mean_delta") & (bl.perturbation == pert)].iloc[0]
        for k in ("pearson_delta", "top20_de_cosine", "mse"):
            assert np.isclose(row[k], expected[k], rtol=1e-9, atol=1e-12)

    # B3 for combo A+B equals control profile + delta_A + delta_B (anchored to xc_log)
    dA = delta_xc["A"]
    dB = delta_xc["B"]
    expected = metric_on_log_pred(xc_log + dA + dB, x_ctrl, sample_true(adata, "A+B"),
                                  celldisect.perturbation_metrics, top_n_de=20)
    row = bl[(bl.baseline == "B3_additive") & (bl.perturbation == "A+B")].iloc[0]
    for k in ("pearson_delta", "top20_de_cosine", "mse"):
        assert np.isclose(row[k], expected[k], rtol=1e-9, atol=1e-12)

    # B3 fallback: unseen single component C uses the mean training single delta (anchored to xc_log)
    expected = metric_on_log_pred(xc_log + dA + mean_single_xc, x_ctrl, sample_true(adata, "A+C"),
                                  celldisect.perturbation_metrics, top_n_de=20)
    row = bl[(bl.baseline == "B3_additive") & (bl.perturbation == "A+C")].iloc[0]
    for k in ("pearson_delta", "top20_de_cosine", "mse"):
        assert np.isclose(row[k], expected[k], rtol=1e-9, atol=1e-12)

    # B2 draw 0 for perturbation index p_idx uses a training perturbation of the same type
    rng = np.random.default_rng([0, 0, 0])
    chosen = str(rng.choice(train_single))  # eval_perts[0] = "A" (single)
    expected = metric_on_log_pred(xc_log + delta_xc[chosen], x_ctrl, sample_true(adata, "A"),
                                  celldisect.perturbation_metrics, top_n_de=20)
    row = bl[(bl.baseline == "B2_random_delta") & (bl.perturbation == "A") & (bl.draw == 0)].iloc[0]
    for k in ("pearson_delta", "top20_de_cosine", "mse"):
        assert np.isclose(row[k], expected[k], rtol=1e-9, atol=1e-12)

    # deterministic rerun
    pd.testing.assert_frame_equal(bl, baseline_predictions(**kwargs))


def test_visualization_helpers(tmp_path):
    import pandas as pd

    from visualization import plot_effect_size, plot_method_bars, plot_metric_boxplots

    rows = []
    groups = [("seen", "single"), ("seen", "combo"), ("unseen", "single"), ("unseen", "combo")]
    for i, (split, ptype) in enumerate(groups):
        for j in range(2):
            rows.append({"perturbation": f"P{i}{j}", "split": split, "type": ptype,
                         "pearson_delta": 0.1 * j, "top20_de_pearson": 0.5 + 0.1 * j,
                         "top20_de_cosine": 0.2 * j, "mse": 0.01 * (j + 1), "method": "CellDISECT"})
    df = pd.DataFrame(rows)
    # works both with and without a 'method' column (old bug: default filter failed without it)
    assert plot_metric_boxplots(df.drop(columns="method"), tmp_path / "box1.png").exists()
    assert plot_metric_boxplots(df, tmp_path / "box2.png", method="CellDISECT").exists()

    agg_rows = []
    for method in ("CellDISECT", "B0_control", "B1_mean_delta"):
        for split, ptype in groups:
            agg_rows.append({"baseline": method, "split": split, "type": ptype,
                             "pearson_delta_mean": 0.3, "top20_de_cosine_mean": 0.4, "mse_mean": 0.01})
    out = plot_method_bars(pd.DataFrame(agg_rows), tmp_path / "bars.png", title="toy")
    assert out.exists()

    eff = df.drop(columns=["method"]).assign(
        delta_norm_ratio_model=0.5, delta_norm_ratio_B1=0.6, delta_norm_ratio_B3=np.nan)
    assert plot_effect_size(eff, tmp_path / "eff.png")


def test_summarize_metrics():
    import pandas as pd

    from evaluation import summarize_metrics

    df = pd.DataFrame([
        {"perturbation": "A", "split": "seen", "type": "single", "pearson_mean": 0.9,
         "pearson_delta": 0.5, "mse": 0.01, "top20_de_pearson": 0.8, "top20_de_cosine": 0.7},
        {"perturbation": "B", "split": "unseen", "type": "single", "pearson_mean": 0.9,
         "pearson_delta": np.nan, "mse": 0.02, "top20_de_pearson": 0.8, "top20_de_cosine": 0.6},
    ])
    s = summarize_metrics(df, group_cols=("split",))
    unseen = s[s.split == "unseen"].iloc[0]
    assert unseen["n_unique_perts"] == 1
    assert unseen["pearson_delta_n_nan"] == 1
    assert np.isnan(unseen["pearson_delta_mean"])
