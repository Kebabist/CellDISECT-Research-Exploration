"""Evaluation helpers: independent metric code and simple reference baselines.

Metric convention (same as celldisect.utils.perturbation_metrics):
  inputs are count-scale arrays (cells x genes or 1-D means); log1p is applied
  first, then cell means are taken. delta = mean - ctrl_mean.

Baselines are defined in log1p space relative to the same 500 sampled control
cells as the model and converted back with expm1 so they pass through the same
metric path as the model predictions.
"""
from __future__ import annotations

import random
from typing import Iterable

import numpy as np
import pandas as pd
import scipy.sparse as sp

from data_prep import CONTROL_LABEL, DELIMITER, PERTURBATION_KEY

METRIC_COLS = ["pearson_mean", "pearson_delta", "mse", "top20_de_pearson", "top20_de_cosine"]


# ----------------------------------------------------------------------------
# Independent metric implementation (no scipy)
# ----------------------------------------------------------------------------
def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    am, bm = a - a.mean(), b - b.mean()
    denom = np.sqrt((am**2).sum() * (bm**2).sum())
    if denom == 0:
        return float("nan")
    return float((am * bm).sum() / denom)


def independent_perturbation_metrics(pred, true, ctrl, top_n_de: int = 20) -> dict:
    """Our own implementation of the tutorial metrics. Matches celldisect.utils.perturbation_metrics."""
    pred = np.log1p(np.asarray(pred, dtype=np.float64))
    true = np.log1p(np.asarray(true, dtype=np.float64))
    ctrl = np.log1p(np.asarray(ctrl, dtype=np.float64))
    if pred.ndim == 2:
        pred = pred.mean(axis=0)
    if true.ndim == 2:
        true = true.mean(axis=0)
    if ctrl.ndim == 2:
        ctrl = ctrl.mean(axis=0)

    delta_pred = pred - ctrl
    delta_true = true - ctrl
    top = np.argsort(-np.abs(delta_true))[:top_n_de]
    num = float(np.dot(delta_pred[top], delta_true[top]))
    den = float(np.linalg.norm(delta_pred[top]) * np.linalg.norm(delta_true[top])) + 1e-8
    return {
        "pearson_mean": _pearson(pred, true),
        "pearson_delta": _pearson(delta_pred, delta_true),
        "mse": float(np.mean((pred - true) ** 2)),
        f"top{top_n_de}_de_pearson": _pearson(pred[top], true[top]),
        f"top{top_n_de}_de_cosine": num / den,
    }


# ----------------------------------------------------------------------------
# Log-space profiles and baselines
# ----------------------------------------------------------------------------
def perturbation_log_means(adata, ctrl_label: str = CONTROL_LABEL):
    """Mean of log1p(counts) per perturbation label (dict order = first-seen label order)."""
    X = adata.layers["counts"] if "counts" in adata.layers else adata.X
    labels = adata.obs[PERTURBATION_KEY].astype(str).to_numpy()
    out = {}
    for lab in pd.unique(labels):
        sub = X[labels == lab]
        if sp.issparse(sub):
            sub = sub.tocsr().astype(np.float64, copy=True)
            sub.data = np.log1p(sub.data)
            out[lab] = np.asarray(sub.mean(axis=0)).ravel()
        else:
            out[lab] = np.log1p(np.asarray(sub, dtype=np.float64)).mean(axis=0)
    return out


def _counts_of(adata, idx: np.ndarray) -> np.ndarray:
    X = adata.layers["counts"] if "counts" in adata.layers else adata.X
    X = X[idx]
    return np.asarray(X.toarray() if sp.issparse(X) else X, dtype=np.float64)


def control_counts(adata_eval, n_source: int = 500, seed: int = 0, ctrl_label: str = CONTROL_LABEL) -> np.ndarray:
    """Sample source control cells exactly as `CellDISECT.predict_perturbations` does.

    The model calls `random.seed(seed)` and `random.sample(list(source_indices), n_source)` on the
    control indices of `adata_eval` (default seed 0). We repeat that here so the baselines and the
    model use the same source control cells. Count scale, shape (n_source, n_genes).
    """
    labels = adata_eval.obs[PERTURBATION_KEY].astype(str).to_numpy()
    idx = np.where(labels == ctrl_label)[0]
    if n_source is not None and n_source < len(idx):
        random.seed(seed)
        idx = np.array(random.sample(list(idx), n_source))
    return _counts_of(adata_eval, idx)


def sample_true(adata_eval, pert: str, seed: int = 0, max_cells: int | None = None) -> np.ndarray:
    """All true cells of `pert` (count scale), in `adata_eval` order, like the model does."""
    labels = adata_eval.obs[PERTURBATION_KEY].astype(str).to_numpy()
    idx = np.where(labels == pert)[0]
    if max_cells is not None and len(idx) > max_cells:
        idx = np.random.default_rng(seed).choice(idx, size=max_cells, replace=False)
    return _counts_of(adata_eval, idx)


def _to_count_scale(log_mean_pred: np.ndarray, n_rows: int) -> np.ndarray:
    """Broadcast a log-space mean profile to n_rows and invert log1p (metric reapplies log1p)."""
    return np.tile(np.expm1(log_mean_pred), (n_rows, 1))


def metric_on_log_pred(pred_log_mean: np.ndarray, x_ctrl: np.ndarray, x_true: np.ndarray, metric_fn, top_n_de: int = 20) -> dict:
    x_pred = _to_count_scale(pred_log_mean, x_ctrl.shape[0])
    return metric_fn(x_pred, x_true, x_ctrl, top_n_de=top_n_de)


def baseline_predictions(
    adata_eval,
    holdout_perts: Iterable[str],
    train_perts: Iterable[str],
    eval_perts: Iterable[str],
    n_source: int = 500,
    seed: int = 0,
    max_true_cells: int | None = None,
    metric_fn=None,
    top_n_de: int = 20,
    n_random_draws: int = 5,
) -> pd.DataFrame:
    """Compute simple reference baselines for each evaluated perturbation.

    All baselines use the same source control cells as the model (seed 0, see control_counts)
    and the same true cells.

    B0_control     : predict no change (x_pred = x_ctrl)
    B1_mean_delta  : add the mean training perturbation delta (all training perturbations)
    B2_random_delta: add the delta of a random training perturbation of the same type
                     (single or combo); n_random_draws deterministic draws per perturbation
    B3_additive    : (combo rows only) add the deltas of the component single perturbations if
                     those single perturbations are in the training set; otherwise use the
                     mean training single delta for that component. No B3 rows are emitted for
                     single perturbations; compare singles with B1_mean_delta.

    All deltas are computed relative to the same 500 sampled control cells as the model
    (see `control_counts`), not relative to the mean of all control cells.
    """
    if metric_fn is None:
        from celldisect import perturbation_metrics as metric_fn  # type: ignore

    holdout_perts = list(holdout_perts)
    train_perts = list(train_perts)
    eval_perts = list(eval_perts)
    x_ctrl = control_counts(adata_eval, n_source=n_source, seed=seed)
    xc_log = np.log1p(x_ctrl).mean(axis=0)
    log_means = perturbation_log_means(adata_eval)
    # Anchor every baseline delta to the same 500 sampled control cells as the model.
    delta = {p: log_means[p] - xc_log for p in log_means if p != CONTROL_LABEL}

    train_single = [p for p in train_perts if DELIMITER not in p]
    train_combo = [p for p in train_perts if DELIMITER in p]
    mean_all = np.mean([delta[p] for p in train_perts], axis=0)
    mean_single = np.mean([delta[p] for p in train_single], axis=0)

    rows = []
    for p_idx, pert in enumerate(eval_perts):
        split = "unseen" if pert in holdout_perts else "seen"
        ptype = "combo" if DELIMITER in pert else "single"
        x_true = sample_true(adata_eval, pert, max_cells=max_true_cells)

        cands = {
            ("B0_control", 0): None,
            ("B1_mean_delta", 0): mean_all,
        }
        if ptype == "combo":
            d = np.zeros_like(mean_all)
            for g in pert.split(DELIMITER):
                d = d + (delta[g] if g in train_single else mean_single)
            cands[("B3_additive", 0)] = d
        pool = train_combo if ptype == "combo" else train_single
        for draw in range(n_random_draws):
            rng = np.random.default_rng([seed, p_idx, draw])
            cands[("B2_random_delta", draw)] = delta[str(rng.choice(pool))]

        for (bname, draw), d in cands.items():
            if bname == "B0_control":
                m = metric_fn(x_ctrl, x_true, x_ctrl, top_n_de=top_n_de)
            else:
                m = metric_on_log_pred(xc_log + d, x_ctrl, x_true, metric_fn, top_n_de=top_n_de)
            rows.append({"perturbation": pert, "split": split, "type": ptype, "baseline": bname, "draw": draw, **m})

    return pd.DataFrame(rows)


def summarize_metrics(df: pd.DataFrame, group_cols=("split", "type"), model_col: str | None = None) -> pd.DataFrame:
    """Mean, median, min, max per group. NaN values (e.g. pearson_delta for no-change) are skipped and counted."""
    metric_cols = [c for c in METRIC_COLS if c in df.columns]
    group_cols = list(group_cols)
    if model_col:
        group_cols = [model_col] + group_cols
    recs = []
    for keys, sub in df.groupby(group_cols, dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        rec = dict(zip(group_cols, keys))
        rec["n_rows"] = len(sub)
        rec["n_unique_perts"] = sub["perturbation"].nunique() if "perturbation" in sub else len(sub)
        for c in metric_cols:
            vals = sub[c].astype(float)
            nn = vals.dropna()
            rec[f"{c}_mean"] = nn.mean() if len(nn) else np.nan
            rec[f"{c}_median"] = nn.median() if len(nn) else np.nan
            rec[f"{c}_min"] = nn.min() if len(nn) else np.nan
            rec[f"{c}_max"] = nn.max() if len(nn) else np.nan
            rec[f"{c}_n_nan"] = int(vals.isna().sum())
        recs.append(rec)
    return pd.DataFrame(recs)
