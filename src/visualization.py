"""Reusable figure helpers for the CellDISECT exploration.

The notebooks keep their own plotting cells (so each executed notebook is self-contained).
This module holds the same plots as functions for report figures and future runs:

    from visualization import plot_scatter_top_de, plot_metric_boxplots, plot_method_bars, plot_effect_size

All functions save a PNG and close the figure. Arrays are count-scale (the functions apply log1p).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

GROUP_ORDER = [("seen", "single"), ("seen", "combo"), ("unseen", "single"), ("unseen", "combo")]
COLORS = {
    "CellDISECT": "#4C72B0",
    "B0_control": "#999999",
    "B1_mean_delta": "#DD8452",
    "B2_random_delta(mean_of_5)": "#55A868",
    "B3_additive": "#8172B2",
}


def _to_np(a):
    if hasattr(a, "detach"):
        a = a.detach().cpu().numpy()
    return np.asarray(a)


def _jitter(n: int, width: float = 0.08) -> np.ndarray:
    if n == 0:
        return np.array([])
    if n == 1:
        return np.zeros(1)
    return np.linspace(-width, width, n)


def plot_scatter_top_de(x_pred, x_true, x_ctrl, title: str, out_path: str | Path, top_n_de: int = 20) -> Path:
    """Scatter of predicted vs true log1p mean expression: all genes (left) and top DE genes (right)."""
    xp, xt, xc = np.log1p(_to_np(x_pred)), np.log1p(_to_np(x_true)), np.log1p(_to_np(x_ctrl))
    pm, tm, cm = xp.mean(0), xt.mean(0), xc.mean(0)
    de_idx = np.argsort(-np.abs(tm - cm))[:top_n_de]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(tm, pm, s=2, alpha=0.3)
    axes[0].set_xlabel("True mean (log1p)")
    axes[0].set_ylabel("Predicted mean (log1p)")
    axes[0].set_title(f"{title} - all genes (r={np.corrcoef(pm, tm)[0, 1]:.3f})")
    lims = [min(tm.min(), pm.min()), max(tm.max(), pm.max())]
    axes[0].plot(lims, lims, "r--", alpha=0.5)
    axes[1].scatter(tm[de_idx], pm[de_idx], s=25, alpha=0.8, color="coral")
    axes[1].set_xlabel("True mean (log1p)")
    axes[1].set_ylabel("Predicted mean (log1p)")
    axes[1].set_title(f"Top-{top_n_de} true DE genes (r={np.corrcoef(pm[de_idx], tm[de_idx])[0, 1]:.3f})")
    lims = [min(tm[de_idx].min(), pm[de_idx].min()), max(tm[de_idx].max(), pm[de_idx].max())]
    axes[1].plot(lims, lims, "r--", alpha=0.5)
    plt.tight_layout()
    out_path = Path(out_path)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_metric_boxplots(df: pd.DataFrame, out_path: str | Path, method: str | None = "CellDISECT",
                         metrics=("pearson_delta", "top20_de_pearson", "top20_de_cosine", "mse"),
                         title: str = "") -> Path:
    """Boxplot with points for each metric, grouped by (split, type) = seen/unseen x single/combo.

    `method`: name in a `method` column of `df`; None uses all rows (single-method tables).
    """
    sub = df if method is None or "method" not in df.columns else df[df["method"] == method]
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.5 * len(metrics), 4))
    labels = [f"{s}/{t}" for s, t in GROUP_ORDER]
    for ax, metric in zip(axes, metrics):
        data = [sub[(sub.split == s) & (sub.type == t)][metric].dropna().values for s, t in GROUP_ORDER]
        ax.boxplot(data, tick_labels=labels, showfliers=True)
        for i, vals in enumerate(data, start=1):
            ax.scatter(i + _jitter(len(vals)), vals, s=18, color="#C44E52", zorder=3)
        ax.set_title(metric)
        ax.tick_params(axis="x", rotation=20)
    if title:
        plt.suptitle(title, y=1.02)
    plt.tight_layout()
    out_path = Path(out_path)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_method_bars(agg: pd.DataFrame, out_path: str | Path,
                     metrics=("pearson_delta", "top20_de_cosine", "mse"),
                     methods=("CellDISECT", "B0_control", "B1_mean_delta", "B3_additive"),
                     title: str = "") -> Path:
    """Bar panels of group means per method.

    `agg` has columns baseline, split, type and `<metric>_mean` (table notebook03_method_comparison.csv).
    """
    if isinstance(metrics, str):
        metrics = (metrics,)
    fig, axes = plt.subplots(1, len(metrics), figsize=(6 * len(metrics), 5), squeeze=False)
    width = 0.8 / len(methods)
    xpos = np.arange(len(GROUP_ORDER))
    for ax, metric in zip(axes[0], metrics):
        col = f"{metric}_mean" if f"{metric}_mean" in agg.columns else metric
        for j, method in enumerate(methods):
            vals = []
            for s, t in GROUP_ORDER:
                row = agg[(agg.baseline == method) & (agg.split == s) & (agg.type == t)]
                vals.append(float(row[col].iloc[0]) if len(row) else np.nan)
            ax.bar(xpos + (j - len(methods) / 2 + 0.5) * width, vals, width=width,
                   label=method, color=COLORS.get(method))
        ax.set_xticks(xpos)
        ax.set_xticklabels([f"{s}/{t}" for s, t in GROUP_ORDER], rotation=15)
        ax.set_title(f"Mean {metric}")
        ax.legend(fontsize=8)
    if title:
        plt.suptitle(title, y=1.02)
    plt.tight_layout()
    out_path = Path(out_path)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_effect_size(effect_df: pd.DataFrame, out_path: str | Path, title: str = "") -> Path:
    """Ratio of predicted delta norm to true delta norm per perturbation (1 = correct effect size)."""
    order = effect_df.sort_values(["split", "type", "delta_norm_ratio_model"])
    xpos = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(10, 5))
    for j, col in enumerate(["delta_norm_ratio_model", "delta_norm_ratio_B1", "delta_norm_ratio_B3"]):
        if col in order.columns:
            ax.plot(xpos + (j - 1) * 0.22, order[col], marker="o", linestyle="", markersize=5, label=col)
    ax.axhline(1.0, color="black", lw=0.8, linestyle="--")
    ax.set_xticks(xpos)
    ax.set_xticklabels(order.perturbation, rotation=80, fontsize=7)
    ax.set_ylabel("predicted delta norm / true delta norm")
    ax.set_title(title or "Effect-size ratio (1 = correct size)")
    ax.legend(fontsize=8)
    plt.tight_layout()
    out_path = Path(out_path)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
