"""Bootstrap confidence intervals and paired tests for the existing full-run tables.

Uses only the committed full-run tables (results/tables/runs/full/). No training, no
new inference. Resampling unit = perturbation (the independent unit in the evaluation).

Outputs (results/tables/runs/full/):
  notebook03_stats_win_counts.csv
  notebook03_stats_model_vs_b3_gaps.csv
  notebook03_stats_model_vs_baseline_gaps.csv
  notebook03_stats_combo_correlations.csv
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = ROOT / "results" / "tables" / "runs" / "full"
N_BOOT = 10_000
N_PERM = 10_000
SEED = 0

WIN_METRICS = [("pearson_delta", True), ("top20_de_cosine", True), ("mse", False)]


def bootstrap_mean_ci(values, seed=SEED, n_boot=N_BOOT):
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def bootstrap_rate_ci(indicators, seed=SEED, n_boot=N_BOOT):
    arr = np.asarray(indicators, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    rates = arr[idx].mean(axis=1)
    return float(np.percentile(rates, 2.5)), float(np.percentile(rates, 97.5))


def wilson_ci(k: int, n: int, z: float = 1.959963984540054):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / den
    half = z * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def wilcoxon_p(diffs):
    d = np.asarray(diffs, dtype=float)
    d = d[~np.isnan(d)]
    if len(d) == 0 or np.all(d == 0):
        return float("nan")
    try:
        return float(stats.wilcoxon(d, alternative="two-sided", zero_method="wilcox").pvalue)
    except ValueError:
        return float("nan")


def sign_test_p(wins: int, losses: int):
    if wins + losses == 0:
        return float("nan")
    return float(stats.binomtest(wins, wins + losses, 0.5, alternative="two-sided").pvalue)


def spearman_rho(x, y):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(stats.spearmanr(x, y).statistic)


def bootstrap_spearman_ci(x, y, seed=SEED, n_boot=N_BOOT):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(x)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        r = spearman_rho(x[idx], y[idx])
        if not np.isnan(r):
            vals.append(r)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def permutation_spearman_p(x, y, seed=SEED, n_perm=N_PERM):
    x = stats.rankdata(np.asarray(x, dtype=float))
    y = stats.rankdata(np.asarray(y, dtype=float))
    rho_obs = abs(spearman_rho(x, y))
    rng = np.random.default_rng(seed)
    yc = y - y.mean()
    xc = x - x.mean()
    den = np.sqrt((xc ** 2).sum() * (yc ** 2).sum())
    count = 0
    for _ in range(n_perm):
        perm = rng.permutation(yc)
        r = abs(float(np.dot(xc, perm) / den))
        if r >= rho_obs - 1e-12:
            count += 1
    return (count + 1) / (n_perm + 1)


def main() -> None:
    comb = pd.read_csv(TABLE_DIR / "notebook03_combined_per_perturbation.csv")
    wide = pd.read_csv(TABLE_DIR / "notebook03_baselines_wide.csv")
    effect = pd.read_csv(TABLE_DIR / "notebook03_effect_size.csv").set_index("perturbation")

    model = comb[comb["baseline"] == "CellDISECT"].set_index("perturbation")

    # ------------------------------------------------------------------
    # 1. Win counts: bootstrap CI for win rate, Wilson CI, exact sign test,
    #    Wilcoxon signed-rank on paired metric differences.
    # ------------------------------------------------------------------
    win_rows = []
    for base_name in ["B0_control", "B1_mean_delta", "B2_random_delta(mean_of_5)", "B3_additive"]:
        base = wide[wide["baseline"] == base_name].set_index("perturbation")
        common = model.index.intersection(base.index)
        for metric, higher_better in WIN_METRICS:
            m = model.loc[common, metric].astype(float)
            b = base.loc[common, metric].astype(float)
            valid = m.notna() & b.notna()
            n = int(valid.sum())
            if n == 0:
                win_rows.append({
                    "baseline": base_name, "metric": metric, "n_compared": 0,
                    "wins": 0, "losses": 0, "ties": 0, "win_rate": np.nan,
                    "boot_ci_lo": np.nan, "boot_ci_hi": np.nan,
                    "wilson_ci_lo": np.nan, "wilson_ci_hi": np.nan,
                    "sign_test_p": np.nan, "wilcoxon_p": np.nan,
                    "median_diff_model_minus_baseline": np.nan,
                })
                continue
            mv, bv = m[valid].to_numpy(), b[valid].to_numpy()
            wins = mv > bv if higher_better else mv < bv
            wins = wins.astype(bool)
            losses = (~wins) & (mv != bv)
            ties = mv == bv
            k = int(wins.sum())
            lo, hi = bootstrap_rate_ci(wins.astype(float))
            wlo, whi = wilson_ci(k, n)
            diff = mv - bv
            win_rows.append({
                "baseline": base_name, "metric": metric, "n_compared": n,
                "wins": k, "losses": int(losses.sum()), "ties": int(ties.sum()),
                "win_rate": k / n,
                "boot_ci_lo": lo, "boot_ci_hi": hi,
                "wilson_ci_lo": wlo, "wilson_ci_hi": whi,
                "sign_test_p": sign_test_p(k, int(losses.sum())),
                "wilcoxon_p": wilcoxon_p(diff),
                "median_diff_model_minus_baseline": float(np.median(diff)),
            })
    win_df = pd.DataFrame(win_rows)
    win_df.to_csv(TABLE_DIR / "notebook03_stats_win_counts.csv", index=False)

    # ------------------------------------------------------------------
    # 1b. Model vs every baseline: paired gaps (model - baseline) with
    #     bootstrap CI for the mean, Wilcoxon signed-rank and sign test.
    # ------------------------------------------------------------------
    gap_base_rows = []
    group_defs = [
        ("all", lambda s, t: pd.Series(True, index=s.index)),
        ("seen", lambda s, t: s == "seen"),
        ("unseen", lambda s, t: s == "unseen"),
        ("seen_single", lambda s, t: (s == "seen") & (t == "single")),
        ("seen_combo", lambda s, t: (s == "seen") & (t == "combo")),
        ("unseen_single", lambda s, t: (s == "unseen") & (t == "single")),
        ("unseen_combo", lambda s, t: (s == "unseen") & (t == "combo")),
    ]
    for base_name in ["B0_control", "B1_mean_delta", "B2_random_delta(mean_of_5)", "B3_additive"]:
        base = wide[wide["baseline"] == base_name].set_index("perturbation")
        common = model.index.intersection(base.index)
        splits_s = model.loc[common, "split"].astype(str)
        types_s = model.loc[common, "type"].astype(str)
        for group_name, mask_fn in group_defs:
            idx = common[mask_fn(splits_s, types_s).to_numpy()]
            if len(idx) == 0:
                continue
            for metric, higher_better in WIN_METRICS:
                mv = model.loc[idx, metric].astype(float).to_numpy()
                bv = base.loc[idx, metric].astype(float).to_numpy()
                valid = ~np.isnan(mv) & ~np.isnan(bv)
                n = int(valid.sum())
                if n == 0:
                    continue
                diff = mv[valid] - bv[valid]
                lo, hi = bootstrap_mean_ci(diff)
                n_pos = int((diff > 0).sum())
                n_neg = int((diff < 0).sum())
                gap_base_rows.append({
                    "baseline": base_name, "group": group_name, "metric": metric,
                    "higher_is_better": higher_better, "n": n,
                    "mean_gap_model_minus_baseline": float(np.mean(diff)),
                    "median_gap_model_minus_baseline": float(np.median(diff)),
                    "boot_ci_lo": lo, "boot_ci_hi": hi,
                    "wilcoxon_p": wilcoxon_p(diff),
                    "sign_test_p": sign_test_p(n_pos, n_neg),
                    "n_positive_model_minus_baseline": n_pos,
                    "n_negative_model_minus_baseline": n_neg,
                    "n_zero": int((diff == 0).sum()),
                })
    gap_base_df = pd.DataFrame(gap_base_rows)
    gap_base_df.to_csv(TABLE_DIR / "notebook03_stats_model_vs_baseline_gaps.csv", index=False)

    # ------------------------------------------------------------------
    # 2. Model vs B3 gaps on combos (paired per-perturbation differences)
    # ------------------------------------------------------------------
    b3 = wide[wide["baseline"] == "B3_additive"].set_index("perturbation")
    combo_common = model.index.intersection(b3.index)
    splits = {p: str(model.loc[p, "split"]) for p in combo_common}

    gap_rows = []
    for group_name, perts in [
        ("all_combo", list(combo_common)),
        ("seen_combo", [p for p in combo_common if splits[p] == "seen"]),
        ("unseen_combo", [p for p in combo_common if splits[p] == "unseen"]),
    ]:
        for metric in ["pearson_delta", "mse", "top20_de_cosine"]:
            diff = (model.loc[perts, metric].astype(float)
                    - b3.loc[perts, metric].astype(float)).to_numpy()
            lo, hi = bootstrap_mean_ci(diff)
            gap_rows.append({
                "group": group_name, "metric": metric, "n": len(perts),
                "mean_gap_model_minus_B3": float(np.mean(diff)),
                "median_gap_model_minus_B3": float(np.median(diff)),
                "boot_ci_lo": lo, "boot_ci_hi": hi,
                "wilcoxon_p": wilcoxon_p(diff),
                "n_negative": int((diff < 0).sum()),
                "n_positive": int((diff > 0).sum()),
                "n_zero": int((diff == 0).sum()),
            })
    gap_df = pd.DataFrame(gap_rows)
    gap_df.to_csv(TABLE_DIR / "notebook03_stats_model_vs_b3_gaps.csv", index=False)

    # ------------------------------------------------------------------
    # 3. Combo correlations (Spearman): bootstrap CI + permutation test
    # ------------------------------------------------------------------
    combo_idx = list(combo_common)
    corr_data = pd.DataFrame({
        "true_l2": effect.loc[combo_idx, "true_delta_l2"].astype(float),
        "model_ratio": effect.loc[combo_idx, "delta_norm_ratio_model"].astype(float),
        "B3_ratio": effect.loc[combo_idx, "delta_norm_ratio_B3"].astype(float),
        "pd_model": model.loc[combo_idx, "pearson_delta"].astype(float),
        "pd_B3": b3.loc[combo_idx, "pearson_delta"].astype(float),
    })
    corr_data["pd_gap"] = corr_data["pd_model"] - corr_data["pd_B3"]
    corr_data["ratio_gap"] = corr_data["model_ratio"] - corr_data["B3_ratio"]

    pairs = [
        ("pearson_delta gap (model - B3)", "pd_gap", "effect-size ratio gap (model - B3)", "ratio_gap"),
        ("true delta norm", "true_l2", "model delta-norm ratio", "model_ratio"),
        ("true delta norm", "true_l2", "B3 delta-norm ratio", "B3_ratio"),
    ]
    corr_rows = []
    for xname, xcol, yname, ycol in pairs:
        x = corr_data[xcol].to_numpy()
        y = corr_data[ycol].to_numpy()
        rho = spearman_rho(x, y)
        lo, hi = bootstrap_spearman_ci(x, y)
        corr_rows.append({
            "x": xname, "y": yname, "n": len(x),
            "spearman_rho": rho,
            "boot_ci_lo": lo, "boot_ci_hi": hi,
            "permutation_p_two_sided": permutation_spearman_p(x, y),
        })
    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv(TABLE_DIR / "notebook03_stats_combo_correlations.csv", index=False)

    pd.set_option("display.width", 200)
    print("=== Win counts (bootstrap 95% CI, Wilson 95% CI, exact sign test, Wilcoxon) ===")
    print(win_df.round(4).to_string(index=False))
    print("\n=== Model vs baseline gaps (mean paired difference, bootstrap 95% CI, Wilcoxon) ===")
    print(gap_base_df.round(4).to_string(index=False))
    print("\n=== Model vs B3 gaps (mean paired difference, bootstrap 95% CI, Wilcoxon) ===")
    print(gap_df.round(4).to_string(index=False))
    print("\n=== Combo Spearman correlations (bootstrap 95% CI, permutation p) ===")
    print(corr_df.round(4).to_string(index=False))
    print("\nsaved:")
    for name in ["notebook03_stats_win_counts.csv", "notebook03_stats_model_vs_b3_gaps.csv",
                 "notebook03_stats_model_vs_baseline_gaps.csv", "notebook03_stats_combo_correlations.csv"]:
        print(" ", TABLE_DIR / name)


if __name__ == "__main__":
    main()
