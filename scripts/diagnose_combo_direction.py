"""Inference-only diagnosis of weak CellDISECT direction accuracy on combinations.

Loads the saved full-run checkpoint (no training) and compares, for the 17 evaluated
combinations:
  - the model's combo prediction vs the additive baseline B3 (training single deltas),
  - the model's combo prediction vs the sum of its own single-gene predictions,
  - gene-level direction errors in the truth top-20 (wrong sign, missed, false positive).

Run on the Linux GPU machine (checkpoint present):
  CELLDISECT_RUN_TAG=full python scripts/diagnose_combo_direction.py

Outputs (under results/tables/runs/<tag>/):
  combo_direction_diagnosis.csv             (17 rows, one per combo)
  combo_direction_diagnosis_top_genes.csv   (25 rows, top genes by squared error)
  combo_direction_diagnosis_summary.json    (small group and top-gene summary)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", os.environ.get("CELLDISECT_JAX_PLATFORM", "cpu"))
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEMORY_FRACTION", "0.15")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


# ---------------------------------------------------------------------------
# Pure helpers (tested without the model)
# ---------------------------------------------------------------------------
def pearson(a, b) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    am, bm = a - a.mean(), b - b.mean()
    den = float(np.sqrt((am ** 2).sum() * (bm ** 2).sum()))
    return float("nan") if den == 0.0 else float((am * bm).sum() / den)


def cosine(a, b) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float("nan") if den == 0.0 else float(np.dot(a, b) / den)


def direction_metrics(d_pred, d_true, n_top: int = 20) -> dict:
    """Direction agreement of predicted vs true delta vectors."""
    d_pred = np.asarray(d_pred, dtype=np.float64)
    d_true = np.asarray(d_true, dtype=np.float64)
    top_true = np.argsort(-np.abs(d_true))[:n_top]
    top_pred = np.argsort(-np.abs(d_pred))[:n_top]
    return {
        "pearson_delta": pearson(d_pred, d_true),
        "cos_all": cosine(d_pred, d_true),
        "top20_cos": cosine(d_pred[top_true], d_true[top_true]),
        "top20_overlap": int(len(set(top_true.tolist()) & set(top_pred.tolist()))),
    }


def pairwise_mean_cosine(vecs) -> float:
    vecs = [np.asarray(v, dtype=np.float64) for v in vecs]
    vals = []
    for i in range(len(vecs)):
        for j in range(i + 1, len(vecs)):
            c = cosine(vecs[i], vecs[j])
            if not np.isnan(c):
                vals.append(c)
    return float(np.mean(vals)) if vals else float("nan")


def rel_norm(a, b) -> float:
    """||a - b|| / ||b||."""
    b = np.asarray(b, dtype=np.float64)
    den = float(np.linalg.norm(b))
    return float("nan") if den == 0.0 else float(np.linalg.norm(np.asarray(a, dtype=np.float64) - b) / den)


def top_genes_for_combo(d_pred, d_true, genes, n_top: int = 20) -> dict:
    """Gene-level direction diagnostics for one combo."""
    d_pred = np.asarray(d_pred, dtype=np.float64)
    d_true = np.asarray(d_true, dtype=np.float64)
    top_true = np.argsort(-np.abs(d_true))[:n_top]
    top_pred = np.argsort(-np.abs(d_pred))[:n_top]
    set_true, set_pred = set(top_true.tolist()), set(top_pred.tolist())
    wrong_sign = int(np.sum(np.sign(d_pred[top_true]) != np.sign(d_true[top_true])))
    err = d_pred - d_true
    return {
        "top20_true_wrong_sign": wrong_sign,
        "top20_true_missed": int(len(set_true - set_pred)),
        "top20_false_positive": int(len(set_pred - set_true)),
        "top20_true_sse": float(np.sum(err[top_true] ** 2)),
        "missed_true_top20_genes": ";".join(genes[i] for i in sorted(set_true - set_pred)),
        "false_positive_top20_genes": ";".join(genes[i] for i in sorted(set_pred - set_true)),
    }


def _to_np(a):
    if hasattr(a, "detach"):
        a = a.detach().cpu().numpy()
    return np.asarray(a, dtype=np.float64)


def _profile(x):
    """Mean of log1p(counts) over the cells of x (same convention as the metrics)."""
    return np.log1p(_to_np(x)).mean(axis=0)


def _summarize(rows: list[dict], cols: list[str]) -> dict:
    if not rows:
        return {"n": 0}
    df = pd.DataFrame(rows)
    out = {"n": int(len(df))}
    for c in cols:
        vals = df[c].astype(float)
        out[c + "_mean"] = round(float(vals.mean()), 4)
        out[c + "_median"] = round(float(vals.median()), 4)
    out["model_beats_B3_pearson_delta"] = int((df["pd_model"] > df["pd_B3"]).sum())
    out["model_add_beats_model_pearson_delta"] = int((df["pd_model_add"] > df["pd_model"]).sum())
    out["model_beats_model_add_pearson_delta"] = int((df["pd_model"] > df["pd_model_add"]).sum())
    return out


GROUP_COLS = [
    "true_l2", "model_l2", "model_ratio", "B3_l2",
    "pd_model", "pd_B3", "pd_model_add", "pd_oracle_add",
    "cos_model_true", "cos_B3_true", "top20_cos_model", "top20_cos_B3",
    "top20_overlap_model", "top20_overlap_B3",
    "cos_model_B3", "cos_model_vs_model_add", "relnorm_model_vs_model_add",
    "cos_model_vs_mean_single",
    "top20_true_wrong_sign", "top20_true_missed", "top20_false_positive", "top20_true_sse",
]


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-tag", default=os.environ.get("CELLDISECT_RUN_TAG", "full"))
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    args = ap.parse_args()
    run_tag = args.run_tag
    table_dir = ROOT / "results" / "tables" / "runs" / run_tag
    table_dir.mkdir(parents=True, exist_ok=True)
    ckpt = ROOT / "checkpoints" / run_tag / "notebook02_norman"
    if not (ckpt / "model.pt").exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt / 'model.pt'} (needed for inference)")

    import torch

    torch.set_float32_matmul_precision("medium")
    cpu_threads = int(os.environ.get("CELLDISECT_CPU_THREADS", "4"))
    torch.set_num_threads(max(1, min(cpu_threads, os.cpu_count() or 1)))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            float(os.environ.get("CELLDISECT_GPU_MEMORY_FRACTION", "0.5")), 0
        )
    import scvi

    scvi.settings.seed = 42
    from celldisect import CellDISECT

    from data_prep import DELIMITER, prepare_norman
    from evaluation import CONTROL_LABEL, perturbation_log_means

    t0 = time.time()
    print(f"device: {device} | run tag: {run_tag} | checkpoint: {ckpt}")
    prep = prepare_norman(args.data_dir)
    adata_train = prep["adata_train"]
    adata_eval = prep["adata_eval"]
    gene_embeddings = prep["gene_embeddings"]
    holdout_perts = prep["holdout_perts"]
    train_perts = prep["train_perts"]
    eval_perts = prep["eval_perts"]
    genes = np.asarray(adata_eval.var_names.astype(str))
    n_genes = len(genes)

    model = CellDISECT.load(str(ckpt), adata=adata_train)

    combos = [p for p in eval_perts if DELIMITER in p]
    components: list[str] = []
    for p in combos:
        for g in p.split(DELIMITER):
            if g not in components:
                components.append(g)
    to_predict = combos + [g for g in components if g not in combos]
    new_embs: dict[str, np.ndarray] = {}
    for p in holdout_perts:
        for g in p.split(DELIMITER):
            new_embs.setdefault(g, gene_embeddings[g])
    print(f"predicting {len(to_predict)} perturbations ({len(combos)} combos + {len(to_predict) - len(combos)} component singles)")
    t1 = time.time()
    preds = model.predict_perturbations(
        adata_eval,
        perturbations=to_predict,
        source_perturbation=CONTROL_LABEL,
        cats=["perturbation"],
        perturbation_key="perturbation",
        new_embeddings=new_embs,
        n_samples_from_source=500,
        batch_size=256,
    )
    print(f"predictions done in {time.time() - t1:.1f} s")

    prof: dict[str, tuple[np.ndarray, np.ndarray | None, np.ndarray]] = {}
    for p in to_predict:
        xc, xt, xp = preds[p]
        cm = _profile(xc)
        tm = None if xt is None else _profile(xt)
        pm = _profile(xp)
        prof[p] = (cm, tm, pm)

    cm_stack = np.vstack([prof[p][0] for p in to_predict])
    ctrl_consistency = float(np.max(np.abs(cm_stack - cm_stack[0])))
    print(f"max abs diff between per-perturbation control profiles: {ctrl_consistency:.2e}")

    log_means = perturbation_log_means(adata_eval)
    # Same anchor as src/evaluation.py: the 500 sampled control cells of the model.
    xc_log = cm_stack[0]
    delta = {p: log_means[p] - xc_log for p in log_means if p != CONTROL_LABEL}
    train_single = [q for q in train_perts if DELIMITER not in q]
    mean_single = np.mean([delta[q] for q in train_single], axis=0)

    rows: list[dict] = []
    model_vecs, b3_vecs, true_vecs = [], [], []
    gene_sse = np.zeros(n_genes, dtype=np.float64)
    gene_mae = np.zeros(n_genes, dtype=np.float64)
    gene_in_true = np.zeros(n_genes, dtype=int)
    gene_in_model = np.zeros(n_genes, dtype=int)
    gene_false = np.zeros(n_genes, dtype=int)
    gene_wrong = np.zeros(n_genes, dtype=int)

    for p in combos:
        a_gene, b_gene = p.split(DELIMITER)
        split = "unseen" if p in holdout_perts else "seen"
        cm, tm, pm = prof[p]
        d_model = pm - cm
        d_true = tm - cm
        cm_a, _, pm_a = prof[a_gene]
        cm_b, _, pm_b = prof[b_gene]
        d_model_a = pm_a - cm_a
        d_model_b = pm_b - cm_b
        d_model_add = d_model_a + d_model_b
        d_oracle_add = (log_means[a_gene] - cm) + (log_means[b_gene] - cm)
        d_b3 = (delta[a_gene] if a_gene in train_single else mean_single) + (
            delta[b_gene] if b_gene in train_single else mean_single
        )
        mm = direction_metrics(d_model, d_true)
        mb = direction_metrics(d_b3, d_true)
        ma = direction_metrics(d_model_add, d_true)
        mo = direction_metrics(d_oracle_add, d_true)
        tg = top_genes_for_combo(d_model, d_true, genes)
        row = {
            "perturbation": p,
            "split": split,
            "n_true_cells": int(round(len(preds[p][1]) if preds[p][1] is not None else 0)),
            "true_l2": float(np.linalg.norm(d_true)),
            "model_l2": float(np.linalg.norm(d_model)),
            "model_ratio": float(np.linalg.norm(d_model) / (np.linalg.norm(d_true) + 1e-12)),
            "B3_l2": float(np.linalg.norm(d_b3)),
            "pd_model": mm["pearson_delta"],
            "cos_model_true": mm["cos_all"],
            "top20_cos_model": mm["top20_cos"],
            "top20_overlap_model": mm["top20_overlap"],
            "pd_B3": mb["pearson_delta"],
            "cos_B3_true": mb["cos_all"],
            "top20_cos_B3": mb["top20_cos"],
            "top20_overlap_B3": mb["top20_overlap"],
            "pd_model_add": ma["pearson_delta"],
            "pd_oracle_add": mo["pearson_delta"],
            "cos_model_B3": cosine(d_model, d_b3),
            "cos_model_vs_model_add": cosine(d_model, d_model_add),
            "relnorm_model_vs_model_add": rel_norm(d_model, d_model_add),
            "cos_model_vs_mean_single": cosine(d_model, mean_single),
            **tg,
        }
        rows.append(row)
        model_vecs.append(d_model)
        b3_vecs.append(d_b3)
        true_vecs.append(d_true)

        err = d_model - d_true
        gene_sse += err ** 2
        gene_mae += np.abs(err)
        top_t = np.argsort(-np.abs(d_true))[:20]
        top_m = np.argsort(-np.abs(d_model))[:20]
        set_t, set_m = set(top_t.tolist()), set(top_m.tolist())
        gene_in_true[top_t] += 1
        gene_in_model[top_m] += 1
        gene_false[sorted(set_m - set_t)] += 1
        wrong = np.sign(d_model[top_t]) != np.sign(d_true[top_t])
        gene_wrong[top_t[wrong]] += 1

    result_df = pd.DataFrame(rows)
    csv_path = table_dir / "combo_direction_diagnosis.csv"
    result_df.to_csv(csv_path, index=False)

    ranking = pd.DataFrame({
        "gene": genes,
        "sse": gene_sse,
        "mean_abs_err": gene_mae / len(combos),
        "in_true_top20": gene_in_true,
        "in_model_top20": gene_in_model,
        "false_positive": gene_false,
        "wrong_sign": gene_wrong,
    }).sort_values("sse", ascending=False).reset_index(drop=True)
    top_genes_path = table_dir / "combo_direction_diagnosis_top_genes.csv"
    ranking.head(25).to_csv(top_genes_path, index=False)

    # Consistency check against the committed full-run tables (if present).
    # pd_model must match. pd_B3 matches only if the table uses the fixed
    # control anchor (the same 500 sampled control cells as the model).
    check = {}
    comb_csv = table_dir / "notebook03_combined_per_perturbation.csv"
    if comb_csv.exists():
        old = pd.read_csv(comb_csv)
        model_old = old[old.baseline == "CellDISECT"].set_index("perturbation")["pearson_delta"]
        b3_old = old[old.baseline == "B3_additive"].set_index("perturbation")["pearson_delta"]
        idx = result_df["perturbation"]
        check["max_abs_diff_pd_model_vs_committed"] = round(
            float(np.max(np.abs(result_df["pd_model"].to_numpy() - model_old.loc[idx].to_numpy()))), 8
        )
        check["max_abs_diff_pd_B3_vs_committed"] = round(
            float(np.max(np.abs(result_df["pd_B3"].to_numpy() - b3_old.loc[idx].to_numpy()))), 8
        )

    def top_records(df: pd.DataFrame, cols: list[str], n: int = 10) -> list[dict]:
        out = []
        for _, r in df.head(n).iterrows():
            rec = {}
            for c in cols:
                v = r[c]
                rec[c] = round(float(v), 4) if isinstance(v, (float, np.floating)) else (v if not isinstance(v, np.integer) else int(v))
            out.append(rec)
        return out

    summary = {
        "run_tag": run_tag,
        "checkpoint": str(ckpt),
        "inference_only": True,
        "predicted_perturbations": len(to_predict),
        "control_profile_max_abs_diff": ctrl_consistency,
        "consistency_vs_committed_tables": check,
        "group_summary": {
            "seen_combo": _summarize([r for r in rows if r["split"] == "seen"], GROUP_COLS),
            "unseen_combo": _summarize([r for r in rows if r["split"] == "unseen"], GROUP_COLS),
            "all_combo": _summarize(rows, GROUP_COLS),
        },
        "pairwise_mean_cosine_between_combo_deltas": {
            "model": round(pairwise_mean_cosine(model_vecs), 4),
            "B3": round(pairwise_mean_cosine(b3_vecs), 4),
            "true": round(pairwise_mean_cosine(true_vecs), 4),
        },
        "top_genes_by_sse": top_records(
            ranking, ["gene", "sse", "mean_abs_err", "in_true_top20", "in_model_top20", "false_positive", "wrong_sign"]
        ),
        "top_genes_by_false_positive_top20": top_records(
            ranking[ranking["false_positive"] > 0].sort_values(
                ["false_positive", "sse"], ascending=[False, False]
            ),
            ["gene", "false_positive", "in_model_top20", "in_true_top20", "sse"],
        ),
        "top_genes_by_wrong_sign_in_true_top20": top_records(
            ranking[ranking["wrong_sign"] > 0].sort_values(
                ["wrong_sign", "sse"], ascending=[False, False]
            ),
            ["gene", "wrong_sign", "in_true_top20", "sse"],
        ),
    }
    json_path = table_dir / "combo_direction_diagnosis_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== BEGIN PASTE BLOCK ===")
    print("=== combo direction diagnosis (inference only) ===")
    print(result_df[[
        "perturbation", "split", "pd_model", "pd_B3", "pd_model_add", "pd_oracle_add",
        "top20_cos_model", "top20_cos_B3", "cos_model_vs_model_add",
        "relnorm_model_vs_model_add", "cos_model_vs_mean_single",
        "top20_true_wrong_sign", "top20_true_missed", "top20_false_positive",
    ]].round(3).to_string(index=False))
    print("\nPer-combo missed / false-positive top-20 genes:")
    print(result_df[["perturbation", "missed_true_top20_genes", "false_positive_top20_genes"]].to_string(index=False))
    print("\nTop 10 genes by squared error across combos:")
    print(ranking.head(10)[["gene", "sse", "mean_abs_err", "in_true_top20", "in_model_top20", "false_positive", "wrong_sign"]].round(4).to_string(index=False))
    print("\nTop 10 false-positive genes (model top-20, truth top-20 not):")
    print(ranking[ranking["false_positive"] > 0].sort_values(["false_positive", "sse"], ascending=[False, False]).head(10)[["gene", "false_positive", "in_model_top20", "in_true_top20", "sse"]].round(4).to_string(index=False))
    print("\nTop 10 wrong-sign genes among true top-20 DE genes:")
    print(ranking[ranking["wrong_sign"] > 0].sort_values(["wrong_sign", "sse"], ascending=[False, False]).head(10)[["gene", "wrong_sign", "in_true_top20", "sse"]].round(4).to_string(index=False))
    print("\nSummary JSON:")
    print(json.dumps(summary, indent=2))
    print("=== END PASTE BLOCK ===")
    for path in (csv_path, top_genes_path, json_path):
        print(f"saved: {path}")
    print(f"total elapsed: {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
