import scanpy as sc
import pandas as pd
import numpy as np

A = sc.read_h5ad("data/norman/perturb_processed.h5ad")
ctrl_mask = A.obs["control"].astype(bool).values if "control" in A.obs.columns else (A.obs["condition"].astype(str).str.lower() == "control").values

# control submatrix
Xc = A[ctrl_mask].X
if hasattr(Xc, "toarray"):
    Xc = Xc.toarray()
Xc = np.asarray(Xc, dtype=np.float64)
mean_ctrl = Xc.mean(axis=0)
frac_ctrl = (Xc > 0).mean(axis=0)
sd_ctrl = Xc.std(axis=0, ddof=1)
cv_ctrl = np.where(mean_ctrl > 0, sd_ctrl / mean_ctrl, np.nan)

all_df = pd.DataFrame({
    "gene": A.var.index.values,
    "symbol": A.var["gene_name"].values,
    "mean_ctrl": mean_ctrl,
    "frac_ctrl": frac_ctrl,
    "cv_ctrl": cv_ctrl,
})
thr_high = np.quantile(mean_ctrl, 0.95)

top = pd.read_csv("results/tables/runs/full/combo_direction_diagnosis_top_genes.csv")
lookup = all_df.set_index("gene")

rows = []
for _, r in top.iterrows():
    g = r["gene"]
    if g in lookup.index:
        info = lookup.loc[g]
        mc = float(info["mean_ctrl"])
        fc = float(info["frac_ctrl"])
        cv = float(info["cv_ctrl"])
        sym = info["symbol"]
        # per-gene mean over all cells (column slice, cheap)
        idx = A.var.index.get_loc(g)
        col = A.X[:, idx]
        if hasattr(col, "toarray"):
            col = col.toarray().ravel()
        else:
            col = np.asarray(col).ravel()
        ma = float(col.mean())
    else:
        mc = fc = cv = ma = float("nan")
        sym = "NA"
    rows.append({
        "gene": g,
        "symbol": sym,
        "sse": r["sse"],
        "mean_abs_err": r["mean_abs_err"],
        "in_true_top20": r["in_true_top20"],
        "in_model_top20": r["in_model_top20"],
        "false_positive": r["false_positive"],
        "wrong_sign": r["wrong_sign"],
        "mean_expr_all": ma,
        "mean_expr_ctrl": mc,
        "frac_expr_ctrl": fc,
        "cv_ctrl": cv,
        "high_expr_top5pct": (mc >= thr_high) if not np.isnan(mc) else False,
        "housekeeping_like": (fc >= 0.95) and (cv < 0.5) if not np.isnan(cv) else False,
    })

out = pd.DataFrame(rows)
out["rank_mean_ctrl"] = out["mean_expr_ctrl"].map(lambda v: (all_df["mean_ctrl"] > v).sum() + 1)

print("threshold high expr (top5%% mean ctrl): %.6f" % thr_high)
print("n control cells: %d, n genes: %d" % (Xc.shape[0], Xc.shape[1]))
print()
cols = ["gene","symbol","sse","in_true_top20","in_model_top20","false_positive","wrong_sign",
        "mean_expr_ctrl","frac_expr_ctrl","cv_ctrl","rank_mean_ctrl","high_expr_top5pct","housekeeping_like"]
print(out[cols].to_string(index=False))

def summarize(label, sub):
    print("\n--- %s (n=%d) ---" % (label, len(sub)))
    print("high_expr_top5pct: %d" % int(sub["high_expr_top5pct"].sum()))
    print("housekeeping_like (frac>=0.95 & cv<0.5): %d" % int(sub["housekeeping_like"].sum()))
    print("mean frac_expr_ctrl: %.3f" % sub["frac_expr_ctrl"].mean())
    print("mean cv_ctrl: %.3f" % sub["cv_ctrl"].mean())
    print("mean mean_expr_ctrl: %.4f" % sub["mean_expr_ctrl"].mean())
    print("median rank_mean_ctrl: %.0f / %d" % (sub["rank_mean_ctrl"].median(), len(all_df)))

fp = out[out["false_positive"] > 0]
ws = out[out["wrong_sign"] > 0]
summarize("False-positive genes", fp)
summarize("Wrong-sign genes", ws)
summarize("All 25 top genes", out)
summarize("Background (all genes)", all_df.rename(columns={"mean_ctrl":"mean_expr_ctrl","frac_ctrl":"frac_expr_ctrl","cv_ctrl":"cv_ctrl"}).assign(high_expr_top5pct=False, housekeeping_like=False, rank_mean_ctrl=np.nan))

out.to_csv("results/tables/runs/full/combo_diagnosis_gene_followup.csv", index=False)
print("\nWrote results/tables/runs/full/combo_diagnosis_gene_followup.csv")
