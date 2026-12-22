"""Build notebooks 01 and 02 (adapted official CellDISECT tutorials) as .ipynb files.

Run: python scripts/build_notebooks.py
The notebooks read their run settings from environment variables:
  CELLDISECT_RUN_TAG     smoke | pilot | full      (default: smoke)
  CELLDISECT_MAX_EPOCHS  integer number of epochs  (default: 2 for smoke, 10 for pilot, 1000 for full)
  CELLDISECT_SAVE_MODEL  1 (default) or 0 to skip model.save()
Rebuilding overwrites the executed notebooks; re-run them to refresh outputs.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def md(text: str) -> dict:
    lines = text.splitlines()
    return {"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in lines[:-1]] + [lines[-1]] if lines else []}


def code(text: str) -> dict:
    lines = text.strip("\n").splitlines()
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [l + "\n" for l in lines[:-1]] + [lines[-1]] if lines else [],
    }


def notebook(cells: list[dict]) -> dict:
    for i, cell in enumerate(cells):
        cell.setdefault("id", f"cell-{i:02d}")
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3 (celldisect)", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


COMMON_HEADER = '''
import json
import os
import sys
import time
from pathlib import Path

# Resource safety for shared desktops: keep JAX on CPU (CellDISECT runs no JAX compute)
# and never let JAX or PyTorch reserve most of the GPU memory.
os.environ.setdefault("JAX_PLATFORMS", os.environ.get("CELLDISECT_JAX_PLATFORM", "cpu"))
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.15")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scvi
import torch

ROOT = Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

torch.set_float32_matmul_precision("medium")
scvi.settings.seed = 42

RUN_TAG = os.environ.get("CELLDISECT_RUN_TAG", "smoke")
DEFAULT_EPOCHS = {"smoke": 2, "pilot": 10, "full": 1000}.get(RUN_TAG, 2)
MAX_EPOCHS = int(os.environ.get("CELLDISECT_MAX_EPOCHS", DEFAULT_EPOCHS))
# model.save() pickles init_params_, which holds the full predefined embedding dict (~0.9 GB);
# set CELLDISECT_SAVE_MODEL=0 to skip saving on low-RAM machines.
SAVE_MODEL = os.environ.get("CELLDISECT_SAVE_MODEL", "1") == "1"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GPU_MEMORY_FRACTION = float(os.environ.get("CELLDISECT_GPU_MEMORY_FRACTION", "0.5"))
CPU_THREADS = int(os.environ.get("CELLDISECT_CPU_THREADS", "4"))
torch.set_num_threads(max(1, min(CPU_THREADS, os.cpu_count() or 1)))
if DEVICE == "cuda":
    torch.cuda.set_per_process_memory_fraction(GPU_MEMORY_FRACTION, 0)
    _free_b, _total_b = torch.cuda.mem_get_info(0)
    print(f"gpu memory cap: {GPU_MEMORY_FRACTION:.0%} of {_total_b / 1e9:.1f} GB (free now: {_free_b / 1e9:.1f} GB)")
print("cpu threads:", torch.get_num_threads(), "| jax platform:", os.environ.get("JAX_PLATFORMS"))

DATA_DIR = ROOT / "data"
TABLE_DIR = ROOT / "results" / "tables" / "runs" / RUN_TAG
FIG_DIR = ROOT / "results" / "figures" / "runs" / RUN_TAG
CKPT_DIR = ROOT / "checkpoints" / RUN_TAG
for d in (TABLE_DIR, FIG_DIR, CKPT_DIR):
    d.mkdir(parents=True, exist_ok=True)

import celldisect
from celldisect import CellDISECT

print("run tag:", RUN_TAG, "| max_epochs:", MAX_EPOCHS)
print("device:", DEVICE, "| torch:", torch.__version__, "| cuda available:", torch.cuda.is_available())
print("celldisect:", getattr(celldisect, "__version__", "?"), "| scanpy:", sc.__version__, "| scvi-tools:", scvi.__version__)
'''


def notebook01_cells() -> list[dict]:
    cells = []
    cells.append(md("""# Notebook 01 — Basic counterfactual tutorial (Kang PBMC, IFN-beta)

Adapted from the official `CellDISECT_Counterfactual.ipynb` (branch `main`, `celldisect==0.1.7`).
Paper: Megas et al., bioRxiv 2025.06.03.657578 (PREPRINT, not peer reviewed).

**What this notebook does**
1. Loads the Kang PBMC dataset (lupus patients, control vs IFN-beta stimulated).
2. Trains CellDISECT from scratch with the tutorial configuration. Models are saved locally under `checkpoints/<run_tag>/`; the Google Drive pretrained model is not used (so every number here comes from our own run).
3. Predicts the counterfactual: CD14 Mono control cells -> stimulated condition. These stimulated CD14 Mono cells are out-of-distribution (`ood`) in `split_CD14 Mono`.
4. Compares the prediction with the ground truth and with a simple no-change baseline (B0).

**Changes from the official notebook (all documented):** no Colab cells, no Google Drive paths, local save path, epochs from `CELLDISECT_MAX_EPOCHS` / `CELLDISECT_RUN_TAG`, git-friendly output folders, top-20 DE genes chosen by |true log-delta| (the official notebook uses a Wilcoxon DEG list from `rank_genes_groups`).

**Run labels:** `smoke` (2 epochs, smoke test only) · `pilot` (10 epochs, modified pilot) · `full` (tutorial config, up to 1000 epochs with early stopping). Never call a smoke or pilot run a reproduction.
"""))
    cells.append(code(COMMON_HEADER))
    cells.append(code('''
KANG_PATH = DATA_DIR / "kang_normalized_hvg.h5ad"
KANG_DRIVE_ID = "1z8gGKQ6oDoi2blCU2IVihKA38h5fORRp"
print("Kang file present:", KANG_PATH.exists())
if not KANG_PATH.exists():
    try:
        import gdown
        gdown.download(f"https://drive.google.com/uc?export=download&id={KANG_DRIVE_ID}", str(KANG_PATH), quiet=False, fuzzy=True)
    except Exception as exc:
        print("Kang download failed:", repr(exc))
print("Kang file present after download attempt:", KANG_PATH.exists())
'''))
    cells.append(md("""## 1. Load data and prepare raw counts

The file has a `counts` layer. CellDISECT needs raw counts in the main matrix. Empty cells are removed (tutorial step).
If the Google Drive file is not reachable, this notebook records **BLOCKED** and stops; notebook 02 (Norman) does not use this file."""))
    cells.append(code('''
if KANG_PATH.exists():
    adata = sc.read_h5ad(KANG_PATH)
    print(adata)
    print("obs columns:", list(adata.obs.columns))
    print("layers:", list(adata.layers.keys()))
    split_key = "split_CD14 Mono"
    print(adata.obs[split_key].value_counts() if split_key in adata.obs else "split key missing")
    adata.X = adata.layers["counts"].copy()
    adata = adata[adata.X.sum(1) != 0].copy()
    print("after removing empty cells:", adata.shape)
else:
    adata = None
    print("BLOCKED: Kang data is not available. See docs/environment_report.md (UNVERIFIED).")
'''))
    cells.append(md("""## 2. Model configuration (official tutorial values)

`weighted_classifier=True` and `cell_type_included=True` as in the Kang tutorial. `split_key='split_CD14 Mono'` uses the predefined train/valid/ood split."""))
    cells.append(code('''
cats = ["cell_type", "condition"]
arch_dict = {
    "n_layers": 2,
    "n_hidden": 128,
    "n_latent_shared": 32,
    "n_latent_attribute": 32,
    "dropout_rate": 0.1,
    "weighted_classifier": True,
}
train_dict = {
    "batch_size": 256,
    "recon_weight": 20,
    "cf_weight": 0.8,
    "beta": 0.003,
    "clf_weight": 0.05,
    "adv_clf_weight": 0.014,
    "adv_period": 5,
    "n_cf": 1,
    "early_stopping_patience": 6,
    "early_stopping": True,
    "save_best": True,
    "kappa_optimizer2": False,
    "n_epochs_pretrain_ae": 0,
}
plan_kwargs = {
    "lr": 0.003,
    "weight_decay": 0.00005,
    "ensemble_method_cf": True,
    "lr_patience": 5,
    "lr_factor": 0.5,
    "lr_scheduler_metric": "loss_validation",
    "n_epochs_kl_warmup": 10,
}
'''))
    cells.append(code('''
if adata is not None:
    CellDISECT.setup_anndata(
        adata,
        layer="counts",
        categorical_covariate_keys=cats,
        continuous_covariate_keys=[],
        add_cluster_covariate=False,
    )
    model = CellDISECT(
        adata,
        split_key="split_CD14 Mono",
        train_split=["train"],
        valid_split=["valid"],
        test_split=["ood"],
        **arch_dict,
    )
    print(model)
'''))
    cells.append(md("## 3. Train (or reload a saved model from the same run tag)"))
    cells.append(code('''
train_info = {"run_tag": RUN_TAG, "max_epochs": MAX_EPOCHS, "device": DEVICE,
              "torch": torch.__version__, "cuda_available": bool(torch.cuda.is_available())}
if adata is not None:
    save_path = CKPT_DIR / "notebook01_kang"
    if SAVE_MODEL and (save_path / "model.pt").exists():
        model = CellDISECT.load(str(save_path), adata=adata)
        train_info["reloaded"] = True
        print("loaded existing model:", save_path)
    else:
        t0 = time.time()
        model.train(max_epochs=MAX_EPOCHS, **train_dict, plan_kwargs=plan_kwargs)
        train_info["elapsed_seconds"] = time.time() - t0
        hist = getattr(model, "history_", None)
        hist_keys = list(hist.columns) if hasattr(hist, "columns") else (list(hist.keys()) if isinstance(hist, dict) else [])
        train_info["history_columns"] = hist_keys
        loss_key = "elbo_train" if "elbo_train" in hist_keys else ("loss_train" if "loss_train" in hist_keys else None)
        train_info["epochs_run"] = int(len(hist[loss_key])) if loss_key is not None else None
        if train_info["epochs_run"]:
            train_info["seconds_per_epoch"] = train_info["elapsed_seconds"] / train_info["epochs_run"]
        train_info["reloaded"] = False
        if SAVE_MODEL:
            try:
                model.save(str(save_path), overwrite=True)
                train_info["saved"] = True
                print("saved to", save_path)
            except MemoryError:
                train_info["saved"] = False
                train_info["save_error"] = "MemoryError"
                print("WARNING: model.save failed with MemoryError; checkpoint not saved")
        else:
            train_info["saved"] = False
            train_info["save_skipped"] = "CELLDISECT_SAVE_MODEL=0"
        print(f"trained in {train_info['elapsed_seconds']:.1f} s; epochs_run={train_info['epochs_run']}; seconds_per_epoch={train_info.get('seconds_per_epoch')}; saved={train_info.get('saved')}")
    print("model device:", model.module.device)
(TABLE_DIR / "notebook01_train_info.json").write_text(json.dumps(train_info, indent=2, default=str))
'''))
    cells.append(md("""## 4. Counterfactual prediction: CD14 Mono control -> stimulated

`predict_counterfactuals` returns count-scale arrays: source (control), true counterfactual (stimulated), predicted counterfactual. We apply `log1p` (as in the official notebook) and compute:
- Pearson r of mean expression and of the delta (prediction - control), on all genes and on the top-20 genes by |true delta|;
- the same numbers for the no-change baseline B0 (`x_pred = x_ctrl`).

For B0, Pearson r of the delta is undefined (constant zero delta). This shows that the delta correlation has no meaning without a magnitude term."""))
    cells.append(code('''
def to_np(a):
    if a is None:
        return None
    if hasattr(a, "detach"):
        a = a.detach().cpu().numpy()
    return np.asarray(a)


def safe_pearson(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


kang_metrics = None
if adata is not None:
    adata_cd14 = adata[adata.obs["cell_type"] == "CD14 Mono"].copy()
    print("CD14 Mono cells by condition:")
    print(adata_cd14.obs["condition"].value_counts())
    x_ctrl, x_true, x_pred = model.predict_counterfactuals(
        adata_cd14,
        cov_names=["condition"],
        cov_values=["ctrl"],
        cov_values_cf=["stimulated"],
        cats=cats,
        n_samples_from_source=None,
        seed=42,
    )
    xc, xt, xp = to_np(x_ctrl), to_np(x_true), to_np(x_pred)
    print("shapes (ctrl, true, pred):", xc.shape, xt.shape, xp.shape)

    lxc, lxt, lxp = np.log1p(xc), np.log1p(xt), np.log1p(xp)
    cm, tm, pm = lxc.mean(0), lxt.mean(0), lxp.mean(0)
    true_delta = tm - cm
    top20 = np.argsort(-np.abs(true_delta))[:20]

    rows = []
    for method, pred_mean in [("CellDISECT", pm), ("B0_control_no_change", cm)]:
        for gene_set, idx in [("all_genes", np.arange(len(cm))), ("top20_de_by_true_delta", top20)]:
            rows.append({
                "method": method,
                "gene_set": gene_set,
                "n_genes": int(len(idx)),
                "pearson": safe_pearson(pred_mean[idx], tm[idx]),
                "delta_pearson": safe_pearson(pred_mean[idx] - cm[idx], tm[idx] - cm[idx]),
            })
    kang_metrics = pd.DataFrame(rows)
    kang_metrics.to_csv(TABLE_DIR / "notebook01_kang_metrics.csv", index=False)
    display(kang_metrics.round(4))
'''))
    cells.append(md("## 5. Figure: predicted vs true mean expression (top-20 DE genes)"))
    cells.append(code('''
if adata is not None and kang_metrics is not None:
    idx = top20
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(tm[idx], pm[idx], s=25, color="#4C72B0", label="CellDISECT")
    axes[0].scatter(tm[idx], cm[idx], s=25, color="#999999", marker="x", label="B0 no change")
    lims = [min(tm[idx].min(), pm[idx].min(), cm[idx].min()), max(tm[idx].max(), pm[idx].max(), cm[idx].max())]
    axes[0].plot(lims, lims, "--", color="red", alpha=0.5)
    axes[0].set_xlabel("True stimulated mean (log1p)")
    axes[0].set_ylabel("Predicted mean (log1p)")
    axes[0].set_title("Top-20 DE genes: predicted vs true")
    axes[0].legend()
    axes[1].scatter(cm[idx], tm[idx] - cm[idx], s=25, color="#DD8452", label="true delta")
    axes[1].scatter(cm[idx], pm[idx] - cm[idx], s=25, color="#4C72B0", label="predicted delta")
    axes[1].axhline(0, color="black", lw=0.5)
    axes[1].set_xlabel("Control mean (log1p)")
    axes[1].set_ylabel("Delta (log1p)")
    axes[1].set_title("Effect size on top-20 DE genes")
    axes[1].legend()
    plt.tight_layout()
    fig.savefig(FIG_DIR / "notebook01_kang_counterfactual.png", dpi=150)
    plt.close(fig)
    print("saved figure:", FIG_DIR / "notebook01_kang_counterfactual.png")
'''))
    cells.append(md("""## 6. Notes and limits

- This notebook is the **basic** counterfactual tutorial. The main question of this project (seen, unseen single, unseen combo perturbations, and simple baselines) is handled in notebook 02 (Norman) and notebook 03 (independent analysis).
- If the data file was not available, the cells print BLOCKED and the result is UNVERIFIED. Record that in the report.
- Top-20 DE genes here are ranked by |true log-delta|; the official notebook uses a Wilcoxon test list. The numbers are therefore close to, but not identical to, the official notebook's printed values.
"""))
    return cells


def notebook02_cells() -> list[dict]:
    cells = []
    cells.append(md("""# Notebook 02 — Perturbation prediction tutorial (Norman, GenePT embeddings)

Adapted from the official `CellDISECT_Perturbation.ipynb` (branch `main`, `celldisect==0.1.7`).
Paper: Megas et al., bioRxiv 2025.06.03.657578 (PREPRINT, not peer reviewed).

**What this notebook does**
1. Prepares the Norman combinatorial perturbation data with the tutorial steps (in `src/data_prep.py`): label normalisation, GenePT embedding filter, seed-42 split with 5 held-out single + 5 held-out combo perturbations.
2. Trains CellDISECT with the tutorial configuration and saves the model to `checkpoints/<run_tag>/notebook02_norman`.
3. Predicts: 5 unseen single, 5 unseen combo, and 20 random seen perturbations (seed 42).
4. Computes the five tutorial metrics per perturbation (`perturbation_metrics`, top-20 DE genes) and saves tables and figures.
5. Prints a comparison with the authors' tutorial reference output (author-reported, NOT our evidence).

**Changes from the official notebook (all documented):** `wget` replaced by `src/download_data.py`; data steps moved to `src/data_prep.py` with the same logic and seed; no `%load_ext autoreload`; `train_plan_experimental` is not passed (the training plan class does not accept it); local paths; epochs from `CELLDISECT_MAX_EPOCHS` / `CELLDISECT_RUN_TAG`; outputs go to `results/.../runs/<run_tag>/`.

**Run labels:** `smoke` (2 epochs, smoke test only) · `pilot` (10 epochs, modified pilot) · `full` (tutorial config, up to 1000 epochs with early stopping). Only `full` is a tutorial-config run.
"""))
    cells.append(code(COMMON_HEADER + '''

from data_prep import compare_expected, prepare_norman
from evaluation import METRIC_COLS, summarize_metrics
from visualization import plot_scatter_top_de
from celldisect import perturbation_metrics
'''))
    cells.append(md("## 1. Data preparation (official tutorial steps 1.1-1.7)"))
    cells.append(code('''
prep = prepare_norman(DATA_DIR)
adata_train = prep["adata_train"]
adata_eval = prep["adata_eval"]
gene_embeddings = prep["gene_embeddings"]
holdout_single = prep["holdout_single"]
holdout_combo = prep["holdout_combo"]
holdout_perts = prep["holdout_perts"]
train_perts = prep["train_perts"]
eval_perts = prep["eval_perts"]
observed = prep["observed"]

print("\\nComparison with the authors' tutorial output:")
for row in compare_expected(observed):
    got = observed.get(row["check"])
    shown = got if not isinstance(got, list) or len(got) <= 6 else f"list(n={len(got)})"
    expected = row["authors_tutorial"] if not isinstance(got, list) else "list"
    print(f"  {row['check']:34s} got={shown} expected={expected} match={row['match']}")
(TABLE_DIR / "notebook02_data_summary.json").write_text(json.dumps(observed, indent=2, default=str))
'''))
    cells.append(md("""## 2. Model setup (official tutorial values, unchanged)

`cats = ['perturbation']`; embeddings from `adata.uns['pert_embeddings']`; delimiter `+`; control embedding = zeros."""))
    cells.append(code('''
perturbation_key = "perturbation"
control_label = "ctrl"
DELIMITER = "+"
cats = [perturbation_key]

arch_dict = {
    "n_layers": 2,
    "n_hidden": 128,
    "n_latent_shared": 32,
    "n_latent_attribute": 32,
    "dropout_rate": 0.1,
    "weighted_classifier": False,
}
train_dict = {
    "batch_size": 256,
    "recon_weight": 20,
    "cf_weight": 0.8,
    "beta": 0.003,
    "clf_weight": 0.05,
    "adv_clf_weight": 0.014,
    "adv_period": 5,
    "n_cf": 1,
    "early_stopping_patience": 6,
    "early_stopping": True,
    "save_best": True,
    "kappa_optimizer2": False,
    "n_epochs_pretrain_ae": 0,
}
plan_kwargs = {
    "lr": 0.003,
    "weight_decay": 0.00005,
    "ensemble_method_cf": True,
    "lr_patience": 5,
    "lr_factor": 0.5,
    "lr_scheduler_metric": "loss_validation",
    "n_epochs_kl_warmup": 10,
}

CellDISECT.setup_anndata(
    adata_train,
    layer="counts",
    categorical_covariate_keys=cats,
    continuous_covariate_keys=[],
    perturbation_key=perturbation_key,
    perturbation_embedding_key="pert_embeddings",
    perturbation_combination_delimiter=DELIMITER,
)
model = CellDISECT(adata_train, **arch_dict)
print(model)
'''))
    cells.append(md("## 3. Train (or reload a saved model from the same run tag)"))
    cells.append(code('''
train_info = {"run_tag": RUN_TAG, "max_epochs": MAX_EPOCHS, "device": DEVICE,
              "torch": torch.__version__, "cuda_available": bool(torch.cuda.is_available()),
              "gpu_memory_fraction": GPU_MEMORY_FRACTION if DEVICE == "cuda" else None,
              "jax_platform": os.environ.get("JAX_PLATFORMS")}
if DEVICE == "cuda":
    props = torch.cuda.get_device_properties(0)
    train_info["gpu_name"] = props.name
    train_info["gpu_vram_gb"] = round(props.total_memory / 1e9, 2)
save_path = CKPT_DIR / "notebook02_norman"
if SAVE_MODEL and (save_path / "model.pt").exists():
    model = CellDISECT.load(str(save_path), adata=adata_train)
    train_info["reloaded"] = True
    print("loaded existing model:", save_path)
else:
    t0 = time.time()
    model.train(max_epochs=MAX_EPOCHS, **train_dict, plan_kwargs=plan_kwargs)
    train_info["elapsed_seconds"] = time.time() - t0
    hist = getattr(model, "history_", None)
    cols = list(hist.columns) if hasattr(hist, "columns") else (list(hist.keys()) if isinstance(hist, dict) else [])
    train_info["history_columns"] = cols
    loss_key = "elbo_train" if "elbo_train" in cols else ("loss_train" if "loss_train" in cols else None)
    if loss_key is not None:
        train_info["epochs_run"] = int(len(hist[loss_key]))
        if train_info["epochs_run"]:
            train_info["seconds_per_epoch"] = train_info["elapsed_seconds"] / train_info["epochs_run"]
    train_info["reloaded"] = False
    if SAVE_MODEL:
        try:
            model.save(str(save_path), overwrite=True)
            train_info["saved"] = True
            print("saved to", save_path)
        except MemoryError:
            train_info["saved"] = False
            train_info["save_error"] = "MemoryError"
            print("WARNING: model.save failed with MemoryError; checkpoint not saved")
    else:
        train_info["saved"] = False
        train_info["save_skipped"] = "CELLDISECT_SAVE_MODEL=0"
    print(f"trained in {train_info['elapsed_seconds']:.1f} s; epochs_run={train_info.get('epochs_run')}; "
          f"seconds_per_epoch={train_info.get('seconds_per_epoch')}; saved={train_info.get('saved')}")
(TABLE_DIR / "notebook02_train_info.json").write_text(json.dumps(train_info, indent=2, default=str))
print(json.dumps(train_info, indent=2, default=str))
'''))
    cells.append(md("""## 4. Predictions for the evaluated perturbations

`new_embeddings` provides GenePT embeddings of the atomic genes of the held-out perturbations. The source is the control group (`ctrl`); 500 control cells are sampled (tutorial value), `seed=0` (the API default; the tutorial does not pass a seed). `x_true` uses all real cells of the perturbation."""))
    cells.append(code('''
new_embs = {}
for p in holdout_perts:
    for g in p.split(DELIMITER):
        if g not in new_embs:
            new_embs[g] = gene_embeddings[g]
print("atomic embeddings supplied for unseen perturbations:", len(new_embs), sorted(new_embs))

t0 = time.time()
results = model.predict_perturbations(
    adata_eval,
    perturbations=eval_perts,
    source_perturbation=control_label,
    cats=cats,
    perturbation_key=perturbation_key,
    new_embeddings=new_embs,
    n_samples_from_source=500,
    batch_size=256,
)
print(f"predictions for {len(results)} perturbations in {time.time() - t0:.1f} s")
for p in eval_perts[:2]:
    xc, xt, xp = results[p]
    print(p, "shapes:", tuple(xc.shape), None if xt is None else tuple(xt.shape), tuple(xp.shape))
'''))
    cells.append(md("## 5. Per-perturbation metrics (official `perturbation_metrics`, top-20 DE genes)"))
    cells.append(code('''
def to_np(a):
    if a is None:
        return None
    if hasattr(a, "detach"):
        a = a.detach().cpu().numpy()
    return np.asarray(a)

records = []
for pert, (x_ctrl_i, x_true_i, x_pred_i) in results.items():
    if x_true_i is None:
        print("no ground truth for", pert)
        continue
    m = perturbation_metrics(to_np(x_pred_i), to_np(x_true_i), to_np(x_ctrl_i), top_n_de=20)
    m["perturbation"] = pert
    m["split"] = "unseen" if pert in holdout_perts else "seen"
    m["type"] = "combo" if DELIMITER in pert else "single"
    m["n_true_cells"] = int(len(x_true_i))
    records.append(m)

metrics_df = pd.DataFrame(records).set_index("perturbation")
cols = ["split", "type", "n_true_cells"] + [c for c in METRIC_COLS if c in metrics_df.columns]
metrics_df = metrics_df[cols]
metrics_df.to_csv(TABLE_DIR / "notebook02_metrics_model.csv")
print(f"metrics computed for {len(metrics_df)} perturbations")
print(metrics_df.round(4).to_string())
'''))
    cells.append(md("## 6. Grouped summary: seen vs unseen, single vs combo"))
    cells.append(code('''
summary = summarize_metrics(metrics_df.reset_index(), group_cols=("split", "type"))
summary.to_csv(TABLE_DIR / "notebook02_metrics_grouped.csv", index=False)
show_cols = ["split", "type", "n_unique_perts"] + [f"{c}_mean" for c in METRIC_COLS] + [f"{c}_median" for c in ["pearson_delta", "top20_de_cosine"]]
print(summary[show_cols].round(4).to_string(index=False))
split_summary = summarize_metrics(metrics_df.reset_index(), group_cols=("split",))
split_summary.to_csv(TABLE_DIR / "notebook02_metrics_grouped_by_split.csv", index=False)
print()
print(split_summary[["split", "n_unique_perts"] + [f"{c}_mean" for c in METRIC_COLS]].round(4).to_string(index=False))
'''))
    cells.append(md("## 7. Reference values from the authors' tutorial run (author-reported, NOT our evidence)\n\nUsed only as a sanity check for order of magnitude. A full run on our Linux GPU may differ."))
    cells.append(code('''
authors = pd.DataFrame([
    {"split": "seen", "n": 20, "pearson_mean": 0.9869, "pearson_delta": 0.3944, "mse": 0.0083, "top20_de_pearson": 0.9436, "top20_de_cosine": 0.7186},
    {"split": "unseen", "n": 10, "pearson_mean": 0.9856, "pearson_delta": 0.1521, "mse": 0.0096, "top20_de_pearson": 0.9362, "top20_de_cosine": 0.6096},
])
print("Authors' tutorial output (Colab GPU, early stop at epoch 568, 1h25m46s):")
print(authors.round(4).to_string(index=False))
ours = split_summary[["split", "n_unique_perts"] + [f"{c}_mean" for c in METRIC_COLS]].copy()
ours = ours.rename(columns={"n_unique_perts": "n"})
for c in METRIC_COLS:
    ours[c] = ours[f"{c}_mean"]
ours = ours[["split", "n"] + METRIC_COLS]
print(f"\\nOur run (run_tag={RUN_TAG}, epochs={train_info.get('epochs_run')}, reloaded={train_info.get('reloaded')}):")
print(ours.round(4).to_string(index=False))
ours.to_csv(TABLE_DIR / "notebook02_metrics_by_split_model.csv", index=False)
'''))
    cells.append(md("## 8. Figures"))
    cells.append(code('''
examples = []
seen_single = [p for p in eval_perts if p not in holdout_perts and DELIMITER not in p]
seen_combo = [p for p in eval_perts if p not in holdout_perts and DELIMITER in p]
if seen_single:
    examples.append(("seen_single", seen_single[0]))
if seen_combo:
    examples.append(("seen_combo", seen_combo[0]))
if holdout_single:
    examples.append(("unseen_single", holdout_single[0]))
if holdout_combo:
    examples.append(("unseen_combo", holdout_combo[0]))
for label, pert in examples:
    xc, xt, xp = results[pert]
    if xt is None:
        continue
    out = FIG_DIR / f"notebook02_scatter_{label}_{pert.replace('+', '_')}.png"
    plot_scatter_top_de(xp, xt, xc, f"{label}: {pert}", out)
    print("saved:", out.name)

plot_metrics = ["pearson_delta", "top20_de_pearson", "top20_de_cosine", "mse"]
fig, axes = plt.subplots(1, len(plot_metrics), figsize=(5 * len(plot_metrics), 4))
for ax, metric in zip(axes, plot_metrics):
    for split in ["seen", "unseen"]:
        sub = metrics_df[metrics_df["split"] == split][metric].dropna()
        if len(sub):
            ax.hist(sub, bins=15, alpha=0.6, label=split)
    ax.set_title(metric)
    ax.set_xlabel(metric)
    ax.set_ylabel("count")
    ax.legend()
plt.suptitle(f"Seen vs unseen ({RUN_TAG} run)", y=1.02)
plt.tight_layout()
fig.savefig(FIG_DIR / "notebook02_hist_seen_unseen.png", dpi=150)
plt.close(fig)

metric_to_plot = "pearson_delta"
df_sorted = metrics_df.sort_values(metric_to_plot, ascending=False)
color_map = {("seen", "single"): "#4C72B0", ("seen", "combo"): "#8172B2", ("unseen", "single"): "#DD8452", ("unseen", "combo"): "#E24A33"}
fig, ax = plt.subplots(figsize=(max(10, len(df_sorted) * 0.4), 5))
ax.bar(range(len(df_sorted)), df_sorted[metric_to_plot], color=[color_map[(s, t)] for s, t in zip(df_sorted["split"], df_sorted["type"])])
ax.set_xticks(range(len(df_sorted)))
ax.set_xticklabels(df_sorted.index, rotation=90, fontsize=7)
ax.set_ylabel(metric_to_plot)
ax.set_title(f"{metric_to_plot} per perturbation ({RUN_TAG} run)\\nblue=seen/single purple=seen/combo orange=unseen/single red=unseen/combo")
plt.tight_layout()
fig.savefig(FIG_DIR / "notebook02_bar_pearson_delta.png", dpi=150)
plt.close(fig)
print("saved summary figures in", FIG_DIR)
'''))
    cells.append(md("""## 9. Notes

- Numbers in the tables under `results/tables/runs/<run_tag>/` come from our run with the tag shown above. Only tag `full` with early stopping is a tutorial-config run.
- The official tutorial also shows UMAP/latent views and learned embedding inspection. They are not needed for the research question; see notebook 03 for the independent analysis (baselines B0-B3, failure cases, effect-size check).
"""))
    return cells


def notebook03_cells() -> list[dict]:
    cells = []
    cells.append(md("""# Notebook 03 — Independent analysis

**Question:** How does CellDISECT's counterfactual prediction performance vary across seen, unseen single-gene, and unseen combinatorial perturbations, and what limitations become visible when predictions are compared with simple reference baselines?

**Inputs**
- Model metrics from notebook 02 for the same run tag: `results/tables/runs/<tag>/notebook02_metrics_model.csv`.
- Norman data via `src/data_prep.py` (same split and seed 42).
- Saved model `checkpoints/<tag>/notebook02_norman` for the effect-size check.

**Settings:** `CELLDISECT_RUN_TAG` selects the run folder (default `smoke`). Use tag `full` for reported numbers (pilot = modified pilot, smoke = smoke test only).

**Baselines (protocol section 7)**
- `B0_control`: predict no change (`x_pred = x_ctrl`).
- `B1_mean_delta`: add the mean training perturbation delta (log1p space).
- `B2_random_delta`: add the delta of one random training perturbation of the same type (5 draws; we report the mean over draws per perturbation).
- `B3_additive`: combos only: add the training single-gene deltas of the two components (held-out or non-training components use the mean training single delta). No B3 rows are made for single perturbations; compare singles with B1.
- `B2_random_delta` draws 5 training perturbations of the same type per evaluated perturbation, with fixed seeds; we report the mean over the 5 draws.

All baselines use the same metric function (`celldisect.perturbation_metrics`), the same 500 source control cells as the model (Python `random.seed(0)` + `random.sample`, like `predict_perturbations`), and the same true cells as the model evaluation. Baseline predictions are built in log1p space and passed through expm1 so that the metric applies `log1p` exactly as it does for the model outputs.

**Statistical note:** the unseen groups have 5 perturbations each. We report all values and simple summaries. We do not run significance tests on n=5.
"""))
    cells.append(code(COMMON_HEADER + '''

from celldisect import perturbation_metrics
from data_prep import prepare_norman
from evaluation import (
    METRIC_COLS,
    baseline_predictions,
    perturbation_log_means,
    summarize_metrics,
)
from visualization import (
    COLORS as METHOD_COLORS,
    plot_effect_size,
    plot_method_bars,
    plot_metric_boxplots,
)
'''))
    cells.append(md("## 1. Load model metrics and data split (same seed-42 split as notebook 02)"))
    cells.append(code('''
model_metrics_path = TABLE_DIR / "notebook02_metrics_model.csv"
if not model_metrics_path.exists():
    raise FileNotFoundError(f"Run notebook 02 with CELLDISECT_RUN_TAG={RUN_TAG} first: {model_metrics_path}")
model_df = pd.read_csv(model_metrics_path)
print("model metrics rows:", len(model_df))
print(model_df.groupby(["split", "type"]).size())

prep = prepare_norman(DATA_DIR)
adata_eval = prep["adata_eval"]
adata_train = prep["adata_train"]
gene_embeddings = prep["gene_embeddings"]
holdout_perts = prep["holdout_perts"]
train_perts = prep["train_perts"]
eval_perts = prep["eval_perts"]

# metric column check (the independent metric implementation is cross-checked against the official
# function in tests/test_metrics.py)
assert all(c in model_df.columns for c in METRIC_COLS), model_df.columns.tolist()
model_df["method"] = "CellDISECT"
'''))
    cells.append(md("## 2. Model metrics by group (seen/unseen x single/combo)"))
    cells.append(code('''
summary = summarize_metrics(model_df, group_cols=("split", "type"))
summary.to_csv(TABLE_DIR / "notebook03_model_grouped.csv", index=False)
show = ["split", "type", "n_unique_perts"] + [f"{c}_mean" for c in METRIC_COLS] + [f"{c}_median" for c in ("pearson_delta", "top20_de_cosine")]
print(summary[show].round(4).to_string(index=False))

plot_metric_boxplots(
    model_df,
    FIG_DIR / "notebook03_model_metrics_by_group.png",
    method="CellDISECT",
    title=f"Model metrics by group ({RUN_TAG} run)",
)
print("saved figure: notebook03_model_metrics_by_group.png")
'''))
    cells.append(md("## 3. Reference baselines B0-B3 on the same perturbations"))
    cells.append(code('''
baselines_long = baseline_predictions(
    adata_eval,
    holdout_perts=holdout_perts,
    train_perts=train_perts,
    eval_perts=eval_perts,
    n_source=500,
    seed=0,
    metric_fn=perturbation_metrics,
    top_n_de=20,
    n_random_draws=5,
)
baselines_long.to_csv(TABLE_DIR / "notebook03_baselines_long.csv", index=False)
print("baseline rows:", len(baselines_long))
print(baselines_long.groupby(["baseline", "split", "type"]).size().to_string())

# one row per perturbation and baseline (B2 = mean over the 5 random draws)
b2 = baselines_long[baselines_long.baseline == "B2_random_delta"].groupby(["perturbation", "split", "type"], as_index=False)[METRIC_COLS].mean()
b2["baseline"] = "B2_random_delta(mean_of_5)"
only0 = baselines_long[baselines_long.baseline.isin(["B0_control", "B1_mean_delta", "B3_additive"])]
baselines_wide = pd.concat([only0, b2], ignore_index=True)
baselines_wide.to_csv(TABLE_DIR / "notebook03_baselines_wide.csv", index=False)
print(baselines_wide.groupby("baseline").size())
'''))
    cells.append(md("## 4. Model vs baselines: group means and win counts"))
    cells.append(code('''
# combined long table: model + baselines, one row per (method, perturbation)
model_wide = model_df[["perturbation", "split", "type"] + METRIC_COLS].copy()
model_wide["baseline"] = "CellDISECT"
combined = pd.concat([model_wide, baselines_wide], ignore_index=True)
combined.to_csv(TABLE_DIR / "notebook03_combined_per_perturbation.csv", index=False)

agg = combined.groupby(["baseline", "split", "type"], as_index=False)[METRIC_COLS].mean()
agg = agg.rename(columns={c: f"{c}_mean" for c in METRIC_COLS})
counts = combined.groupby(["baseline", "split", "type"], as_index=False).size().rename(columns={"size": "n_perts"})
agg = agg.merge(counts, on=["baseline", "split", "type"], how="left")
agg.to_csv(TABLE_DIR / "notebook03_method_comparison.csv", index=False)
for metric in ["pearson_delta", "top20_de_cosine", "mse", "top20_de_pearson", "pearson_mean"]:
    piv = agg.pivot_table(index=["split", "type"], columns="baseline", values=f"{metric}_mean")
    print(f"\\nMean {metric} by method:")
    print(piv.round(4).to_string())

# win counts: model better than each baseline per metric (higher is better except mse)
models = model_df.set_index("perturbation")
win_rows = []
for base_name in ["B0_control", "B1_mean_delta", "B2_random_delta(mean_of_5)", "B3_additive"]:
    b = baselines_wide[baselines_wide.baseline == base_name].set_index("perturbation")
    common = models.index.intersection(b.index)
    for metric, higher_better in [("pearson_delta", True), ("top20_de_cosine", True), ("mse", False)]:
        mvals = models.loc[common, metric].astype(float)
        bvals = b.loc[common, metric].astype(float)
        valid = mvals.notna() & bvals.notna()
        if valid.sum() == 0:
            win_rows.append({"baseline": base_name, "metric": metric, "n_compared": 0, "model_wins": 0, "model_win_rate": np.nan, "note": "all baseline values NaN"})
            continue
        wins = (mvals[valid] > bvals[valid]) if higher_better else (mvals[valid] < bvals[valid])
        win_rows.append({"baseline": base_name, "metric": metric, "n_compared": int(valid.sum()), "model_wins": int(wins.sum()), "model_win_rate": float(wins.mean()), "note": f"{(~valid).sum()} NaN excluded"})
win_df = pd.DataFrame(win_rows)
win_df.to_csv(TABLE_DIR / "notebook03_win_counts.csv", index=False)
print("\\nWin counts (model better than baseline):")
print(win_df.to_string(index=False))
'''))
    cells.append(md("## 5. Models vs baselines: figures"))
    cells.append(code('''
show_methods = ["CellDISECT", "B0_control", "B1_mean_delta", "B3_additive"]
plot_method_bars(
    agg,
    FIG_DIR / "notebook03_model_vs_baselines.png",
    metrics=("pearson_delta", "top20_de_cosine", "mse"),
    methods=show_methods,
    title=f"CellDISECT vs simple baselines ({RUN_TAG} run); lower mse is better",
)
print("saved figure: notebook03_model_vs_baselines.png")

# per-perturbation view for unseen perturbations and for combos (model vs B1 vs B3)
fig, axes = plt.subplots(1, 2, figsize=(16, 5), sharey=False)
for ax, (title, mask_fn) in zip(axes, [
    ("Unseen perturbations", lambda d: d.split == "unseen"),
    ("Combinatorial perturbations (seen+unseen)", lambda d: d.type == "combo"),
]):
    sub = combined[mask_fn(combined) & combined.baseline.isin(["CellDISECT", "B1_mean_delta", "B3_additive"])]
    perts = sorted(sub.perturbation.unique(), key=lambda p: (p in holdout_perts, p))
    xpos = np.arange(len(perts))
    for j, method in enumerate(["CellDISECT", "B1_mean_delta", "B3_additive"]):
        vals = []
        for p in perts:
            sel = sub[(sub.perturbation == p) & (sub.baseline == method)]["pearson_delta"]
            vals.append(float(sel.mean()) if len(sel) else np.nan)
        ax.plot(xpos + (j - 1) * 0.24, vals, marker="o", linestyle="", label=method, color=METHOD_COLORS[method])
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(xpos)
    ax.set_xticklabels(perts, rotation=75, fontsize=7)
    ax.set_ylabel("pearson_delta")
    ax.set_title(title + " (B3: combos only)")
    ax.legend(fontsize=8)
plt.suptitle(f"pearson_delta per perturbation: model vs baselines ({RUN_TAG} run)", y=1.02)
plt.tight_layout()
fig.savefig(FIG_DIR / "notebook03_pearson_delta_per_perturbation.png", dpi=150)
plt.close(fig)
print("saved figure: notebook03_pearson_delta_per_perturbation.png")
'''))
    cells.append(md("## 6. Failure analysis: where does the model lose to a simple baseline?"))
    cells.append(code('''
# per-perturbation delta characteristics (from log1p means)
log_means = perturbation_log_means(adata_eval)
ctrl_log = log_means["ctrl"]
char_rows = []
for p in eval_perts:
    d = log_means[p] - ctrl_log
    chars = p.split("+")
    emb_norm = float(np.linalg.norm(sum(gene_embeddings[g] for g in chars)))
    char_rows.append({
        "perturbation": p,
        "split": "unseen" if p in holdout_perts else "seen",
        "type": "combo" if "+" in p else "single",
        "n_true_cells": int((adata_eval.obs["perturbation"].astype(str) == p).sum()),
        "true_delta_l2": float(np.linalg.norm(d)),
        "true_delta_top20_l2": float(np.linalg.norm(np.sort(np.abs(d))[::-1][:20])),
        "n_genes_absdelta_gt_0.1": int((np.abs(d) > 0.1).sum()),
        "n_genes_absdelta_gt_0.25": int((np.abs(d) > 0.25).sum()),
        "embedding_l2": emb_norm,
        "component_is_training_single": all(g in set(q for q in train_perts if "+" not in q) for g in chars),
    })
chars_df = pd.DataFrame(char_rows).set_index("perturbation")

b1 = baselines_wide[baselines_wide.baseline == "B1_mean_delta"].set_index("perturbation")
b3 = baselines_wide[baselines_wide.baseline == "B3_additive"].set_index("perturbation")
b0 = baselines_wide[baselines_wide.baseline == "B0_control"].set_index("perturbation")
fail = chars_df.join(models[["pearson_delta", "top20_de_cosine", "mse"]].rename(columns={"pearson_delta": "model_pearson_delta", "top20_de_cosine": "model_top20_de_cosine", "mse": "model_mse"}))
fail["B1_pearson_delta"] = b1["pearson_delta"]
fail["B3_pearson_delta"] = b3["pearson_delta"]
fail["model_minus_B1_pearson_delta"] = fail["model_pearson_delta"] - fail["B1_pearson_delta"]
fail["model_minus_B3_pearson_delta"] = fail["model_pearson_delta"] - fail["B3_pearson_delta"]
fail["B0_pearson_delta"] = b0["pearson_delta"]
fail = fail.sort_values("model_pearson_delta")
fail.to_csv(TABLE_DIR / "notebook03_failure_analysis.csv")
print("B3_pearson_delta and model_minus_B3_pearson_delta are NaN for single perturbations (B3 applies to combos only).")
print("Worst perturbations by model pearson_delta (NaN = undefined):")
print(fail.head(10).round(4).to_string())

print("\\nPerturbations (combos) where CellDISECT is worse than B1_mean_delta or B3_additive on pearson_delta:")
lose = fail[(fail["model_minus_B1_pearson_delta"] < 0) | (fail["model_minus_B3_pearson_delta"] < 0)]
print(lose[["split", "type", "n_true_cells", "model_pearson_delta", "B1_pearson_delta", "B3_pearson_delta"]].round(4).to_string())

print()
print("Spearman correlation across all evaluated perturbations (descriptive only, n=30):")
corr_cols = ["n_true_cells", "true_delta_l2", "n_genes_absdelta_gt_0.1", "embedding_l2", "model_pearson_delta", "B1_pearson_delta"]
print(fail[corr_cols].corr(method="spearman").round(3).to_string())
'''))
    cells.append(md("## 7. Effect-size check: does the model shrink or inflate the predicted effect?"))
    cells.append(code('''
ckpt_path = CKPT_DIR / "notebook02_norman"
if not (ckpt_path / "model.pt").exists():
    print("model checkpoint not found; skipping effect-size check:", ckpt_path)
    effect_df = None
else:
    model_loaded = CellDISECT.load(str(ckpt_path), adata=adata_train)
    new_embs = {}
    for p in holdout_perts:
        for g in p.split("+"):
            new_embs.setdefault(g, gene_embeddings[g])
    preds = model_loaded.predict_perturbations(
        adata_eval, perturbations=eval_perts, source_perturbation="ctrl", cats=["perturbation"],
        perturbation_key="perturbation", new_embeddings=new_embs, n_samples_from_source=500, batch_size=256,
    )
    def to_np(a):
        if hasattr(a, "detach"):
            a = a.detach().cpu().numpy()
        return np.asarray(a)
    eff_rows = []
    for p in eval_perts:
        xc, xt, xp = preds[p]
        if xt is None:
            continue
        cm = np.log1p(to_np(xc)).mean(0)
        tm = np.log1p(to_np(xt)).mean(0)
        pm = np.log1p(to_np(xp)).mean(0)
        d_true, d_pred = tm - cm, pm - cm
        eff_rows.append({
            "perturbation": p,
            "split": "unseen" if p in holdout_perts else "seen",
            "type": "combo" if "+" in p else "single",
            "true_delta_l2": float(np.linalg.norm(d_true)),
            "pred_delta_l2": float(np.linalg.norm(d_pred)),
            "delta_norm_ratio_model": float(np.linalg.norm(d_pred) / (np.linalg.norm(d_true) + 1e-12)),
        })
    effect_df = pd.DataFrame(eff_rows)
    # Same sampled 500-control-cell anchor as the model and src/evaluation.py
    ctrl_sample_log = np.log1p(to_np(preds[eval_perts[0]][0])).mean(0)
    # B1 delta norm (mean training delta) and B3 delta norm for combos
    b1_delta = np.mean([log_means[q] - ctrl_sample_log for q in train_perts], axis=0)
    train_single = [q for q in train_perts if "+" not in q]
    mean_single_delta = np.mean([log_means[q] - ctrl_sample_log for q in train_single], axis=0)
    extra = []
    for p in effect_df.perturbation:
        ratio_b1 = float(np.linalg.norm(b1_delta) / (effect_df.loc[effect_df.perturbation == p, "true_delta_l2"].iloc[0] + 1e-12))
        d3 = None
        if "+" in p:
            d3 = np.zeros_like(b1_delta)
            for g in p.split("+"):
                d3 = d3 + (log_means[g] - ctrl_sample_log if g in train_single else mean_single_delta)
        extra.append({"perturbation": p, "delta_norm_ratio_B1": ratio_b1, "delta_norm_ratio_B3": (float(np.linalg.norm(d3) / (effect_df.loc[effect_df.perturbation == p, "true_delta_l2"].iloc[0] + 1e-12)) if d3 is not None else np.nan)})
    effect_df = effect_df.merge(pd.DataFrame(extra), on="perturbation")
    effect_df.to_csv(TABLE_DIR / "notebook03_effect_size.csv", index=False)
    print(effect_df.groupby(["split", "type"])[["delta_norm_ratio_model", "delta_norm_ratio_B1", "delta_norm_ratio_B3"]].agg(["mean", "median", "min", "max"]).round(3).to_string())
    plot_effect_size(effect_df, FIG_DIR / "notebook03_effect_size_ratio.png", title=f"Effect-size ratio (1 = correct size); {RUN_TAG} run")
    print("saved figure: notebook03_effect_size_ratio.png")
'''))
    cells.append(md("## 8. The pearson_mean trap"))
    cells.append(code('''
print("Mean pearson_mean by method and group (no-change baseline B0 also scores high):")
piv = agg.pivot_table(index=["split", "type"], columns="baseline", values="pearson_mean_mean")
print(piv.round(4).to_string())
print("\\nMean pearson_delta by method and group (NaN for B0: constant zero delta):")
piv2 = agg.pivot_table(index=["split", "type"], columns="baseline", values="pearson_delta_mean")
print(piv2.round(4).to_string())
'''))
    cells.append(md("## 9. Machine-readable summary for the report"))
    cells.append(code('''
summary_json = {
    "run_tag": RUN_TAG,
    "is_full_tutorial_config": RUN_TAG == "full",
    "n_eval_perts": len(eval_perts),
    "groups": {
        "seen_single": len([p for p in eval_perts if p not in holdout_perts and "+" not in p]),
        "seen_combo": len([p for p in eval_perts if p not in holdout_perts and "+" in p]),
        "unseen_single": len(holdout_perts) - len([p for p in holdout_perts if "+" in p]),
        "unseen_combo": len([p for p in holdout_perts if "+" in p]),
    },
    "model_group_means": summary[["split", "type", "n_unique_perts"] + [f"{c}_mean" for c in METRIC_COLS]].round(6).to_dict(orient="records"),
    "method_group_means": agg.round(6).to_dict(orient="records"),
    "win_counts": win_df.to_dict(orient="records"),
}
if effect_df is not None:
    summary_json["effect_size_group_means"] = (
        effect_df.groupby(["split", "type"])[["delta_norm_ratio_model", "delta_norm_ratio_B1", "delta_norm_ratio_B3"]]
        .mean().round(6).reset_index().to_dict(orient="records")
    )
(TABLE_DIR / "notebook03_summary.json").write_text(json.dumps(summary_json, indent=2, default=str))
print("saved:", TABLE_DIR / "notebook03_summary.json")
'''))
    cells.append(md("""## 10. Notes and limits

- Unseen groups have n=5 perturbations each. Group means hide large per-perturbation differences; read the per-perturbation tables.
- B0 `pearson_delta` is NaN by construction (zero delta has no correlation). Comparing the model to B0 on `pearson_delta` is not possible; compare it on `mse` and `top20_de_cosine` instead, and compare model to B1/B3 on `pearson_delta`.
- B3 uses the observed training single-gene deltas. It is not a neural model. B3 is defined for combos only; its columns are NaN for single perturbations (compare singles with B1). A model that does not beat B3 on unseen combos has not shown a benefit from its learned decoder for that task.
- The baselines sample the same 500 source control cells as the model (Python `random.seed(0)` + `random.sample`, matching `predict_perturbations` default `seed=0`). B2 uses 5 fixed per-perturbation draws of training perturbations of the same type.
- Correlations across 30 perturbations are descriptive. Do not treat them as hypothesis tests.
"""))
    return cells


def main() -> None:
    nb_dir = ROOT / "notebooks"
    nb_dir.mkdir(parents=True, exist_ok=True)
    for name, cells in [
        ("01_basic_counterfactual_tutorial.ipynb", notebook01_cells()),
        ("02_perturbation_prediction_tutorial.ipynb", notebook02_cells()),
        ("03_independent_analysis.ipynb", notebook03_cells()),
    ]:
        path = nb_dir / name
        path.write_text(json.dumps(notebook(cells), indent=1), encoding="utf-8")
        print("wrote", path, f"({len(cells)} cells)")


if __name__ == "__main__":
    main()
