# Notebook 01 (Kang PBMC): plan and run steps

Status: 2026-12-22. Done on the Linux machine on 2026-12-21: the Kang file was downloaded by a separate route (544,912,376 bytes, SHA256 `f04d4d31...`) after `gdown --kang` failed on gdown 7.0.0 (`fuzzy` keyword), and notebook 01 ran on tag `full` (early stop at epoch 390, 865.11 s, 2.22 s/epoch, `saved: true`). Results: `results/tables/runs/full/notebook01_*` and `results/figures/runs/full/notebook01_kang_counterfactual.png`. This file stays for a rerun.
Evidence labels: PASSED / FAILED / UNVERIFIED / BLOCKED.

## 1. Check if the Google Drive file is reachable

The tutorial file is Google Drive id `1z8gGKQ6oDoi2blCU2IVihKA38h5fORRp`. The target is `data/kang_normalized_hvg.h5ad`.

On the Linux machine (env `celldisect` active, `cd ~/work/CellDISECT-Research-Exploration`):

### 1.1 Quick HTTP check

Look for HTTP 200. An HTML page with "Quota exceeded" or "Sign in" means the file is not reachable.

```bash
curl -sIL "https://drive.google.com/uc?export=download&id=1z8gGKQ6oDoi2blCU2IVihKA38h5fORRp" | head -n 20
```

### 1.2 Real download with the project script

It uses `gdown` 7.0.0 from the lock and prints a clear result. It also writes the Kang checksum into `data/CHECKSUMS.md`.

```bash
python src/download_data.py --data-dir data --kang
```

Look for `present: data/kang_normalized_hvg.h5ad`.
If it prints `Kang file NOT available: record as UNVERIFIED/BLOCKED`, the file is blocked from this machine.

### 1.3 Check the file is a valid h5ad, not an HTML error page

```bash
ls -lh data/kang_normalized_hvg.h5ad
python -c "import h5py; f=h5py.File('data/kang_normalized_hvg.h5ad','r'); print(list(f.keys()))"
python -c "import anndata as ad; a=ad.read_h5ad('data/kang_normalized_hvg.h5ad', backed='r'); print(a.shape); print(list(a.obs.columns)); print(list(a.layers.keys()))"
```

Expected: shape about 13,576 cells x 5,000 genes; `cell_type` and `condition` in `obs`; a `split_CD14 Mono` column; `counts` in `layers`.

### 1.4 Free disk

The notebook makes a dense copy of `counts` (about 13,576 x 5,000 floats, about 280 MB). That is much smaller than Norman. Check `df -h .` and `free -h` first.

If the file is reachable, keep a copy. The notebook also tries the download itself (same id, `gdown`) if the file is missing. If the file is still missing, it prints `BLOCKED` and stops.

## 2. Run notebook 01

It trains from scratch (the Google Drive pretrained model is not used). Settings: `weighted_classifier=True`, `cell_type_included=True`, split `split_CD14 Mono` (train/valid/ood), up to 1000 epochs, early stopping patience 6. This is a different config from notebook 02, so its seconds per epoch must be measured first.

Use tmux. Start with a short smoke or pilot on the shared GPU, then the full run only after the time estimate and your approval.

```bash
tmux new -s celldisect_kang
```

Inside tmux:

```bash
cd ~/work/CellDISECT-Research-Exploration
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate celldisect
export CELLDISECT_RUN_TAG=pilot
export CELLDISECT_MAX_EPOCHS=10
export CELLDISECT_GPU_MEMORY_FRACTION=0.5
export CELLDISECT_CPU_THREADS=4
mkdir -p logs
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=86400 notebooks/01_basic_counterfactual_tutorial.ipynb 2>&1 | tee logs/pilot_notebook01.log
cat results/tables/runs/pilot/notebook01_train_info.json
```

Monitor from a second terminal:

```bash
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv -l 5
watch -n 5 free -h
top -u "$USER"
```

Then compute `seconds_per_epoch x 1000` (upper bound). If it is more than 2 h, ask for approval before the full run.
For the full run, use `CELLDISECT_RUN_TAG=full CELLDISECT_MAX_EPOCHS=1000` (same command).
The first save tells you whether `checkpoints/pilot/notebook01_kang/model.pt` works.
Delete a checkpoint folder before rerunning if it holds an old or incomplete model.

Expected outputs under `results/tables/runs/<tag>/`: `notebook01_train_info.json`, `notebook01_kang_metrics.csv` (CellDISECT and B0 no-change, all genes and top-20 DE by |true delta|), and `results/figures/runs/<tag>/notebook01_kang_counterfactual.png`.

## 3. What changes in the reports if it succeeds

- `data/CHECKSUMS.md`: add the Kang file size and SHA256 (written by the download script).
- `reports/technical_report.md`: change the Kang row in the section 2 table from UNVERIFIED to PASSED or FAILED with the real numbers. Add a Kang results section (training time, epochs run, metric table, figure). Remove Kang from pending work.
- `reports/final_research_summary.md`: update status and section 5 (Kang data downloaded). Add a short Kang results subsection in section 8 or 7. Move Kang from UNVERIFIED to PASSED in the evidence ledger. Remove it from next steps.
- `reports/implementation_report.md`: same ledger and pending-work updates.
- `docs/limitations.md`: replace item 1.3 ("Kang notebook not run"). Keep item 4.8 (the Kang deviations: top-20 by true delta instead of Wilcoxon, trained from scratch, no `train_plan_experimental`). Add any limits the numbers show (for example B0 only, one cell type, one split).
- `README.md`: update status; Kang notebook 01 is no longer "data not yet available".
- `docs/environment_report.md`: Kang data row and evidence ledger.
- `docs/reproducibility.md`, `docs/upload_and_run_guide.md`, `docs/transfer_checklist.md`: mark Kang as downloaded and tested, and add the exact tag and commands used.
- Labels: it is a tutorial-config run on a second dataset only if tag `full` with early stopping. A pilot stays "modified pilot". It does not reproduce the paper.

## 4. What changes in the reports if it fails

- Keep the result as **BLOCKED** (file not reachable) or **UNVERIFIED** (not run), and record the exact error text, date and command in `docs/environment_report.md` and the evidence ledgers.
- `docs/limitations.md` item 1.3 stays, with the tested date and the failure reason. All other limitations and the Norman results do not change.
- Mark notebook 01 as "tried, blocked" in the README status, the pending-work lists, and the guides. No new numbers, no new figure, and no Kang row in the results tables.
- Do not silently swap in a different Kang file from another source. If you choose to try one, it is a deviation from the tutorial and must be labelled that way and recorded in `docs/reproducibility.md` section 5.
