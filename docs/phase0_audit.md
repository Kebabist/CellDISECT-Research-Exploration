# Phase 0 — Capability, Environment, Resource and Paper Audit

Date: 2026-12-19. Status: audit only. No packages installed, no files from other projects
touched, no training started.

## 1. Workspace and protection of existing projects

- Active workspace: `D:\Disect` (contains only `.freebuff` before this project).
- No `AnatGlottis-Net` directory or other project exists inside `D:\Disect`. Nothing outside
  `D:\Disect` was modified.
- New project directory created: `D:\Disect\CellDISECT-Research-Exploration`.
- Dedicated environment will live inside the project (`tools/` or `envs/`), on drive D:.

## 2. Hardware and system (measured)

| Item | Measured value |
|---|---|
| OS | Windows 11 Pro, build 26300 |
| CPU | 12th Gen Intel Core i7-12700H, 14 cores / 20 threads |
| RAM | 15.6 GB total, 1.8 GB free at audit time (several user apps open) |
| GPU | NVIDIA GeForce RTX 3050 Ti Laptop GPU, 4.00 GB VRAM, WDDM |
| GPU driver | 32.0.16.2147 (NVIDIA-SMI 621.47, CUDA UMD 13.5) |
| VRAM in use at audit | 2184 MiB of 4096 MiB (about 1.9 GB free) |
| Disk C: | 4.3 GB free of ~499 GB (tight) |
| Disk D: | 144.1 GB free of ~454 GB |
| CUDA toolkit (`nvcc`) | Not on PATH |
| WSL | No distribution installed |
| Historical GTX 1080 Ti Linux workstation | Not reachable from this session; not assumed |

## 3. Software toolchain (measured)

| Item | Status |
|---|---|
| Python (system) | 3.12.10 at `C:\Program Files\Python312` |
| Other Python versions | None (`py -0p` lists only 3.12) |
| Conda / Mamba | Not installed |
| `uv` | Not installed |
| `venv` | Available (usable from Python 3.12) |
| pip | 25.0.1 |
| Installed scientific packages | None (global `pip list` has 3 packages; no torch, numpy, jax, anndata, scanpy, scvi-tools) |
| Jupyter (global) | Broken shim (`jupyter_core` missing). Will be installed inside the project env. |
| Git | 2.56.0 |
| Node / Bun | Available (`node`, Freebuff Bun) |
| Internet | GitHub, readthedocs, Dataverse, Zenodo, PyPI reachable (HTTP 200/206) |
| GPU visibility | `nvidia-smi` works |

## 4. Agent capability audit

| Capability | Available | Tool / evidence | Limits |
|---|---|---|---|
| Terminal / shell | Yes | Git Bash on Windows | PowerShell needs `.ps1` files to avoid bash `$` expansion |
| Python execution | Yes | System Python 3.12 | Project needs Python 3.9–3.11 → must create a project-local interpreter |
| Git | Yes | git 2.56.0 | No GitHub publish without approval |
| Internet / downloads | Yes | curl; HTTP 206 range test on Dataverse, 200 on Zenodo | S3 HEAD returns 403; range GET works |
| Web/doc reading | Yes | `read_url`, `web_search`, researcher-web subagent | None relevant |
| Jupyter notebooks | After install | Will be installed in project env; `nbconvert --execute` planned | Global install is broken; do not use it |
| GPU compute | Partly | RTX 3050 Ti, 4 GB VRAM (~1.9 GB free) | Small VRAM and RAM headroom; CUDA PyTorch/JAX not yet tested |
| Image/plot inspection | Yes | File reader supports PNG/JPG | Notebook figures saved as PNG for review |
| Installed agent skills | None | Skill list is empty | No pre-built domain skills; use official docs and packages |
| Subagents | Yes | `researcher-web` | Used only if needed |

### Required-skill check

1. Python development — available (after project env).
2. PyTorch / deep learning — available via install; GPU use unverified until tested.
3. Scientific paper analysis — available through web access to bioRxiv and docs.
4. Computational biology — not pre-installed as a skill; learn from official docs and package source.
5. Single-cell RNA-seq — same as 4; no domain expert skill.
6. AnnData / Scanpy — installable; no skill.
7. scvi-tools — installable as a CellDISECT dependency; no skill.
8. Statistical analysis — available (Python; numpy/scipy to be installed).
9. Jupyter — installable in project env; no working global install.
10. Data visualisation — installable (matplotlib, seaborn); plots inspectable as images.
11. Git / GitHub — available; publishing needs approval.
12. Reproducibility — available (locking, seeds, manifests); tests to be written.
13. Scientific writing — available; no specialised skill.
14. Testing / code review — available (pytest to install).

### Decision: PARTIALLY PASSED

Reasons:
- No conda and no Python 3.9–3.11 interpreter on the machine; CellDISECT requires
  Python `>=3.9,<3.11` (stable 0.1.7) or `>=3.9,<3.12` (beta 0.2.0b1). System Python 3.12
  cannot run either release.
- GPU has 4 GB VRAM and about 1.9 GB is free; RAM has only 1.8 GB free at audit time.
- The tutorial's full training run took 1 h 26 min for 568 epochs on a Colab-class GPU
  (about 9 s per epoch). On this laptop it will likely exceed 2 hours.

Fallback / plan:
- Install Miniconda (user-level, inside the project `tools/` folder on D:) and create a
  dedicated Python 3.10 or 3.11 environment there. No admin rights, no system change.
- Install PyTorch with CUDA 12.1 wheels and CellDISECT after checking which release
  (stable 0.1.7 vs beta 0.2.0b1) matches the tutorial code. Verify Torch CUDA separately
  from JAX; the tutorial itself shows JAX falling back to CPU, so JAX GPU is not required.
- Run a short GPU smoke test, then a clearly labelled reduced-epoch pilot.
- Keep CPU as documented fallback if GPU memory is insufficient.

## 5. Official sources inspected

- Repo: `Lotfollahi-lab/CellDISECT`, branches `main`, `beta-colab`, `perturbation`, etc.
- `main` `pyproject.toml`: `celldisect 0.1.7`; Python `>=3.9,<3.11`; torch `>=2.1.0,<2.3.0`;
  scvi-tools `>=0.20.3,<1.0.0`; anndata `>=0.10.8,<0.10.9`; numpy `>=1.26.3,<1.27.0`;
  jax/jaxlib `>=0.4.16,<0.4.24`; lightning `>=2.2.0,<2.3.0`; scipy `>=1.12.0,<1.13.0`.
- `beta-colab` `pyproject.toml`: `celldisect 0.2.0b1`; Python `>=3.9,<3.12`;
  scvi-tools `<=1.3.0`; other pins similar.
- PyPI: versions 0.1.0–0.1.7 and 0.2.0b1. Latest stable is 0.1.7.
- Docs installation page: recommends conda, Python 3.9, PyTorch 2.1.2 + CUDA 12.1,
  `pip install celldisect` or `pip install celldisect==0.2.0b1`.
- Documentation source notebooks:
  - `CellDISECT_Counterfactual.ipynb` (Kang; 5.3 MB with outputs; 60 cells).
  - `CellDISECT_Perturbation.ipynb` (Norman + GenePT; 736 KB; 60 cells).
- Paper: bioRxiv 2025.06.03.657578v1, posted 2025-06-06, CC-BY-NC-ND 4.0.
  bioRxiv states it is a preprint not certified by peer review; author pages list it as
  under review. Treat as PREPRINT, not peer-reviewed.
- License: BSD 3-Clause for the code repository. The bioRxiv text is CC-BY-NC-ND 4.0.

## 6. Tutorial facts and resource estimates

### Norman perturbation tutorial (main tutorial for this project)

- Data source 1: Harvard Dataverse file 6154020 → `norman.zip`, 168,758,985 bytes
  (~161 MiB), MD5 not yet checked. Range GET works (HTTP 206, zip signature `PK`).
- Data source 2: Zenodo record 10833191 → `GenePT_emebdding_v2.zip`, 574,395,233 bytes
  (~548 MiB). Tutorial extracts one pickle, `GenePT_gene_embedding_ada_text.pickle`.
- Total download: about 740 MB. Expected extracted data: about 1–2 GB. Disk D: has 144 GB
  free; disk C: must be avoided.
- Saved tutorial outputs (from the authors' run):
  - 91,205 cells × 5,045 genes; 284 raw perturbation labels; 237 after normalisation;
    105 single + 131 combinatorial; 4 perturbations removed for missing embeddings;
    90,231 cells kept; 233 perturbations including `ctrl`.
  - Split (seed 42): 5 held-out single perturbations (`FOXO4`, `FOXL2`, `ARRDC3`,
    `C19orf26`, `PTPN12`) and 5 held-out combos (`MAP2K6+IKZF3`, `FEV+ISL2`,
    `FOXA3+FOXL2`, `LHX1+ELMSAN1`, `FOXA1+FOXL2`). Train: 86,623 cells, 223 perturbations.
  - GenePT embedding dimension: 1536.
  - Architecture: 2 layers, 128 hidden, 32 shared + 32 attribute latent, dropout 0.1,
    weighted_classifier False.
  - Training: max_epochs 1000, batch_size 256, recon 20, cf 0.8, beta 0.003, clf 0.05,
    adv_clf 0.014, adv_period 5, n_cf 1, early stopping patience 6, lr 0.003,
    weight_decay 5e-5, ensemble_method_cf True, KL warmup 10.
  - Device in tutorial: CUDA (Colab-class GPU, MIG). JAX fell back to CPU.
  - Observed run: stopped by early stopping at epoch 568, 1 h 25 min 46 s, about 9 s/epoch.
  - Tutorial reports aggregate metrics: seen n=20, unseen n=10 (these are authors' outputs,
    not our results).
- Expected cost on this machine (estimate, UNVERIFIED):
  - VRAM: model is small (batch 256 × 5,045 genes); likely 0.5–2 GB. About 1.9 GB is free
    now; closing user apps should free more.
  - RAM: several GB for data loading; currently only 1.8 GB free — a real risk.
  - Time on RTX 3050 Ti: likely 15–40 s/epoch (2–4× slower than the tutorial GPU).
    A full early-stopped run (about 570 epochs) could take 2.5–6 hours. This exceeds the
    2-hour limit, so full training needs explicit approval.
  - Pilot (modified): same architecture, split and seed, reduced epochs (for example 40–80)
    to measure seconds/epoch and metric behaviour. This will be labelled a modified pilot,
    not a tutorial reproduction.

### Kang counterfactual tutorial

- Uses Google Drive files via `gdown` (Kang dataset and a pretrained model path under
  `drive/MyDrive/cellDISECT/models/Kang/`). Availability and size still UNVERIFIED.
- Covariates: `cell_type`, `condition`; split key `split_CD14 Mono` (train/valid/ood).
- Same architecture and training schedule (max_epochs 1000, patience 6).

## 7. Proposed execution plan

| Phase | Work | Estimated cost |
|---|---|---|
| 1 | Create project skeleton; install Miniconda locally on D:; create Python 3.10/3.11 env; verify tutorial code against `celldisect 0.1.7` vs `0.2.0b1`; install PyTorch 2.1.2/2.2 + cu121, CellDISECT, Jupyter, pytest; write `environment.yml`, lock file, `environment_report.md` | ~6–8 GB on D:, 20–40 min |
| 2 | Read paper (abstract, intro, methods, figures) and source code; write `research_background.md`, `model_explanation.md`, `data_inspection.py` | docs only |
| 3 | Download Norman + GenePT to `data/` on D:; record checksums; inspect AnnData; smoke test GPU (Torch CUDA); run reduced pilot and measure s/epoch | ~740 MB download; 10–30 min GPU |
| 4 | Execute basic counterfactual tutorial notebook from a clean kernel (with documented modifications if the Google Drive files fail) | small dataset; short GPU/CPU run |
| 5 | Execute perturbation tutorial / configuration; if full 1000-epoch run >2 h, request approval; otherwise use labelled reduced pilot | 20 min–6 h |
| 6 | Independent analysis: seen/unseen × single/combo, control baseline, failure analysis, statistical caveats; `03_independent_analysis.ipynb` | depends on Phase 5 |
| 7 | Tests, figures, README, technical report, final summary, evidence ledger | writing |

## 8. Current evidence ledger (Phase 0)

| Claim | Status | Evidence |
|---|---|---|
| Machine hardware and disk measured | PASSED | PowerShell system report, `df -h` |
| Internet access to data and docs | PASSED | HTTP 200/206 checks |
| `norman.zip` accessible, 168,758,985 bytes | PASSED | HTTP 206 Content-Range |
| GenePT zip accessible, 574,395,233 bytes | PASSED | Zenodo API and HEAD |
| Paper is a preprint (not peer-reviewed) | PASSED | bioRxiv page, Europe PMC, author page |
| Dedicated env with CellDISECT | BLOCKED (pending Phase 1) | No compatible Python interpreter yet |
| PyTorch/JAX GPU use on RTX 3050 Ti | UNVERIFIED | Not installed |
| Google Drive files for Kang tutorial | UNVERIFIED | Not tested |
| Full tutorial training under 2 h on this laptop | UNVERIFIED (likely exceeds 2 h) | Estimate from tutorial timing |

## 9. Next action

Phase 1: create the dedicated workspace and local environment (Miniconda on D:, Python
3.10/3.11, PyTorch + CellDISECT), then run capability checks. No long training without
approval.
