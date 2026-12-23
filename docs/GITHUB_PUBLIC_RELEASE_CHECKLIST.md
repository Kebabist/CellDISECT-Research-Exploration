# GitHub Public-Release Checklist — `celldisect-baseline-audit`

**Repository:** `https://github.com/Kebabist/celldisect-baseline-audit`  
**Audit baseline:** `d3da88e88e7bef76b3b28e6b9960454f22a7abcf`  
**Remediation branch (local, unpushed):** `remediation/public-release-readiness`  
**Checked:** 2026-12-23

---

## 1. Repository Security & Hygiene

- [x] **No secrets in tree or reachable history** (regex scan: `0` hits; note limitation: dedicated scanners `gitleaks`/`trufflehog` are not installed locally).
- [x] **`hadip1` absent from `HEAD` and all 53 reachable commits on `main`** (`0` hits).
- [x] **No raw data, checkpoints, or pickles tracked** (`.gitignore` updated to also ignore `*.pickle`). Largest tracked blob: `notebooks/02_perturbation_prediction_tutorial.ipynb` (~1.25 MB).
- [x] **Owner files preserved:** `reports/portfolio_summary.md` (already tracked at `d3da88e`, untouched in this worktree; owner's local edit stays uncommitted in main checkout — **owner decision required** on whether the tracked version is intended to remain public) and `reports/portfolio_summary.pdf` (untracked in main checkout, untouched).
- [ ] **Owner-only — Purge `refs/pull/1/head` (`edb77ead693c0e500d128604bfd43612e09ddc26`)** *(still live, HTTP 200 on 2026-12-23; brings back 25 pre-rewrite commits containing `hadip1` in 4 files).*
- [ ] **Owner-only — Check ImgBot GitHub App installation** *(unauthenticated API returns 401/403).*
- [ ] **Informational — 3 reachable commits (`5981ba8`, `9c3f5d1`, `c02ff74`) retain a non-email 16-char string in git author email** (owner previously confirmed harmless; regex scans found no secret pattern; do **not** rewrite history unless owner decides otherwise).
- [ ] **Optional — Enable branch protection on `main`** and GitHub secret scanning / push protection.
- [ ] **Optional — Rebuild stale external bundle** `D:\Disect\CellDISECT-Research-Exploration.bundle` (currently at `2eac4bb`, behind `d3da88e` and remediation branch).

## 2. Licensing & Citation

- [x] **`LICENSE` cleaned to standard BSD 3-Clause text** (both copyright lines preserved; custom derivation prose moved to `NOTICE`).
- [ ] **Verify after push:** GitHub API `/repos/Kebabist/celldisect-baseline-audit` reports `license.spdx_id == "BSD-3-Clause"` (was `NOASSERTION` before remediation).
- [x] **`NOTICE` created** preserving upstream CellDISECT attribution and explicitly stating no relicensing of upstream code, preprint, or datasets.
- [x] **`CITATION.cff` updated:** `celldisect==0.1.7` `date-released` corrected to `2026-11-02` (verified on PyPI); repository cites itself with CellDISECT preprint + code under `references`.
- [x] **`CITATION.md` updated** with verified DOIs for Norman (2019), GenePT (2024/2025 & 2023 preprint), and Kang (2018); fixed Kang label (`notebook 01`).
- [x] **Data licenses honestly recorded:** GenePT CC BY 4.0 (verified), bioRxiv preprint CC BY-NC-ND 4.0 (verified), Norman Dataverse HTTP 403 (**Not verified**), Kang Drive file (**no stated license**). No raw data committed or redistributed.

## 3. Continuous Integration (`.github/workflows/tests.yml`)

- [x] Fixed missing `cache-dependency-path: requirements-lock.txt` (root cause of failed run `51237614210`).
- [x] Switched to CPU-only PyTorch wheels (`https://download.pytorch.org/whl/cpu`) on `ubuntu-latest`.
- [x] Pinned `actions/checkout` (`11d5960a326750d5838078e36cf38b85af677262`, v4) and `actions/setup-python` (`a26af69be951a213d495a4c3e4e4022e16d87065`, v5) to full commit SHAs.
- [x] Added `permissions: contents: read` and `timeout-minutes: 15`.
- [x] Data-free tests (`test_metrics.py` + `test_label_normalization` + SHA256 guard tests) always execute; 6 Norman-data tests skip transparently with reason `"Norman data not downloaded"`.
- [ ] **Verify after push:** Confirm the live GitHub Actions workflow run passes green and actually prints `passed` and `skipped` counts (not just setup).

## 4. Data Integrity & Safe Loading

- [x] Trusted SHA256 constants from `data/CHECKSUMS.md` pinned in `src/download_data.py`.
- [x] `src/download_data.py` verifies SHA256 **before** archive extraction and on existing Norman/GenePT files.
- [x] `src/data_prep.py:load_gene_embeddings()` verifies trusted GenePT SHA256 **before** `pickle.load()`.
- [x] Unit tests confirm tampered/mismatched files raise `ValueError` before loading.
- [ ] **Documented limitation:** Kang PBMC (`kang_normalized_hvg.h5ad`) comes from Google Drive with no official checksum manifest; `gdown --kang` fails on `gdown 7.0.0`.

## 5. Documentation & Scientific Integrity

- [x] `README.md` aligned with intended internship-project scope ("not an independent reproduction of the complete study or a validation of the proposed model").
- [x] BioRxiv preprint (`10.1101/2025.06.03.657578`) consistently labeled **preprint, not peer reviewed**.
- [x] All 5 verified upstream `celldisect==0.1.7` behaviors documented accurately (`docs/model_explanation.md` section 6, `docs/limitations.md`, `README.md`).
- [x] Split exposure (`PTPN12`/`FOXL2`/`C19orf26`, 2 truly unseen singles, 0/5 double-unseen combos, `PTPN12+UBASH3A` fallback) and `B1` confounding disclosed.
- [x] `docs/statistical_methods.md:24` inverted sign convention fixed; `reports/implementation_report.md:272` `77%` → `73%` fixed; `0.0096` residual cause corrected to unseeded `dist.rsample()`.
- [x] Reproduction status clearly separated across all 5 categories (`Successfully reproduced` / `Independently verified` / `Partially reproduced` / `Not reproduced` / `Not independently verifiable`).

---

## 6. Owner-Only Manual GitHub Actions (Do NOT Automate)

1. **Submit GitHub Support purge ticket for `refs/pull/1/head`:**
   - Open GitHub Support portal (signed in as `Kebabist`).
   - Request removal of cached pull-request ref `refs/pull/1/head` pointing to `edb77ead693c0e500d128604bfd43612e09ddc26` (closed, unmerged ImgBot PR #1; parent pre-rewrite tip `86f76de...`) on `Kebabist/celldisect-baseline-audit` (renamed from `CellDISECT-Research-Exploration`, `0` forks).
   - **Verify after Support acts:**
     ```bash
     git ls-remote origin 'refs/pull/*'   # expected: empty output
     ```
     And verify `https://api.github.com/repos/Kebabist/celldisect-baseline-audit/commits/edb77ea` returns `404` / `422`.
2. **Check & optionally uninstall ImgBot:**
   - Visit `https://github.com/settings/installations` while signed in as `Kebabist`.
   - If ImgBot is listed with access to `celldisect-baseline-audit`, uninstall or revoke it so it cannot open new PRs.
3. **Review and merge/push the remediation branch (only when ready):**
   - Inspect `git -C D:\Disect\celldisect-remediation-wt diff main` and `git status`.
   - Once satisfied, merge/push to `origin/main` from your authorized environment, then verify:
     - GitHub Actions `tests` run is **green** and executes `pytest tests -v -rs`.
     - `https://api.github.com/repos/Kebabist/celldisect-baseline-audit` reports `license.spdx_id: "BSD-3-Clause"`.
4. **Optional:** Verify Norman Dataverse license terms (`https://doi.org/10.7910/DVN/Q2ZV3E`) once the HTTP 403 restriction clears, and rebuild `D:\Disect\CellDISECT-Research-Exploration.bundle` after merging.
