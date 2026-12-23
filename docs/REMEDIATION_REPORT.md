# Remediation Report — CellDISECT Baseline Audit

**Date:** 2026-12-23  
**Base commit:** `d3da88e88e7bef76b3b28e6b9960454f22a7abcf` (`main` = `origin/main`)  
**Remediation worktree / branch:** `D:\Disect\celldisect-remediation-wt` (`remediation/public-release-readiness`, local only — **not pushed**)  
**Scope:** Internship-project public-release readiness — essential technical, scientific-honesty, CI, data-integrity, licensing, and documentation remediation. No model retraining, no split redesign, no new research baselines, no upstream package patching, and no remote GitHub mutations.

---

## 1. Phase 1 Evidence-Based Remediation Matrix

Every finding from `audit/independent-review/` (and current live repository/API state) was re-verified before making edits:

| Finding | Original Audit Ref | Current Verification (2026-12-23) | Severity | Required Action | Acceptance Criteria | Status |
|---|---|---|---|---|---|---|
| Inverted sign convention in `docs/statistical_methods.md:24` | `E-17`, `A4-01`, `A8-01` | Confirmed verbatim (`"negative gap is better for pearson_delta..."`) | High | Fix sign convention + add post-hoc limits | Matches `model - baseline` math & report tables | **Resolved** |
| Wrong win rate `77%` in `reports/implementation_report.md:272` | `E-18`, `A8-02` | Confirmed (`22/30 = 73.3%`, line `:258` says `73%`) | High | Change `77%` → `73%` (`22/30`) | Matches `notebook03_win_counts.csv` | **Resolved** |
| Misattributed `0.0096` inference residual | `E-06`, `A3-03`, `A1-07` | Confirmed (`control_profile_max_abs_diff == 0.0`; `scvi/nn/_base_components.py:290` calls `dist.rsample()` without seeding PyTorch RNG) | High | Update explanation in `combo_direction_diagnosis.md`, `final_research_summary.md`, `technical_report.md`, `implementation_report.md`, `limitations.md` | Root cause accurately stated across all docs | **Resolved** |
| Contradictory significance-testing policy | `E-27`, `A8-03`, `A1-03` | Confirmed (`experiment_protocol.md:71`, `limitations.md:16,42` vs `stats_uncertainty.py`) | High | Reconcile as post-hoc exploratory addition | Zero contradiction between protocol/limitations/stats | **Resolved** |
| Undocumented upstream `celldisect==0.1.7` behaviors | `E-02`–`E-05`, `A3-01`–`A3-05` | Confirmed byte-for-byte vs upstream `main` `a86f9f3` (`_module.py:814-815`, `trainingplan.py:391-403`, `_model.py:1293`, `_module.py:1146-1151`, `scvi/...:290`) | Critical/High | Document faithfully (do NOT patch upstream) | All 5 behaviors cited with exact lines & impact | **Resolved** |
| Non-disjoint tutorial split & `B1` confounding | `E-01`, `E-07`, `A2-01`, `A1-02`, `A5-02/03` | Confirmed (`PTPN12`=12, `FOXL2`=6, `C19orf26`=1; 2 truly unseen `-0.1310`; 0/5 double-unseen; `PTPN12+UBASH3A` fallback; `0/14` pure-train; `B1` `0.7705` vs `0.4014`; `r=-0.6621`) | Critical/High | Disclose accurately in `README.md`, `limitations.md`, `research_background.md`, `final_research_summary.md`, `technical_report.md` | No claim describes combo-exposed singles/combos as gene-disjoint | **Resolved** |
| Failing GitHub Actions CI (`51237614210`) | `E-16`, `A7-02`, `A6-06` | Re-verified live via GitHub API (`conclusion=failure` on `d3da88e`) | High | Fix `cache-dependency-path`, CPU PyTorch, pinned SHAs, `permissions: contents: read`, `timeout-minutes: 15`, run pure-Python tests | Local clean CI simulation passes 14 data-free tests + cleanly skips 6 Norman tests; live run pending push | **Resolved locally (live CI pending owner push)** |
| Unenforced SHA256 before extraction / `pickle.load()` | `E-13`, `A6-01`, `A7-05` | Confirmed (`download_data.py` logged post-hoc; `data_prep.py:90` unpickled directly) | High | Pin trusted SHA256 constants; verify before unzip & before `pickle.load()`; add unit tests | Mismatched SHA256 raises `ValueError` pre-load | **Resolved** |
| `LICENSE` custom prose → `spdx_id: NOASSERTION` | `E-28`, `A7-03` | Re-verified live via GitHub API (`license=NOASSERTION`) | High | Standard BSD 3-Clause in `LICENSE`; move prose to new root `NOTICE` | Standard SPDX text preserved; both copyright lines kept | **Resolved locally (API re-check pending owner push)** |
| `CITATION.cff` wrong `celldisect` date & `preferred-citation` | `E-29`, `A7-07` | Re-verified PyPI API (`2026-11-02T22:29:48Z`, not `2025-06-06`) | High | Fix date to `2026-11-02`, cite repo itself & list paper/code under `references` | Valid CFF 1.2.0 YAML | **Resolved** |
| `CITATION.md` missing DOIs & wrong Kang tutorial label | `E-35`, `A8-04` | Verified DOIs (`10.1038/s41551-024-01284-6`, `10.1126/science.aax4438`, `10.1038/nbt.4042`) | Medium | Add exact DOIs, fix `tutorial 02` → `notebook 01` | Exact citations verified | **Resolved** |
| Live `refs/pull/1/head` (`edb77ea...`) exposing `hadip1` | `E-15`, `A7-01` | Re-verified live (`git ls-remote origin` + HTTP `200`) | High | **Owner-only** GitHub Support purge ticket | Documented in `GITHUB_PUBLIC_RELEASE_CHECKLIST.md` | **Owner Action** |
| ImgBot installation status unverifiable | `A7-15` | Still unauthenticated 401/403 | Medium | **Owner-only** check at GitHub Settings | Documented in checklist | **Owner Action** |
| Biological/metric caveats (`"A549"`, CRISPRa, raw `log1p`, oracle top-20, `gene_followup.py` `A.X`) | `E-10`, `E-11`, `E-19`, `E-20`, `E-26` | Confirmed directly in `norman_h5py_metadata.json`, `gene_followup.py:9,41`, `combo_direction_diagnosis_summary.json` | High/Medium | Disclose accurately in `README.md`, `limitations.md`, `combo_direction_diagnosis.md`, `technical_report.md`, `research_background.md` | Clear caveats without expanding scope | **Resolved (disclosed)** |
| Small hygiene fixes (`requirements-lock.txt` count `250`→`253`, `experiment.yaml:45` comment, `XLA_PYTHON_CLIENT_MEM_FRACTION` typo, `*.pickle` in `.gitignore`, stale Kang `UNVERIFIED` note, `research_background.md` placeholders, duplicate B3 note) | `E-21`, `E-34`, `E-36`, `E-37`, `E-38` | All confirmed verbatim | Low/Medium | Minimal targeted edits | Clean, accurate docs & config | **Resolved** |
| Norman Dataverse license HTTP 403 / Kang unstated license | `E-30`, `A7-06` | Still unavailable/unstated; raw data uncommitted | Medium | Disclose honestly in `NOTICE`, `LICENSE_NOTES.md`, `README.md` | No invented license claims | **Disclosed** |
| Full checkpoints / Kang `.h5ad` absent locally; clean Linux setup unverified | `E-14`, `A6-02`, `A6-08` | Verified on disk | High | Clearly separate 5 reproduction categories in `README.md` & `docs/reproducibility.md` | Zero overclaims of reproduction | **Disclosed** |
| 3 reachable commits keep non-email author string | `E-31`, `A7-08` | Confirmed (owner previously confirmed harmless; no secret pattern) | Medium | No history rewrite; noted in checklist | Documented honestly | **Disclosed / Owner Decision** |
| Out-of-scope research extensions (multi-seed, patched retrain, Ridge baseline, Systema, Kang B1/B2, raw-count re-eval, `px_cf.mean` checkpoint re-score) | `P1-2`, `P1-7`, `P1-8` | Intentionally excluded by user scope | N/A | Record as future work only | Zero scope creep | **Out of Scope** |

---

## 2. Files Changed on Branch `remediation/public-release-readiness`

- **CI & repository config:** `.github/workflows/tests.yml`, `.gitignore`, `configs/experiment.yaml`
- **Licensing & citation:** `LICENSE`, `NOTICE` (new), `LICENSE_NOTES.md`, `CITATION.cff`, `CITATION.md`
- **Code & tests:** `src/download_data.py`, `src/data_prep.py`, `scripts/diagnose_combo_direction.py`, `tests/test_data_integrity.py`
- **Documentation & reports:** `README.md`, `docs/statistical_methods.md`, `docs/experiment_protocol.md`, `docs/limitations.md`, `docs/model_explanation.md`, `docs/combo_direction_diagnosis.md`, `docs/environment_report.md`, `docs/reproducibility.md`, `docs/research_background.md`, `reports/implementation_report.md`, `reports/final_research_summary.md`, `reports/technical_report.md`
- **Remediation deliverables:** `docs/REMEDIATION_REPORT.md`, `docs/GITHUB_PUBLIC_RELEASE_CHECKLIST.md`, `docs/INDEPENDENT_VERIFICATION_REPORT.md`

### Post-verification closure (`IV-01`–`IV-06`, 2026-12-23)

Reconciled against `docs/INDEPENDENT_VERIFICATION_REPORT.md` (left unedited to preserve the original review record):
- **`IV-01` (Resolved):** `docs/reproducibility.md:13` updated `11/18` / `7 skipped` → `14/20` / `6 skipped` (historical `18 tests` references preserved).
- **`IV-02` (Resolved in docs; owner decision flagged):** `GITHUB_PUBLIC_RELEASE_CHECKLIST.md` and `REMEDIATION_REPORT.md` clarified that `reports/portfolio_summary.md` is tracked at `d3da88e` (owner's edit uncommitted in main checkout) while only `reports/portfolio_summary.pdf` is untracked. Owner must confirm whether tracked `reports/portfolio_summary.md` should remain public.
- **`IV-03` (Resolved):** `scripts/gene_followup.py:41` references updated to `:9,41` in `docs/limitations.md`, `docs/combo_direction_diagnosis.md`, `reports/technical_report.md`, and `docs/REMEDIATION_REPORT.md`.
- **`IV-04` (Resolved — all 6 sub-items):** Fixed duplicate numbering in `docs/limitations.md` (`1`–`10`, `1`–`16`); updated `reports/technical_report.md:3` status header to `(audit-remediated 2026-12-23)` and clarified the historical `18 tests` line at `:23`; fixed duplicate `vs` typo in `docs/statistical_methods.md:37`; added `scripts/gene_followup.py` to the list of 5 scripts lacking `--out`/`--check` below; noted both BCa CI values (`[-0.0049, +0.4275]` vs `[-0.0003, +0.4345]`, both crossing zero) in `docs/limitations.md:43`; tightened `celldisect/_module.py` executable range from `1145-1152` to `1146-1151` across `README.md`, `docs/limitations.md`, `docs/model_explanation.md`, and this report.
- **`IV-05` (Accepted as-is / no code change):** Bare `from download_data import ...` matches existing `src/` convention (`src/evaluation.py:20`); `load_norman()` skips redundant `h5ad` SHA256 because `h5ad` does not execute arbitrary code like `pickle.load()`.
- **`IV-06` (Verified fail-closed / no code change):** `README.md` link to `docs/INDEPENDENT_VERIFICATION_REPORT.md` resolves; a same-size corrupted existing archive causes `download()` to return early and `verify_sha256()` to raise `ValueError` before extraction (safe fail-closed; user deletes bad zip to re-download).

---

## 3. Protected Artifacts Status

The following were **never modified, overwritten, regenerated, deleted, or staged**:
- `reports/portfolio_summary.md` (already tracked at `d3da88e`, untouched here; owner's local edit stays uncommitted in main checkout) & `reports/portfolio_summary.pdf` (untracked in main checkout, untouched)
- `data/*` (except `data/CHECKSUMS.md`, which was also untouched)
- `results/tables/runs/full/*` (25 files) & `results/figures/runs/full/*` (11 PNGs)
- `notebooks/01_basic_counterfactual_tutorial.ipynb`, `02_perturbation_prediction_tutorial.ipynb`, `03_independent_analysis.ipynb`

---

## 4. Remaining Limitations (Disclosed, Not Hidden)

1. Single `seed=42` split and single training run on `celldisect==0.1.7` (with its 5 verified upstream behaviors).
2. `stats_uncertainty.py` CSVs are unchanged (preserves canonical tables) and still hold 6 duplicate `B3` pairs (`71` rows → `65` unique tests) without multiple-testing correction; this is explicitly documented in `docs/statistical_methods.md`.
3. `scripts/gene_followup.py` was not refactored (to avoid altering/regenerating protected evidence); its `A.X` log-norm input and erythroid/histone caveats are documented explicitly.
4. `tools/verify_env.py`, `src/data_inspection.py`, `scripts/stats_uncertainty.py`, `scripts/gene_followup.py`, and `scripts/build_notebooks.py` lack `--out` / `--check` flags; documented prominently in `docs/reproducibility.md`.
5. Live GitHub Actions CI run and GitHub `spdx_id` re-detection require pushing this branch/commit (awaiting explicit owner authorization).
6. Full checkpoints and `kang_normalized_hvg.h5ad` remain absent locally; clean Linux setup remains unverified.
