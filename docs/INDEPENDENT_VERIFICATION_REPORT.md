# Independent Verification Report — CellDISECT Baseline Audit Remediation

**Date:** 2026-12-23  
**Reviewer role:** Fresh, independent verification reviewer (did not implement any remediation edits)  
**Target worktree / branch:** `D:\Disect\celldisect-remediation-wt` (`remediation/public-release-readiness`)  
**Base commit:** `d3da88e88e7bef76b3b28e6b9960454f22a7abcf` (`main` = `origin/main`)  
**Remote repository:** `https://github.com/Kebabist/celldisect-baseline-audit`  
**Scope check:** Read-only verification on all files except this deliverable (`docs/INDEPENDENT_VERIFICATION_REPORT.md`). `reports/portfolio_summary.md` and `reports/portfolio_summary.pdf` were **never read or modified**. No commits, pushes, history rewrites, training runs, pytest executions, or GitHub setting changes were performed.

---

## 1. Executive Verdict

**Release-Readiness Verdict: `READY WITH QUALIFICATIONS`**

The remediation branch substantially improves scientific honesty, statistical rigor, upstream-code accuracy, SPDX licensing clarity, citation metadata, data-integrity guards, and CI configuration — all strictly within internship-project release-readiness scope, with **zero modifications to protected artifacts** (`notebooks/`, `results/`, `data/`, `reports/portfolio_summary.md`).

However, this branch is **not** unconditionally ready for public GitHub release yet because of:
1. **Owner-only security action (pre-public-release blocker):** `refs/pull/1/head` (`edb77ead693c0e500d128604bfd43612e09ddc26`) is still live on GitHub (HTTP `200` on 2026-12-23) and exposes pre-rewrite history containing `hadip1`.
2. **Post-push verification pending:** Live GitHub Actions CI pass (`run 51237614210` on `d3da88e` is still `completed/failure`) and live `license.spdx_id == "BSD-3-Clause"` detection (currently `NOASSERTION` on `origin/main`) cannot be verified until the remediation branch is pushed.
3. **Three minor factual inaccuracies caught on the remediation branch itself (`IV-01`–`IV-03`)** plus minor formatting/citation items (`IV-04`–`IV-06`) that should be patched in a quick follow-up edit before pushing.

---

## 2. Diff & Scope Audit

**Epistemic basis:** *Directly inspected* (`git status`, `git log`, full `git diff` across 23 modified files, and full read of 3 untracked files: `NOTICE`, `docs/GITHUB_PUBLIC_RELEASE_CHECKLIST.md`, `docs/REMEDIATION_REPORT.md`).

- **Diff stat:** `23 files changed, 301 insertions(+), 158 deletions(-)` plus 3 untracked files.
- **Modified files (23):** `.github/workflows/tests.yml`, `.gitignore`, `CITATION.cff`, `CITATION.md`, `LICENSE`, `LICENSE_NOTES.md`, `README.md`, `configs/experiment.yaml`, `docs/combo_direction_diagnosis.md`, `docs/environment_report.md`, `docs/experiment_protocol.md`, `docs/limitations.md`, `docs/model_explanation.md`, `docs/reproducibility.md`, `docs/research_background.md`, `docs/statistical_methods.md`, `reports/final_research_summary.md`, `reports/implementation_report.md`, `reports/technical_report.md`, `scripts/diagnose_combo_direction.py`, `src/data_prep.py`, `src/download_data.py`, `tests/test_data_integrity.py`.
- **Protected paths diff check:** `git diff -- notebooks/ results/ data/ reports/portfolio_summary.md reports/portfolio_summary.pdf` returned **empty** (zero modifications).
- **Internship-scope discipline:** Zero model retraining, zero split redesign, zero new baselines, zero upstream package patching, zero remote GitHub mutations.

---

## 3. Independent Evidence Verification Matrix

Every corrected claim and number was independently checked against primary evidence (`results/tables/runs/full/*`, `data/CHECKSUMS.md`, installed `celldisect==0.1.7` / `scvi` source files, `audit/independent-review/verification/*`, and live PyPI / GitHub / OpenAlex APIs accessed `2026-12-23`).

| Check Item | Claim on Branch | Primary Evidence Checked | Observed Value | Status | Epistemic Basis |
|---|---|---|---|---|---|
| Sign convention | `docs/statistical_methods.md:24`: positive better for `pearson_delta`/`top20_de_cosine`; negative better for `mse` | Direct file read + `notebook03_stats_model_vs_baseline_gaps.csv` | Matches `model - baseline` math | **Pass** | Directly inspected |
| `B2` win rate | `reports/implementation_report.md:272`: `73%` (`22/30`) | `notebook03_win_counts.csv` + repo-wide regex scan for `77%` | `22/30 = 0.7333...`; zero stale `77%` claims remain | **Pass** | Independently reproduced |
| `0.00960293` residual | Unseeded `dist.rsample()` in `eval()`, `control_profile_max_abs_diff == 0.0` | `combo_direction_diagnosis_summary.json` + `scvi/nn/_base_components.py:290` | `control_profile_max_abs_diff: 0.0`, `max_abs_diff_pd_model_vs_committed: 0.00960293`; line 290 calls `dist.rsample()` | **Pass** | Directly inspected |
| Upstream `zs_num == 1` | `celldisect/_module.py:814-815` | Installed `celldisect/_module.py:814-815` | `if self.zs_num == 1: return None` | **Pass** | Directly inspected |
| Upstream `adv_period = 5` | `celldisect/trainingplan.py:391-403`; `114/570` NB02, `78/390` NB01 | Installed `trainingplan.py:391-403` + `notebook02_train_info.json` (`epochs_run: 570`) + `notebook01_train_info.json` (`epochs_run: 390`) | `0..569` has `(565/5)+1 = 114` updates; `0..389` has `(385/5)+1 = 78` updates | **Pass** | Derived mathematically & Directly inspected |
| Upstream `px_cf.mu` | `celldisect/_model.py:1293` | Installed `_model.py:1293` | `batch_preds = [px_cf.mu for px_cf in pxs_cf if px_cf is not None]` | **Pass** | Directly inspected |
| Upstream `reconst_loss_x_cf` | `celldisect/_module.py:1145-1152` | Installed `_module.py:1145-1152` | Comment `:1145`, `exp(log_prob)` batch mean + `-torch.log(mean_probs)` at `:1146-1151` (`:1152` blank) | **Pass** (minor line end note) | Directly inspected |
| Upstream `optax` usage | Type hint / unused import only | Installed `celldisect/trainingplan.py:4,11` | Only `import optax` and `JaxOptimizerCreator` type alias | **Pass** | Directly inspected |
| Split exposure | `PTPN12`=12, `FOXL2`=6, `C19orf26`=1; 2 truly unseen `-0.1310`, 3 exposed `+0.2274`; 0/5 double-unseen; `PTPN12+UBASH3A`; `0/14` pure-train | `cross_agent_verification.json` + `notebook03_combined_per_perturbation.csv` | Exposed mean `+0.2274`, truly unseen mean `-0.1310`, pure-14 wins `0/14`, `0/14`, `0/14` | **Pass** | Independently reproduced |
| `B1` confounding | `0.7705` vs `0.4014`, `r = -0.6621` (13 singles) | `notebook03_combined_per_perturbation.csv` | `B1` unseen single `0.7705`, seen single `0.4014`, Pearson `r = -0.6621` (`n=13`) | **Pass** | Independently reproduced |
| Connected components | `30→20`, `17→12`, `5→4` | Union-find over `notebook03_combined_per_perturbation.csv` | `all30=20`, `combo17=12`, `unseen_combo5=4` | **Pass** | Independently reproduced |
| Duplicate `B3` pairs | `71` rows, `6` dup pairs (`12` rows) → `65` unique | `notebook03_stats_model_vs_baseline_gaps.csv` | `71` total rows, `15` `B3_additive` rows, `seen`==`seen_combo` & `unseen`==`unseen_combo` (6 pairs) | **Pass** | Independently reproduced |
| `B2` single-draw mean & BCa CI | `19.0/30` single-draw mean; BCa CI crosses zero (`[-0.0049, +0.4275]` cited) | `notebook03_baselines_long.csv` + pure-stdlib BCa (`B=10000, seed=0`) | Per-draw wins `[20,17,18,19,21]` mean **`19.0/30`**. Pure-stdlib BCa CI `[-0.0003, +0.4345]` (percentile `[+0.0181, +0.4476]` vs CSV `[+0.0176, +0.4426]`); exact `[-0.0049, +0.4275]` not bitwise reproduced (different RNG) but **crosses zero** confirmed | **Pass** (qualitative verified) | Independently reproduced |
| Oracle gap & Kang metrics | Combo `+0.4422` (`+0.5386` unseen), pairwise `0.6421` vs `0.5835`; `B0 top20_de_pearson` `0.9235`; Kang `0.9286/0.8268/0.7904/0.8934` vs `B0` `0.7539/-0.2106` | `combo_direction_diagnosis_summary.json`, `notebook03_combined_per_perturbation.csv`, `notebook01_kang_metrics.csv` | All match exactly | **Pass** | Independently reproduced |
| `norman` metadata | `91,205 × 5,045`, `"A549"` mislabel | `audit/independent-review/verification/norman_h5py_metadata.json` | `n_obs=91205`, `n_vars=5045`, `cell_type_counts={"A549": 91205}` | **Pass** | Directly inspected |
| `CITATION.cff` | Valid CFF 1.2.0, no `preferred-citation`, `celldisect 0.1.7` date `2026-11-02` | PyYAML parse + PyPI JSON API (`https://pypi.org/pypi/celldisect/0.1.7/json`) | Valid YAML, `has preferred-citation: False`, PyPI upload `2026-11-02T22:29:48.823811Z` | **Pass** | Independently reproduced |
| `CITATION.md` DOIs | Norman `10.1126/science.aax4438`, GenePT `10.1038/s41551-024-01284-6` / `10.1101/2023.10.16.562533`, Kang `10.1038/nbt.4042`, CellDISECT `10.1101/2025.06.03.657578` | OpenAlex API (`2026-12-23`; Crossref returned HTTP 429) | All 5 DOIs resolve to the exact cited works (note: CellDISECT bioRxiv consistently labeled **preprint, not peer reviewed**) | **Pass** | Independently reproduced |
| `LICENSE` & `NOTICE` | Pure BSD-3-Clause + upstream attribution in `NOTICE` | Full file read of `LICENSE`, `NOTICE`, `LICENSE_NOTES.md` | Exact standard BSD-3-Clause text, both copyright lines preserved; live GitHub API still returns `NOASSERTION` on unpushed `origin/main` | **Pass locally** (API check post-push) | Directly inspected |
| SHA256 constants & guards | Pinned hashes match `data/CHECKSUMS.md`; checked pre-extract & pre-`pickle.load()` | Direct comparison of `src/download_data.py` constants vs `data/CHECKSUMS.md` + read of `src/data_prep.py:87-96` | All 4 digests match 100% verbatim; `download_data.py` verifies before unzip; `load_gene_embeddings()` verifies before `pickle.load()` | **Pass** | Independently reproduced |
| `.github/workflows/tests.yml` | Pinned `v4`/`v5` SHAs, `cache-dependency-path`, CPU torch, `permissions: contents: read`, `timeout-minutes: 15`, lockfile compatibility | GitHub API tag refs + installed package `METADATA` + PyPI Linux `cp310` wheel check | `actions/checkout` `v4` == `11d5960a326750d5838078e36cf38b85af677262`; `actions/setup-python` `v5` == `a26af69be951a213d495a4c3e4e4022e16d87065`; all checked packages accept `torch==2.1.2+cpu` and have Linux `cp310`/`py3-none-any` wheels; `requirements-lock.txt` = `261` lines (`8` comments + `253` packages); `pywinpty` is marker-gated; `ansicon` stripped | **Pass locally** (live run post-push) | Independently reproduced |
| `tests/` count | AST count vs docs | `ast.parse` on `tests/test_*.py` | `20` total (`14` data-free: `11` in `test_metrics.py` + `3` in `test_data_integrity.py`; `6` `@requires_norman`) | **FAIL in `docs/reproducibility.md:13`** (see `IV-01`) | Independently reproduced |
| `reports/portfolio_summary.*` | Claimed uncommitted / main-checkout-only | `git ls-files reports/` + `git diff` | `portfolio_summary.md` **is tracked in git** (untouched, zero diff); `portfolio_summary.pdf` is untracked | **FAIL in checklist/report** (see `IV-02`) | Directly inspected |
| Live GitHub security state | `refs/pull/1/head` still live | `git ls-remote origin 'refs/pull/*'` + GitHub API commit check | `edb77ead693c0e500d128604bfd43612e09ddc26` still live (HTTP `200`) | **Owner Action** | Independently reproduced |
| Peer-review wording | Preprint never called peer-reviewed | Regex scan across all `*.md` / `CITATION.cff` | Zero occurrences calling Megas et al. peer-reviewed | **Pass** | Directly inspected |

---

## 4. Findings Caught During Independent Verification

### `IV-01` — Stale test counts in `docs/reproducibility.md:13`
- **Severity:** Medium
- **Description:** The new Phase 2 reproduction status table in `docs/reproducibility.md:13` reports the wrong total, data-free, and skipped test counts after the 2 new SHA256 guard tests were added to `tests/test_data_integrity.py`.
- **Exact Evidence:** `docs/reproducibility.md:13` reads `` `pytest tests -q` (11/18 data-free tests run locally and in CPU CI; 7 data-dependent tests skipped without Norman data or sufficient RAM). `` AST inspection of `tests/test_metrics.py` (`11` tests) and `tests/test_data_integrity.py` (`3` data-free + `6` `@requires_norman`) gives **20 total (14 data-free, 6 skipped)** — matching `docs/REMEDIATION_REPORT.md:23`.
- **Expected vs Observed:** Expected `14/20 data-free` and `6 Norman-data-dependent tests skipped`. Observed `11/18` and `7`.
- **Impact:** Directly contradicts the CI output users will see (`14 passed, 6 skipped`) and `docs/REMEDIATION_REPORT.md`.
- **Confidence:** High (Directly inspected & AST-verified).
- **Recommended Action:** Update `docs/reproducibility.md:13` to `14/20 data-free tests` and `6 Norman-data-dependent tests skipped`. (Note: historical references to `18 tests` in `environment_report.md:92,144` and `reproducibility.md:46` accurately describe the pre-remediation runs and should stay.)

### `IV-02` — Inaccurate tracking claim for `reports/portfolio_summary.md`
- **Severity:** Medium
- **Description:** Both `docs/GITHUB_PUBLIC_RELEASE_CHECKLIST.md:14` and `docs/REMEDIATION_REPORT.md:49` describe `reports/portfolio_summary.md` as uncommitted / main-checkout-only.
- **Exact Evidence:** `git -C D:\Disect\celldisect-remediation-wt ls-files reports/` outputs `reports/portfolio_summary.md` (tracked in git at base `d3da88e`, untouched with zero diff on this branch). Only `reports/portfolio_summary.pdf` is untracked / absent from the worktree. *(Neither file was read.)*
- **Expected vs Observed:** Expected accurate distinction between tracked-and-untouched `.md` and untracked `.pdf`. Observed claim that both are uncommitted / main-checkout-only.
- **Impact:** Misleads the owner about what will appear publicly on GitHub when the repository is made public.
- **Confidence:** High (Directly inspected via `git ls-files`).
- **Recommended Action:** Update `docs/GITHUB_PUBLIC_RELEASE_CHECKLIST.md:14` and `docs/REMEDIATION_REPORT.md:49` to state `reports/portfolio_summary.md` is tracked and unmodified (owner should confirm whether it is intended to be public), while `reports/portfolio_summary.pdf` is untracked and absent from the worktree.

### `IV-03` — Incomplete line citation for `scripts/gene_followup.py` (`A.X` input)
- **Severity:** Low
- **Description:** Four documents cite `scripts/gene_followup.py:41` as where log-normalized `A.X` is read (biasing CV and the heuristic "housekeeping-like" flag).
- **Exact Evidence:** `scripts/gene_followup.py:9` reads `Xc = A[ctrl_mask].X` (driving `mean_ctrl`, `frac_ctrl`, `cv_ctrl`, and the heuristic flag at lines `13–16`), whereas line `41` (`col = A.X[:, idx]`) only computes `mean_all`. Cited in `docs/combo_direction_diagnosis.md:50`, `docs/limitations.md:59`, `reports/technical_report.md:260`, and `docs/REMEDIATION_REPORT.md:30`.
- **Expected vs Observed:** Expected `scripts/gene_followup.py:9,41`. Observed `:41` only.
- **Impact:** Minor source-reference imprecision for readers checking the code.
- **Confidence:** High (Directly inspected).
- **Recommended Action:** Change `:41` to `:9,41` in those four references.

### `IV-04` — Minor numbering, wording, and header staleness
- **Severity:** Low
- **Description:** Small editorial inconsistencies remain on the branch:
  - `docs/limitations.md` repeats item number `3.` (lines `18` and `19`) and `7.` (lines `44` and `51`).
  - `reports/technical_report.md:3` still reads `Status: final, 2026-12-22.` (unlike `reports/final_research_summary.md:3`, which notes `audit-remediated 2026-12-23`), and line `:23` notes `18 tests` without clarifying 2 SHA256 guard tests were added post-run.
  - `docs/statistical_methods.md:37` contains a small typo: `"mean wins across single draws 19.0/30 vs 22/30 vs mean_of_5"` (second `vs` should be `for`).
  - `docs/REMEDIATION_REPORT.md:62` lists 4 scripts lacking `--out`/`--check` and omits `scripts/gene_followup.py`, which `docs/reproducibility.md:17` accurately includes.
  - `docs/limitations.md:43` cites `[-0.0049, +0.4275]` for `B2` BCa CI without noting RNG/implementation (`stdlib` BCa with `B=10,000, seed=0` gives `[-0.0003, +0.4345]`; both cross zero).
  - `docs/model_explanation.md:88` / `docs/limitations.md:48` cite `celldisect/_module.py:1145-1152`; exact code is `:1146-1151` (`:1145` comment, `:1152` blank).
- **Confidence:** High (Directly inspected).
- **Recommended Action:** Optional tidy-up pass alongside `IV-01`–`IV-03`.

### `IV-05` — `src/data_prep.py:89` import style & `load_norman` checksum behavior
- **Severity:** Low
- **Description:** `src/data_prep.py:89` uses `from download_data import ...`, assuming `src/` is on `sys.path`. Also, `load_norman()` does not verify `NORMAN_H5AD_SHA256` directly (unlike `load_gene_embeddings()`, which enforces `GENEPT_PICKLE_SHA256` before `pickle.load()`).
- **Exact Evidence:** `src/__init__.py` does not exist; `src/evaluation.py:20` uses the same bare import pattern (`from data_prep import ...`), and all callers (`tests/`, `src/data_inspection.py`, notebooks) prepend `src/` to `sys.path`.
- **Expected vs Observed:** Matches existing repository convention; protects the high-risk `pickle.load()` path. `h5ad` does not execute arbitrary code on load.
- **Impact:** Negligible for normal repo usage; importing `src.data_prep` as a package without `src/` on `sys.path` would raise `ModuleNotFoundError`.
- **Confidence:** High (Directly inspected).
- **Recommended Action:** No change required for release; optionally add a fallback `from .download_data` if `src/` is ever packaged.

### `IV-06` — `README.md` link & `download_data.py` same-size corrupt zip edge case
- **Severity:** Informational
- **Description:** `README.md:72` references `docs/INDEPENDENT_VERIFICATION_REPORT.md` (satisfied by creation of this file). In `src/download_data.py`, if an existing `norman.zip` or `GenePT_emebdding_v2.zip` has the exact expected byte length but corrupted bytes, `download()` returns early and `verify_sha256()` safely raises `ValueError` (refusing to extract), though the user must delete the bad zip manually to re-download.
- **Confidence:** High (Directly inspected).
- **Recommended Action:** None required; safe fail-closed behavior.

---

## 5. Classification of All Open Items

| Category | Items |
|---|---|
| **Genuine blocker (before/at public launch)** | None inside the remediation code diff itself; **owner-only `refs/pull/1/head` (`edb77ea...`) purge** is required so pre-rewrite `hadip1` history is no longer retrievable via GitHub. |
| **Owner-only action** | (1) Submit GitHub Support ticket to purge `refs/pull/1/head` (`edb77ead693c0e500d128604bfd43612e09ddc26`) and verify empty `git ls-remote origin 'refs/pull/*'`. (2) Check/revoke ImgBot at `github.com/settings/installations`. (3) Confirm whether tracked `reports/portfolio_summary.md` is intended to be public (`IV-02`). (4) Decide whether to keep the 3 reachable commits (`5981ba8`, `9c3f5d1`, `c02ff74`) with a non-email 16-char author string. (5) Patch `IV-01`–`IV-03` (optional `IV-04`), merge/push branch, then verify live GitHub Actions green (`14 passed, 6 skipped`) and `license.spdx_id == "BSD-3-Clause"`. |
| **Disclosed limitation (scientifically honest, non-blocking)** | Single `seed=42` split & training run on `celldisect==0.1.7` (all 5 verified upstream behaviors documented); non-disjoint tutorial split & `B1` confounding; `stats_uncertainty.py` CSVs keep 6 duplicate `B3` pairs without multiple-testing correction; `gene_followup.py` reads log-normalized `A.X`; Kang `.h5ad` lacks official checksum and `gdown --kang` fails on `gdown 7.0.0`; Norman Dataverse license unverified (HTTP `403` on `2026-12-23`); Kang file has no stated license; full `.pt` checkpoints & Kang `.h5ad` absent locally; clean Linux setup unverified; scripts lack `--out`/`--check` flags. |
| **Optional future research (out of scope)** | Multi-seed/multi-split retraining; patched `celldisect` (`px_cf.mean`, `adv_period`, multi-covariate); learned linear baseline (e.g., GenePT Ridge); Systema-style centered metrics; Kang `B1`/`B2`; raw-count re-evaluation; checkpoint `px_cf.mean` causal re-scoring; rebuilding stale `D:\Disect\CellDISECT-Research-Exploration.bundle`. |

---

## 6. Verification Limitations & Unresolved Gaps

- **No `pytest` execution or heavy `.h5ad` loading** was performed by this reviewer (read-only/lightweight policy); test counts were verified via Python AST parsing, and dataset metadata was read from `audit/independent-review/verification/norman_h5py_metadata.json` and `data/CHECKSUMS.md`.
- **Base Python lacks `numpy`/`scipy`**, so `B2` BCa CI was independently verified with a pure-stdlib BCa bootstrap (`[-0.0003, +0.4345]`), confirming the qualitative finding (crosses zero) rather than bitwise reproducing `[-0.0049, +0.4275]`.
- **Crossref API returned HTTP `429`** on `2026-12-23`; DOIs were verified via the OpenAlex API instead.
- **Live CI pass, live `spdx_id` detection, and ImgBot installation status** cannot be verified until the owner pushes the branch and checks authenticated GitHub Settings.
- **No dedicated secret scanner (`gitleaks`/`trufflehog`)** was run in this verification pass (prior regex scan status cited as *Reported by project*).
