# SPEC.md — Project Specification
## Predictive Maintenance under Distribution Shift — ML Capstone Project

| | |
|---|---|
| **Version** | 1.0 |
| **Status** | Active |
| **Deliverable** | `bai_tap_cuoi_khoa_<STUDENT_ID>.ipynb` — fully executed notebook with outputs and narrative |
| **Grading** | 10.0 total = 7.0 process (rubric §4) + 3.0 results (**F1 on the test set is the cross-team ranking metric**) |

The key words **MUST**, **MUST NOT**, **SHALL**, **SHOULD**, and **MAY** in this document are to be interpreted as described in RFC 2119.

---

## 1. Overview

### 1.1 Problem Statement
A machining plant operates a fleet of CNC milling machines and intends to move from reactive maintenance (run-to-failure) to predictive maintenance. The objective is a **binary classifier** that predicts whether a machine will fail during the next production shift (`hong_hoc` ∈ {0, 1}) from sensor readings.

### 1.2 Core Challenge — Distribution Shift
Training data originates from **Production Line A** (mature plant, cooler climate, stable operation). Test data originates from **Production Line B** (newly commissioned plant, hotter climate, different load regime). Input distributions therefore differ between train and test, while the underlying physical failure mechanisms are identical. The project's central requirement is to **detect, quantify, and mitigate** this shift.

**Verified shift characterization: pure covariate shift** — P(x) is displaced; P(y|x) is invariant (the assignment explicitly states "same physical failure mechanisms"). This characterization drives Rules R6 and the expected outcome in §6.3.

### 1.3 Repository Layout
```
.
├── SPEC.md                                  ← this document
├── bai_tap_cuoi_khoa_<STUDENT_ID>.ipynb     ← primary deliverable
├── data/
│   ├── train.csv                            ← 14,000 rows, Line A
│   └── test.csv                             ←  6,000 rows, Line B
├── docs/
│   ├── PROJECT_PLAN.md                      ← team allocation & 7-day schedule
│   └── CONCEPTS_EXPLAINED.md                ← plain-language study guide
└── requirements.txt
```
If the data directory in the repository differs (e.g., `Data_Final/`), the notebook data paths MUST be reconciled with the actual layout (see Defect D-2).

### 1.4 Team & Section Ownership
Section ownership MUST be preserved through any refactor (sections map to both the grading rubric and per-member oral-defense responsibility).

| Member | Role | Owned sections |
|---|---|---|
| Minh Khoa | Junior — EDA | 0, 1.x; final clean-machine Run-All |
| Cuong Nguyen | Lead — Pipeline, conclusions, integration | 2.x, 5.x |
| Dan Hon | Senior — Distribution shift (entire Part 3) | 3.1–3.4 |
| Quang Le | Senior — Modeling & evaluation | 4.x |

---

## 2. Data Specification

Source data is immutable. Nothing in this project SHALL modify, regenerate, or filter the provided CSV files.

### 2.1 Schema
| Column | Type / Unit | Description |
|---|---|---|
| `nhiet_do_moi_truong` | float, K | Ambient air temperature (~300 K) |
| `nhiet_do_quy_trinh` | float, K | Process temperature at the cutting point (~310 K) |
| `toc_do_quay` | float, rpm | Spindle rotational speed (~1,540) |
| `momen_xoan` | float, Nm | Torque (~40) |
| `do_mon_dao` | float, min | Cumulative tool wear (0–253) |
| `loai_san_pham` | categorical: L/M/H | Product quality class — **near-zero signal (distractor)** |
| `ca_lam_viec` | categorical: Sáng/Chiều/Đêm | Work shift — **near-zero signal (distractor)** |
| `hong_hoc` | int {0,1} | **TARGET** — failure in the next shift |

### 2.2 Verified Facts (ground truth for regression testing)
All figures below were independently reproduced from the raw data. Any code change producing materially different values indicates a defect.

- **Shapes:** train (14,000 × 8); test (6,000 × 8). No missing values; no duplicates.
- **Class balance:** 7.36% positive (train), 7.95% positive (test) → random-guess AUC-PR baseline ≈ 0.074–0.080. Accuracy is not a valid metric for this problem.
- **Shift magnitudes** (PSI, 10 quantile bins fitted on train):
  `nhiet_do_moi_truong` **1.08** (severe) · `nhiet_do_quy_trinh` **0.55** (severe) · `toc_do_quay` 0.16 (mild) · `momen_xoan` 0.12 (mild) · `do_mon_dao` **0.001** (none). KS-test p ≈ 0 for all features except tool wear (p = 0.86).
- **Mean displacement (test − train):** ambient temp +2.5 K; process temp +1.9 K; speed +70 rpm; torque −3.4 Nm; tool wear ≈ 0.
- **Drift classifier** (train-vs-test on numeric features, cross-validated): AUC ≈ **0.83**; feature importance identifies ambient temperature as the dominant driver, process temperature second.
- **Failure mechanisms** (failure rate by quintile, train):
  - `do_mon_dao` > ~200 min: 4% → **19.4%**
  - `wear × torque` top quintile: **17.2%**
  - `strain_index` (wear × torque / rpm) top quintile: **17.2%**; PSI 0.048 (shift-resistant)
  - `delta_T` (process − ambient) **lowest** quintile: **11.7%** — ⚠️ **LOW ΔT means poor heat dissipation and elevated risk** (see Defect D-1)
  - Mechanical power at both extremes: 10.5% / 8.6% vs ~5–6% mid-range

### 2.3 Verified Performance Benchmarks
Every proposed improvement MUST be compared against these baselines. Values were independently reproduced.

| Configuration | AUC-ROC | AUC-PR | F1 |
|---|---|---|---|
| RF baseline (5 raw + 3 engineered features, balanced class weights) → test | 0.862 | 0.631 | 0.568 @0.5 |
| RF in-domain (train holdout) — measures loss attributable to shift | 0.868 | 0.617 | 0.567 @0.5 |
| HistGradientBoosting (9 numeric + categorical, balanced, lr = 0.08, depth = 4) → test | 0.874 | 0.651 | 0.749 @0.5 · 0.764 @thr* |
| RF (400 trees, depth 12, min leaf 10, balanced) → test | **0.879** | **0.687** | 0.772 @0.5 · **0.776 @thr*** |

**Interpretation:** current performance ceiling ≈ F1 0.77–0.78. The in-domain vs. transfer gap is only ~0.006 AUC — there is almost no shift-induced loss for importance reweighting to recover. A near-zero reweighting improvement is therefore the **expected, correct** result (§6.3, Rule R6).

---

## 3. Functional Requirements (Rubric Mapping)

| ID | Requirement | Points | Notebook section | Status |
|---|---|---|---|---|
| FR-1 | EDA: descriptive statistics, class imbalance, visual train/test distribution comparison, correlation heatmap with commentary | 1.0 | 1.1–1.4 | ✅ Complete |
| FR-2 | Preprocessing: appropriate scaling/encoding; scaler fitted on train only; imbalance handling (class_weight or SMOTE); ≥2 mechanically meaningful engineered features with justification and validation | 1.5 | 2.1–2.3 | ✅ Complete (4 features, dual validation) |
| FR-3 | Shift detection & mitigation: PSI + KS table with severity classification; drift classifier (AUC + feature importance); ≥1 mitigation technique (importance reweighting / threshold calibration) with before/after comparison | 2.0 | 3.1–3.4 | ✅ Complete (both techniques) |
| FR-4 | Modeling: ≥3 models; RandomizedSearchCV + Stratified K-Fold; AUC-ROC, AUC-PR, F1, PR curve; model comparison table | 2.0 | 4.1–4.3 | ✅ Complete (LogReg, RF, HistGBM) |
| FR-5 | Report: clear narrative; operational maintenance insights; limitations and future work | 0.5 | 5.1–5.4 | ✅ Complete |
| FR-6 | Results: F1 on test (cross-team ranking) | 3.0 | — | F1 ≈ 0.77 |

---

## 4. Invariant Rules

These rules apply to **every** change made to this repository, whether by a human or by an automated agent (e.g., Claude Code). A change violating any rule MUST be rejected regardless of any metric improvement it produces.

**R1 — No test-set leakage (highest severity).** Scalers, SMOTE, threshold selection, model selection, and hyperparameter tuning MUST be fitted/decided exclusively on the training set or on validation/OOF folds derived from it. Test labels MAY be touched only in final evaluation cells. Any diff that introduces `yte`/test data into any `.fit(...)`, search, or threshold-selection step MUST be rejected — **including changes that raise F1**. Optimizing the decision threshold directly on the test set constitutes cheating under the grading criteria.

**R2 — Determinism.** `random_state=42` MUST be set on every split, model, CV object, SMOTE instance, and RandomizedSearchCV. All results MUST be reproducible.

**R3 — Linear executability.** The notebook MUST execute cleanly top-to-bottom from a fresh kernel (Restart → Run All). No cell may depend on state defined in a later cell. Where Section 3.3 requires the best hyperparameters found in Section 4, those parameters MUST be hard-coded with a provenance comment rather than reordering the dependency.

**R4 — Fixed metric suite.** AUC-ROC, AUC-PR, F1, and the PR curve are rubric requirements and MUST NOT be removed. Every reported F1 MUST state its decision threshold and the dataset on which that threshold was selected.

**R5 — Dependency discipline.** Prefer scikit-learn-native components (e.g., HistGradientBoosting over XGBoost) to avoid environment failures on the grader's machine. Any new dependency MUST be added to `requirements.txt`.

**R6 — No result manipulation on shift mitigation.** The near-zero improvement from importance reweighting is scientifically correct (pure covariate shift; a sufficiently expressive model already transfers; reweighting reduces the effective sample size to ~33% and increases variance). The following are PROHIBITED: reseeding until a favorable result appears, tuning thresholds on the test set, and cherry-picking runs. The canonical interpretation in §9 MUST be preserved in the notebook narrative.

**R7 — Narrative/output consistency.** Every number quoted in a markdown cell MUST match the output of the code cell it describes. After any code change, affected cells MUST be re-executed and the narrative figures updated.

**R8 — Structural stability.** The section structure 0→5 and per-member ownership (§1.4) MUST be preserved through refactors; they map to the rubric and to oral-defense assignments.

---

## 5. Known Defects (fix in priority order)

### D-1 — [FACTUAL ERROR] Inverted physics for `chenh_lech_nhiet` (Section 2.1 table)
- **Current text:** "large temperature difference = poor heat dissipation" — **direction is inverted**.
- **Verified reality:** LOW ΔT indicates poor heat dissipation (heat trapped in the machine) and elevated failure risk — lowest quintile 11.7% failure vs 6.5% in the highest.
- **Fix:** correct the mechanism description to "small ΔT = heat trapped, poor dissipation → elevated failure risk". Apply the same correction everywhere the mechanism is referenced, including operational insight 5.3(1), which currently repeats the inverted claim.

### D-2 — [RUNTIME ERROR] Data path mismatch
- Notebook reads `data/train.csv` / `data/test.csv`. Verify the repository's actual data directory, standardize on `data/`, fix paths, and confirm the load cell executes.

### D-3 — [INCONSISTENCY] Two different threshold-selection procedures
- Section 3.3 selects the threshold on train OOF predictions **weighted by the density-ratio weights**; Section 4.2's `best_thr()` uses **unweighted** OOF. Both are leakage-free, but the unexplained discrepancy invites oral-defense questions.
- **Fix (choose one):** (a) standardize both on unweighted OOF (recommended for simplicity), or (b) retain both and add a 2–3 sentence markdown note explaining the intent (3.3 = shift-aware threshold via density-ratio weighting; Part 4 = standard shift-agnostic procedure). If (a), re-run and update the F1 figures in narrative 3.3 (per R7).

### D-4 — [SUBMISSION HYGIENE] Metadata
- Populate name/student ID in the header cell; rename the file to `bai_tap_cuoi_khoa_<STUDENT_ID>.ipynb`; review `warnings.filterwarnings('ignore')` — FutureWarnings may be suppressed, but ConvergenceWarnings from LogisticRegression MUST be resolved by raising `max_iter`, not hidden.

### D-5 — [DEFENSE RISK] Comprehension, not just execution
- Not a code defect. Automated assistance MAY add explanatory comments at the non-obvious points: why `cross_val_predict` is used for the drift classifier (avoids optimistically biased AUC from in-sample fitting), the effective-sample-size formula, the purpose of `drop_first=True`, and why PSI is preferred over KS p-values for magnitude when n is large.

---

## 6. Improvement Roadmap

### 6.1 P0 — Mandatory before submission
1. Resolve Defects D-1 through D-4.
2. Append a final **SANITY CHECK** cell: assert data shapes, assert no NaNs in feature matrices, reprint the final metric table with each threshold's provenance ("selected on train OOF; test never touched").
3. Create `requirements.txt` with pinned versions (numpy, pandas, scikit-learn, scipy, matplotlib, seaborn, imbalanced-learn); print `sklearn.__version__` in the setup cell.
4. Validate with `jupyter nbconvert --to notebook --execute` from a clean kernel; retain outputs in the submitted file.

### 6.2 P1 — Result improvement (F1), within Rules R1–R6
5. Increase RandomizedSearchCV `n_iter` from 15 to 40–60 for RF/HistGBM (compute cost only; no methodological change). Expected gain: +0.00–0.01 F1.
6. Stabilize the decision threshold: average the F1-optimal threshold across 5 OOF seeds (still train-only) instead of a single OOF argmax — reduces thr* variance and stabilizes test F1.
7. Soft-voting ensemble of RF + HistGBM (probability averaging), threshold on OOF — typically +0.005–0.015 AUC-PR. If added, include it in the model comparison table (rubric's ≥3-model requirement remains satisfied at 4).
8. Candidate features: `momen_xoan / toc_do_quay` (torque-per-speed) and a binary `do_mon_dao > 200` flag (physical threshold). Every candidate MUST pass the Section 2.2 validation protocol (quintile failure-rate table + PSI); discard any feature that does not improve CV AUC-PR.

### 6.3 P2 — Presentation quality (process points + oral defense)
9. Consolidate shared utilities (`psi`, `eval_at`, `best_thr`, `add_features`) into a single TOOLBOX cell immediately after imports — satisfies the team's "contract functions" convention and removes Section 3.3's implicit dependency.
10. Add a section-ownership table at the top of the notebook (mapping §1.4) in preparation for per-member oral defense.
11. Ensure every section's narrative follows the pattern *what was done → why → what was concluded* (several current comments lack the "why").
12. Add one figure to Section 3.4: ΔF1 bar chart of the four mitigation variants vs baseline, annotated "reweighting ≈ 0 is the theoretical expectation".

### 6.4 P3 — Nice to have
13. Cost-sensitive analysis: precision/recall at three operating thresholds with a cost narrative (missed failure vs false alarm), linked to insight 5.3.
14. Bootstrap confidence intervals for F1/AUC-PR on test (1,000 resamples) — answers "how certain is this number?" in defense.
15. Standalone `verify.py` reproducing the §2.2 facts as a repository regression test.

---

## 7. Common Commands

```bash
# Execute the notebook end-to-end (clean Run-All validation)
jupyter nbconvert --to notebook --execute --inplace bai_tap_cuoi_khoa_<STUDENT_ID>.ipynb

# Environment setup
pip install -r requirements.txt

# Quick data integrity check — expected output: (14000, 8) 0.0736
python -c "import pandas as pd; d=pd.read_csv('data/train.csv'); print(d.shape, d['hong_hoc'].mean())"
```

---

## 8. Definition of Done (applies to every change)
1. Clean top-to-bottom execution from a fresh kernel; no errors; no unresolved serious warnings.
2. No violation of Rules R1–R8. In particular for R1: grep the notebook — `yte`/test data MUST NOT appear in any `.fit(`, hyperparameter search, or threshold-selection step.
3. All narrative figures match cell outputs (R7).
4. F1/AUC-PR not degraded relative to the §2.3 benchmarks, unless the degradation is intentional and documented.
5. Section structure 0→5 and ownership intact (R8).

---

## 9. Canonical Interpretation (preserve verbatim in the notebook narrative)

> "Importance reweighting yields no meaningful improvement because this is pure covariate shift — P(x) is displaced while P(y|x) is invariant, since the physical failure mechanisms are identical across lines. A sufficiently expressive model has learned the true relationship and transfers on its own (the in-domain vs. transfer gap is only ~0.006 AUC). Reweighting additionally reduces the effective sample size to ~33%, increasing variance. The real value of the shift-handling pipeline is detection and monitoring: in deployment on Line B, PSI should be computed on a schedule so that if the shift ever evolves into concept shift, the system raises an alert and triggers labeling of Line B data and retraining."
