# PROJECT_AUDIT.md — MetaPerformanceAnalyzer

**Audit date:** 2026-12-01
**Audited revision:** `1b61a4e` ("Initial commit: Meta-Learning Performance Analyzer framework", 2026-10-14). This is the only commit on GitHub `main`. The local branch `audit/initial-pipeline` points at the same commit.
**Audit host:** MacBook Pro, Apple M4 Pro (12 cores), 24 GB RAM, macOS 26.7.3, Python 3.13.7
**Method:** Every file in the repository was read. The pipeline was run end to end in an isolated copy, and edge cases were probed with small scripts. Nothing in this document rests on the README alone.

---

## 1. Project overview

The repository is a **command-line Python research script**. Its name is *Meta-Learning Performance Analyzer*. It is not a platform, and it has no backend, frontend, database, or API.

A single entry point, `main.py`, runs a fixed 10-step pipeline on a synthetic dataset:

1. Generate `data/raw/dummy.csv` with `sklearn.make_classification` (500 rows, 10 features, binary target).
2. Preprocess it: impute, label-encode, and standard-scale.
3. Extract 8 dataset meta-features.
4. Train three scikit-learn classifiers (LogisticRegression, SVC, RandomForest).
5. Evaluate them (accuracy, weighted precision/recall/F1).
6. Append the meta-features and metrics to `data/meta_data/meta_dataset.csv`.
7. Train an MLP "meta-learner" on that CSV.
8. Predict each model's accuracy from the meta-features.
9. Recommend the model with the highest predicted accuracy.
10. Compute a heuristic difficulty score, run a hyperparameter sensitivity sweep, run an optional TPOT comparison, and save four matplotlib PNGs.

| Item | Value |
|---|---|
| Python source files | 14 modules + `main.py` (~600 lines of code) |
| Tests | **0** |
| Git history | 1 commit, 1 author |
| Packaging | none (no `pyproject.toml`, no `__init__.py`; it relies on implicit namespace packages) |
| Config | `configs/config.yaml`, which **is never read by any code** |

## 2. Original vision (reconstructed)

From the README, the module names, and the code comments, the project was meant to be a **meta-learning research framework**. It would:

- **predict how well an ML algorithm will perform on a dataset** *before* training it, using dataset meta-features;
- **recommend the best algorithm** for a new dataset;
- **quantify dataset difficulty**;
- **benchmark itself against AutoML** (TPOT / auto-sklearn);
- try a **neural (MLP) meta-learner** against traditional ones (RF / linear).

The intended users are researchers and students studying algorithm selection. The intended input is a tabular dataset. The intended outputs are performance predictions, a ranked recommendation, a difficulty score, and plots.

### Contradiction with the new directive

The new directive describes a **general, model-agnostic ML training, evaluation, and benchmarking platform**: multi-framework, with a web UI, hardware-aware execution, and experiment tracking. The original project is narrower. It is **algorithm selection by meta-learning** on tabular data.

The two are **complementary, not conflicting**. A meta-learner can only become useful with a large meta-dataset of real (dataset, model) → performance records. An evaluation platform produces exactly those records as a by-product of every experiment.

**Recommended resolution:**
- Build the evaluation and benchmarking platform as the core.
- Keep meta-learning as a first-class **"Advisor"** module.
- Train the Advisor on the platform's own accumulated experiment history.
- This preserves the original research idea and fixes its biggest defect: it has no real meta-data (see §8).

## 3. Current implementation — feature completion matrix

Legend:
- ✅ works as intended
- 🟡 partial or flawed
- 🔴 exists but broken or misleading
- ⚪ dead code (exists, never used)
- ❌ not implemented

| Feature | Location | Status | Evidence |
|---|---|---|---|
| CSV loading | `data_preprocessing/preprocess.py` | ✅ | runs |
| Missing-value imputation | `preprocess.py:35-41` | 🔴 | **No-op under pandas ≥3.0.** `df[col].fillna(..., inplace=True)` is chained assignment, and Copy-on-Write discards it. The probe left 2 NaNs after "cleaning" and raised `ChainedAssignmentError` warnings. |
| Categorical encoding | `preprocess.py:43-54` | 🟡 | Label-encodes *features* (imposes a false order). Missing categoricals become a literal `"nan"`/`"None"` category. |
| Scaling | `preprocess.py:56-70` | 🟡 | Fit on the **full dataset before the train/test split**, which leaks test data. Also scales the label-encoded categoricals. |
| Meta-feature extraction | `meta_features/extractor.py` | 🟡 | Runs on *already standardised* data, so `mean_variance` is always ≈1.0 (observed 1.002) and carries no information. The "is classification" rule is `nunique < 20`. |
| Base model training | `main.py:61-64` | ✅ | Real `.fit()` calls on 3 sklearn classifiers. Each class is instantiated an extra time just to inspect params. |
| Classification metrics | `evaluation/metrics.py` | 🟡 | Real, but only accuracy and *weighted* P/R/F1. No confusion matrix, ROC-AUC, MCC, balanced accuracy, or macro averages. |
| Regression metrics | `metrics.py` | ⚪ | RMSE and MAE only. Never called. |
| Clustering metrics | `metrics.py` | ⚪/🟡 | Silhouette only. Never called. Returns **-1 on error**, which is a fabricated valid-looking score. |
| Regression / clustering models | `models/regression.py`, `models/clustering.py` | ⚪ | Never used. The `train_*` helpers are unused everywhere. |
| Meta-dataset persistence | `utils/helpers.py` | 🔴 | Appends duplicate rows on every run (3 rows in git → 6 locally → +3 per run). Reads the existing CSV and ignores it. Schema drift is not handled. |
| MLP meta-learner | `meta_learning/neural_mlp.py` | 🔴 | The code is valid, but it is trained on rows from **one dataset** with **no model-identity feature**. Every input row is identical, so it predicts the same number for every model. Observed: `{'LogisticRegression': 0.86358, 'SVM': 0.86358, 'RandomForest': 0.86358}`. It is never evaluated out of sample. |
| Traditional meta-learner | `meta_learning/traditional.py` | ⚪ | Never used. |
| Recommendation | `recommendation/recommender.py` | 🔴 (by input) | The sorting logic is fine. Because the inputs are identical, the "top recommendation" (LogisticRegression) is decided by float rounding, even though RandomForest was actually best (0.94 vs 0.88). |
| Difficulty score | `difficulty/difficulty_score.py` | 🟡 | A hand-weighted heuristic (0.5/0.3/0.2) that has never been validated against real outcomes. The assumption that correlation means harder is arbitrary. It must be labelled as a heuristic. |
| Hyperparameter sensitivity | `hyperparameter/sensitivity.py` | 🟡 | Real 5-fold CV. **On exception it records accuracy 0**, which plots a fabricated value. The `None` values in YAML parse as the string `"None"` (unused anyway). |
| AutoML comparison | `automl_comparison/automl.py` | 🔴 | It compares the meta-learner's *predicted* accuracy against TPOT's *measured* accuracy, which is apples to oranges. `Time_Seconds: 0.0` is a **hard-coded placeholder** presented as a measurement. TPOT is not installed, so the comparison is always skipped. |
| Visualisation | `visualization/dashboard.py` | ✅/🟡 | Static PNGs (not a dashboard). Emits seaborn `FutureWarning`s. `pred_vs_actual` plots in-sample predictions. |
| Config file | `configs/config.yaml` | ⚪ | Never loaded. PyYAML is a dependency for nothing. |
| Notebooks | `notebooks/` | ❌ | Empty (`.gitkeep`). |
| Saved models / reports | `outputs/models`, `outputs/reports` | ❌ | Empty. Nothing ever writes there. |
| Web UI, API, DB, jobs, auth | — | ❌ | None exist. |
| Benchmarking (latency, memory, throughput) | — | ❌ | None. The only timing is the TPOT wall clock. |
| Hardware detection / MPS / GPU | — | ❌ | None. |
| Non-sklearn frameworks | — | ❌ | None. `torch` and `auto-sklearn` are commented out in requirements. |
| Tests / CI / lint / typing | — | ❌ | None. |

## 4. Existing architecture

```mermaid
flowchart LR
  main[main.py<br/>hard-coded script] --> pre[DataPreprocessor]
  pre --> mf[MetaFeatureExtractor]
  main --> models[3 sklearn classifiers]
  models --> ev[evaluate_model]
  ev --> csv[(meta_dataset.csv<br/>append-only)]
  csv --> mlp[MetaLearnerMLP]
  mlp --> rec[Recommender]
  main --> diff[DifficultyScorer]
  main --> sens[run_sensitivity_analysis]
  main --> automl[compare_with_automl]
  main --> viz[matplotlib PNGs]
```

It is a linear script with no interfaces, no plugin points, and no separation between engine and orchestration. All paths are relative to the current working directory, so it only works when launched from the repo root.

## 5. Technology stack

| Layer | Present |
|---|---|
| Language | Python (README claims 3.9+; the local venv is 3.13.7) |
| ML | scikit-learn only |
| Data | pandas, numpy, scipy |
| Plots | matplotlib, seaborn |
| Config | PyYAML (unused) |
| Frontend / backend / DB / infra | none |

## 6. ML models inventory

| Model | Framework | Used | Trained | Evaluated |
|---|---|---|---|---|
| LogisticRegression | sklearn | yes | yes (real) | yes |
| SVC | sklearn | yes | yes (real) | yes |
| RandomForestClassifier | sklearn | yes | yes (real) | yes; also in the sensitivity sweep |
| LinearRegression, DecisionTreeRegressor | sklearn | no | — | — |
| KMeans | sklearn | no | — | — |
| MLPRegressor (meta) | sklearn | yes | yes (on degenerate data) | no |
| RandomForestRegressor / LinearRegression (meta) | sklearn | no | — | — |

No model is ever saved, versioned, or reloaded.

## 7. Dataset inventory

| File | Origin | Notes |
|---|---|---|
| `data/raw/dummy.csv` | synthetic, `make_classification(n=500, f=10, seed=42)` | The only dataset. It is committed even though it is generated. |
| `data/meta_data/meta_dataset.csv` | pipeline output | 3 rows in git. Grows with duplicates on every run. Only one distinct dataset. |
| `data/processed/` | — | Empty local directory, not in git. |

There are no real-world datasets, no loaders for other formats, no validation, and no versioning.

## 8. ML training and evaluation audit — genuineness

- **Genuine:** base-model `.fit()`/`.predict()`, the sklearn metric calls, and the CV in the sensitivity sweep. These produce real numbers.
- **Not genuine or misleading:**
  - The meta-learner's predictions are constant by construction. Shown as "Predicted Accuracies" with a recommendation, they look like a real result but contain no information.
  - The AutoML table's `0.0` seconds is a placeholder, not a measurement.
  - The sensitivity sweep's `0` on error and the clustering metric's `-1` on error are substituted values.
  - `pred_vs_actual.png` is an in-sample comparison on the training dataset.
- **Methodological issues:** preprocessing leaks test data; the meta-features are computed post-scaling; a single unseeded-by-config split is used with no repeated CV or confidence intervals for the base models; and the meta-learner is never validated (leave-one-dataset-out would be the correct protocol).

**Verdict:** the base-model training is real but minimal. The *meta-learning* layer, which is the project's stated purpose, is **not functional**. It needs (a) many datasets, (b) model identity or hyperparameters as inputs, and (c) out-of-sample validation.

## 9. Backend audit

No backend exists. The nearest equivalents are the plain functions in `src/`, which have no stable interface, no type hints, and no error contracts.

## 10. Frontend audit

No frontend exists. `src/visualization/dashboard.py` writes static PNGs. Nothing can be preserved for a web UI apart from the chart *ideas* (model comparison, predicted-vs-actual, difficulty, sensitivity curve).

## 11. Security audit

| Area | Finding |
|---|---|
| Secrets | None committed. `.gitignore` already excludes `.env*` and keeps `.env.example`. |
| Network surface | None (offline script). |
| Untrusted input | None accepted yet. Once uploads exist, model files (pickle/joblib) become **arbitrary-code-execution vectors** and need a safe-loading policy. |
| Supply chain | Requirements use `>=` floors with no upper bounds or lockfile. This already caused a silent behaviour break: pandas 3.0 turned imputation into a no-op. |
| Licence | **No LICENSE file.** The repo is legally "all rights reserved" until one is added (an owner decision). |

## 12. Performance audit

- The pipeline takes about 35 s wall clock on the M4 Pro, almost all of it in the sensitivity sweep (15 RF fits with `n_jobs=-1`).
- Nothing is measured: no latency, memory, throughput, or model size.
- The `meta_dataset.csv` read-then-append pattern is O(n) per run and is racy under concurrency.

## 13. Dependency audit

Versions installed in `.venv` (resolved from unpinned `>=` specs): numpy 2.5.4, pandas 3.0.6, scikit-learn 1.9.1, scipy 1.18.1, matplotlib 3.11.2, seaborn 0.13.2, joblib 1.6.0, PyYAML 6.0.3.

| Package | Licence | Notes |
|---|---|---|
| numpy | BSD-3 (+ bundled MIT/Zlib/0BSD/CC0) | OK |
| pandas | BSD-3 | **The 3.x behaviour change breaks the preprocessor** |
| scikit-learn | BSD-3 | OK |
| scipy | BSD-3 | OK |
| matplotlib | PSF-style Matplotlib licence | permissive, OK |
| seaborn | BSD-3 | deprecation warnings with the current call style |
| joblib | BSD-3 | listed but not imported directly |
| PyYAML | MIT | listed but unused |
| TPOT (optional) | **LGPL-3.0** | review before bundling |
| auto-sklearn (commented) | BSD-3 | Linux-only in practice; does not install on macOS arm64 |

All current dependencies are permissive and compatible with MIT or Apache-2.0.

**Environment note:** the system Python on this Mac has **PyTorch 2.11 with MPS available and verified** (a tensor op ran on `mps:0`). The project venv does not include torch.

## 14. Existing bugs (verified)

| # | Severity | Bug | Evidence |
|---|---|---|---|
| B1 | **Critical** | Imputation silently does nothing on pandas ≥3 | probe: 2 NaNs remain + `ChainedAssignmentError` |
| B2 | **Critical** | Meta-learner outputs identical predictions for all models, so the recommendation is meaningless | run log: 3× `0.86358…` |
| B3 | High | `meta_dataset.csv` accumulates duplicate rows every run, which skews any future meta-training | 3 → 6 rows locally |
| B4 | High | Train/test leakage: scaler fit before split | `main.py:43-49` |
| B5 | High | AutoML table reports hard-coded `0.0` s and compares predicted vs measured accuracy | `automl.py:34` |
| B6 | Medium | Sensitivity sweep records `0` accuracy on failure, which plots a fake point | `sensitivity.py:40-41` |
| B7 | Medium | Clustering metric returns `-1` on error | `metrics.py:31-32` |
| B8 | Medium | Meta-feature `mean_variance` is ≈1 by construction (computed after scaling) | meta CSV: 1.002 |
| B9 | Medium | Categorical features label-encoded and then standardised | `preprocess.py` |
| B10 | Low | `config.yaml` never loaded; `None` in YAML is a string | — |
| B11 | Low | Paths relative to CWD; running from elsewhere fails | — |
| B12 | Low | `logging.basicConfig` called inside a library class | `preprocess.py:16` |
| B13 | Low | seaborn `palette` without `hue` deprecation warnings | run log |
| B14 | Low | Generated artefacts (PNGs, CSVs) are committed to git | `git status` shows them modified after one run |

## 15. Missing features (relative to the directive)

Everything in Parts 3–11 of the directive beyond basic sklearn classification is missing:

- model adapters and other frameworks;
- a model registry and safe loading;
- the training engine (epochs, early stopping, checkpoints);
- the full metric suites;
- benchmarking;
- hardware detection, MPS, and adaptive execution;
- dataset management;
- the API, DB, and job system;
- the web application;
- experiment tracking and reproducibility metadata;
- tests and CI;
- Docker and deployment;
- open-source documentation.

## 16. Technical debt summary

1. A monolithic script with no interfaces, so nothing is extensible without editing `main.py`.
2. No package structure, no tests, and no typing, so refactoring is unsafe until tests exist.
3. Unpinned dependencies have already caused a silent correctness bug.
4. The CSV is used as a database.
5. Dead modules (regression, clustering, traditional meta-learner, `train_*` helpers, config).
6. Placeholder values in outputs (B5–B7).

## 17. Recommended improvements (summary — detail in FEATURE_ROADMAP.md)

1. **Fix B1–B9 in place** in the existing modules, behind regression tests. The modules are small and worth keeping.
2. Turn `src/` into an installable package (`mpa`), with the existing modules relocated, not rewritten.
3. Introduce the **ModelAdapter** protocol. The sklearn adapter wraps the existing classifier, regressor, and clusterer code.
4. Build the evaluation, benchmark, and hardware services as engine modules **with no web dependency**.
5. Add FastAPI + SQLAlchemy/Alembic (SQLite locally, Postgres hosted) and a process-isolated job runner.
6. Add a React + TypeScript web app on top of the API.
7. Rebuild the meta-learner as the **Advisor**, trained on real experiment history with leave-one-dataset-out validation.
