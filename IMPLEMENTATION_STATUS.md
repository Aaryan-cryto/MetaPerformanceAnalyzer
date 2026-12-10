# IMPLEMENTATION_STATUS.md

Updated after every development phase. Legend: **Completed** · **Partial** · **Pending** · **Blocked** · **Needs verification**.
Test evidence: TESTING_REPORT.md (160 tests passing on 2026-12-01, macOS arm64 / Python 3.13.7).

## Phase 0 — Repository discovery: **Completed** (2026-12-01)

PROJECT_AUDIT.md, ARCHITECTURE.md and FEATURE_ROADMAP.md were written. Bugs B1–B14 were identified, each with evidence.

## Phase 1 — Architecture and planning: **Completed** (2026-12-01)

The owner approved D1 (evaluation platform + Advisor), D2 (FastAPI / SQLAlchemy / SQLite→Postgres / React+TS / subprocess workers) and D3 (`src/` → installable `mpa` package). D4 (licence) and D5 (hosting) remain open.

## Phase 2 — Core functionality: **Completed for scikit-learn; other frameworks pending**

### Critical fixes

| ID | Item | Status | Evidence |
|---|---|---|---|
| CF1 / B1 | Imputation under pandas ≥ 3 | Completed | `test_b1_imputation_actually_fills_missing_values` |
| CF2 / B4 | Fit preprocessing on train only | Completed | `test_b4_scaler_is_fit_on_training_rows_only` |
| CF3 / B9 | One-hot categoricals, not scaled | Completed | `test_b9_categoricals_are_one_hot_and_not_scaled` |
| CF4 / B8 | Meta-features on raw data | Completed | `test_meta_features_use_raw_data_b8` |
| CF5 / B3 | Idempotent meta-dataset | Completed | `test_meta_store_upserts_b3`, `test_legacy_demo_runs_and_is_idempotent` |
| CF6 / B5–B7 | No substituted values | Completed | `test_sweep_records_failures_instead_of_zero_b6`, `test_automl_baseline_is_measured_only_b5`, clustering metric test |
| CF7 / B2 | Advisor with model identity, LODO validation, refuses without data | Completed | `test_advisor_refuses_with_insufficient_data_b2`, `test_advisor_learns_model_dependent_predictions` |
| CF8 | Bounded dependency ranges + verified constraints snapshot; CI matrix | Partial | `pyproject.toml`, `requirements/constraints-py313-macos-arm64.txt`. The CI workflow is written but has **not run** (nothing pushed). |
| CF9 / B10–B14 | Config loaded, CWD-independent, no `basicConfig` in library code, no seaborn warnings, generated files untracked | Completed | demo test runs from `/` and asserts no FutureWarning; `.gitignore` updated; outputs removed from the git index (files kept on disk) |

### Engine and backend

| ID | Item | Status | Notes |
|---|---|---|---|
| E1 | Package, ruff, mypy, pytest | Completed | ruff and mypy are clean |
| E2 | Adapter protocol + capabilities + registry + entry-point plugins | Completed | Unimplemented frameworks are listed as `planned` |
| E3 | scikit-learn adapter (26 estimators, skops safe loading) | Completed | |
| E4 | Loaders (CSV/TSV/JSON/JSONL/Parquet/XLSX), profiler, fingerprint | Completed | Image/text dataset loaders: **Pending** |
| E5 | Deterministic splitter | Completed | k-fold CV for experiments: **Pending** (the sweep has CV) |
| E6 | Metric registry (classification / regression / clustering) | Completed | NLP / CV / time-series metrics: **Pending** (F7–F9) |
| E7 | Training engine (epochs, early stopping, checkpoints, resume, cancellation, seeds) | Completed for scikit-learn | Resume is supported by the engine; the API has no "resume job" endpoint yet |
| E8 | Benchmark engine | Completed for CPU | FLOPs and GPU utilisation are reported as *unavailable* |
| E9 | Environment manifest | Completed | |
| E10 | Worker process, NDJSON protocol, memory watchdog, cancellation, timeout | Completed | Windows behaviour **needs verification** |
| E11 | Advisor trained from experiment history | Completed | Becomes useful only after ≥ 5 datasets are in the history |
| B-1…B-8 | API, DB + migrations, routers, uploads, scheduler, SSE, reports, reproduce | Completed | Postgres **needs verification**; auth **Pending** (Phase 6) |

## Problem-statement track (PROBLEM_STATEMENT.md), started 2026-12-01

| Item | Status | Evidence / notes |
|---|---|---|
| Precise problem, protocol, pre-registered success criteria | Completed | PROBLEM_STATEMENT.md |
| Positioning vs. HAPEns, Caml | Completed | PROBLEM_STATEMENT.md §3 |
| Meta-dataset collector (sequential, resumable) | Completed | `scripts/collect_meta.py`; pilot verified |
| Measurement fixes found by the pilot (train time incl. checkpoint save; memory incl. lazy imports) | Completed | CHANGELOG "Fixed" |
| Collection on OpenML-CC18, device 1 (M4 Pro) | Completed | 645/648 ok, 3 timeouts; `data/meta_runs/*.jsonl` (not committed; machine-specific) |
| Predictor + conformal intervals + budgeted pick + Pareto + evaluation | Completed (code) | `mpa/engine/advisor/tradeoff.py`, `tests/test_tradeoff.py` (real-data fixture) |
| Results against success criteria | Completed (device 1) | PROBLEM_STATEMENT.md §8, `results/tradeoff_cc18_m4pro_v1.json`. Criteria 1–2 met; criterion 3 met as written, but 81% abstention |
| Protocol v2: relative-accuracy decomposition + risk-controlled decision rule | Completed | PROBLEM_STATEMENT.md §9 (registered) and §10 (results); `results/tradeoff_cc18_m4pro_v2.json`; all 3 v2 criteria met (MAE a tie with B1; risk rule picks λ = 0 at ε = 0.10) |
| Cross-device generalisation | **Blocked** | needs the collector run on ≥ 3 other machines |
| Measurement test-retest noise | Completed (12 smallest datasets, same day) | PROBLEM_STATEMENT.md §8. Noise is well below the prediction error, except for training time (about ⅓) |

## Phase 3 — MacBook optimisation: **Completed** (2026-12-01)

| ID | Item | Status | Evidence |
|---|---|---|---|
| H1 | Hardware detection | Completed | `test_hardware_detection_matches_this_machine` |
| F3 | PyTorch adapter (tabular MLP classifier/regressor) | Completed | `tests/test_torch_adapter.py` (15 tests) |
| H2 | Device selection plus post-placement verification; the job reports the device actually used | Completed | `test_trains_on_device_and_verifies_placement[mps]`, `test_worker_job_runs_on_mps_and_reports_it` |
| H3 | MPS→CPU fallback | Completed | `test_unsupported_op_falls_back_to_cpu` (injected fault) |
| H4 | Memory feasibility check plus per-job watchdog | Completed | Phase 2 tests |
| H5 | Out of memory → halve batch size and retry | Completed | `test_out_of_memory_halves_batch_size` (injected fault) |
| H6 | HARDWARE_COMPATIBILITY.md with measured CPU-vs-MPS numbers | Completed | — |
| — | Safe PyTorch artifacts (tensor-only weights; malicious archives refused) | Completed | `test_malicious_archives_are_rejected` |

Not done (deliberately left out of the phase):
- Uploading PyTorch models.
- Non-MLP architectures.
- TensorFlow Metal execution.
- CUDA on real hardware.

## Phase 4 — Web application: **Partial** (2026-12-01)

React 19 + TypeScript + Vite in `web/`; types generated from the OpenAPI schema (`npm run gen:api`). Served by `mpa serve --static web/dist`. Every page reads live API data; there are no placeholder controls.

| ID | Page | Status | Evidence |
|---|---|---|---|
| W0 | Layout shell, light/dark theme, generated API types, error boundary | Completed | Storybook and an a11y linter: **not done** |
| W1/W2 | Dashboard (doubles as the landing page) | Completed | Counts come from `/system/summary` |
| W3 | Models: frameworks with real status, catalogue with capabilities, register (parameters validated on submit), upload, delete | Completed | Invalid `n_estimators=-5` shows `invalid_config` |
| W4 | Datasets: upload, profile, columns, paged preview, split preview, new version, delete | Completed | Real OpenML credit-g uploaded through the form |
| W5 | Experiment builder: only the device, epoch and metric options valid for the chosen model and this machine | Completed | RF offers CPU only; Torch MLP offers CPU/MPS and epochs |
| W6 | Live job: SSE progress, loss curves, memory, metrics, log, cancel | Completed | Torch MLP trained on MPS live; a 300-epoch job cancelled at epoch 27 |
| W7 | Comparison with hardware/data warnings and best-value highlighting | Completed | — |
| W8 | History, result detail, reproduce, HTML/Markdown/JSON export | Completed | Reproduce re-ran and succeeded; exports return 200 |
| W9 | Hardware monitor (live CPU/RAM, per-core, verified accelerators) | Completed | GPU utilisation shown as unavailable on macOS |
| W10 | Settings and docs | Completed | Server settings are read-only; they come from `MPA_*` |
| — | Advisor page on the new `/advisor/tradeoff` endpoint | Completed | `test_tradeoff_advisor_endpoint` |
| W11 | Playwright e2e in CI | **Pending** | Verification so far was manual, in a browser, on 2026-12-01 |

Not measured: Lighthouse accessibility score. Not tested: browsers other than the Chromium-based app pane.

## Phases 5–7: **Pending**

- Hosting (D5) needs owner accounts.
- The licence (D4) needs an owner decision.
