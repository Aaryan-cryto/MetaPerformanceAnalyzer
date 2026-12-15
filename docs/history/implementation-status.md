# Implementation status

Updated after every development phase. Legend: **Completed** · **Partial** · **Pending** · **Blocked** · **Needs verification**.
Test evidence: docs/testing.md (latest run 2026-12-15).

## Phase 0 — Repository discovery: **Completed** (2026-12-01)

docs/history/project-audit.md, docs/architecture.md and docs/history/roadmap.md were written. Bugs B1–B14 were identified, each with evidence.

## Phase 1 — Architecture and planning: **Completed** (2026-12-01)

The owner approved D1 (evaluation platform + Advisor), D2 (FastAPI / SQLAlchemy / SQLite→Postgres / React+TS / subprocess workers) and D3 (`src/` → installable `mpa` package). D4 (licence) was decided on 2026-12-15: Apache-2.0. D5 (hosting) remains open.

## Phase 2 — Core functionality: **Completed**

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
| CF8 | Bounded dependency ranges + verified constraints snapshot; CI matrix | Completed | `pyproject.toml`, `requirements/constraints-py313-macos-arm64.txt`; CI is green on macOS and Linux, Python 3.11–3.13 |
| CF9 / B10–B14 | Config loaded, CWD-independent, no `basicConfig` in library code, no seaborn warnings, generated files untracked | Completed | demo test runs from `/` and asserts no FutureWarning; `.gitignore` updated; outputs removed from the git index (files kept on disk) |

### Engine and backend

| ID | Item | Status | Notes |
|---|---|---|---|
| E1 | Package, ruff, mypy, pytest | Completed | ruff and mypy are clean |
| E2 | Adapter protocol + capabilities + registry + entry-point plugins | Completed | A framework that is not installed is listed as `unavailable` with the reason |
| E3 | scikit-learn adapter (26 estimators, skops safe loading) | Completed | |
| E4 | Loaders (CSV/TSV/JSON/JSONL/Parquet/XLSX), profiler, fingerprint | Completed | Image/text dataset loaders: **Pending** |
| E5 | Deterministic splitter | Completed | k-fold CV on the training rows: `test_cross_validation` |
| E6 | Metric registry (classification / regression / clustering) | Completed | NLP / CV / time-series metrics: **Pending** (F7–F9) |
| E7 | Training engine (epochs, early stopping, checkpoints, resume, cancellation, seeds) | Completed | Resume through the API and the job page: `test_resume_continues_from_the_last_checkpoint` |
| E8 | Benchmark engine | Completed for CPU | FLOPs and GPU utilisation are reported as *unavailable* |
| E9 | Environment manifest | Completed | |
| E10 | Worker process, NDJSON protocol, memory watchdog, cancellation, timeout | Completed | On Windows a job is killed, not stopped cleanly |
| E11 | Advisor trained from experiment history | Completed | Becomes useful only after ≥ 5 datasets are in the history |
| B-1…B-8 | API, DB + migrations, routers, uploads, scheduler, SSE, reports, reproduce | Completed | API tests also pass on Postgres; access token for non-local use |

## Problem-statement track (docs/problem-statement.md), started 2026-12-01

| Item | Status | Evidence / notes |
|---|---|---|
| Precise problem, protocol, pre-registered success criteria | Completed | docs/problem-statement.md |
| Positioning vs. HAPEns, Caml | Completed | docs/problem-statement.md §3 |
| Meta-dataset collector (sequential, resumable) | Completed | `scripts/collect_meta.py`; pilot verified |
| Measurement fixes found by the pilot (train time incl. checkpoint save; memory incl. lazy imports) | Completed | CHANGELOG "Fixed" |
| Collection on OpenML-CC18, device 1 (M4 Pro) | Completed | 645/648 ok, 3 timeouts; `data/meta_runs/*.jsonl` (not committed; machine-specific) |
| Predictor + conformal intervals + budgeted pick + Pareto + evaluation | Completed (code) | `mpa/engine/advisor/tradeoff.py`, `tests/test_tradeoff.py` (real-data fixture) |
| Results against success criteria | Completed (device 1) | docs/problem-statement.md §8, `results/tradeoff_cc18_m4pro_v1.json`. Criteria 1–2 met; criterion 3 met as written, but 81% abstention |
| Protocol v2: relative-accuracy decomposition + risk-controlled decision rule | Completed | docs/problem-statement.md §9 (registered) and §10 (results); `results/tradeoff_cc18_m4pro_v2.json`; all 3 v2 criteria met (MAE a tie with B1; risk rule picks λ = 0 at ε = 0.10) |
| Cross-device generalisation | **Blocked** | needs the collector run on ≥ 3 other machines |
| Measurement test-retest noise | Completed (12 smallest datasets, same day) | docs/problem-statement.md §8. Noise is well below the prediction error, except for training time (about ⅓) |

## Phase 3 — MacBook optimisation: **Completed** (2026-12-01)

| ID | Item | Status | Evidence |
|---|---|---|---|
| H1 | Hardware detection | Completed | `test_hardware_detection_matches_this_machine` |
| F3 | PyTorch adapter (tabular MLP classifier/regressor) | Completed | `tests/test_torch_adapter.py` (15 tests) |
| H2 | Device selection plus post-placement verification; the job reports the device actually used | Completed | `test_trains_on_device_and_verifies_placement[mps]`, `test_worker_job_runs_on_mps_and_reports_it` |
| H3 | MPS→CPU fallback | Completed | `test_unsupported_op_falls_back_to_cpu` (injected fault) |
| H4 | Memory feasibility check plus per-job watchdog | Completed | Phase 2 tests |
| H5 | Out of memory → halve batch size and retry | Completed | `test_out_of_memory_halves_batch_size` (injected fault) |
| H6 | docs/platforms.md with measured CPU-vs-MPS numbers | Completed | — |
| — | Safe PyTorch artifacts (tensor-only weights; malicious archives refused) | Completed | `test_malicious_archives_are_rejected` |

Not done (deliberately left out of the phase):
- Non-MLP architectures.
- CUDA on real hardware.

## Phase 4 — Web application: **Completed** (2026-12-15)

React 19 + TypeScript + Vite in `web/`; types generated from the OpenAPI schema (`npm run gen:api`). Served by `mpa serve --static web/dist`. Every page reads live API data; there are no placeholder controls.

| ID | Page | Status | Evidence |
|---|---|---|---|
| W0 | Layout shell, light/dark theme, generated API types, error boundary | Completed | axe finds no serious problem on any main page, light or dark (`web/e2e`) |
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
| W11 | Playwright e2e in CI | Completed | `web/e2e/core.spec.ts`: upload, register, train, compare, cancel, resume, delete, Advisor |

Not tested: browsers other than Chromium.

## Phase 5 — Hardening: **Completed** (2026-12-15)

A full audit found the problems listed in CHANGELOG.md ("audit of 2026-12-15"). Each was reproduced first, then fixed with a test (`tests/test_hardening.py`).

F1 (XGBoost) and F2 (LightGBM) are completed: `test_boosting_frameworks_end_to_end`.

## Phase 6 — Deployment: **Completed for self-hosting**

Dockerfile, `compose.yaml`, access token, health check and docs/deployment.md. A public hosted instance (D5) needs the owner's account and budget.

## Phase 7 — Open source: **Completed**

README, CONTRIBUTING, SECURITY, CODE_OF_CONDUCT, issue and pull request templates, Dependabot, CI. All runtime dependencies use permissive licences (MIT, BSD, Apache-2.0, PSF); the optional Postgres driver is LGPL-3.0. Licence: Apache-2.0, chosen by the owner on 2026-12-15 (D4).

## Not planned

These roadmap items do not serve the problem statement (tabular data) and are left out: F4 Transformers, F5 TensorFlow, F6 custom Python models, F7 text metrics, F8 vision metrics, F9 time series, user accounts, object storage, and a remote agent.
