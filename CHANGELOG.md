# Changelog

## [Unreleased] — 0.2.0

### New on 2026-12-16
- **Predict on new data:** experiments of kind `predict` write a CSV file with every row, its prediction and the class probabilities (`GET /results/{id}/predictions`).
- **Check the Advisor:** `POST /advisor/checks` stores the predictions, then trains the chosen models the way the predictor's data was measured, with nothing else running. The Advisor page shows predicted next to measured, and how often the 90% intervals held.
- The Advisor warns in low power mode, results record it, and `scripts/collect_meta.py` refuses to measure in it.
- `scripts/collect_meta.py` also measures XGBoost and LightGBM. The published evaluation does not include them yet (docs/problem-statement.md §11).
- Fixed: for a moment, more jobs than the limit could be shown as running.

### Platforms and layout
- Windows, Linux and macOS are supported on x86-64 and ARM64, and CI tests each. Libraries with no build for a system are skipped by the installer.
- Cancelling a job on Windows stops it cleanly; it used to be killed.
- Names in any language work on Windows, and the processor is identified on Windows and ARM.
- Documents moved to `docs/`, and the original demo to `mpa/demo`. `main.py`, `requirements.txt` and `configs/` are gone: use `mpa demo` and `pip install -e .`. The demo's plotting libraries are now an extra (`.[demo]`).
- Text files with many non-English characters were sometimes rejected as "not valid UTF-8".
- Two jobs of the same model that ended together could get the same version number on Postgres, and one failed.

### Added
- Apache-2.0 licence.
- XGBoost and LightGBM adapters (`pip install ".[boosting]"`).
- Cross-validation on the training rows (`cv_folds`), reported as mean ± standard deviation.
- `POST /experiments/{id}/resume`: continue a cancelled or failed run from its last checkpoint.
- `GET /models/versions/{id}/download`, and upload of PyTorch `.zip` models.
- Access token (`MPA_API_TOKEN`) for hosted mode and non-local addresses.
- Dockerfile, `compose.yaml`, docs/deployment.md, CONTRIBUTING.md, SECURITY.md, CODE_OF_CONDUCT.md, issue templates.
- Browser tests (Playwright) with accessibility checks. CI also covers Postgres, PyTorch and Docker.
- Web app: cross-validation, checkpoint, resume, delete-experiment and model-download controls.

### Changed (API behaviour)
- `evaluate` on the dataset a model was trained on returns 422 unless it uses the training run's split and seed. Any other split scored rows the model had already seen: a decision tree reached 0.88 accuracy on random labels.
- Requests with an unknown `Host` header get 400, and writes from a foreign `Origin` get 403 (`MPA_ALLOWED_HOSTS`, `MPA_CORS_ORIGINS`).
- A job over its time limit is now `failed` / `timeout`; it was reported as `cancelled`.
- `/advisor/tradeoff` returns 422 with fewer than five measured datasets.
- A second server on the same `MPA_HOME` refuses to start.
- Unknown `/api/...` addresses return 404 instead of the web page.

### Fixed (audit of 2026-12-15)
- Deleting an experiment that had a result failed with HTTP 500, which also made its model and dataset impossible to delete. Deleting now removes the files on disk too.
- Two uploads at the same time froze the whole server for 30 seconds, and one of them failed.
- Starting a second server marked the first one's running jobs as orphaned.
- Cancelling a job in the instant it was starting had no effect.
- A database error while storing a job event left the job "running" for ever.
- Worker processes kept running after the server was killed.
- A memory sample could arrive after a job's final event.
- The dataset preview showed 50 rows per page but moved on by 20.
- A slow answer for a previously selected item could replace the current one on screen.
- `MPA_HOME=~/.mpa` in a `.env` file created a folder named `~`.
- Database URLs containing `%` could not be migrated.
- `scripts/fetch_openml_cc18.py` needed a package that was not declared (`pip install ".[collect]"`).

## Earlier work on 0.2.0

### Added
- Web app (`web/`): dashboard, datasets, models, experiment builder, live job view, history, comparison, Advisor, hardware monitor, settings. It is served by `mpa serve --static web/dist`. CI builds it.
- `GET /api/v1/advisor/tradeoff`: per-model predicted accuracy, latency, memory and training time with 90% intervals, plus a budgeted pick, from this device's measurements (`MPA_META_RUNS_DIR`).
- Trade-off predictor protocol v2 (`--v1` reproduces v1):
  - bal_acc predicted as dataset level + model-relative part;
  - risk-controlled decision rule (`--risk`, default 0.10) that calibrates a margin on held-out training datasets.
- `results/tradeoff_cc18_m4pro_v1.json` and `results/tradeoff_cc18_m4pro_v2.json`: evaluation on all 72 OpenML-CC18 datasets (M4 Pro).
- PyTorch adapter (`TorchMLPClassifier`, `TorchMLPRegressor`):
  - trains on CPU or the Apple GPU (MPS), with placement verified;
  - falls back from MPS to CPU when an operation is unsupported;
  - halves the batch size and retries when memory runs out;
  - supports early stopping, checkpoints and resume;
  - saves to a safe zip format.
- Jobs record the device actually used (`device.used`, `device.verified`, `fallback_from`). Adapters declare their own artifact type.
- docs/problem-statement.md: precise problem, protocol and pre-registered success criteria.
- `scripts/collect_meta.py`: sequential, resumable meta-dataset collection over OpenML-CC18 (one worker process per dataset × model).
- `mpa/engine/advisor/tradeoff.py`: quality/latency/memory/train-time predictor with split-conformal intervals, budgeted recommendation, Pareto filter, and the grouped-CV evaluation.
- Installable `mpa` package (`pyproject.toml`) with the `mpa` CLI (`serve`, `demo`, `hardware`, `db upgrade`, `run-spec`).
- Model adapter protocol with capabilities and a registry. Plugins load via the `mpa.adapters` entry points.
- scikit-learn adapter:
  - 26 estimators;
  - epoch training with early stopping, checkpoints and resume;
  - skops persistence with type allow-listing.
- Dataset loaders (CSV, TSV, JSON, JSONL, Parquet, XLSX) with content validation, profiling, fingerprinting and seeded splits.
- Task-aware metric registry for classification, regression and clustering, with explicit *unavailable* reasons.
- Inference benchmark engine and environment manifest.
- Hardware detection, with MPS and CUDA verified by test allocation.
- Worker subprocess protocol (NDJSON events), memory watchdog, cancellation and timeouts.
- FastAPI backend under `/api/v1`:
  - SQLAlchemy models and Alembic migrations;
  - a DB-backed job scheduler;
  - SSE job streams;
  - comparisons, reports and reproduction.
- Advisor (meta-learning) trained from experiment history and validated leave-one-dataset-out.
- A test suite of 138 tests; ruff and mypy configuration; GitHub Actions workflow; `.env.example`.

### Changed
- Original modules moved from `src/` to `mpa/engine/` with `git mv`, so their history is kept.
- `compare_with_automl` now takes the *measured* score and time of the selected model (it previously used the predicted accuracy and a hard-coded 0.0 s).
- `update_meta_dataset` now upserts by (dataset, model, config hash) instead of appending.
- `main.py` runs the demo on the fixed modules and works from any directory. It reads `configs/config.yaml`.
- Accuracies printed by the demo differ from the original run. Preprocessing no longer leaks test data, and the split is now stratified.

### Fixed
- The benchmark's FLOPs "unavailable" reason named scikit-learn for every model; it now names the model's framework.
- Training time included saving a checkpoint (and importing the serialisation library) inside the timed section (~0.3 s on every job); native fits no longer checkpoint inside `fit`.
- Job memory measurements included lazily imported I/O libraries (~26 MB); the worker now loads them before taking its memory baseline.

B1–B14 from docs/history/project-audit.md §14, including:
- imputation silently doing nothing on pandas 3;
- identical meta-learner predictions;
- duplicate meta-dataset rows;
- test-data leakage;
- placeholder values in outputs.

### Removed
- `src/models/regression.py` and `src/models/clustering.py`. Their estimators now live in `mpa/engine/adapters/sklearn_catalogue.py`, and `get_regression_models()` / `get_clustering_models()` remain available.
- `src/meta_learning/traditional.py`. `MetaLearnerTraditional` is now in `mpa/engine/advisor/learners.py`.
- The unused `train_*` helper functions. Training goes through `SklearnAdapter.fit`.
- Generated artefacts (`outputs/plots/*.png`, `data/raw/dummy.csv`, `data/meta_data/meta_dataset.csv`) are no longer tracked by git. The local files are kept on disk.
