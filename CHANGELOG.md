# Changelog

## [Unreleased] — 0.2.0.dev0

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
- PROBLEM_STATEMENT.md: precise problem, protocol and pre-registered success criteria.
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

B1–B14 from PROJECT_AUDIT.md §14, including:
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
