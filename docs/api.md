# API

The authoritative, always-current reference is the OpenAPI document served by the app. Start the server with `mpa serve`, then open:

- Interactive docs: `http://127.0.0.1:8765/api/v1/docs`
- Machine-readable schema: `/api/v1/openapi.json` (the web client's types are generated from it)

This page explains the conventions and the workflow. The table below lists all 44 operations.

## Conventions

| Topic | Rule |
|---|---|
| Base path | `/api/v1`. Breaking changes require `/api/v2`; existing contracts are not changed silently. |
| Errors | `application/problem+json` (RFC 9457): `{type, title, status, detail, code, instance, request_id, ...}`. Validation errors add `errors[]`. |
| Error codes | `validation_error` (422), `invalid_config` (422), `dataset_error` (422), `unsupported` (422), `untrusted_model` (422), `unauthorized` (401), `forbidden_origin` (403), `not_found` (404), `conflict` (409), `payload_too_large` (413), `unsupported_media_type` (415), `insufficient_resources` (507), `internal_error` (500) |
| Request id | Every response carries `X-Request-ID` (echoed if the client sent one). It also appears in error bodies and access logs. |
| Pagination | List endpoints take `limit` (≤500) and `offset` and return `{items, total, limit, offset}`. |
| Uploads | `multipart/form-data`. Size limit is `MPA_MAX_UPLOAD_BYTES`. Extension allow-lists apply. Content is checked (magic bytes / UTF-8). Files are stored under server-chosen names; the client's filename is sanitised and kept only as metadata. |
| Values | Metric and benchmark values carry `status`/`kind` (`ok`/`measured`, `unavailable` + `reason`, `estimated`, `heuristic`). Placeholder numbers are never returned. |
| Auth | None by default: the server binds to 127.0.0.1. If `MPA_API_TOKEN` is set (required for hosted mode and other addresses), send `Authorization: Bearer <token>`, or HTTP Basic with the token as password. Only `/system/health` is open. |
| Origin | Unknown `Host` headers get 400. Writes with a foreign `Origin` get 403. |

## Why there are no `/training`, `/evaluation` or `/benchmark` endpoints

Training, evaluation and benchmarking are **experiment kinds**: `POST /experiments` with `kind = train | evaluate | benchmark | predict`. Separate endpoints would duplicate the same lifecycle (validate → queue job → stream events → store result).

## Typical workflow

```text
POST /datasets                    (multipart: file, name, target_column)  -> dataset + version 1 with profile
POST /models                      {name, estimator: "RandomForestClassifier", task, params}
POST /experiments                 {name, kind: "train", model_id, dataset_version_id,
                                   split, training, benchmark, metrics, device, seed} -> experiment + queued job
GET  /jobs/{id}/stream            Server-Sent Events: status/progress/epoch/metric/resource/log/... then "end"
GET  /results?experiment_id=...   metrics, training history, benchmark, environment manifest
GET  /results/compare?ids=a,b     side by side + warnings if hardware/dataset/task differ
GET  /results/{id}/report?format=markdown|html|json
POST /experiments/{id}/reproduce  re-run with the recorded config (same seed, same dataset version)
POST /experiments/{id}/resume     continue a cancelled or failed run from its last checkpoint
```

### Experiment body (main fields)

| Field | Notes |
|---|---|
| `kind` | `train` (catalogue models only), `evaluate` / `benchmark` / `predict` (need a model version; the latest is used by default). `predict` needs no target column and ignores `split` and `metrics`. |
| `split` | `{test_size: 0.2, val_size: 0.0, stratify: true, shuffle: true}`. Seeded and deterministic. `evaluate` on the model's own training dataset must use the training run's split and seed (422 otherwise). |
| `cv_folds` | 0 (off) or 2–20; `train` only. Cross-validates on the training rows; the result is in `training.cross_validation`. Not combinable with early stopping. |
| `training` | `{epochs, batch_size, learning_rate, optimizer, loss, early_stopping: {enabled, patience, min_delta}, checkpoint_every, threads}`. `epochs` applies only to iterative models (`capabilities.iterative`). Knobs a model lacks are rejected, never ignored. |
| `benchmark` | `{enabled, warmup, repetitions, batch_sizes, max_seconds_per_batch_size, measure_load_time}` |
| `metrics` | Names from `GET /metrics?task=...`; default is the task's default set. Inapplicable names are rejected. |
| `device` | `auto | cpu | mps | cuda`. It must be supported by the model's adapter (scikit-learn is CPU only). |

## Endpoints

| Tag | Method | Path | Summary |
|---|---|---|---|
| datasets | `GET` | `/api/v1/datasets` | List datasets |
| datasets | `POST` | `/api/v1/datasets` | Upload a new dataset (version 1) |
| datasets | `GET` | `/api/v1/datasets/formats` | Supported file extensions |
| datasets | `GET` | `/api/v1/datasets/{dataset_id}` | Get dataset with versions |
| datasets | `DELETE` | `/api/v1/datasets/{dataset_id}` | Delete (409 if used by experiments) |
| datasets | `POST` | `/api/v1/datasets/{dataset_id}/versions` | Upload a new version |
| datasets | `GET` | `/api/v1/datasets/versions/{version_id}` | Profile + meta-features + difficulty (heuristic) |
| datasets | `GET` | `/api/v1/datasets/versions/{version_id}/preview` | Paged rows |
| datasets | `POST` | `/api/v1/datasets/versions/{version_id}/split-preview` | Row counts and class balance a split would produce |
| models | `GET` | `/api/v1/models` | List models |
| models | `POST` | `/api/v1/models` | Register a catalogue model with parameters (validated) |
| models | `POST` | `/api/v1/models/upload` | Upload a pretrained artifact (.skops; .zip for PyTorch; .pkl/.joblib only with `trusted=true`, local mode only) |
| models | `GET` | `/api/v1/models/catalogue` | Built-in trainable models with capabilities |
| models | `GET` | `/api/v1/models/frameworks` | Every known framework with its real status (`available`/`unavailable`) |
| models | `GET` | `/api/v1/models/{model_id}` | Get model with versions and capabilities |
| models | `GET` | `/api/v1/models/versions/{version_id}/download` | Download a trained or uploaded model file |
| models | `DELETE` | `/api/v1/models/{model_id}` | Delete (409 if used by experiments) |
| experiments | `GET` | `/api/v1/experiments` | List experiments |
| experiments | `POST` | `/api/v1/experiments` | Create an experiment and queue its job |
| experiments | `GET` | `/api/v1/experiments/{experiment_id}` | Get experiment with jobs |
| experiments | `DELETE` | `/api/v1/experiments/{experiment_id}` | Delete (409 while a job is active) |
| experiments | `POST` | `/api/v1/experiments/{experiment_id}/reproduce` | Re-run with exactly the recorded configuration |
| experiments | `POST` | `/api/v1/experiments/{experiment_id}/resume` | Continue from the last checkpoint (409 if there is none, or the run succeeded) |
| jobs | `GET` | `/api/v1/jobs` | List jobs (`status=running,queued`) |
| jobs | `GET` | `/api/v1/jobs/{job_id}` | Job status / progress / error |
| jobs | `POST` | `/api/v1/jobs/{job_id}/cancel` | Cancel (queued → immediate; running → SIGTERM, then SIGKILL after 10 s) |
| jobs | `GET` | `/api/v1/jobs/{job_id}/events` | Stored events (`after`, `types`) |
| jobs | `GET` | `/api/v1/jobs/{job_id}/stream` | Server-Sent Events until the job finishes |
| results | `GET` | `/api/v1/results` | List results |
| results | `GET` | `/api/v1/results/summaries` | Compact rows for tables and charts |
| results | `GET` | `/api/v1/results/compare` | Side-by-side comparison; flags hardware/dataset/task differences |
| results | `GET` | `/api/v1/results/{result_id}` | Full result |
| results | `GET` | `/api/v1/results/{result_id}/predictions` | CSV file of a `predict` job (404 for other kinds) |
| results | `GET` | `/api/v1/results/{result_id}/report` | Export report (json / markdown / html) |
| system | `GET` | `/api/v1/system/health` | Liveness + DB connectivity |
| system | `GET` | `/api/v1/system/info` | Version, mode, limits, frameworks |
| system | `GET` | `/api/v1/system/summary` | Dashboard figures computed from stored data |
| system | `GET` | `/api/v1/hardware` | Detected hardware (accelerators verified by allocation) |
| system | `GET` | `/api/v1/hardware/live` | Current CPU / memory utilisation |
| system | `GET` | `/api/v1/metrics` | Metric registry (`task` filter) |
| advisor | `GET` | `/api/v1/advisor/recommend` | Meta-learning recommendation, or `insufficient_data` |
| advisor | `GET` | `/api/v1/advisor/tradeoff` | Predicted accuracy / latency / memory / training time per candidate with 90% intervals, plus a budgeted pick (`latency_budget_ms`, `memory_budget_mb`, `risk`). Uses this device's measurements; 422 `unsupported` if there are fewer than five datasets (docs/problem-statement.md §9–10) |
| advisor | `POST` | `/api/v1/advisor/checks` | `{dataset_version_id, models}`: store the predictions, then train those models to check them. These jobs run alone |
| advisor | `GET` | `/api/v1/advisor/checks` | Predicted and measured values, and how many measurements fell inside the interval |

## Job event types (SSE `event:` names and `/events` `type`)

| Type | Payload |
|---|---|
| `status` | `{state}` |
| `progress` | `{stage: data/fit/train/evaluate/cross-validate/benchmark/predict, fraction, message}` |
| `epoch` | `{epoch, loss_name, train_loss, val_loss?, best, epochs_total}` |
| `metric` | `{name, status, value, reason, higher_is_better}` |
| `resource` | `{stage: feasibility|sample, rss_bytes, cpu_percent, ...}` |
| `log` | `{level, logger, message}` (worker stderr is captured as `level=STDERR`) |
| `artifact` | `{name, path, bytes}` |
| `result` | `{stored: bool}` (the full result is available at `/results`) |
| `error` | `{code, message, traceback?}` |
| `job` / `end` | SSE only: a job snapshot after new events, and when the job finishes |
