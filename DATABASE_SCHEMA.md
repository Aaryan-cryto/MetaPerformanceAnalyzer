# DATABASE_SCHEMA.md

- **ORM:** SQLAlchemy 2 (`mpa/api/db.py`).
- **Migrations:** Alembic (`mpa/migrations/versions/`). They are applied automatically by `mpa serve`, or manually with `mpa db upgrade`.
- **Engines:** SQLite (local default, WAL mode, foreign keys ON) is verified by tests. Postgres is the planned hosted engine, but migrations against it are **not yet tested** (Phase 6).

Large objects are **never** stored in the database. Dataset files, model artifacts, checkpoints and job outputs live under `MPA_HOME` (`datasets/`, `artifacts/`, `jobs/`). The database stores their paths, SHA-256 hashes and sizes.

```mermaid
erDiagram
  models ||--o{ model_versions : has
  datasets ||--o{ dataset_versions : has
  experiments }o--|| models : uses
  experiments }o--o| model_versions : "evaluates (evaluate/benchmark)"
  experiments }o--|| dataset_versions : uses
  experiments ||--o{ jobs : runs
  jobs ||--o{ job_events : emits
  jobs ||--o| results : produces
  results ||--o{ metric_values : indexes
  experiments }o--o| experiments : reproduced_from
```

## Tables

| Table | Key columns | Constraints / notes |
|---|---|---|
| `models` | `id`, `name`, `framework`, `estimator`, `task`, `params` (JSON), `source` (`catalogue`/`upload`) | `name` unique |
| `model_versions` | `model_id`, `version`, `source` (`upload`/`trained`), `format`, `artifact_path`, `sha256`, `size_bytes`, `trusted`, `job_id`, `inspection` (JSON) | unique (`model_id`, `version`); cascade on model delete. `job_id` is a plain reference, not a foreign key, to avoid an FK cycle. |
| `datasets` | `id`, `name`, `description` | `name` unique |
| `dataset_versions` | `dataset_id`, `version`, `original_filename`, `format`, `path`, `size_bytes`, `sha256` (file), `fingerprint` (content), `n_rows`, `n_columns`, `target_column`, `profile` (JSON), `meta_features` (JSON) | unique (`dataset_id`, `version`); index on `fingerprint` |
| `experiments` | `name`, `kind`, `task`, `model_id`, `model_version_id`, `dataset_version_id`, `target_column`, `feature_columns`, `config` (JSON: split/training/benchmark/metrics/device), `seed`, `reproduced_from` | FKs `RESTRICT` (models and dataset versions in use cannot be deleted; the API returns 409) |
| `jobs` | `experiment_id`, `status` (`queued`/`running`/`succeeded`/`failed`/`cancelled`), `stage`, `progress`, `message`, `started_at`, `finished_at`, `exit_code`, `error_code`, `error_message`, `pid`, `cancel_requested`, `output_dir` | index (`status`, `created_at`) for the queue |
| `job_events` | `job_id`, `seq`, `ts`, `type`, `payload` (JSON) | unique (`job_id`, `seq`). Stored log lines are capped at 5000 per job. |
| `results` | `job_id` (unique), `experiment_id`, `evaluated_on`, `metrics`, `train_metrics`, `training`, `benchmark`, `timing`, `resources`, `environment`, `model_info`, `data_info`, `notes` (JSON), `hardware_key` | one result per job |
| `metric_values` | `result_id`, `name`, `value`, `status` | unique (`result_id`, `name`); index on `name`. Used for querying and comparison. |

## Reproducibility record

Every result's `environment` JSON holds:
- mpa version and git SHA (with `-dirty` if the working tree had uncommitted changes);
- Python, OS, CPU, cores, RAM, Apple Silicon flag and GPU name;
- tracked package versions;
- seed, the full job config and its hash;
- dataset fingerprint;
- device requested / used / verified.

`hardware_key` lets comparisons flag results from different machines.
