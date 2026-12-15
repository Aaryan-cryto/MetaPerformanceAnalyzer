# ARCHITECTURE.md — MetaPerformanceAnalyzer

Status: **Approved 2026-12-01.**

- Section 1 describes the original code.
- Sections 2 onward describe the design. The engine, backend and web application are implemented, with adapters for scikit-learn, XGBoost, LightGBM and PyTorch. The Keras, Transformers and custom adapters, and the multi-user hosted mode in §2.6 (object storage, remote agent), were not built (see IMPLEMENTATION_STATUS.md).
- Implementation note: the job queue claims work with an atomic `UPDATE … WHERE status='queued'` on both SQLite and Postgres, rather than `SKIP LOCKED`.

---

## 1. Existing architecture (as of `1b61a4e`)

A single-process script. `main.py` imports plain functions and classes from `src/*` and calls them in a fixed order. State lives in CWD-relative files.

```mermaid
flowchart TD
  subgraph script["main.py (one process, CWD-relative paths)"]
    gen[create_dummy_dataset] --> pre[DataPreprocessor.process]
    pre --> split[train_test_split]
    pre --> mfe[MetaFeatureExtractor]
    split --> fit[3 × sklearn .fit/.predict]
    fit --> ev[evaluate_model]
    ev --> upd[update_meta_dataset]
    upd --> mlp[MetaLearnerMLP.train/predict]
    mlp --> rec[Recommender.recommend]
    mfe --> diff[DifficultyScorer]
    split --> sens[run_sensitivity_analysis]
    split --> aml[compare_with_automl]
    ev --> viz[dashboard.plot_*]
  end
  raw[(data/raw/dummy.csv)] --> pre
  upd --> meta[(data/meta_data/meta_dataset.csv)]
  meta --> mlp
  viz --> png[(outputs/plots/*.png)]
```

**Communication:** direct Python calls only. There are no interfaces, no persistence beyond CSV/PNG, and no concurrency.

---

## 2. Target architecture — three independent systems

```mermaid
flowchart LR
  subgraph web["C. Web application (React + TypeScript)"]
    ui[Pages: Landing, Dashboard, Model Lab,<br/>Dataset Lab, Experiment Builder, Live Run,<br/>Compare, History, Hardware, Docs/Settings]
  end

  subgraph api["B. Application backend (FastAPI)"]
    rest["/api/v1/* REST<br/>(validated, versioned, OpenAPI)"]
    sse[SSE event stream<br/>job progress/logs]
    svc[Services: models, datasets,<br/>experiments, jobs, results]
    sched[Job scheduler<br/>DB-backed queue]
    db[(SQL DB<br/>SQLite local / Postgres hosted)]
    store[(Artifact store<br/>filesystem local / S3-compatible hosted)]
  end

  subgraph engine["A. ML execution engine (Python package mpa.engine)"]
    worker[Worker process<br/>one per job]
    adapters[Model adapters<br/>sklearn · xgboost · lightgbm · torch · keras · HF · custom]
    train[Training engine]
    evals[Evaluation engine<br/>task-aware metric registry]
    bench[Benchmark engine]
    hw[Hardware layer<br/>detect · device select · resource guard]
    data[Dataset loaders + profiler]
    advisor[Advisor<br/>meta-learning, from original project]
  end

  ui -- HTTPS JSON --> rest
  ui -- EventSource --> sse
  rest --> svc --> db
  svc --> store
  svc --> sched
  sched -- spawn subprocess<br/>job spec JSON --> worker
  worker -- progress events / results JSON --> sched
  worker --> adapters & train & evals & bench & hw & data
  worker -- artifacts --> store
  advisor -- reads experiment history --> db
```

### 2.1 Boundaries and contracts

| From → To | Mechanism | Contract |
|---|---|---|
| Web → Backend | HTTPS REST `/api/v1/...` + Server-Sent Events | OpenAPI schema generated from Pydantic models. A TypeScript client is generated from it, so the frontend can never drift from the API. |
| Backend → Engine | **Subprocess** (`python -m mpa.engine.worker --job <id>`) | Input: a validated `JobSpec` JSON. Output: a newline-delimited JSON event stream on stdout (`progress`, `metric`, `log`, `resource`, `artifact`, `result`, `error`) and an exit code. |
| Engine → Storage | Filesystem paths handed in by the backend | The engine never opens the DB. It writes only under its job's artifact directory. |
| Engine → Hardware | `mpa.engine.hardware` API | `detect() -> HardwareProfile`, `select_device(adapter, prefs) -> Device`, `ResourceGuard` context manager. |

**Why a subprocess and not in-process threads:**
- Process isolation: a crashing or leaking model cannot take down the API.
- Hard cancellation (SIGTERM, then SIGKILL).
- Per-job memory watchdog (the guard checks RSS and kills the job over its limit).
- Clean GPU/MPS memory release when the process exits.
- Untrusted-model loading can later move into a stricter sandbox without changing the contract.

**Why a DB-backed queue and not Redis/Celery:** local mode must be a single `pip install` plus one command. A `jobs` table with row-level claim (SQLite `BEGIN IMMEDIATE`, Postgres `SKIP LOCKED`) is enough for single-host concurrency. The scheduler interface stays swappable.

### 2.2 Model adapter architecture

```mermaid
classDiagram
  class ModelAdapter {
    <<Protocol>>
    +framework: str
    +capabilities: Capabilities
    +load(source, trust) ModelHandle
    +init(spec) ModelHandle
    +fit(handle, data, cfg, callbacks) FitResult
    +predict(handle, X, batch_size) Predictions
    +predict_proba(handle, X)
    +save(handle, path) ArtifactRef
    +metadata(handle) ModelMetadata
    +supported_devices() list~Device~
    +to_device(handle, device)
    +release(handle)
  }
  class Capabilities {
    trainable: bool
    fine_tunable: bool
    inference: bool
    proba: bool
    tasks: set~Task~
    devices: set~DeviceKind~
    safe_formats: set~str~
  }
  ModelAdapter --> Capabilities
  ModelAdapter <|.. SklearnAdapter
  ModelAdapter <|.. XGBoostAdapter
  ModelAdapter <|.. LightGBMAdapter
  ModelAdapter <|.. TorchAdapter
  ModelAdapter <|.. KerasAdapter
  ModelAdapter <|.. HFTransformersAdapter
  ModelAdapter <|.. CustomPythonAdapter
```

- Adapters register through Python entry points (`mpa.adapters`). Third-party packages can add frameworks without touching the core.
- An adapter whose framework is not installed reports itself as **unavailable** with the reason. The UI shows that state; it is never hidden or faked.
- The existing `src/models/{classification,regression,clustering}.py` model catalogues become the built-in sklearn estimator catalogue behind `SklearnAdapter`.

**Safe loading policy:**

| Format | Policy |
|---|---|
| `skops` (sklearn), `safetensors` (torch weights + architecture from the catalogue), ONNX, XGBoost/LightGBM native JSON/text, HF `safetensors` | Allowed |
| pickle / joblib / `torch.load(weights_only=False)` / Keras `.h5` with custom objects | Refused **in hosted mode**. In local mode, allowed only with an explicit per-model "I trust this file" flag that is recorded in the DB. |

### 2.3 Engine internals

```mermaid
flowchart TD
  spec[JobSpec] --> hwchk[Hardware layer:<br/>detect + feasibility check]
  hwchk -- reject: insufficient memory / unsupported device --> err[error event, exit≠0]
  hwchk --> ds[Dataset loader → validated frame/tensors<br/>+ fingerprint SHA-256]
  ds --> split[Deterministic split<br/>seeded, stratified where applicable]
  split --> prep[Preprocessing pipeline<br/>fit on TRAIN only]
  prep --> mode{job.kind}
  mode -- train --> tr[Training engine<br/>epochs / early stopping / checkpoints]
  mode -- evaluate --> ld[Adapter.load]
  tr --> evl
  ld --> evl[Evaluation engine<br/>metric registry filtered by task + capabilities]
  evl --> bm{benchmark enabled?}
  bm -- yes --> bench[Benchmark engine<br/>warm-up, N reps, batch sweep,<br/>latency pXX, throughput, RSS peak, size, params]
  bm -- no --> res
  bench --> res[Result bundle<br/>metrics + benchmark + env manifest]
```

- **Metric registry:** each metric declares `tasks`, `requires` (`proba`, `labels`, `X`), and `constraints` (for example, MAPE is excluded when `y_true` contains 0). Inapplicable metrics are reported as `unavailable` with a reason, never as 0 or -1.
- **Environment manifest** (stored with every result): OS, CPU model, cores, RAM, accelerator and its *verified* device, Python version, framework versions, dataset fingerprint, seed, full config, and git SHA of the engine.
- **Measured vs estimated:** every benchmark field carries `kind: measured | estimated | unavailable`.

### 2.4 Hardware layer (MacBook-first)

```mermaid
flowchart LR
  detect[detect()] --> prof[HardwareProfile<br/>os, arch, cpu, cores, ram total/avail,<br/>disk free, python, accelerators]
  prof --> sel[select_device(adapter, prefs)]
  sel -->|torch & mps available & op-check passes| mps[MPS]
  sel -->|torch & cuda| cuda[CUDA]
  sel -->|tf & metal plugin| metal[TF Metal]
  sel -->|else| cpu[CPU]
  sel --> verify[post-placement verification:<br/>tensor.device / framework report]
```

- Platform specifics live in `hardware/macos.py`, `linux.py`, and `windows.py`.
- A device is only recorded as used if verification confirms it.
- MPS-unsupported ops fall back by catching `NotImplementedError` at the adapter boundary and retrying on CPU. That fallback is recorded in the result. `PYTORCH_ENABLE_MPS_FALLBACK=1` is set only when the user opts in.

### 2.5 Data model (summary — full schema will live in DATABASE_SCHEMA.md)

```mermaid
erDiagram
  MODEL ||--o{ MODEL_VERSION : has
  DATASET ||--o{ DATASET_VERSION : has
  EXPERIMENT }o--|| MODEL_VERSION : uses
  EXPERIMENT }o--|| DATASET_VERSION : uses
  EXPERIMENT ||--o{ JOB : runs
  JOB ||--o{ JOB_EVENT : emits
  JOB ||--o| RESULT : produces
  RESULT ||--o{ METRIC_VALUE : contains
  RESULT ||--o| BENCHMARK : contains
  RESULT ||--|| ENV_MANIFEST : records
  JOB ||--o{ ARTIFACT : writes
```

Large blobs (datasets, model files, checkpoints) live in the artifact store. The DB holds metadata, hashes, and paths only.

### 2.6 Deployment modes

```mermaid
flowchart TB
  subgraph local["Local mode (default)"]
    browser1[Browser] --> app1["mpa serve (FastAPI + static web build)<br/>binds 127.0.0.1 only"]
    app1 --> w1[Worker subprocesses on this Mac<br/>CPU / MPS]
    app1 --> sqlite[(SQLite + ~/.mpa/artifacts)]
  end

  subgraph hosted["Hosted mode"]
    browser2[Browser] --> cdn[Static web build<br/>CDN]
    browser2 --> apih[API container<br/>small instance]
    apih --> pg[(Postgres)]
    apih --> s3[(Object storage)]
    apih --> wh[Optional hosted worker pool<br/>CPU, quota-limited]
    agent["mpa agent on user's Mac<br/>(outbound HTTPS only, token-scoped)"] -- long-poll: claim job / push events --> apih
  end
```

- The local Mac **never accepts inbound connections**. The agent dials out, authenticates with a revocable token scoped to one user, pulls jobs, and uploads results.
- Hosted mode requires auth (multi-user data isolation). Local mode is single-user with no login, bound to loopback.

### 2.7 Where the original project lives in the target

| Original module | Target location | Change |
|---|---|---|
| `data_preprocessing/preprocess.py` | `mpa/engine/data/preprocess.py` | Fix B1/B4/B9. Becomes a train-fitted sklearn `ColumnTransformer` pipeline. |
| `meta_features/extractor.py` | `mpa/engine/advisor/meta_features.py` + dataset profiler | Compute on raw data (fix B8). Extend with standard meta-features. |
| `models/*.py` | `mpa/engine/adapters/sklearn/catalogue.py` | Becomes the estimator catalogue. |
| `evaluation/metrics.py` | `mpa/engine/evaluation/metrics/*` | Expanded into the metric registry. |
| `meta_learning/*`, `recommendation/*` | `mpa/engine/advisor/*` | Trained on real experiment history. Model identity becomes an input. Leave-one-dataset-out validation. |
| `difficulty/difficulty_score.py` | `mpa/engine/advisor/difficulty.py` | Kept and labelled "heuristic". Calibrated later against history. |
| `hyperparameter/sensitivity.py` | `mpa/engine/experiments/sweep.py` | Generalised. Failures recorded as failures. |
| `automl_comparison/automl.py` | `mpa/engine/experiments/automl_baseline.py` | Optional. Compares *measured* vs *measured* only. |
| `visualization/dashboard.py` | Web charts (plus kept as a static report exporter) | — |
| `main.py` | `mpa run-legacy-demo` CLI command | Same demo pipeline, now on the fixed modules. |
