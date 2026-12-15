# FEATURE_ROADMAP.md — MetaPerformanceAnalyzer

Status: **Approved 2026-12-01 (D1–D3).** D4 and D5 are still open. This is the original plan; what was built and what was dropped is in IMPLEMENTATION_STATUS.md.

Each item has an ID, an acceptance criterion (AC), and dependencies. An item is done only when its AC is met *and* recorded with evidence in IMPLEMENTATION_STATUS.md. Bug IDs (B1…) refer to PROJECT_AUDIT.md §14.

---

> **Guiding problem statement:** [PROBLEM_STATEMENT.md](PROBLEM_STATEMENT.md) (adopted 2026-12-01). Work that does not serve it is deprioritised.

## 0. Decisions needing owner sign-off

| ID | Decision | Recommendation |
|---|---|---|
| D1 | Product scope: a general evaluation platform with meta-learning as the "Advisor" module, rather than a pure meta-learning tool | **Approved** |
| D2 | Stack: FastAPI + SQLAlchemy/Alembic + SQLite/Postgres; React + TypeScript + Vite web; subprocess workers | **Approved** |
| D3 | Package rename `src/` → `mpa/` (installable, `pyproject.toml`) | **Approved**; done |
| D4 | Open-source licence | MIT or Apache-2.0 (Apache adds a patent grant). **No LICENSE file until you choose.** |
| D5 | Hosting provider and domain | Defer to Phase 6. Requires your accounts and incurs cost. |

---

## 1. Critical fixes (Phase 2, first)

| ID | Item | AC | Deps |
|---|---|---|---|
| CF1 | Fix imputation under pandas ≥3 (B1) | A regression test with NaNs in numeric, float32, and string columns has 0 NaNs after processing on pandas 2.x and 3.x | test harness |
| CF2 | Fit preprocessing on train only (B4) | A test asserts that scaler statistics equal train-split statistics | CF1 |
| CF3 | One-hot encode (or explicitly ordinal-encode) categoricals; do not scale encoded categoricals (B9) | Test on a mixed-type frame | CF1 |
| CF4 | Meta-features on raw data (B8) | `mean_variance` differs between two datasets with different scales | — |
| CF5 | Idempotent meta-dataset writes keyed by (dataset fingerprint, model, config hash) (B3) | Running the demo twice leaves the row count unchanged | — |
| CF6 | Remove substituted values: `0` on CV failure, `-1` silhouette, `0.0` AutoML time (B5–B7) | Failures appear as `status=failed` / `unavailable` with a reason | — |
| CF7 | Meta-learner input includes model identity; validated leave-one-dataset-out; refuses to predict with fewer than *k* datasets (B2) | Demo says "insufficient meta-data" instead of printing identical predictions | CF5 |
| CF8 | Pin dependencies (lockfile) and test on Python 3.11–3.13 | CI matrix green | CI |
| CF9 | Repo hygiene: untrack generated artefacts (B14); load config or delete it (B10); absolute paths (B11); no `basicConfig` in library code (B12); seaborn warnings (B13) | `git status` clean after a demo run; demo runs from any CWD | — |

## 2. Core functionality — ML engine (Phase 2)

| ID | Item | AC |
|---|---|---|
| E1 | `pyproject.toml`, `mpa` package, ruff, mypy (strict on new code), pytest, coverage | `pytest`, `ruff check`, and `mypy mpa` pass in CI |
| E2 | `ModelAdapter` protocol + `Capabilities` + registry (entry points) | Unit tests for registration, discovery, and unavailable-framework reporting |
| E3 | `SklearnAdapter` (catalogue from existing models; skops save/load) | Train → save → reload → identical predictions; pickle refused without the trust flag |
| E4 | Dataset loaders: CSV, JSON, Parquet, Excel; profiler (schema, dtypes, missing, duplicates, class balance, stats); SHA-256 fingerprint | Tests incl. empty, corrupted, all-NaN, single-class, and wrong-delimiter files |
| E5 | Deterministic splitter (holdout / k-fold / stratified, seeded) | Same seed gives identical indices across runs |
| E6 | Metric registry: classification (acc, P/R/F1 micro/macro/weighted, confusion matrix, ROC-AUC OvR/OvO, PR-AUC, specificity, balanced acc, MCC); regression (MAE, MSE, RMSE, R², MAPE with zero-guard); clustering (silhouette, DB, CH) | Each metric checked against a hand-computed fixture; inapplicable metrics return `unavailable` with a reason |
| E7 | Training engine: config schema, early stopping, checkpoints, callbacks → event stream, seed control, resume from checkpoint where the adapter supports it | Interrupt-and-resume test (torch); event stream schema test |
| E8 | Benchmark engine: load time, warm-up, N reps, latency mean/p50/p95/p99, throughput, batch sweep, peak RSS, model size on disk, parameter count; `measured`/`estimated` tags | Repeatability test (CV of p50 below a threshold on a fixed model); fields tagged |
| E9 | Environment manifest | Every result has a complete manifest; test asserts the required keys |
| E10 | Worker process + JobSpec + NDJSON event protocol + memory watchdog + cancellation | Tests: OOM-guard kill, SIGTERM cancel, crash produces a `failed` status with a traceback |
| E11 | Advisor (rebuilt meta-learner and difficulty), trained from the experiment DB | LODO validation report; "insufficient data" path tested |

## 3. ML engine — additional frameworks (Phases 2–3)

Each framework is claimed as supported only after its adapter test suite passes on the macOS arm64 CI runner.

| ID | Adapter | Notes |
|---|---|---|
| F1 | XGBoost | native JSON format |
| F2 | LightGBM | native text format |
| F3 | PyTorch | safetensors; catalogue architectures + user module path (local only); MPS/CPU |
| F4 | Hugging Face Transformers | sequence classification and generation; safetensors only; local cache |
| F5 | TensorFlow/Keras | `.keras` format; tensorflow-metal is optional and verified at runtime |
| F6 | Custom Python | a user class implementing the protocol; local mode only |
| F7 | NLP/generative metrics | exact match, BLEU/ROUGE (via `evaluate` or `sacrebleu`/`rouge-score`), perplexity |
| F8 | CV metrics | IoU, mAP (via `torchmetrics`) |
| F9 | Time-series | forecasting adapters and metrics (sMAPE, MASE) |

## 4. MacBook / hardware (Phase 3)

| ID | Item | AC |
|---|---|---|
| H1 | `detect()` for macOS, Linux, and Windows (psutil + platform + sysctl) | Matches `sysctl`/`system_profiler` on this M4 Pro |
| H2 | Device selection + post-placement verification | MPS run records `device=mps` only when the tensor is on `mps:0` |
| H3 | MPS→CPU op fallback | A test with an op known to be unsupported falls back and records it |
| H4 | Feasibility check (estimated memory vs available, configurable limits) | Oversized job rejected before load |
| H5 | Adaptive batch size (halve on OOM, bounded retries) | Test with a forced OOM |
| H6 | HARDWARE_COMPATIBILITY.md with a verified matrix | Every ✅ links to a CI or test log |

## 5. Backend (Phase 2, after E10)

| ID | Item | AC |
|---|---|---|
| B-1 | FastAPI app, `/api/v1`, structured errors (RFC 7807), request IDs, structured JSON logging | OpenAPI served; error-format tests |
| B-2 | SQLAlchemy models + Alembic migrations (SQLite + Postgres) | Migrations up/down tested on both |
| B-3 | Routers: models, datasets, experiments, jobs (training/evaluation/benchmark kinds), results, hardware, system | API tests for success and failure paths |
| B-4 | Upload handling: size limits, extension + magic-byte checks, quarantine dir, no path traversal | Malicious filename tests |
| B-5 | Scheduler: DB queue, concurrency limit, restart recovery (orphaned `running` becomes `failed`) | Kill-the-server test |
| B-6 | SSE event stream per job | Integration test receives ordered events |
| B-7 | Reports: export a result as JSON / Markdown / HTML | Snapshot tests |
| B-8 | Reproduce: clone an experiment from its recorded config | Rerun gives identical metrics for deterministic models |

## 6. Frontend (Phase 4)

| ID | Page | AC (all must use live API data; no placeholder buttons) |
|---|---|---|
| W0 | Design system, theme (light/dark), layout shell, generated API client | Storybook or a component test page; a11y lint passes |
| W1 | Landing page | Lighthouse a11y ≥ 95 |
| W2 | Dashboard | Counts match API totals in an e2e test |
| W3 | Model Laboratory | Register sklearn/XGB model; capabilities shown; unavailable frameworks explained |
| W4 | Dataset Laboratory | Upload → profile → split preview |
| W5 | Experiment Builder | Only valid metric/device combinations selectable |
| W6 | Live Execution | Progress, losses, resources, and logs stream; cancel works |
| W7 | Comparison | Hardware differences flagged when runs differ |
| W8 | History | Inspect, reproduce, export |
| W9 | Hardware Monitor | Live CPU/RAM; GPU where available |
| W10 | Docs and Settings | — |
| W11 | Playwright e2e for the core flow (upload → register → run → compare) | Green in CI |

## 7. Performance optimisation (Phase 5)

- Parquet caching of uploaded datasets.
- Streamed profiling for large files.
- Pagination on all list endpoints.
- Bounded worker concurrency by RAM.
- Load test of the API with concurrent job submissions (locust or k6).

## 8. Deployment (Phase 6)

- Dockerfiles: api, web, and worker images (multi-arch).
- `docker compose` for self-hosting.
- Health and readiness endpoints.
- Postgres + object storage configuration.
- Agent protocol with token auth.
- Auth (hosted).
- HTTPS and domain.
- Monitoring (structured logs + metrics endpoint).
- DEPLOYMENT_GUIDE.md.
- AC: deployed URL verified with a smoke test. **Needs owner accounts and spend approval.**

## 9. Open-source preparation (Phase 7)

- README, CONTRIBUTING, SECURITY, CODE_OF_CONDUCT, CHANGELOG, `.env.example`.
- LICENSE (after D4).
- Dependency licence report (pip-licenses + license-checker in CI).
- Example experiments.
- GitHub Actions: lint, type-check, test matrix (macOS-arm64, Linux, Windows), and e2e.
- Release checklist.

## 10. Sequence

```mermaid
gantt
  dateFormat  X
  axisFormat  %s
  section Phase 2
  CF1-CF9 critical fixes + tests      :a1, 0, 3
  E1-E6 package, adapters, data, metrics :a2, after a1, 5
  E7-E10 training, benchmark, worker  :a3, after a2, 5
  B-1..B-8 backend                    :a4, after a3, 5
  E11 Advisor                         :a5, after a4, 2
  section Phase 3
  H1-H6 hardware + F1-F3 adapters     :b1, after a3, 5
  section Phase 4
  W0-W11 web app                      :c1, after a4, 8
  section Phase 5-7
  hardening, deploy, OSS              :d1, after c1, 6
```

(Relative ordering only; units are not time estimates.)
