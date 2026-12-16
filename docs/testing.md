# Testing

Newest first. Earlier entries describe the code as it was then.

## Run of 2026-12-15 (hardening and release preparation)

On the M4 Pro (macOS, Python 3.13.7):

| Check | Result |
|---|---|
| `pytest -q` (SQLite, with PyTorch, XGBoost and LightGBM) | 179 passed |
| API and hardening tests on Postgres 17 | 48 passed |
| `npm run test:e2e` (Chromium, real server, includes axe in light and dark) | 6 passed |
| ruff, ruff format, mypy, `tsc`, `vite build` | clean |
| Docker image: token check, training with scikit-learn, XGBoost and LightGBM, data kept after a restart | passed |

The audit problems were reproduced on a real server before and after the fixes. Two parallel uploads: 31 s freeze and one failure before; 2.4 s and no failure after.

CI repeats these on Linux and macOS.

## Run of 2026-12-01 (Phase 4, web app)

`pytest -q`: **161 passed**, 0 failed (101 s); ruff, ruff format and mypy are clean. New: `tests/test_api.py::test_tradeoff_advisor_endpoint`, which covers the missing-measurements 422, 9 candidates with ordered intervals, abstaining on an impossible budget, and a pick that fits. Web: `tsc` and `vite build` are clean.

Manual browser verification (there is no automated UI test yet; Playwright is pending), against a scratch `MPA_HOME` using real OpenML data:
- Upload through the form; profile and preview.
- Model registration rejecting invalid parameters.
- Torch MLP trained on MPS with live loss curves.
- RF trained on CPU.
- History, then compare.
- Result detail, reproduce and three exports.
- Advisor pick and abstention.
- Live hardware monitor.
- Theme switch and the mobile layout.
- Cancelling a running job.

Defects found and fixed during this pass:
- A non-numeric metric (the confusion matrix) crashed the job page.
- Wide tables widened the page.
- The catalogue only listed scikit-learn models.
- Per-core CPU bars didn't render.
- The accuracy interval exceeded 1.
- The FLOPs reason was wrong for PyTorch.

## Run of 2026-12-01 (protocol v2)

`pytest -q`: **160 passed**, 0 failed (99 s); ruff and mypy are clean. There are 2 third-party warnings (a starlette `httpx` deprecation, and an MLPRegressor ConvergenceWarning in a smoke test). New in `tests/test_tradeoff.py` (now 6 tests):
- `test_calibrate_margin_hand_checked`: the margin calibration against a hand-worked case.
- `test_v1_mode_has_no_risk_policy`.

Also checked outside the suite: on the full data, `--v1` reproduces the recorded v1 report exactly.

## Run of 2026-12-01 (Phase 3)

`pytest -q`: **158 passed**, 0 failed (85 s) on the M4 Pro, torch 2.15 in the venv. `ruff check`, `ruff format --check` and `mypy` (60 files) are all clean. New tests:
- `tests/test_torch_adapter.py`: 15 tests. Real training on CPU and MPS, CPU determinism, early stopping, checkpoints and resume, cancellation, the MPS→CPU fallback and OOM batch-halving paths (both with **injected faults**, labelled in the code), invalid specs, honest device selection, and malicious archives (an extra file in the zip; a pickle payload in `net.pt`) being refused.
- `tests/test_tradeoff.py`: 4 tests on real measured OpenML-CC18 rows.
- `tests/test_api.py::test_pytorch_train_on_accelerator_then_evaluate`.

Defects found and fixed in this phase:
- pandas 3 returns read-only arrays, which made PyTorch warn about writing to them. The adapter now makes writable copies.
- Training time included checkpoint saving.
- Job memory included lazily imported libraries.

## Run of 2026-12-01 (Phase 2)

| Item | Value |
|---|---|
| Machine | MacBook Pro, Apple M4 Pro, 24 GB, macOS 26.7.3 |
| Python | 3.13.7 (project venv) |
| Key packages | numpy 2.5.4, pandas 3.0.6, scikit-learn 1.9.1, skops 0.16.0, SQLAlchemy 2.1.9, FastAPI 0.165.0 (full list in `requirements/constraints-py313-macos-arm64.txt`) |
| Command | `pytest -q --cov=mpa` |
| Result | **138 passed, 0 failed** in ~50 s. The suite was run twice consecutively with identical results. |
| Lint / format / types | `ruff check`: clean · `ruff format --check`: clean · `mypy` (58 files, `disallow_untyped_defs`, pydantic plugin): clean |
| Line coverage | 79% overall. `jobs/runner.py`, `jobs/worker.py`, `legacy_demo.py` and `cli.py` show 0% only because they run in **subprocesses** (worker and demo tests; scheduler-launched jobs in API tests), which coverage does not follow yet. |

## What is tested (no mocked results anywhere)

All model results in tests come from real training on scikit-learn's bundled datasets (breast cancer, iris, wine, diabetes) or small hand-built frames.

| File | Tests | Covers |
|---|---|---|
| `tests/test_data.py` | 28 | 6 loader formats; 8 invalid-file cases (empty, header-only, binary, bad parquet/xlsx signature, non-UTF-8, duplicate headers, bad JSON); fingerprinting; profiling; split determinism and stratification; **regressions for B1, B4, B9** |
| `tests/test_metrics.py` | 9 | Metrics checked against **hand-computed** values (binary confusion matrix, MCC, specificity, ROC-AUC by pair counting, regression errors); unavailable paths (no proba, MAPE with zeros, constant R², single cluster); **B7 regression** |
| `tests/test_adapters.py` | 46 | Every catalogue model trains and predicts; skops round-trip gives identical predictions; pickle refused without trust; a skops file referencing `os.system` is flagged and refused; corrupted artifacts; non-estimator objects; input-dimension mismatch; invalid params and tasks; epoch training with early stopping, best-weight restore, checkpoints and **resume**; cancellation; parameter counting; nothing printed to stdout on import |
| `tests/test_engine_misc.py` | 15 | Benchmark fields and `measured`/`unavailable` tags; time-budget truncation; hardware detection matches this Mac; feasibility rejection; memory monitor and limit callback; environment manifest; Advisor (insufficient data, model-dependent ranking, LODO validation); **regressions for B2, B3, B5, B6, B8** |
| `tests/test_worker.py` | 12 | Worker subprocess: NDJSON protocol (no stray stdout); same seed gives identical metrics; 6 failure modes reported with codes; **memory limit kill (exit 137)**; **SIGTERM cancellation (exit 130)**; the legacy `main.py` demo run twice from `/` (idempotent, no FutureWarnings) |
| `tests/test_api.py` | 28 | Health, OpenAPI, problem+json errors; dataset upload, profile, preview, versions, split preview; upload rejections, size limit, **path traversal**; model validation and upload safety (pickle refused without trust, disabled in hosted mode); full **train → evaluate → benchmark → compare → report → reproduce** (reproduction gives identical metrics); regression and clustering; 7 experiment-validation errors; tampered dataset fails the job loudly; **cancel running and queued jobs**; **concurrency limit (6 jobs, ≤2 running)**; SSE stream; delete conflicts; orphaned-job recovery; Advisor endpoint; migrations up/down/up |

## Defects found by this test pass (and fixed)

1. **Duplicate CSV headers were silently renamed** by pandas (`a`, `a.1`) instead of being rejected. The loader now reads the raw header and rejects duplicates.
2. **Invalid parameter values** (for example `C=-5`) were only caught inside `fit()`, so they surfaced as `internal_error`. They are now validated when the model is registered or created (`invalid_config`).
3. **Model registration validation depended on an `isinstance` check** against a private method. It was replaced by a public `ModelAdapter.validate_spec()` hook; the problem was found through an order-dependent test failure.
4. **Feature-name warnings during epoch training** came from changing the transformer output format after fitting. The fix keeps pandas output end to end.

## Not yet tested

- Load testing beyond four parallel uploads and six parallel jobs.
- CUDA, and browsers other than Chromium.
- Datasets larger than about 20k rows.
