# MetaPerformanceAnalyzer

**Problem we solve** ([PROBLEM_STATEMENT.md](PROBLEM_STATEMENT.md)): for an unseen tabular dataset and a given device, predict each candidate model's quality, latency, memory and training time *before training it*, with calibrated intervals, and recommend the models that fit your latency/memory budget.

The platform underneath trains, evaluates, benchmarks and compares models reproducibly; its measurements are the data the predictor learns from.

> **Status: pre-release (0.2.0.dev0).**
> - The engine, API and job system work and are tested for **scikit-learn** on macOS (Apple Silicon).
> - PyTorch tabular MLPs run on CPU or the Apple GPU (MPS). XGBoost, LightGBM and Transformers are planned.
> - The web app covers the whole flow (datasets, models, experiments, live jobs, history, comparison, Advisor, hardware); automated browser tests are not written yet.
> - See [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) and [MODEL_SUPPORT_MATRIX.md](MODEL_SUPPORT_MATRIX.md) for exactly what works today.

## What it does today

- **Datasets:** upload CSV/TSV/JSON/JSONL/Parquet/XLSX. Each upload is validated, profiled (types, missing values, duplicates, class balance, statistics), versioned and fingerprinted.
- **Models:**
  - 26 built-in scikit-learn estimators (classification, regression, clustering).
  - Pretrained models can be uploaded as `.skops`, loaded only if every type is on an allow-list.
  - Pickle/joblib uploads are refused unless you explicitly trust them, and are never accepted in hosted mode.
- **Experiments:**
  - Real training, including epoch training with early stopping, checkpoints and resume for iterative models.
  - Task-appropriate metrics; inapplicable ones are reported as *unavailable* with a reason.
  - Standardised inference benchmarks: warm-up, repetitions, latency percentiles, throughput, memory, model size, parameter count.
- **Execution:** every job runs in its own process, with a memory limit, cancellation, a timeout and live progress over Server-Sent Events.
- **Reproducibility:** each result records the seed, full config, dataset fingerprint, package versions, git SHA and hardware. Any experiment can be re-run from its record.
- **Comparison:** results are shown side by side. Differences in hardware, dataset or task are flagged.

## Quick start (macOS / Linux, Python ≥ 3.11)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
mpa serve            # API at http://127.0.0.1:8765, docs at /api/v1/docs
```

Web app (needs Node ≥ 20):

```bash
cd web && npm ci && npm run build && cd ..
mpa serve --static web/dist     # UI and API together at http://127.0.0.1:8765
```

For UI development, run `mpa serve` and `cd web && npm run dev` (http://127.0.0.1:5173; it proxies `/api`).

The Advisor's trade-off predictions need measurements from *this* device: run `python scripts/fetch_openml_cc18.py` and then `python scripts/collect_meta.py --out ~/.mpa/meta_runs` (several hours; sequential), or point `MPA_META_RUNS_DIR` at an existing measurement folder.

State is stored in `~/.mpa` (override with `MPA_HOME`). See [.env.example](.env.example) for all settings.

Other commands:

```bash
mpa hardware         # print detected hardware as JSON
mpa demo             # the original meta-learning demo pipeline (same as: python main.py)
pytest -q            # run the test suite
```

## Documentation

| Document | Contents |
|---|---|
| [PROJECT_AUDIT.md](PROJECT_AUDIT.md) | Audit of the original code (bugs B1–B14) |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Engine / backend / web separation, adapters, worker protocol |
| [FEATURE_ROADMAP.md](FEATURE_ROADMAP.md) | Remaining work with acceptance criteria |
| [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) | What is done, partial, pending or blocked |
| [API_DOCUMENTATION.md](API_DOCUMENTATION.md) | REST/SSE conventions and endpoints |
| [DATABASE_SCHEMA.md](DATABASE_SCHEMA.md) | Tables and reproducibility record |
| [MODEL_SUPPORT_MATRIX.md](MODEL_SUPPORT_MATRIX.md) | Frameworks, estimators, metrics |
| [HARDWARE_COMPATIBILITY.md](HARDWARE_COMPATIBILITY.md) | Verified platforms and accelerators |
| [TESTING_REPORT.md](TESTING_REPORT.md) | Latest test run and what it covers |

## Security note

Local mode has **no authentication** and binds to `127.0.0.1` only. Do not expose it to a network. Model files are untrusted input; see ARCHITECTURE.md §2.2.

## Licence

Not yet chosen by the project owner. Until a LICENSE file is added, all rights are reserved.
