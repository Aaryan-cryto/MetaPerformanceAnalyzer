# MetaPerformanceAnalyzer

**Problem we solve** ([docs/problem-statement.md](docs/problem-statement.md)): for an unseen tabular dataset and a given device, predict each candidate model's quality, latency, memory and training time *before training it*, with calibrated intervals, and recommend the models that fit your latency/memory budget.

The platform underneath trains, evaluates, benchmarks and compares models reproducibly; its measurements are the data the predictor learns from.

[![CI](https://github.com/Aaryan-cryto/MetaPerformanceAnalyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/Aaryan-cryto/MetaPerformanceAnalyzer/actions/workflows/ci.yml)

## What you can do with it

- **Predict before training.** The Advisor ranks nine scikit-learn classifiers for your dataset by accuracy, latency, memory and training time, with 90% intervals, and picks one that fits your budget, or says that none does. [How well it works, and where it does not](docs/problem-statement.md#10-results-protocol-v2-2026-12-01).
- **Train and evaluate.** Models from scikit-learn (26), XGBoost, LightGBM and PyTorch (tabular networks, on CPU or the Apple GPU), with seeded splits, optional cross-validation, early stopping, and checkpoints to resume from.
- **Benchmark inference.** Latency percentiles, throughput, memory, model size and load time, each marked as measured, estimated or unavailable.
- **Compare and reproduce.** Side-by-side results with warnings when hardware, data or splits differ. Every result stores its seed, configuration, data fingerprint, package versions and hardware, and can be re-run with one click.
- **Bring your own.** CSV, TSV, JSON, JSONL, Parquet and XLSX datasets; `.skops` and PyTorch models, checked without running any code in them.

It is a single-server tool for one person or one trusted team working with **tabular data**. It has no user accounts, and no image, text or time-series models. Supported on macOS and Linux; on Windows the tests run, but cancelling a job kills it instead of stopping it cleanly.

## Quick start

Needs Python 3.11 or newer and Node 20 or newer.

```bash
git clone https://github.com/Aaryan-cryto/MetaPerformanceAnalyzer.git && cd MetaPerformanceAnalyzer
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[boosting]"                 # add ",torch" inside the brackets for PyTorch
cd web && npm ci && npm run build && cd ..
mpa serve --static web/dist                  # open http://127.0.0.1:8765
```

On macOS, XGBoost and LightGBM also need `brew install libomp`.

With Docker instead:

```bash
MPA_API_TOKEN=$(openssl rand -hex 24) && export MPA_API_TOKEN && echo "Password: $MPA_API_TOKEN"
docker compose up -d --build                 # open http://localhost:8765, any user name
```

Then upload a dataset with a target column, register a model, and start an experiment. The API reference is at `/api/v1/docs`.

### Setting up the Advisor

Latency and memory depend on the machine, so the Advisor needs measurements from *yours*. This trains nine models on 72 public datasets and takes several hours. It can be stopped and continued, and the Advisor starts working after five datasets.

```bash
pip install -e ".[collect]"
python scripts/fetch_openml_cc18.py
python scripts/collect_meta.py --out ~/.mpa/meta_runs
```

### Other commands

```bash
mpa hardware         # detected hardware as JSON
mpa demo             # the original meta-learning demo
```

Data is stored in `~/.mpa` (change it with `MPA_HOME`). For web development, run `mpa serve` and `cd web && npm run dev`.

## Documentation

| Document | Contents |
|---|---|
| [docs/problem-statement.md](docs/problem-statement.md) | What the Advisor predicts, how it was tested, results and limits |
| [docs/deployment.md](docs/deployment.md) | Docker, HTTPS, settings, backup and upgrades |
| [docs/history/project-audit.md](docs/history/project-audit.md) | Audit of the original code (bugs B1–B14) |
| [docs/architecture.md](docs/architecture.md) | Engine / backend / web separation, adapters, worker protocol |
| [docs/history/roadmap.md](docs/history/roadmap.md) | Remaining work with acceptance criteria |
| [docs/history/implementation-status.md](docs/history/implementation-status.md) | What is done, partial, pending or blocked |
| [docs/api.md](docs/api.md) | REST/SSE conventions and endpoints |
| [docs/database.md](docs/database.md) | Tables and reproducibility record |
| [docs/models-and-metrics.md](docs/models-and-metrics.md) | Frameworks, estimators, metrics |
| [docs/platforms.md](docs/platforms.md) | Verified platforms and accelerators |
| [docs/testing.md](docs/testing.md) | Latest test run and what it covers |

## Security

By default the server answers only to your own computer and has no login. Any other address needs a token. Read [SECURITY.md](SECURITY.md) before exposing it, and only trust pickle files you made yourself.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Measurements from other machines are especially welcome.

## Licence

Copyright 2026 Aaryan Mehta. Released under the [Apache License 2.0](LICENSE).
