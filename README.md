# MetaPerformanceAnalyzer

[![CI](https://github.com/Aaryan-cryto/MetaPerformanceAnalyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/Aaryan-cryto/MetaPerformanceAnalyzer/actions/workflows/ci.yml)
[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue.svg)](LICENSE)

**Find out which machine-learning model suits your table of data and your computer, before you train any of them.**

Give it a dataset. It predicts how accurate, how fast, how large and how slow to train each candidate model would be *on your machine*, and recommends one that fits your limits. Then train, test, benchmark and compare the real models in the same web app.

## What you can do with it

- **Predict before training.** The Advisor ranks common classifiers (scikit-learn, XGBoost, LightGBM) by accuracy, latency, memory and training time, with 90% intervals, and picks one that fits your budget, or says that none does. [How well it works, and where it does not](docs/problem-statement.md#10-results-protocol-v2-2026-12-01).
- **Check the prediction.** One click trains the models you choose and shows what was predicted next to what was measured.
- **Train and evaluate** with seeded splits, cross-validation, early stopping, and checkpoints to resume from.
- **Use your model:** predict on new rows and download them as a CSV file, or download the model itself.
- **Benchmark inference:** latency percentiles, throughput, memory, model size and load time, each marked as measured, estimated or unavailable.
- **Compare and reproduce.** You are warned when hardware, data or splits differ. Every result stores its seed, settings, data fingerprint, package versions and hardware, and can be re-run with one click.

## What it works on

### Computers

| System | Intel / AMD (x86-64) | ARM64 |
|---|---|---|
| **macOS** | ✅ Intel Macs, without PyTorch ¹ ² | ✅ Apple silicon (M1 and later) |
| **Windows** | ✅ | ✅ without PyTorch, LightGBM and Parquet files ¹ |
| **Linux** | ✅ | ✅ such as Raspberry Pi 5, AWS Graviton, Ampere |
| **Docker** | ✅ | ✅ |

Needs a 64-bit processor and Python 3.11 or newer. [CI](.github/workflows/ci.yml) runs the tests on every combination in this table.

¹ The makers of these libraries publish no version for that system. The installer skips them and everything else works. On Windows ARM64 you can install the x86-64 version of Python instead to get all of them.

² XGBoost and LightGBM need `libomp`, which Homebrew has to compile on Intel Macs; that can take an hour. Until it is there, the app lists the two as unavailable and everything else works. They are not covered by the tests on Intel Macs.

### Graphics processors (PyTorch models only)

| GPU | Status |
|---|---|
| Apple GPU (MPS) | ✅ Tested on an M4 Pro |
| NVIDIA (CUDA) | Built in, not tested: no NVIDIA hardware was available. Install [PyTorch's CUDA build](https://pytorch.org/get-started/locally/) first. |
| AMD, Intel | Not supported; models run on the processor |

All other models run on the processor. `mpa hardware` shows what was detected.

### Data and models

| | Supported |
|---|---|
| **Data** | Tables: CSV, TSV, JSON, JSONL, Parquet, Excel (`.xlsx`) |
| **Tasks** | Classification, regression, clustering |
| **Models** | scikit-learn (26), XGBoost, LightGBM, PyTorch networks for tables |
| **Your own trained models** | `.skops`, or PyTorch `.zip` files exported from this app; both are checked without running any code in them |
| **Database** | SQLite (built in) or PostgreSQL |
| **Browsers** | Tested in Chromium (Chrome, Edge) |

It does not handle images, text or time series. It is made for one person or one trusted team, so there are no user accounts.

## Quick start

You need [Python](https://www.python.org/downloads/) 3.11+, [Node.js](https://nodejs.org) 20+ and Git.

**macOS and Linux**

```bash
git clone https://github.com/Aaryan-cryto/MetaPerformanceAnalyzer.git
cd MetaPerformanceAnalyzer
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[boosting,torch]"
cd web && npm ci && npm run build && cd ..
mpa serve --static web/dist
```

On macOS, first run `brew install libomp`, which XGBoost and LightGBM need.

**Windows (PowerShell)**

```powershell
git clone https://github.com/Aaryan-cryto/MetaPerformanceAnalyzer.git
cd MetaPerformanceAnalyzer
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[boosting,torch]"
cd web; npm ci; npm run build; cd ..
mpa serve --static web/dist
```

Open <http://127.0.0.1:8765>. Upload a dataset with a target column, register a model, and start an experiment. Leave out `torch` for a much smaller installation.

**Docker**

```bash
export MPA_API_TOKEN=$(openssl rand -hex 24) && echo "Password: $MPA_API_TOKEN"
docker compose up -d --build
```

Open <http://localhost:8765> and log in with any user name and that password.

### Setting up the Advisor

Speed and memory depend on the computer, so the Advisor needs measurements from *yours*. This trains eleven models on 72 public datasets and takes several hours. You can stop and continue it, and the Advisor starts working after five datasets. Turn off low power mode first, and leave the computer alone while it runs.

```bash
pip install -e ".[boosting,collect]"
python scripts/fetch_openml_cc18.py
python scripts/collect_meta.py --out ~/.mpa/meta_runs
```

## What is where

```text
mpa/            The Python package
  api/            Web server: routes, database, job scheduler
  engine/         Training, evaluation, benchmarking, hardware detection, the Advisor
  migrations/     Database migrations
  demo/           The original meta-learning demo (pip install -e ".[demo]", then mpa demo)
web/            The web app (React, TypeScript) and its browser tests
scripts/        Download public datasets and measure this computer
tests/          Python tests
results/        Published evaluation results of the Advisor
docs/           Documentation
```

Your data is stored outside the repository, in `~/.mpa` (change it with `MPA_HOME`).

## Documentation

| Read this | To learn |
|---|---|
| [Problem statement](docs/problem-statement.md) | What the Advisor predicts, how it was tested, its results and limits |
| [Platforms and hardware](docs/platforms.md) | Details per system, GPU behaviour, memory limits |
| [Models and metrics](docs/models-and-metrics.md) | Every model, its settings, and every metric |
| [Deployment](docs/deployment.md) | Docker, HTTPS, settings, backup and upgrades |
| [API](docs/api.md) | REST endpoints and live events (interactive version at `/api/v1/docs`) |
| [Architecture](docs/architecture.md) · [Database](docs/database.md) · [Testing](docs/testing.md) | How it is built and checked |
| [History](docs/history) | The original audit, roadmap and status log |
| [Changelog](CHANGELOG.md) | What changed |

## Security

By default the server answers only to your own computer and has no login. Any other address needs a token. Read [SECURITY.md](SECURITY.md) before exposing it, and only trust pickle files you made yourself.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Measurements from other computers are especially welcome.

## Licence

Copyright 2026 Aaryan Mehta. Released under the [Apache License 2.0](LICENSE).
