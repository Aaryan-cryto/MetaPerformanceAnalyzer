# Platforms and hardware

Only combinations with test evidence are marked ✅.

| System | Processor | Python in CI | Left out, because the library has no build for it |
|---|---|---|---|
| Linux | x86-64 | 3.11, 3.12, 3.13, 3.15 | — |
| Linux | ARM64 | 3.13 | — |
| macOS | Apple silicon | 3.13; also by hand on an M4 Pro, with MPS | — |
| macOS | Intel | 3.13 | PyTorch. XGBoost and LightGBM are not tested here: Homebrew must compile `libomp` |
| Windows | x86-64 | 3.11, 3.13 | — |
| Windows | ARM64 | 3.13 | PyTorch, LightGBM, Parquet (pyarrow), the Postgres driver |
| Docker | x86-64 and ARM64 | 3.15 | PyTorch unless you build with it |

`.github/workflows/ci.yml` runs the Python tests on each of these. PyTorch is tested in CI on Linux and Windows x86-64, and the browser tests run on Linux. 32-bit systems are not supported.

How systems differ:

- **Stopping a job.** macOS and Linux send SIGTERM; Windows sends Ctrl+Break to the job's process group. If the server runs without a console on Windows (for example as a service), jobs are ended after 10 seconds without clean-up.
- **OpenMP on macOS.** XGBoost and LightGBM need `brew install libomp`. Without it they are listed as unavailable, with the reason.
- **Scripts.** `scripts/fetch_openml_cc18.py` stores Parquet files, so the Advisor's measurements cannot be collected with ARM64 Python on Windows. Use x86-64 Python there.

## Acceleration

| Accelerator | Status |
|---|---|
| CPU | ✅ All scikit-learn models (CPU-only) and PyTorch models on request. Thread count is controlled via `training.threads` (`n_jobs` / `torch.set_num_threads`). |
| Apple GPU via PyTorch MPS | ✅ **Verified** (torch 2.15, M4 Pro). PyTorch MLPs train and run inference on MPS. After `.to(device)` the adapter checks where the parameters actually are, and the job reports `device.used` and `device.verified`. `device=auto` prefers MPS when it is available. An explicit request for a device that isn't present is rejected, never silently changed. |
| CUDA | Detection and allocation check implemented; untested (no NVIDIA hardware available). |

## Resource safety (implemented and tested)

- **Up-front feasibility check.** The job's estimated working set (file size × expansion factor, labelled *estimated*) must fit in available memory and the job limit; otherwise the job is rejected before loading.
- **Per-job memory watchdog** (`MPA_JOB_MEMORY_LIMIT_MB`). The worker samples its own RSS every 50 ms and terminates itself with exit code 137 and an `insufficient_resources` error when over the limit. This is tested with a 64 MB limit.
- **Job timeout and cancellation.** A stop signal asks the job to finish cleanly; it is killed after 10 s if it has not.
- **Concurrency limit.** At most `MPA_MAX_CONCURRENT_JOBS` worker processes run at once (tested).

## Measured: CPU vs Apple GPU (2026-12-01, M4 Pro, torch 2.15)

Setup: TorchMLPClassifier `[256, 128]`, OpenML bank-marketing (45,211 rows, 16 features), 10 epochs, batch 512, seed 0. Latency is the median of 30 runs after 5 warm-ups, including sklearn preprocessing.

| Device | Train (s) | Balanced acc. | p50 latency, batch 1 | batch 256 | batch 4096 | Peak RSS Δ | MPS driver memory |
|---|---|---|---|---|---|---|---|
| CPU | 1.71 | 0.742 | 3.36 ms | 4.03 ms | 14.07 ms | 208 MB | — |
| MPS | 2.17 | 0.740 | 4.24 ms | 4.57 ms | 16.96 ms | 359 MB | 10 MB |

**For small tabular networks, the Apple GPU is slower than the CPU** at every batch size tested. Host–device transfer and preprocessing dominate. This is a single measurement (one dataset, one run), not a general law. It is why the device has to be measured or predicted rather than assumed (docs/problem-statement.md).

## Fallbacks (implemented and tested)

- **Unsupported operation on MPS** (`NotImplementedError` or an "MPS … not supported" error): training moves to CPU, the optimiser state is reset, the epoch is retried, and the result records `fallback_from: mps` with a note. This is tested with an injected fault, because no such operator occurs in the MLP.
- **Out of memory:** the batch size is halved and the epoch retried, down to batch size 1; then the job fails with `insufficient_resources`. This is tested with an injected fault.
- Process RSS does not fully capture Metal allocations, so jobs on MPS also report `torch.mps.driver_allocated_memory()`.

## Known limitations

- GPU utilisation is reported as *unavailable* on macOS; reading it requires elevated privileges (`powermetrics`).
- MPS training is not bit-for-bit deterministic across runs. CPU training with the same seed is (tested).
