# HARDWARE_COMPATIBILITY.md

Only combinations with test evidence are marked ✅.

| Platform | Python | Status | Evidence |
|---|---|---|---|
| macOS 26.7.3, Apple M4 Pro (arm64, 12 cores, 24 GB) | 3.13.7 | ✅ Verified: full test suite (158 tests, incl. MPS) and `mpa serve` smoke test | TESTING_REPORT.md, 2026-12-01 |
| macOS arm64 (GitHub `macos-14` runner) | 3.11–3.13 | ⏳ CI configured, not yet run | `.github/workflows/ci.yml` |
| Linux x86_64 (`ubuntu-latest`) | 3.11–3.13 | ⏳ CI configured, not yet run | — |
| Windows | 3.13 | ❓ Unverified; CI job is non-blocking. Job cancellation uses POSIX signals and process sessions, which behave differently on Windows. | — |
| macOS Intel | — | ❓ Untested | — |

## Acceleration

| Accelerator | Status |
|---|---|
| CPU | ✅ All scikit-learn models (CPU-only) and PyTorch models on request. Thread count is controlled via `training.threads` (`n_jobs` / `torch.set_num_threads`). |
| Apple GPU via PyTorch MPS | ✅ **Verified** (torch 2.15, M4 Pro). PyTorch MLPs train and run inference on MPS. After `.to(device)` the adapter checks where the parameters actually are, and the job reports `device.used` and `device.verified`. `device=auto` prefers MPS when it is available. An explicit request for a device that isn't present is rejected, never silently changed. |
| TensorFlow Metal | Detection only (lists devices; not exercised). Not installed here. |
| CUDA | Detection and allocation check implemented; untested (no NVIDIA hardware available). |

## Resource safety (implemented and tested)

- **Up-front feasibility check.** The job's estimated working set (file size × expansion factor, labelled *estimated*) must fit in available memory and the job limit; otherwise the job is rejected before loading.
- **Per-job memory watchdog** (`MPA_JOB_MEMORY_LIMIT_MB`). The worker samples its own RSS every 50 ms and terminates itself with exit code 137 and an `insufficient_resources` error when over the limit. This is tested with a 64 MB limit.
- **Job timeout and cancellation.** SIGTERM triggers cooperative cancellation, followed by SIGKILL after a 10 s grace period.
- **Concurrency limit.** At most `MPA_MAX_CONCURRENT_JOBS` worker processes run at once (tested).

## Measured: CPU vs Apple GPU (2026-12-01, M4 Pro, torch 2.15)

Setup: TorchMLPClassifier `[256, 128]`, OpenML bank-marketing (45,211 rows, 16 features), 10 epochs, batch 512, seed 0. Latency is the median of 30 runs after 5 warm-ups, including sklearn preprocessing.

| Device | Train (s) | Balanced acc. | p50 latency, batch 1 | batch 256 | batch 4096 | Peak RSS Δ | MPS driver memory |
|---|---|---|---|---|---|---|---|
| CPU | 1.71 | 0.742 | 3.36 ms | 4.03 ms | 14.07 ms | 208 MB | — |
| MPS | 2.17 | 0.740 | 4.24 ms | 4.57 ms | 16.96 ms | 359 MB | 10 MB |

**For small tabular networks, the Apple GPU is slower than the CPU** at every batch size tested. Host–device transfer and preprocessing dominate. This is a single measurement (one dataset, one run), not a general law. It is why the device has to be measured or predicted rather than assumed (PROBLEM_STATEMENT.md).

## Fallbacks (implemented and tested)

- **Unsupported operation on MPS** (`NotImplementedError` or an "MPS … not supported" error): training moves to CPU, the optimiser state is reset, the epoch is retried, and the result records `fallback_from: mps` with a note. This is tested with an injected fault, because no such operator occurs in the MLP.
- **Out of memory:** the batch size is halved and the epoch retried, down to batch size 1; then the job fails with `insufficient_resources`. This is tested with an injected fault.
- Process RSS does not fully capture Metal allocations, so jobs on MPS also report `torch.mps.driver_allocated_memory()`.

## Known limitations

- GPU utilisation is reported as *unavailable* on macOS; reading it requires elevated privileges (`powermetrics`).
- MPS training is not bit-for-bit deterministic across runs. CPU training with the same seed is (tested).
- TensorFlow Metal: detection only.
