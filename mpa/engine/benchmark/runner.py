"""Standardised inference benchmarking.

Procedure (per batch size): ``warmup`` untimed calls, then ``repetitions`` timed calls of
``predict`` on a fixed, seeded batch of rows. Reports latency distribution, throughput and memory.
Every value carries ``kind`` = measured | estimated | unavailable. FLOPs and GPU utilisation are
reported as unavailable for CPU-only scikit-learn models rather than guessed.
"""

from __future__ import annotations

import statistics
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from mpa.engine.adapters.base import ModelAdapter, ModelHandle
from mpa.engine.hardware.guard import ResourceMonitor
from mpa.engine.types import Cancelled


class BenchmarkConfig(BaseModel):
    enabled: bool = True
    warmup: int = Field(3, ge=0, le=1000)
    repetitions: int = Field(20, ge=1, le=100_000)
    batch_sizes: list[int] = Field(default_factory=lambda: [1, 32, 256])
    max_seconds_per_batch_size: float = Field(30.0, gt=0, le=3600)
    measure_load_time: bool = True


def _m(value: Any, unit: str | None = None) -> dict[str, Any]:
    return {"value": value, "unit": unit, "kind": "measured"}


def _na(reason: str) -> dict[str, Any]:
    return {"value": None, "unit": None, "kind": "unavailable", "reason": reason}


def _percentile(sorted_vals: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(sorted_vals), q))


def _batch(X: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    idx = rng.integers(0, len(X), size=n) if n > len(X) else rng.permutation(len(X))[:n]
    return X.iloc[idx]


def run_benchmark(
    adapter: ModelAdapter,
    handle: ModelHandle,
    X: pd.DataFrame,
    cfg: BenchmarkConfig,
    seed: int,
    emit: Callable[[str, dict[str, Any]], None] = lambda t, p: None,
    should_stop: Callable[[], bool] = lambda: False,
    artifact_path: Path | None = None,
) -> dict[str, Any]:
    if len(X) == 0:
        raise ValueError("Benchmark needs at least one input row.")
    rng = np.random.default_rng(seed)
    result: dict[str, Any] = {
        "procedure": {
            "warmup": cfg.warmup,
            "repetitions": cfg.repetitions,
            "batch_sizes": cfg.batch_sizes,
            "max_seconds_per_batch_size": cfg.max_seconds_per_batch_size,
            "timer": "time.perf_counter_ns",
            "input_rows_available": len(X),
            "includes_preprocessing": True,
            "note": "Rows are sampled with replacement when a batch is larger than the evaluation split.",
        },
        "device": handle.device.value,
    }

    # Model size and load time
    tmpdir: tempfile.TemporaryDirectory[str] | None = None
    path = artifact_path
    if path is None:
        tmpdir = tempfile.TemporaryDirectory(prefix="mpa-bench-")
        path = adapter.save(handle, Path(tmpdir.name) / f"model{adapter.artifact_suffix}")
    try:
        result["model_size_bytes"] = _m(path.stat().st_size, "bytes")
        if cfg.measure_load_time:
            times = []
            for _ in range(3):
                t0 = time.perf_counter()
                adapter.load(path, handle.spec, trust=handle.info.get("trusted", False))
                times.append(time.perf_counter() - t0)
            result["load_time_s"] = {
                **_m(statistics.median(times), "s"),
                "repetitions": 3,
                "statistic": "median",
            }
    finally:
        if tmpdir is not None:
            tmpdir.cleanup()

    params = adapter.describe(handle).get("parameters") or {}
    if params.get("learned_parameters") is not None:
        result["parameter_count"] = {
            **_m(params["learned_parameters"], "elements"),
            "basis": params.get("basis"),
        }
    else:
        result["parameter_count"] = _na(params.get("basis") or "not countable for this model")
    if params.get("tree_nodes") is not None:
        result["tree_nodes"] = _m(params["tree_nodes"], "nodes")
    result["flops"] = _na(f"FLOP counting is not implemented for {adapter.framework} models")
    result["gpu_utilisation"] = _na(
        "model runs on CPU"
        if handle.device.value == "cpu"
        else "GPU utilisation is not measured: there is no permission-free way that works on every system"
    )

    per_batch: list[dict[str, Any]] = []
    with ResourceMonitor(interval_s=0.02, sample_every_s=0.25) as mon:
        for bi, bs in enumerate(cfg.batch_sizes):
            batch = _batch(X, bs, rng)
            for _ in range(cfg.warmup):
                adapter.predict(handle, batch)
            lat: list[float] = []
            deadline = time.perf_counter() + cfg.max_seconds_per_batch_size
            truncated = False
            for _ in range(cfg.repetitions):
                if should_stop():
                    raise Cancelled("Cancelled during benchmark.")
                t0 = time.perf_counter_ns()
                adapter.predict(handle, batch)
                lat.append((time.perf_counter_ns() - t0) / 1e9)
                if time.perf_counter() > deadline:
                    truncated = True
                    break
            lat_sorted = sorted(lat)
            mean = statistics.fmean(lat)
            row = {
                "batch_size": bs,
                "repetitions_completed": len(lat),
                "truncated_by_time_budget": truncated,
                "latency_s": {
                    "mean": mean,
                    "std": statistics.pstdev(lat) if len(lat) > 1 else 0.0,
                    "min": lat_sorted[0],
                    "p50": _percentile(lat_sorted, 50),
                    "p95": _percentile(lat_sorted, 95),
                    "p99": _percentile(lat_sorted, 99),
                    "max": lat_sorted[-1],
                    "kind": "measured",
                },
                "per_row_latency_s": {"value": mean / bs, "kind": "measured"},
                "throughput_rows_per_s": {"value": bs / mean if mean > 0 else None, "kind": "measured"},
            }
            per_batch.append(row)
            emit(
                "progress",
                {
                    "stage": "benchmark",
                    "fraction": (bi + 1) / len(cfg.batch_sizes),
                    "message": f"batch size {bs}: p50 {statistics.median(lat) * 1e3:.3f} ms",
                },
            )
    mem = mon.summary()
    result["batches"] = per_batch
    result["memory"] = {
        "peak_rss_bytes": _m(mem["peak_rss_bytes"], "bytes"),
        "peak_rss_delta_bytes": _m(mem["peak_rss_delta_bytes"], "bytes"),
        "note": "Process RSS sampled every 20 ms; delta is relative to the start of the benchmark.",
    }
    result["cpu_percent_mean"] = (
        _m(mem["cpu_percent_mean"], "%")
        if mem["cpu_percent_mean"] is not None
        else _na("benchmark too short to sample")
    )
    return result
