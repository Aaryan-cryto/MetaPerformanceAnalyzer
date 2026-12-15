"""Resource monitoring and limits for a job process.

``ResourceMonitor`` samples this process (and its children) in a background thread: peak RSS,
CPU utilisation. When a memory limit is set and exceeded, it invokes ``on_limit`` (the worker
reports the error and terminates itself) so a runaway model cannot exhaust the machine.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from types import TracebackType
from typing import Any

import psutil

from mpa.engine.types import ResourceError


def _tree_rss(proc: psutil.Process) -> int:
    total = 0
    try:
        total = proc.memory_info().rss
        for child in proc.children(recursive=True):
            try:
                total += child.memory_info().rss
            except psutil.Error:
                continue
    except psutil.Error:
        pass
    return total


class ResourceMonitor:
    def __init__(
        self,
        interval_s: float = 0.1,
        memory_limit_bytes: int | None = None,
        on_limit: Callable[[int], None] | None = None,
        on_sample: Callable[[dict[str, Any]], None] | None = None,
        sample_every_s: float = 1.0,
    ) -> None:
        self.interval_s = interval_s
        self.memory_limit_bytes = memory_limit_bytes
        self.on_limit = on_limit
        self.on_sample = on_sample
        self.sample_every_s = sample_every_s
        self.proc = psutil.Process()
        self.baseline_rss = self.proc.memory_info().rss
        self.peak_rss = self.baseline_rss
        self.cpu_samples: list[float] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._t0 = 0.0

    def _loop(self) -> None:
        self.proc.cpu_percent(None)
        last_emit = time.monotonic()
        while not self._stop.wait(self.interval_s):
            rss = _tree_rss(self.proc)
            self.peak_rss = max(self.peak_rss, rss)
            if self.memory_limit_bytes and rss > self.memory_limit_bytes and self.on_limit:
                self.on_limit(rss)
                return
            now = time.monotonic()
            if now - last_emit >= self.sample_every_s:
                cpu = self.proc.cpu_percent(None)
                self.cpu_samples.append(cpu)
                last_emit = now
                if self.on_sample:
                    self.on_sample({"rss_bytes": rss, "cpu_percent": cpu, "t": now - self._t0})

    def start(self) -> ResourceMonitor:
        self._t0 = time.monotonic()
        self._thread = threading.Thread(target=self._loop, name="mpa-resource-monitor", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        self.peak_rss = max(self.peak_rss, _tree_rss(self.proc))
        return self.summary()

    def summary(self) -> dict[str, Any]:
        return {
            "baseline_rss_bytes": self.baseline_rss,
            "peak_rss_bytes": self.peak_rss,
            "peak_rss_delta_bytes": self.peak_rss - self.baseline_rss,
            "cpu_percent_mean": (sum(self.cpu_samples) / len(self.cpu_samples)) if self.cpu_samples else None,
            "cpu_percent_max": max(self.cpu_samples) if self.cpu_samples else None,
            "sampling_interval_s": self.interval_s,
        }

    def __enter__(self) -> ResourceMonitor:
        return self.start()

    def __exit__(
        self, et: type[BaseException] | None, ev: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.stop()


def check_feasibility(
    estimated_bytes: int, memory_limit_bytes: int | None, safety_factor: float = 1.5
) -> dict[str, Any]:
    """Reject a job up front if its estimated working set cannot fit. Raises ``ResourceError``."""
    available = int(psutil.virtual_memory().available)
    need = int(estimated_bytes * safety_factor)
    budget = min(available, memory_limit_bytes) if memory_limit_bytes else available
    report = {
        "estimated_bytes": estimated_bytes,
        "required_with_margin_bytes": need,
        "budget_bytes": budget,
        "available_bytes": available,
        "kind": "estimated",
    }
    if need > budget:
        raise ResourceError(
            f"Job needs ~{need / 2**20:.0f} MiB (estimate x{safety_factor}) but only {budget / 2**20:.0f} MiB is "
            "available within the configured limit."
        )
    return report
