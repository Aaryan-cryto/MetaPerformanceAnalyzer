"""Newline-delimited JSON event protocol between the worker (writer) and the scheduler (reader).

Event types: status, progress, epoch, metric, resource, log, artifact, result, error.
Each line: {"seq": int, "ts": iso8601, "type": str, "payload": {...}}
"""

from __future__ import annotations

import json
import logging
import math
import threading
from datetime import UTC, datetime
from typing import IO, Any

import numpy as np

EVENT_TYPES = frozenset(
    {"status", "progress", "epoch", "metric", "resource", "log", "artifact", "result", "error"}
)


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple | set):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return to_jsonable(obj.item())
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if isinstance(obj, str | int | float | bool) or obj is None:
        return obj
    return str(obj)


class EventWriter:
    def __init__(self, stream: IO[str]) -> None:
        self.stream = stream
        self.seq = 0
        self._lock = threading.Lock()

    def emit(self, type_: str, payload: dict[str, Any]) -> None:
        if type_ not in EVENT_TYPES:
            raise ValueError(f"unknown event type {type_}")
        with self._lock:
            self.seq += 1
            line = json.dumps(
                {
                    "seq": self.seq,
                    "ts": datetime.now(UTC).isoformat(),
                    "type": type_,
                    "payload": to_jsonable(payload),
                },
                allow_nan=False,
            )
            self.stream.write(line + "\n")
            self.stream.flush()


def parse_event(line: str) -> dict[str, Any] | None:
    """Parse one protocol line; returns None for anything that is not a valid event."""
    line = line.strip()
    if not line.startswith("{"):
        return None
    try:
        ev = json.loads(line)
    except json.JSONDecodeError:
        return None
    if (
        not isinstance(ev, dict)
        or ev.get("type") not in EVENT_TYPES
        or not isinstance(ev.get("payload"), dict)
    ):
        return None
    return ev


class EventLogHandler(logging.Handler):
    """Forwards log records from engine/library loggers as ``log`` events."""

    def __init__(self, writer: EventWriter, level: int = logging.INFO) -> None:
        super().__init__(level)
        self.writer = writer

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.writer.emit(
                "log", {"level": record.levelname, "logger": record.name, "message": record.getMessage()}
            )
        except Exception:  # never let logging kill the job
            self.handleError(record)
