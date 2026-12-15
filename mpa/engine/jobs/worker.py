"""Worker process entry point: ``python -m mpa.engine.jobs.worker <spec.json>``.

* The real stdout is reserved for the NDJSON event stream; file descriptor 1 is redirected to stderr
  so any stray ``print`` from a library cannot corrupt the protocol.
* SIGTERM/SIGINT (Windows: Ctrl+Break) request cooperative cancellation (checked between batches/epochs/repetitions).
* A resource monitor enforces the job memory limit and streams resource samples.

Exit codes: 0 success, 1 failure, 2 invalid spec, 130 cancelled, 137 memory limit exceeded.
"""

from __future__ import annotations

import contextlib
import importlib
import json
import logging
import os
import signal
import sys
import traceback
import warnings
from pathlib import Path
from types import FrameType

EXIT_OK, EXIT_FAIL, EXIT_SPEC, EXIT_CANCELLED, EXIT_OOM = 0, 1, 2, 130, 137


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    # Reserve the original stdout for events before anything else can write to it.
    event_fd = os.dup(1)
    os.dup2(2, 1)
    event_stream = os.fdopen(event_fd, "w", buffering=1, encoding="utf-8")
    sys.stdout = sys.stderr

    from mpa.engine.jobs.events import EventLogHandler, EventWriter

    writer = EventWriter(event_stream)
    if len(argv) != 1:
        writer.emit("error", {"code": "invalid_spec", "message": "usage: worker <spec.json>"})
        return EXIT_SPEC

    from pydantic import ValidationError

    try:
        raw = Path(argv[0]).read_text(encoding="utf-8")
        framework = str(json.loads(raw)["model"]["framework"])
    except (OSError, ValueError, LookupError, TypeError) as exc:
        writer.emit("error", {"code": "invalid_spec", "message": f"{type(exc).__name__}: {exc}"})
        return EXIT_SPEC
    if framework in ("xgboost", "lightgbm"):
        # Must come before scikit-learn, which JobSpec imports: see boosting_adapter.
        with contextlib.suppress(ImportError, OSError):  # the adapter reports why it is unavailable
            importlib.import_module(framework)

    from mpa.engine.jobs.spec import JobSpec

    try:
        spec = JobSpec.model_validate_json(raw)
    except ValidationError as exc:
        writer.emit("error", {"code": "invalid_spec", "message": str(exc)})
        return EXIT_SPEC

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers[:] = [EventLogHandler(writer)]
    logging.captureWarnings(True)
    warnings.simplefilter("default")

    cancel = {"requested": False}

    def _on_signal(signum: int, frame: FrameType | None) -> None:
        cancel["requested"] = True

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    if sys.platform == "win32":
        signal.signal(signal.SIGBREAK, _on_signal)

    import skops.io  # noqa: F401 - I/O libraries load before the memory baseline: not model cost

    with contextlib.suppress(ImportError):  # not published for Windows on ARM
        import pyarrow.parquet  # noqa: F401

    if spec.model.framework == "pytorch":
        import torch  # noqa: F401 - same reason: the framework import is not model cost

    from mpa.engine.hardware.guard import ResourceMonitor
    from mpa.engine.jobs.runner import run_job
    from mpa.engine.types import Cancelled, EngineError

    limit = spec.memory_limit_mb * 2**20 if spec.memory_limit_mb else None

    def _on_limit(rss: int) -> None:
        writer.emit(
            "error",
            {
                "code": "insufficient_resources",
                "message": f"Memory limit exceeded: {rss / 2**20:.0f} MiB > {spec.memory_limit_mb} MiB",
            },
        )
        event_stream.flush()
        os._exit(EXIT_OOM)

    def _on_sample(sample: dict[str, object]) -> None:
        try:
            writer.emit("resource", {"stage": "sample", **sample})
        except OSError:  # the server is gone (killed): nobody can use this job's result
            os._exit(EXIT_FAIL)

    monitor = ResourceMonitor(
        interval_s=0.05,
        memory_limit_bytes=limit,
        on_limit=_on_limit,
        on_sample=_on_sample,
        sample_every_s=1.0,
    )
    monitor.start()
    try:
        try:
            result = run_job(spec, writer.emit, should_stop=lambda: cancel["requested"])
        finally:
            resources = monitor.stop()  # before the final event, so no sample can follow it
        result["resources"] = resources
        writer.emit("result", result)
        writer.emit("status", {"state": "succeeded"})
        return EXIT_OK
    except Cancelled as exc:
        writer.emit("error", {"code": exc.code, "message": str(exc)})
        return EXIT_CANCELLED
    except EngineError as exc:
        writer.emit("error", {"code": exc.code, "message": str(exc)})
        return EXIT_FAIL
    except MemoryError:
        writer.emit("error", {"code": "insufficient_resources", "message": "Out of memory (MemoryError)."})
        return EXIT_OOM
    except Exception as exc:
        writer.emit(
            "error",
            {
                "code": "internal_error",
                "message": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(limit=20),
            },
        )
        return EXIT_FAIL
    finally:
        event_stream.flush()


if __name__ == "__main__":
    sys.exit(main())
