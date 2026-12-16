"""DB-backed job scheduler that runs each job in its own worker subprocess.

* Claims queued jobs atomically (``UPDATE ... WHERE status='queued'``), bounded by
  ``max_concurrent_jobs``.
* Spawns ``python -m mpa.engine.jobs.worker spec.json``; parses its NDJSON event stream from stdout
  and captures stderr lines as log events.
* Persists events, progress, results; registers trained models as new model versions.
* Cancellation: a stop signal (cooperative), then a kill after a grace period. Timeouts likewise.
* On start-up, jobs left ``running`` by a previous server process are marked failed (orphaned).
"""

from __future__ import annotations

import contextlib
import logging
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import IO, Any

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session, sessionmaker

from mpa.api.db import (
    DatasetVersion,
    Job,
    JobEvent,
    MetricValue,
    Model,
    ModelVersion,
    Result,
    utcnow,
)
from mpa.engine.adapters.registry import get_adapter
from mpa.engine.data.loaders import file_sha256
from mpa.engine.env import hardware_key
from mpa.engine.jobs.events import parse_event, to_jsonable
from mpa.engine.jobs.spec import DatasetRef, JobKind, JobSpec, ModelRef
from mpa.settings import Settings

logger = logging.getLogger("mpa.scheduler")

TERMINAL = frozenset({"succeeded", "failed", "cancelled"})
CANCEL_GRACE_S = 10.0
_MAX_STORED_LOG_LINES = 5000

# Ask a worker to stop without touching the server. Windows has no SIGTERM: the closest is a Ctrl+Break sent to
# the worker's own process group.
STOP_SIGNAL: int
OWN_GROUP: dict[str, Any]
if sys.platform == "win32":
    STOP_SIGNAL = signal.CTRL_BREAK_EVENT
    OWN_GROUP = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
else:
    STOP_SIGNAL = signal.SIGTERM
    OWN_GROUP = {"start_new_session": True}


def build_spec(session: Session, job: Job, settings: Settings) -> JobSpec:
    exp = job.experiment
    dv: DatasetVersion = exp.dataset_version
    model: Model = exp.model
    cfg = exp.config
    mv = exp.model_version
    model_ref = ModelRef(
        framework=model.framework,
        estimator=model.estimator,
        params=model.params,
        artifact_path=Path(mv.artifact_path) if mv else None,
        trusted=bool(mv.trusted) if mv else False,
    )
    return JobSpec(
        job_id=job.id,
        kind=JobKind(exp.kind),
        task=exp.task,
        dataset=DatasetRef(
            path=Path(dv.path),
            format=dv.format,
            fingerprint=dv.fingerprint,
            target=exp.target_column,
            feature_columns=exp.feature_columns,
        ),
        model=model_ref,
        split=cfg.get("split", {}),
        training=cfg.get("training", {}),
        cv_folds=cfg.get("cv_folds", 0),
        benchmark=cfg.get("benchmark", {"enabled": False}),
        metrics=cfg.get("metrics"),
        seed=exp.seed,
        device=cfg.get("device", "auto"),
        output_dir=settings.jobs_dir / job.id,
        memory_limit_mb=settings.job_memory_limit_mb,
        resume_from=cfg.get("resume_from"),
    )


class _RunningJob:
    def __init__(self, job_id: str, proc: subprocess.Popen[str], exclusive: bool = False) -> None:
        self.job_id = job_id
        self.exclusive = exclusive
        self.proc = proc
        self.started = time.monotonic()
        self.term_sent_at: float | None = None
        self.seq = 0
        self.lock = threading.Lock()
        self.got_result = False
        self.error: dict[str, Any] | None = None
        self.log_lines = 0


class Scheduler:
    def __init__(
        self, settings: Settings, factory: sessionmaker[Session], poll_interval_s: float = 0.25
    ) -> None:
        self.settings = settings
        self.factory = factory
        self.poll_interval_s = poll_interval_s
        self._running: dict[str, _RunningJob] = {}
        self._lock = threading.Lock()
        self._result_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._home_lock: IO[str] | None = None

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        self._lock_home()
        self.recover_orphans()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="mpa-scheduler", daemon=True)
        self._thread.start()

    def _lock_home(self) -> None:
        """One server per home: a second one would mark this one's running jobs as orphaned. The OS drops
        the lock when the process dies, however it dies."""
        self.settings.home.mkdir(parents=True, exist_ok=True)
        fh = (self.settings.home / "server.lock").open("a")
        try:
            if sys.platform == "win32":
                import msvcrt

                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            fh.close()
            raise RuntimeError(
                f"Another mpa server is already using {self.settings.home}. Stop it, or set MPA_HOME."
            ) from exc
        self._home_lock = fh

    def stop(self, timeout: float = 15.0) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)  # first, so no job is launched after the snapshot below
        with self._lock:
            running = list(self._running.values())
        for rj in running:
            self._terminate(rj)
        deadline = time.monotonic() + timeout
        for rj in running:
            try:
                rj.proc.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                rj.proc.kill()
        if self._home_lock:
            self._home_lock.close()

    def recover_orphans(self) -> int:
        with self.factory() as s:
            res = s.execute(
                update(Job)
                .where(Job.status == "running")
                .values(
                    status="failed",
                    error_code="orphaned",
                    finished_at=utcnow(),
                    error_message="The server stopped while this job was running; it did not complete.",
                )
            )
            s.commit()
            n = res.rowcount or 0  # type: ignore[attr-defined]
        if n:
            logger.warning("Marked %d orphaned running job(s) as failed", n)
        return n

    @property
    def active_jobs(self) -> int:
        with self._lock:
            return len(self._running)

    # ------------------------------------------------------------------ public actions
    def cancel(self, job_id: str) -> str:
        """Request cancellation; returns the resulting status."""
        with self.factory() as s:
            job = s.get(Job, job_id)
            if job is None:
                raise KeyError(job_id)
            if job.status in TERMINAL:
                return job.status
            if job.status == "queued":
                res = s.execute(
                    update(Job)
                    .where(Job.id == job_id, Job.status == "queued")
                    .values(
                        status="cancelled",
                        cancel_requested=True,
                        finished_at=utcnow(),
                        error_code="cancelled",
                        error_message="Cancelled before start.",
                    )
                )
                s.commit()
                if res.rowcount:  # type: ignore[attr-defined]
                    return "cancelled"
            job.cancel_requested = True
            s.commit()
        with self._lock:
            rj = self._running.get(job_id)
        if rj is not None:
            self._terminate(rj)
        return "cancelling"

    # ------------------------------------------------------------------ loop
    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._watchdog()
                while self.active_jobs < self.settings.max_concurrent_jobs and not self._stop.is_set():
                    job_id = self._claim_next()
                    if job_id is None:
                        break
                    self._launch(job_id)
            except Exception:
                logger.exception("Scheduler loop error")
            self._stop.wait(self.poll_interval_s)

    def _may_start(self, job: Job) -> bool:
        """An "exclusive" job is being timed, so it runs alone: it waits for others, and others wait for it."""
        with self._lock:
            running = list(self._running.values())
        if any(rj.exclusive for rj in running):
            return False
        return not (running and job.experiment.config.get("exclusive"))

    def _claim_next(self) -> str | None:
        with self.factory() as s:
            job = s.scalar(select(Job).where(Job.status == "queued").order_by(Job.created_at).limit(1))
            if job is None or not self._may_start(job):
                return None
            candidate = job.id
            res = s.execute(
                update(Job)
                .where(Job.id == candidate, Job.status == "queued")
                .values(status="running", started_at=utcnow(), stage="starting", progress=0.0)
            )
            s.commit()
            return candidate if res.rowcount else None  # type: ignore[attr-defined]

    def _launch(self, job_id: str) -> None:
        try:
            with self.factory() as s:
                job = s.get(Job, job_id)
                assert job is not None
                spec = build_spec(s, job, self.settings)
                exclusive = bool(job.experiment.config.get("exclusive"))
                spec.output_dir.mkdir(parents=True, exist_ok=True)
                spec_path = spec.output_dir / "spec.json"
                spec_path.write_text(spec.model_dump_json(indent=2), encoding="utf-8")
                job.output_dir = str(spec.output_dir)
                s.commit()
            proc = subprocess.Popen(
                [sys.executable, "-m", "mpa.engine.jobs.worker", str(spec_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                cwd=str(spec.output_dir),
                **OWN_GROUP,
            )
        except Exception as exc:
            logger.exception("Failed to launch job %s", job_id)
            self._finish(
                job_id, "failed", None, {"code": "launch_failed", "message": f"{type(exc).__name__}: {exc}"}
            )
            return
        rj = _RunningJob(job_id, proc, exclusive)
        with self._lock:
            self._running[job_id] = rj
        threading.Thread(
            target=self._read_stderr, args=(rj,), daemon=True, name=f"mpa-stderr-{job_id[:8]}"
        ).start()
        threading.Thread(
            target=self._read_stdout, args=(rj,), daemon=True, name=f"mpa-stdout-{job_id[:8]}"
        ).start()
        with self.factory() as s:
            s.execute(update(Job).where(Job.id == job_id).values(pid=proc.pid))
            s.commit()
            if s.scalar(select(Job.cancel_requested).where(Job.id == job_id)):
                self._terminate(rj)  # cancelled between claim and registration above

    def _terminate(self, rj: _RunningJob) -> None:
        if rj.proc.poll() is None and rj.term_sent_at is None:
            rj.term_sent_at = time.monotonic()
            with contextlib.suppress(OSError):  # already gone, or (Windows) no console: killed later
                rj.proc.send_signal(STOP_SIGNAL)

    def _watchdog(self) -> None:
        now = time.monotonic()
        with self._lock:
            running = list(self._running.values())
        for rj in running:
            if rj.proc.poll() is not None:
                continue
            if now - rj.started > self.settings.job_timeout_s and rj.term_sent_at is None:
                rj.error = {
                    "code": "timeout",
                    "message": f"Job exceeded {self.settings.job_timeout_s}s timeout.",
                }
                self._terminate(rj)
            if rj.term_sent_at is not None and now - rj.term_sent_at > CANCEL_GRACE_S:
                rj.proc.kill()

    # ------------------------------------------------------------------ stream handling
    def _store_event(self, rj: _RunningJob, ev_type: str, payload: dict[str, Any]) -> None:
        with rj.lock:
            rj.seq += 1
            seq = rj.seq
        with self.factory() as s:
            s.add(JobEvent(job_id=rj.job_id, seq=seq, type=ev_type, payload=to_jsonable(payload)))
            if ev_type == "progress":
                s.execute(
                    update(Job)
                    .where(Job.id == rj.job_id)
                    .values(
                        stage=payload.get("stage"),
                        message=payload.get("message"),
                        progress=float(payload.get("fraction") or 0.0),
                    )
                )
            s.commit()

    def _read_stderr(self, rj: _RunningJob) -> None:
        assert rj.proc.stderr is not None
        for line in rj.proc.stderr:
            line = line.rstrip()
            if not line:
                continue
            rj.log_lines += 1
            if rj.log_lines <= _MAX_STORED_LOG_LINES:
                try:
                    self._store_event(
                        rj, "log", {"level": "STDERR", "logger": "worker.stderr", "message": line[:4000]}
                    )
                except Exception:  # keep draining, or the worker blocks on a full pipe
                    logger.exception("Could not store a log line for %s", rj.job_id)

    def _read_stdout(self, rj: _RunningJob) -> None:
        assert rj.proc.stdout is not None
        for line in rj.proc.stdout:
            ev = parse_event(line)
            if ev is None:
                continue
            try:
                self._handle_event(rj, ev["type"], ev["payload"])
            except Exception:  # one lost event must not leave the job "running" for ever
                logger.exception("Could not store a %s event for %s", ev["type"], rj.job_id)
        try:
            self._record_exit(rj, rj.proc.wait())
        finally:  # only now: freeing the slot first would show more jobs "running" than the limit
            with self._lock:
                self._running.pop(rj.job_id, None)

    def _record_exit(self, rj: _RunningJob, code: int) -> None:
        with self.factory() as s:
            job = s.get(Job, rj.job_id)
            cancel_requested = bool(job and job.cancel_requested)
        if code == 0 and rj.got_result:
            status = "succeeded"
        elif (rj.error or {}).get("code") == "timeout":
            status = "failed"
        elif cancel_requested or code == 130 or (rj.error or {}).get("code") == "cancelled":
            status = "cancelled"
        else:
            status = "failed"
        err = rj.error
        if status == "failed" and err is None:
            err = {
                "code": "worker_crashed",
                "message": f"Worker exited with code {code} without reporting an error.",
            }
        if status == "cancelled" and err is None:
            err = {"code": "cancelled", "message": "Cancelled by user."}
        self._finish(rj.job_id, status, code, err if status != "succeeded" else None)

    def _handle_event(self, rj: _RunningJob, etype: str, payload: dict[str, Any]) -> None:
        if etype == "result":
            try:
                with self._result_lock:  # jobs of one model that end together need different version numbers
                    self._store_result(rj.job_id, payload)
                rj.got_result = True
            except Exception as exc:
                logger.exception("Failed to store result for %s", rj.job_id)
                rj.error = {"code": "result_store_failed", "message": str(exc)}
            payload = {"stored": rj.got_result}
        elif etype == "error":
            # A timed-out worker reports "cancelled" when it stops; keep the real reason.
            if (rj.error or {}).get("code") != "timeout":
                rj.error = payload
        elif etype == "log":
            if rj.log_lines > _MAX_STORED_LOG_LINES:
                return
            rj.log_lines += 1
        self._store_event(rj, etype, payload)

    def _finish(self, job_id: str, status: str, exit_code: int | None, err: dict[str, Any] | None) -> None:
        with self.factory() as s:
            values: dict[str, Any] = {"status": status, "finished_at": utcnow(), "exit_code": exit_code}
            if status == "succeeded":
                values.update(progress=1.0, stage="done", message="Completed")
            if err:
                values.update(error_code=str(err.get("code")), error_message=str(err.get("message"))[:10000])
            s.execute(update(Job).where(Job.id == job_id).values(**values))
            s.commit()
        logger.info("Job %s finished: %s (exit %s)", job_id, status, exit_code)

    def _store_result(self, job_id: str, r: dict[str, Any]) -> None:
        with self.factory() as s:
            job = s.get(Job, job_id)
            assert job is not None
            exp = job.experiment
            env = r.get("environment", {})
            res = Result(
                job_id=job_id,
                experiment_id=exp.id,
                evaluated_on=r.get("evaluated_on"),
                metrics=r.get("metrics", {}),
                train_metrics=r.get("train_metrics", {}),
                training=r.get("training"),
                benchmark=r.get("benchmark"),
                timing=r.get("timing", {}),
                resources=r.get("resources", {}),
                environment=env,
                model_info=r.get("model", {}),
                data_info=r.get("data", {}),
                notes=r.get("notes", []),
                hardware_key=hardware_key(env) if env else None,
            )
            for name, m in (r.get("metrics") or {}).items():
                val = m.get("value")
                res.metric_values.append(
                    MetricValue(
                        name=name,
                        status=m.get("status", "error"),
                        value=float(val)
                        if isinstance(val, int | float) and not isinstance(val, bool)
                        else None,
                    )
                )
            s.add(res)
            artifact = (r.get("artifacts") or {}).get("model")
            if exp.kind == JobKind.TRAIN.value and artifact:
                src = Path(artifact)
                next_v = (
                    s.scalar(
                        select(func.max(ModelVersion.version)).where(ModelVersion.model_id == exp.model_id)
                    )
                    or 0
                ) + 1
                dest = self.settings.artifacts_dir / "models" / exp.model_id / f"v{next_v}{src.suffix}"
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest)
                s.add(
                    ModelVersion(
                        model_id=exp.model_id,
                        version=next_v,
                        source="trained",
                        format=get_adapter(exp.model.framework).artifact_format,
                        artifact_path=str(dest),
                        sha256=file_sha256(dest),
                        size_bytes=dest.stat().st_size,
                        trusted=False,
                        job_id=job_id,
                        inspection={
                            "produced_by": "platform",
                            "training": r.get("training", {}).get("notes"),
                            "trained_on": {
                                "fingerprint": exp.dataset_version.fingerprint,
                                "seed": exp.seed,
                                **exp.config.get("split", {}),
                            },
                        },
                    )
                )
            s.commit()
