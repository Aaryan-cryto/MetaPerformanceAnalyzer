"""/api/v1/system, /api/v1/hardware, /api/v1/metrics."""

from __future__ import annotations

import time
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

import mpa
from mpa.api.db import Dataset, Experiment, Job, Model, Result
from mpa.api.deps import get_scheduler, get_session, get_settings_dep
from mpa.api.routers.results import summarize
from mpa.api.scheduler import Scheduler
from mpa.engine.adapters.registry import list_frameworks
from mpa.engine.evaluation.metrics import REGISTRY
from mpa.engine.hardware.detect import detect, live_utilisation
from mpa.engine.types import Task
from mpa.settings import Settings

router = APIRouter(tags=["system"])
_STARTED = time.time()


@router.get("/system/health", summary="Liveness + DB connectivity")
def health(
    session: Annotated[Session, Depends(get_session)], scheduler: Annotated[Scheduler, Depends(get_scheduler)]
) -> dict[str, Any]:
    session.execute(text("SELECT 1"))
    return {
        "status": "ok",
        "db": "ok",
        "scheduler_active_jobs": scheduler.active_jobs,
        "uptime_s": round(time.time() - _STARTED, 1),
    }


@router.get("/system/info")
def info(settings: Annotated[Settings, Depends(get_settings_dep)]) -> dict[str, Any]:
    return {
        "version": mpa.__version__,
        "mode": settings.mode.value,
        "home": str(settings.home),
        "database": settings.effective_database_url.split("://")[0],
        "max_upload_bytes": settings.max_upload_bytes,
        "max_concurrent_jobs": settings.max_concurrent_jobs,
        "job_memory_limit_mb": settings.job_memory_limit_mb,
        "job_timeout_s": settings.job_timeout_s,
        "pickle_loading_permitted": settings.pickle_loading_permitted,
        "frameworks": list_frameworks(),
    }


@router.get("/system/summary", summary="Dashboard figures computed from stored data")
def summary(session: Annotated[Session, Depends(get_session)]) -> dict[str, Any]:
    by_status = dict(session.execute(select(Job.status, func.count()).group_by(Job.status)).all())
    by_kind = dict(session.execute(select(Experiment.kind, func.count()).group_by(Experiment.kind)).all())
    recent_jobs = session.execute(
        select(
            Job.id,
            Job.status,
            Job.progress,
            Job.created_at,
            Job.finished_at,
            Experiment.name,
            Experiment.kind,
        )
        .join(Experiment)
        .order_by(Job.created_at.desc())
        .limit(8)
    ).all()
    recent_results = session.scalars(select(Result).order_by(Result.created_at.desc()).limit(8)).all()
    return {
        "counts": {
            "experiments": session.scalar(select(func.count(Experiment.id))) or 0,
            "models": session.scalar(select(func.count(Model.id))) or 0,
            "datasets": session.scalar(select(func.count(Dataset.id))) or 0,
            "results": session.scalar(select(func.count(Result.id))) or 0,
            "completed_evaluations": session.scalar(
                select(func.count(Result.id)).where(Result.evaluated_on.is_not(None))
            )
            or 0,
            "training_jobs": by_kind.get("train", 0),
            "jobs_by_status": by_status,
        },
        "recent_jobs": [
            {
                "id": r.id,
                "status": r.status,
                "progress": r.progress,
                "created_at": r.created_at,
                "finished_at": r.finished_at,
                "experiment": r.name,
                "kind": r.kind,
            }
            for r in recent_jobs
        ],
        "recent_results": [summarize(r) for r in recent_results],
    }


@router.get("/hardware", summary="Detected hardware (accelerators verified where possible)")
def hardware(request: Request, refresh: bool = False) -> dict[str, Any]:
    cache = request.app.state.__dict__.setdefault("hw_cache", {})
    if refresh or "profile" not in cache:
        cache["profile"] = detect(request.app.state.settings.home).to_dict()
    return cache["profile"]


@router.get("/hardware/live", summary="Current CPU / memory utilisation")
def hardware_live() -> dict[str, Any]:
    return live_utilisation()


@router.get("/metrics", summary="Metric registry")
def metric_catalogue(task: Task | None = None) -> list[dict[str, Any]]:
    return [
        {
            "name": m.name,
            "tasks": [t.value for t in m.tasks],
            "requires": sorted(m.requires),
            "higher_is_better": m.higher_is_better,
            "description": m.description,
            "scalar": m.scalar,
            "default": m.default,
        }
        for m in REGISTRY.values()
        if task is None or task in m.tasks
    ]
