"""/api/v1/system, /api/v1/hardware, /api/v1/metrics, /api/v1/advisor."""

from __future__ import annotations

import time
from dataclasses import asdict
from functools import lru_cache
from typing import Annotated, Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

import mpa
from mpa.api.db import Dataset, DatasetVersion, Experiment, Job, Model, Result
from mpa.api.deps import get_scheduler, get_session, get_settings_dep
from mpa.api.errors import ApiError, not_found
from mpa.api.routers.results import summarize
from mpa.api.scheduler import Scheduler
from mpa.engine.adapters.registry import list_frameworks
from mpa.engine.advisor.advisor import Advisor, Observation
from mpa.engine.advisor.meta_features import SCALE_FREE_FEATURES
from mpa.engine.advisor.tradeoff import TradeoffModel, calibrate_margin, load_runs, pareto_mask, runs_filename
from mpa.engine.env import build_manifest, hardware_key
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


_DEFAULT_METRIC = {Task.CLASSIFICATION: "accuracy", Task.REGRESSION: "r2", Task.CLUSTERING: "silhouette"}


@router.get("/advisor/recommend", summary="Meta-learning recommendation from experiment history")
def advisor_recommend(
    session: Annotated[Session, Depends(get_session)],
    dataset_version_id: str,
    task: Task = Task.CLASSIFICATION,
    metric: str | None = None,
    min_datasets: int = Query(5, ge=2, le=1000),
) -> dict[str, Any]:
    dv = session.get(DatasetVersion, dataset_version_id)
    if dv is None:
        raise not_found("Dataset version", dataset_version_id)
    if not dv.meta_features:
        raise ApiError(
            422,
            "invalid_request",
            "This dataset version has no target column, so it has no "
            "meta-features. Upload it with a target column.",
        )
    metric = metric or _DEFAULT_METRIC[task]
    if metric not in REGISTRY or task not in REGISTRY[metric].tasks:
        raise ApiError(422, "invalid_request", f"Metric '{metric}' does not apply to {task.value}.")
    rows = session.execute(
        select(Result, Experiment, Model, DatasetVersion)
        .join(Experiment, Result.experiment_id == Experiment.id)
        .join(Model, Experiment.model_id == Model.id)
        .join(DatasetVersion, Experiment.dataset_version_id == DatasetVersion.id)
        .where(Experiment.task == task.value, Result.evaluated_on == "test")
    ).all()
    history = []
    for res, _exp, model, hist_dv in rows:
        m = res.metrics.get(metric, {})
        if (
            m.get("status") == "ok"
            and model.source == "catalogue"
            and hist_dv.meta_features
            and hist_dv.fingerprint != dv.fingerprint
        ):
            history.append(
                Observation(
                    hist_dv.fingerprint,
                    hist_dv.meta_features,
                    f"{model.framework}:{model.estimator}",
                    float(m["value"]),
                )
            )
    adv = Advisor(metric, bool(REGISTRY[metric].higher_is_better), min_datasets)
    return asdict(adv.recommend(history, dv.meta_features))


MIN_TRADEOFF_DATASETS = 5  # one per inner calibration fold


@lru_cache(maxsize=2)
def _fitted_tradeoff(path: str, mtime: float) -> tuple[pd.DataFrame, TradeoffModel | None, dict[str, int]]:
    df, counts = load_runs(path)  # mtime is only in the cache key, so new measurements refit
    enough = df["dataset_id"].nunique() >= MIN_TRADEOFF_DATASETS
    return df, TradeoffModel().fit(df) if enough else None, counts


def _band(pred: float, lo: float, hi: float, scale: float = 1.0) -> dict[str, Any]:
    return {"kind": "estimated", "pred": pred * scale, "lo": lo * scale, "hi": hi * scale}


@router.get(
    "/advisor/tradeoff",
    summary="Predicted accuracy, latency, memory and training time per candidate model, with a budgeted pick",
)
def advisor_tradeoff(
    request: Request,
    session: Annotated[Session, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
    dataset_version_id: str,
    latency_budget_ms: float | None = Query(None, gt=0),
    memory_budget_mb: float | None = Query(None, gt=0),
    risk: float = Query(0.1, gt=0, lt=1),
) -> dict[str, Any]:
    """docs/problem-statement.md protocol v2, trained on this device's measurements. Nothing is trained on the
    dataset itself: predictions come from its meta-features only."""
    dv = session.get(DatasetVersion, dataset_version_id)
    if dv is None:
        raise not_found("Dataset version", dataset_version_id)
    suggested = (dv.profile.get("target") or {}).get("suggested_task")
    if suggested != Task.CLASSIFICATION.value or not dv.meta_features:
        raise ApiError(
            422,
            "unsupported",
            "Trade-off prediction covers classification datasets with a target column only.",
        )
    cache = request.app.state.__dict__
    if "hw_key" not in cache:
        cache["hw_key"] = hardware_key(build_manifest(0, {}, None))
    runs_dir = settings.meta_runs_dir or settings.home / "meta_runs"
    path = runs_dir / runs_filename(cache["hw_key"])
    if not path.is_file():
        raise ApiError(
            422,
            "unsupported",
            f"No measurements for this device ({cache['hw_key']}) in {runs_dir}. Predictions are only "
            f"valid for the device they were measured on; run `python scripts/collect_meta.py --out {runs_dir}`.",
        )
    df, tm, counts = _fitted_tradeoff(str(path), path.stat().st_mtime)
    if tm is None:
        raise ApiError(
            422,
            "unsupported",
            f"Only {df['dataset_id'].nunique()} measured datasets so far; predictions need at least "
            f"{MIN_TRADEOFF_DATASETS}. Let scripts/collect_meta.py run longer.",
        )
    lam = calibrate_margin(df, tm.oof, tm.q, risk)
    p = tm.predict(
        pd.DataFrame(
            [{**{f: dv.meta_features.get(f) for f in SCALE_FREE_FEATURES}, "model": m} for m in tm.models]
        )
    )
    lat_rc = p["lat1_s_pred"].to_numpy() * 10 ** (lam * tm.q["lat1_s"]) * 1e3
    mem_rc = p["mem_bytes_pred"].to_numpy() * 10 ** (lam * tm.q["mem_bytes"]) / 2**20
    fits = np.ones(len(p), dtype=bool)
    if latency_budget_ms is not None:
        fits &= lat_rc <= latency_budget_ms
    if memory_budget_mb is not None:
        fits &= mem_rc <= memory_budget_mb
    acc = p["bal_acc_pred"].to_numpy()
    pareto = pareto_mask(acc, p[["lat1_s_pred", "mem_bytes_pred"]].to_numpy())
    candidates = [
        {
            "model": r.model,
            # clipping to the metric's range [0, 1] cannot lower the interval's coverage
            "balanced_accuracy": _band(r.bal_acc_pred, max(r.bal_acc_lo, 0.0), min(r.bal_acc_hi, 1.0)),
            "latency_batch1_ms": _band(r.lat1_s_pred, r.lat1_s_lo, r.lat1_s_hi, 1e3),
            "latency_batch256_per_row_ms": _band(
                r.lat256_row_s_pred, r.lat256_row_s_lo, r.lat256_row_s_hi, 1e3
            ),
            "memory_mb": _band(r.mem_bytes_pred, r.mem_bytes_lo, r.mem_bytes_hi, 1 / 2**20),
            "train_s": _band(r.train_s_pred, r.train_s_lo, r.train_s_hi),
            "latency_with_margin_ms": float(lat_rc[i]),
            "memory_with_margin_mb": float(mem_rc[i]),
            "fits_budget": bool(fits[i]),
            "pareto": bool(pareto[i]),
        }
        for i, r in enumerate(p.itertuples())
    ]
    pick = str(p["model"].iloc[int(np.argmax(np.where(fits, acc, -np.inf)))]) if fits.any() else None
    return {
        "device": cache["hw_key"],
        "measurements": {
            "rows": len(df),
            "datasets": int(df["dataset_id"].nunique()),
            "status_counts": counts,
        },
        "interval_coverage": 1 - tm.alpha,
        "risk": risk,
        "margin_lambda": lam,
        "pick": pick,
        "abstained": pick is None,
        "candidates": sorted(candidates, key=lambda c: -c["balanced_accuracy"]["pred"]),
        "notes": [
            "Estimated from meta-features; no model was trained on this dataset.",
            "Budget check uses prediction + margin; the margin is calibrated so that about `risk` of picks "
            "exceeded a budget on held-out measured datasets (empirical, not guaranteed).",
            "Absolute accuracy is about as good as per-model medians; the ranking between models is better "
            "(docs/problem-statement.md §10).",
            "Memory includes the loaded dataset.",
        ],
    }
