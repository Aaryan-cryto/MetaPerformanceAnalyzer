"""/api/v1/advisor — predictions made before training, and checks of those predictions by real runs."""

from __future__ import annotations

from dataclasses import asdict
from functools import lru_cache
from typing import Annotated, Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from mpa.api.db import DatasetVersion, Experiment, Model, Result
from mpa.api.deps import get_session, get_settings_dep
from mpa.api.errors import ApiError, not_found
from mpa.api.routers.experiments import create_experiment_and_job
from mpa.api.schemas import ExperimentCreate
from mpa.engine.adapters.registry import get_adapter, list_frameworks
from mpa.engine.advisor.advisor import Advisor, Observation
from mpa.engine.advisor.meta_features import SCALE_FREE_FEATURES
from mpa.engine.advisor.tradeoff import (
    MEASURE_BENCHMARK,
    MEASURE_SEED,
    MEASURE_SPLIT,
    TARGETS,
    TradeoffModel,
    calibrate_margin,
    load_runs,
    measured_targets,
    pareto_mask,
    runs_filename,
)
from mpa.engine.env import build_manifest, hardware_key
from mpa.engine.evaluation.metrics import REGISTRY
from mpa.engine.hardware.detect import low_power_mode
from mpa.engine.types import Task
from mpa.settings import Settings

router = APIRouter(prefix="/advisor", tags=["advisor"])

_DEFAULT_METRIC = {Task.CLASSIFICATION: "accuracy", Task.REGRESSION: "r2", Task.CLUSTERING: "silhouette"}


@router.get("/recommend", summary="Meta-learning recommendation from experiment history")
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


def _predict(
    request: Request, session: Session, settings: Settings, dataset_version_id: str
) -> tuple[TradeoffModel, pd.DataFrame, dict[str, int], pd.DataFrame]:
    """(fitted predictor, its measurements, their status counts, one prediction row per candidate model)."""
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
    p = tm.predict(
        pd.DataFrame(
            [{**{f: dv.meta_features.get(f) for f in SCALE_FREE_FEATURES}, "model": m} for m in tm.models]
        )
    )
    # clipping to the metric's range [0, 1] cannot lower the interval's coverage
    p["bal_acc_lo"], p["bal_acc_hi"] = p["bal_acc_lo"].clip(lower=0.0), p["bal_acc_hi"].clip(upper=1.0)
    return tm, df, counts, p


@router.get(
    "/tradeoff",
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
    tm, df, counts, p = _predict(request, session, settings, dataset_version_id)
    lam = calibrate_margin(df, tm.oof, tm.q, risk)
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
            "balanced_accuracy": _band(r.bal_acc_pred, r.bal_acc_lo, r.bal_acc_hi),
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
        "device": request.app.state.hw_key,
        "measurements": {
            "rows": len(df),
            "datasets": int(df["dataset_id"].nunique()),
            "status_counts": counts,
        },
        "low_power_mode": low_power_mode(),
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


class CheckRequest(BaseModel):
    dataset_version_id: str
    models: list[str] = Field(
        min_length=1, max_length=20, description="Candidate names from /advisor/tradeoff"
    )


def _default_model(session: Session, estimator: str) -> Model:
    """The registered model with this estimator's default settings, created if there is none."""
    for m in session.scalars(select(Model).where(Model.estimator == estimator, Model.source == "catalogue")):
        if not m.params:
            return m
    for fw in list_frameworks():
        if fw["installed"] and any(e.key == estimator for e in get_adapter(fw["framework"]).catalogue()):
            name = f"{estimator} (defaults)"
            while session.scalar(select(Model.id).where(Model.name == name)):
                name += "*"
            m = Model(
                name=name,
                framework=fw["framework"],
                estimator=estimator,
                task=Task.CLASSIFICATION.value,
                params={},
                source="catalogue",
            )
            session.add(m)
            session.flush()
            return m
    raise ApiError(422, "unsupported", f"The library that provides {estimator} is not installed here.")


@router.post("/checks", status_code=201, summary="Train models for real to check their predictions")
def create_checks(
    body: CheckRequest,
    request: Request,
    session: Annotated[Session, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> list[dict[str, Any]]:
    """The prediction is stored with the experiment *before* it runs, and is never recomputed. The run uses the
    measuring protocol of the predictor's own data, alone on the machine."""
    *_, p = _predict(request, session, settings, body.dataset_version_id)
    rows = p.set_index("model")
    unknown = [m for m in body.models if m not in rows.index]
    if unknown:
        raise ApiError(422, "invalid_request", f"Not among the predicted models: {unknown[:10]}")
    models = {name: _default_model(session, name) for name in dict.fromkeys(body.models)}
    created = []
    for name, model in models.items():
        predicted = {t: {k: float(rows.loc[name, f"{t}_{k}"]) for k in ("pred", "lo", "hi")} for t in TARGETS}
        e = create_experiment_and_job(
            session,
            ExperimentCreate(
                name=f"Check: {name}",
                model_id=model.id,
                dataset_version_id=body.dataset_version_id,
                split=MEASURE_SPLIT,
                benchmark=MEASURE_BENCHMARK,
                seed=MEASURE_SEED,
            ),
            extra_config={"prediction": predicted, "exclusive": True},
        )
        created.append({"experiment_id": e.id, "job_id": e.jobs[0].id, "model": name})
    return created


@router.get("/checks", summary="Predictions next to what was then measured")
def list_checks(
    session: Annotated[Session, Depends(get_session)], dataset_version_id: str | None = None
) -> dict[str, Any]:
    """Values are in base units: fractions, seconds and bytes."""
    stmt = select(Experiment).where(Experiment.name.like("Check: %")).order_by(Experiment.created_at.desc())
    if dataset_version_id:
        stmt = stmt.where(Experiment.dataset_version_id == dataset_version_id)
    checks = []
    inside: dict[str, list[bool]] = {t: [] for t in TARGETS}
    for e in session.scalars(stmt):
        predicted = e.config.get("prediction")
        if not predicted or not e.jobs:
            continue
        job = e.jobs[-1]
        measured: dict[str, float | None] = dict.fromkeys(TARGETS)
        if job.result:
            r = job.result
            measured = measured_targets(
                {"metrics": r.metrics, "benchmark": r.benchmark, "resources": r.resources, "timing": r.timing}
            )
        for t, v in measured.items():
            if v is not None:
                inside[t].append(predicted[t]["lo"] <= v <= predicted[t]["hi"])
        checks.append(
            {
                "experiment_id": e.id,
                "job_id": job.id,
                "result_id": job.result.id if job.result else None,
                "status": job.status,
                "model": e.model.estimator,
                "dataset": e.dataset_version.dataset.name,
                "predicted": predicted,
                "measured": measured,
            }
        )
    return {
        "checks": checks,
        "inside_interval": {t: {"inside": sum(v), "of": len(v)} for t, v in inside.items()},
    }
