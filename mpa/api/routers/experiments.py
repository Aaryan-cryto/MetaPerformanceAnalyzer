"""/api/v1/experiments — create (validated), list, inspect, reproduce, delete.

Training, evaluation and benchmarking are experiment *kinds* (train | evaluate | benchmark); there
are no separate /training, /evaluation or /benchmark endpoints that would duplicate this one.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from mpa.api.db import DatasetVersion, Experiment, Job, Model, ModelVersion
from mpa.api.deps import get_session
from mpa.api.errors import ApiError, conflict, not_found
from mpa.api.schemas import ExperimentCreate, ExperimentOut, Page
from mpa.engine.adapters.base import ModelSpec
from mpa.engine.adapters.registry import get_adapter
from mpa.engine.evaluation.metrics import REGISTRY
from mpa.engine.jobs.spec import DevicePref, JobKind
from mpa.engine.types import Task

router = APIRouter(prefix="/experiments", tags=["experiments"])


def _out(e: Experiment) -> ExperimentOut:
    o = ExperimentOut.model_validate(e)
    o.model_name = e.model.name if e.model else None
    o.dataset_name = e.dataset_version.dataset.name if e.dataset_version else None
    return o


def validate_experiment(
    session: Session, body: ExperimentCreate
) -> tuple[Model, ModelVersion | None, DatasetVersion]:
    model = session.get(Model, body.model_id)
    if model is None:
        raise not_found("Model", body.model_id)
    dv = session.get(DatasetVersion, body.dataset_version_id)
    if dv is None:
        raise not_found("Dataset version", body.dataset_version_id)
    task = Task(model.task)
    columns = [c["name"] for c in dv.profile.get("columns", [])]

    if task != Task.CLUSTERING:
        target = body.target_column or dv.target_column
        if not target:
            raise ApiError(422, "invalid_config", f"{task.value} needs a target column.")
        if target not in columns:
            raise ApiError(422, "invalid_config", f"Target column '{target}' is not in the dataset.")
        body.target_column = target
    elif body.target_column and body.target_column not in columns:
        raise ApiError(422, "invalid_config", f"Column '{body.target_column}' is not in the dataset.")
    if body.feature_columns:
        bad = [c for c in body.feature_columns if c not in columns]
        if bad:
            raise ApiError(422, "invalid_config", f"Unknown feature columns: {bad[:10]}")
        if body.target_column in body.feature_columns:
            raise ApiError(422, "invalid_config", "The target column cannot also be a feature.")

    if body.metrics:
        bad = [m for m in body.metrics if m not in REGISTRY or task not in REGISTRY[m].tasks]
        if bad:
            raise ApiError(422, "invalid_config", f"Metrics not applicable to {task.value}: {bad}")

    mv: ModelVersion | None = None
    adapter = get_adapter(model.framework)
    if body.kind == JobKind.TRAIN:
        if model.source != "catalogue":
            raise ApiError(
                422, "invalid_config", "Uploaded models cannot be trained; use kind=evaluate or benchmark."
            )
        caps = adapter.capabilities(ModelSpec(model.framework, model.estimator, task, model.params))
        if body.training.epochs is not None and not caps.iterative:
            raise ApiError(
                422,
                "invalid_config",
                f"{model.estimator} does not support epoch training; leave training.epochs empty.",
            )
        if body.training.early_stopping.enabled and body.split.val_size <= 0:
            raise ApiError(422, "invalid_config", "Early stopping needs split.val_size > 0.")
        if body.device not in (DevicePref.AUTO, DevicePref.CPU) and body.device.value not in [
            d.value for d in caps.devices
        ]:
            raise ApiError(422, "invalid_config", f"{model.estimator} cannot run on '{body.device.value}'.")
        # Generic training knobs must map onto real model parameters.
        adapter.hyperparams_from_training(
            ModelSpec(model.framework, model.estimator, task, model.params),
            body.training.learning_rate,
            body.training.optimizer,
            body.training.loss,
        )
    else:
        if body.model_version_id:
            mv = session.get(ModelVersion, body.model_version_id)
            if mv is None or mv.model_id != model.id:
                raise not_found("Model version", body.model_version_id)
        else:
            mv = model.versions[-1] if model.versions else None
        if mv is None:
            raise ApiError(
                422, "invalid_config", "This model has no trained or uploaded version to evaluate yet."
            )
        if body.kind == JobKind.BENCHMARK and not body.benchmark.enabled:
            body.benchmark.enabled = True
    return model, mv, dv


def create_experiment_and_job(
    session: Session, body: ExperimentCreate, reproduced_from: str | None = None
) -> Experiment:
    model, mv, dv = validate_experiment(session, body)
    exp = Experiment(
        name=body.name,
        kind=body.kind.value,
        task=model.task,
        model_id=model.id,
        model_version_id=mv.id if mv else None,
        dataset_version_id=dv.id,
        target_column=body.target_column,
        feature_columns=body.feature_columns,
        seed=body.seed,
        reproduced_from=reproduced_from,
        config={
            "split": body.split.model_dump(),
            "training": body.training.model_dump(),
            "benchmark": body.benchmark.model_dump(),
            "metrics": body.metrics,
            "device": body.device.value,
        },
    )
    session.add(exp)
    session.flush()
    session.add(Job(experiment_id=exp.id, status="queued"))
    session.commit()
    session.refresh(exp)
    return exp


@router.post(
    "", response_model=ExperimentOut, status_code=201, summary="Create an experiment and queue its job"
)
def create(body: ExperimentCreate, session: Annotated[Session, Depends(get_session)]) -> ExperimentOut:
    return _out(create_experiment_and_job(session, body))


@router.get("", response_model=Page[ExperimentOut])
def list_experiments(
    session: Annotated[Session, Depends(get_session)],
    model_id: str | None = None,
    dataset_version_id: str | None = None,
    kind: JobKind | None = None,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
) -> Page[ExperimentOut]:
    stmt = select(Experiment)
    if model_id:
        stmt = stmt.where(Experiment.model_id == model_id)
    if dataset_version_id:
        stmt = stmt.where(Experiment.dataset_version_id == dataset_version_id)
    if kind:
        stmt = stmt.where(Experiment.kind == kind.value)
    total = session.scalar(select(func.count()).select_from(stmt.subquery())) or 0
    items = session.scalars(stmt.order_by(Experiment.created_at.desc()).limit(limit).offset(offset)).all()
    return Page(items=[_out(e) for e in items], total=total, limit=limit, offset=offset)


@router.get("/{experiment_id}", response_model=ExperimentOut)
def get(experiment_id: str, session: Annotated[Session, Depends(get_session)]) -> ExperimentOut:
    e = session.get(Experiment, experiment_id)
    if e is None:
        raise not_found("Experiment", experiment_id)
    return _out(e)


@router.post(
    "/{experiment_id}/reproduce",
    response_model=ExperimentOut,
    status_code=201,
    summary="Re-run an experiment with exactly the recorded configuration",
)
def reproduce(experiment_id: str, session: Annotated[Session, Depends(get_session)]) -> ExperimentOut:
    e = session.get(Experiment, experiment_id)
    if e is None:
        raise not_found("Experiment", experiment_id)
    body = ExperimentCreate(
        name=f"{e.name} (reproduction)",
        kind=JobKind(e.kind),
        model_id=e.model_id,
        model_version_id=e.model_version_id,
        dataset_version_id=e.dataset_version_id,
        target_column=e.target_column,
        feature_columns=e.feature_columns,
        seed=e.seed,
        split=e.config.get("split", {}),
        training=e.config.get("training", {}),
        benchmark=e.config.get("benchmark", {}),
        metrics=e.config.get("metrics"),
        device=e.config.get("device", "auto"),
    )
    return _out(create_experiment_and_job(session, body, reproduced_from=e.id))


@router.delete("/{experiment_id}", status_code=204)
def delete(experiment_id: str, session: Annotated[Session, Depends(get_session)]) -> None:
    e = session.get(Experiment, experiment_id)
    if e is None:
        raise not_found("Experiment", experiment_id)
    if any(j.status in ("queued", "running") for j in e.jobs):
        raise conflict("Experiment has an active job; cancel it first.")
    for j in list(e.jobs):
        session.delete(j)
    session.delete(e)
    session.commit()
