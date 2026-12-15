"""/api/v1/models — model registry (catalogue models and uploaded artifacts)."""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from mpa.api.db import Experiment, Model, ModelVersion
from mpa.api.deps import get_session, get_settings_dep
from mpa.api.errors import ApiError, conflict, not_found
from mpa.api.schemas import ModelCreate, ModelOut, Page
from mpa.api.storage import discard, promote, receive_upload
from mpa.engine.adapters.base import ModelSpec
from mpa.engine.adapters.registry import get_adapter, list_frameworks
from mpa.engine.types import Task
from mpa.settings import Settings

router = APIRouter(prefix="/models", tags=["models"])

MODEL_EXTENSIONS = {".skops", ".zip", ".pkl", ".pickle", ".joblib"}  # .zip: PyTorch archives saved by mpa
PICKLE_EXTENSIONS = {".pkl", ".pickle", ".joblib"}


def _out(m: Model) -> ModelOut:
    out = ModelOut.model_validate(m)
    if m.source == "catalogue":
        try:
            adapter = get_adapter(m.framework)
            out.capabilities = adapter.capabilities(
                ModelSpec(m.framework, m.estimator, Task(m.task), m.params)
            ).to_dict()
        except Exception as exc:
            out.capabilities = {"error": str(exc)}
    else:
        out.capabilities = {
            "trainable": False,
            "iterative": False,
            "fine_tunable": False,
            "inference": True,
            "tasks": [m.task],
            "devices": ["cpu"],
            "note": "Uploaded artifact: evaluate/benchmark only.",
        }
    return out


@router.get("/frameworks", summary="Every known framework with its honest support status")
def frameworks() -> list[dict[str, Any]]:
    return list_frameworks()


@router.get("/catalogue", summary="Built-in trainable models")
def catalogue(framework: str = "sklearn", task: Task | None = None) -> list[dict[str, Any]]:
    adapter = get_adapter(framework)
    return [
        {
            "framework": framework,
            "key": e.key,
            "display_name": e.display_name,
            "task": e.task.value,
            "description": e.description,
            "default_params": e.default_params,
            "capabilities": e.capabilities.to_dict(),
        }
        for e in adapter.catalogue()
        if task is None or e.task == task
    ]


@router.get("", response_model=Page[ModelOut])
def list_models(
    session: Annotated[Session, Depends(get_session)],
    task: Task | None = None,
    q: str | None = Query(None, max_length=200),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
) -> Page[ModelOut]:
    stmt = select(Model)
    if task:
        stmt = stmt.where(Model.task == task.value)
    if q:
        stmt = stmt.where(Model.name.ilike(f"%{q}%"))
    total = session.scalar(select(func.count()).select_from(stmt.subquery())) or 0
    items = session.scalars(stmt.order_by(Model.created_at.desc()).limit(limit).offset(offset)).all()
    return Page(items=[_out(m) for m in items], total=total, limit=limit, offset=offset)


@router.post(
    "", response_model=ModelOut, status_code=201, summary="Register a catalogue model with parameters"
)
def create_model(body: ModelCreate, session: Annotated[Session, Depends(get_session)]) -> ModelOut:
    adapter = get_adapter(body.framework)
    spec = ModelSpec(body.framework, body.estimator, body.task, body.params)
    adapter.validate_spec(spec)  # estimator, task and parameter values, without training
    m = Model(
        name=body.name,
        description=body.description,
        framework=body.framework,
        estimator=body.estimator,
        task=body.task.value,
        params=body.params,
        source="catalogue",
    )
    session.add(m)
    try:
        session.commit()
    except IntegrityError as exc:
        session.rollback()
        raise conflict(f"A model named '{body.name}' already exists.") from exc
    session.refresh(m)
    return _out(m)


@router.post(
    "/upload",
    response_model=ModelOut,
    status_code=201,
    summary="Upload a pretrained model artifact (.skops; .pkl/.joblib only if explicitly trusted)",
)
async def upload_model(
    session: Annotated[Session, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
    file: Annotated[UploadFile, File()],
    name: Annotated[str, Form(min_length=1, max_length=200)],
    task: Annotated[Task, Form()],
    framework: Annotated[str, Form()] = "sklearn",
    description: Annotated[str | None, Form(max_length=5000)] = None,
    trusted: Annotated[bool, Form()] = False,
) -> ModelOut:
    adapter = get_adapter(framework)
    if session.scalar(select(Model.id).where(Model.name == name)):
        raise conflict(f"A model named '{name}' already exists.")
    stored = await receive_upload(
        file, MODEL_EXTENSIONS, settings.max_upload_bytes, settings.home / "quarantine"
    )
    try:
        if stored.extension in PICKLE_EXTENSIONS:
            if not settings.pickle_loading_permitted:
                raise ApiError(
                    422, "untrusted_model", "Pickle/joblib uploads are disabled on this server. Use .skops."
                )
            if not trusted:
                raise ApiError(
                    422,
                    "untrusted_model",
                    "Pickle/joblib files can execute arbitrary code when loaded. Re-upload with "
                    "trusted=true only if you created this file yourself or fully trust its source.",
                )
        # Inspect without loading/executing anything.
        inspection = adapter.inspect_artifact(stored.path)
        if inspection.get("requires_trust") and not trusted:
            raise ApiError(
                422,
                "untrusted_model",
                "The artifact references types outside the safe allow-list.",
                {"untrusted_types": inspection.get("untrusted_types", [])},
            )
        m = Model(
            name=name,
            description=description,
            framework=framework,
            estimator="uploaded",
            task=task.value,
            params={},
            source="upload",
        )
        session.add(m)
        session.flush()
        dest = promote(stored, settings.artifacts_dir / "models" / m.id / f"v1{stored.extension}")
        session.add(
            ModelVersion(
                model_id=m.id,
                version=1,
                source="upload",
                format=inspection.get("format", "unknown"),
                artifact_path=str(dest),
                sha256=stored.sha256,
                size_bytes=stored.size_bytes,
                trusted=trusted,
                inspection={**inspection, "original_filename": stored.original_filename},
            )
        )
        session.commit()
    except BaseException:
        session.rollback()
        discard(stored)
        raise
    session.refresh(m)
    return _out(m)


@router.get("/versions/{version_id}/download", summary="Download a trained or uploaded model file")
def download_version(version_id: str, session: Annotated[Session, Depends(get_session)]) -> FileResponse:
    v = session.get(ModelVersion, version_id)
    if v is None or not Path(v.artifact_path).is_file():
        raise not_found("Model version", version_id)
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", v.model.name)
    return FileResponse(
        v.artifact_path,
        media_type="application/octet-stream",
        filename=f"{stem}-v{v.version}{Path(v.artifact_path).suffix}",
    )


@router.get("/{model_id}", response_model=ModelOut)
def get_model(model_id: str, session: Annotated[Session, Depends(get_session)]) -> ModelOut:
    m = session.get(Model, model_id)
    if m is None:
        raise not_found("Model", model_id)
    return _out(m)


@router.delete("/{model_id}", status_code=204)
def delete_model(
    model_id: str,
    session: Annotated[Session, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> None:
    m = session.get(Model, model_id)
    if m is None:
        raise not_found("Model", model_id)
    if session.scalar(select(Experiment.id).where(Experiment.model_id == model_id).limit(1)):
        raise conflict("Model is used by experiments; delete those experiments first.")
    session.delete(m)
    session.commit()
    shutil.rmtree(settings.artifacts_dir / "models" / model_id, ignore_errors=True)
