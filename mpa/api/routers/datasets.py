"""/api/v1/datasets — upload, version, profile and preview datasets."""

from __future__ import annotations

import shutil
from typing import Annotated, Any

import numpy as np
from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from mpa.api.db import Dataset, DatasetVersion, Experiment, new_id
from mpa.api.deps import get_session, get_settings_dep
from mpa.api.errors import conflict, not_found
from mpa.api.schemas import DatasetOut, DatasetVersionDetail, Page
from mpa.api.storage import StoredUpload, discard, promote, receive_upload
from mpa.engine.advisor.difficulty import DifficultyScorer
from mpa.engine.advisor.meta_features import MetaFeatureExtractor
from mpa.engine.data.loaders import detect_format, frame_fingerprint, load_table, supported_extensions
from mpa.engine.data.profile import profile_dataframe
from mpa.engine.data.split import SplitConfig, make_split
from mpa.engine.jobs.events import to_jsonable
from mpa.engine.types import DatasetError
from mpa.settings import Settings

router = APIRouter(prefix="/datasets", tags=["datasets"])


def _analyse(stored: StoredUpload, target: str | None) -> dict[str, Any]:
    fmt = detect_format(stored.path)
    df = load_table(stored.path, fmt)
    if target is not None and target not in df.columns:
        raise DatasetError(f"Target column '{target}' not found. Columns: {list(df.columns)[:30]}")
    return {
        "format": fmt,
        "fingerprint": frame_fingerprint(df),
        "n_rows": len(df),
        "n_columns": df.shape[1],
        "profile": to_jsonable(profile_dataframe(df, target)),
        "meta_features": to_jsonable(MetaFeatureExtractor(target).extract_features(df)) if target else {},
    }


def _detail(v: DatasetVersion) -> DatasetVersionDetail:
    d = DatasetVersionDetail.model_validate(v)
    if v.meta_features:
        d.difficulty = DifficultyScorer().explain(v.meta_features)
    return d


async def _store_version(
    session: Session, settings: Settings, ds: Dataset, file: UploadFile, target: str | None
) -> DatasetVersion:
    """Nothing may be written to the session before the last ``await``: an open SQLite write transaction
    would block every other writer (and, through them, the event loop) for the whole upload."""
    stored = await receive_upload(
        file, set(supported_extensions()), settings.max_upload_bytes, settings.home / "quarantine"
    )
    try:
        info = await run_in_threadpool(_analyse, stored, target)
        version = (
            session.scalar(select(func.max(DatasetVersion.version)).where(DatasetVersion.dataset_id == ds.id))
            or 0
        ) + 1
        dest = promote(stored, settings.data_dir / ds.id / f"v{version}{stored.extension}")
        dv = DatasetVersion(
            dataset_id=ds.id,
            version=version,
            original_filename=stored.original_filename,
            path=str(dest),
            size_bytes=stored.size_bytes,
            sha256=stored.sha256,
            target_column=target,
            **info,
        )
        session.add_all([ds, dv])
        session.commit()
    except IntegrityError as exc:
        session.rollback()
        dest.unlink(missing_ok=True)
        raise conflict(f"A dataset named '{ds.name}' already exists; upload a new version instead.") from exc
    except BaseException:
        session.rollback()
        discard(stored)
        raise
    session.refresh(dv)
    return dv


@router.get("", response_model=Page[DatasetOut])
def list_datasets(
    session: Annotated[Session, Depends(get_session)],
    q: str | None = Query(None, max_length=200),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
) -> Page[DatasetOut]:
    stmt = select(Dataset)
    if q:
        stmt = stmt.where(Dataset.name.ilike(f"%{q}%"))
    total = session.scalar(select(func.count()).select_from(stmt.subquery())) or 0
    items = session.scalars(stmt.order_by(Dataset.created_at.desc()).limit(limit).offset(offset)).all()
    return Page(items=[DatasetOut.model_validate(d) for d in items], total=total, limit=limit, offset=offset)


@router.get("/formats")
def formats() -> dict[str, Any]:
    return {"extensions": supported_extensions()}


@router.post("", response_model=DatasetOut, status_code=201, summary="Upload a new dataset (version 1)")
async def create_dataset(
    session: Annotated[Session, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
    file: Annotated[UploadFile, File()],
    name: Annotated[str, Form(min_length=1, max_length=200)],
    description: Annotated[str | None, Form(max_length=5000)] = None,
    target_column: Annotated[str | None, Form(max_length=255)] = None,
) -> DatasetOut:
    if session.scalar(select(Dataset.id).where(Dataset.name == name)):
        raise conflict(f"A dataset named '{name}' already exists; upload a new version instead.")
    ds = Dataset(id=new_id(), name=name, description=description)
    await _store_version(session, settings, ds, file, target_column or None)
    session.refresh(ds)
    return DatasetOut.model_validate(ds)


@router.post("/{dataset_id}/versions", response_model=DatasetVersionDetail, status_code=201)
async def add_version(
    dataset_id: str,
    session: Annotated[Session, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
    file: Annotated[UploadFile, File()],
    target_column: Annotated[str | None, Form(max_length=255)] = None,
) -> DatasetVersionDetail:
    ds = session.get(Dataset, dataset_id)
    if ds is None:
        raise not_found("Dataset", dataset_id)
    return _detail(await _store_version(session, settings, ds, file, target_column or None))


@router.get("/{dataset_id}", response_model=DatasetOut)
def get_dataset(dataset_id: str, session: Annotated[Session, Depends(get_session)]) -> DatasetOut:
    ds = session.get(Dataset, dataset_id)
    if ds is None:
        raise not_found("Dataset", dataset_id)
    return DatasetOut.model_validate(ds)


def _version(session: Session, version_id: str) -> DatasetVersion:
    v = session.get(DatasetVersion, version_id)
    if v is None:
        raise not_found("Dataset version", version_id)
    return v


@router.get("/versions/{version_id}", response_model=DatasetVersionDetail, summary="Profile + meta-features")
def get_version(version_id: str, session: Annotated[Session, Depends(get_session)]) -> DatasetVersionDetail:
    return _detail(_version(session, version_id))


@router.get("/versions/{version_id}/preview")
def preview(
    version_id: str,
    session: Annotated[Session, Depends(get_session)],
    rows: int = Query(50, ge=1, le=1000),
    offset: int = Query(0, ge=0),
) -> dict[str, Any]:
    v = _version(session, version_id)
    df = load_table(v.path, v.format)
    page = df.iloc[offset : offset + rows]
    return {
        "columns": list(df.columns),
        "rows": to_jsonable(page.astype(object).where(page.notna(), None).to_numpy().tolist()),
        "total_rows": len(df),
        "offset": offset,
    }


@router.post(
    "/versions/{version_id}/split-preview", summary="Row counts (and class balance) a split would produce"
)
def split_preview(
    version_id: str,
    cfg: SplitConfig,
    session: Annotated[Session, Depends(get_session)],
    target_column: str | None = None,
    seed: int = Query(42, ge=0),
) -> dict[str, Any]:
    v = _version(session, version_id)
    df = load_table(v.path, v.format)
    target = target_column or v.target_column
    y = df[target].astype(str).to_numpy() if target and target in df.columns else None
    s = make_split(len(df), cfg, seed, y)
    out: dict[str, Any] = {"sizes": s.sizes(), "seed": seed}
    if y is not None:
        out["class_balance"] = {
            part: {str(k): int(c) for k, c in zip(*np.unique(y[idx], return_counts=True), strict=True)}
            for part, idx in (("train", s.train), ("val", s.val), ("test", s.test))
            if len(idx)
        }
    return out


@router.delete("/{dataset_id}", status_code=204)
def delete_dataset(
    dataset_id: str,
    session: Annotated[Session, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> None:
    ds = session.get(Dataset, dataset_id)
    if ds is None:
        raise not_found("Dataset", dataset_id)
    ids = [v.id for v in ds.versions]
    if ids and session.scalar(select(Experiment.id).where(Experiment.dataset_version_id.in_(ids)).limit(1)):
        raise conflict("Dataset is used by experiments; delete those experiments first.")
    session.delete(ds)
    session.commit()
    shutil.rmtree(settings.data_dir / dataset_id, ignore_errors=True)
