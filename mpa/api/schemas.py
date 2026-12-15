"""Request/response schemas for /api/v1 (these drive the OpenAPI document and the TS client)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field

from mpa.engine.benchmark.runner import BenchmarkConfig
from mpa.engine.data.split import SplitConfig
from mpa.engine.jobs.spec import DevicePref, JobKind
from mpa.engine.training.trainer import TrainingConfig
from mpa.engine.types import Task


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)


T = TypeVar("T")


class Page(BaseModel, Generic[T]):
    items: list[T]
    total: int
    limit: int
    offset: int


# ------------------------------------------------------------------ models
class ModelCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    description: str | None = Field(None, max_length=5000)
    framework: str = "sklearn"
    estimator: str = Field(min_length=1, max_length=200)
    task: Task
    params: dict[str, Any] = Field(default_factory=dict)


class ModelVersionOut(ORM):
    id: str
    version: int
    source: str
    format: str
    sha256: str
    size_bytes: int
    trusted: bool
    job_id: str | None
    inspection: dict[str, Any]
    created_at: datetime


class ModelOut(ORM):
    id: str
    name: str
    description: str | None
    framework: str
    estimator: str
    task: str
    params: dict[str, Any]
    source: str
    created_at: datetime
    versions: list[ModelVersionOut] = []
    capabilities: dict[str, Any] | None = None


# ------------------------------------------------------------------ datasets
class DatasetVersionOut(ORM):
    id: str
    version: int
    original_filename: str
    format: str
    size_bytes: int
    sha256: str
    fingerprint: str
    n_rows: int
    n_columns: int
    target_column: str | None
    created_at: datetime


class DatasetVersionDetail(DatasetVersionOut):
    profile: dict[str, Any]
    meta_features: dict[str, Any]
    difficulty: dict[str, Any] | None = None


class DatasetOut(ORM):
    id: str
    name: str
    description: str | None
    created_at: datetime
    versions: list[DatasetVersionOut] = []


# ------------------------------------------------------------------ experiments / jobs / results
class ExperimentCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    kind: JobKind = JobKind.TRAIN
    model_id: str
    model_version_id: str | None = Field(
        None, description="Required for evaluate/benchmark; default = latest version."
    )
    dataset_version_id: str
    target_column: str | None = None
    feature_columns: list[str] | None = None
    split: SplitConfig = Field(default_factory=SplitConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    cv_folds: int = Field(
        0, ge=0, le=20, description="Also cross-validate on the training rows (train only; 0 = off)."
    )
    benchmark: BenchmarkConfig = Field(default_factory=lambda: BenchmarkConfig(enabled=False))
    metrics: list[str] | None = None
    device: DevicePref = DevicePref.AUTO
    seed: int = Field(42, ge=0, le=2**32 - 1)


class JobOut(ORM):
    id: str
    experiment_id: str
    status: str
    stage: str | None
    progress: float
    message: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    exit_code: int | None
    error_code: str | None
    error_message: str | None
    cancel_requested: bool


class ExperimentOut(ORM):
    id: str
    name: str
    kind: str
    task: str
    model_id: str
    model_version_id: str | None
    dataset_version_id: str
    target_column: str | None
    feature_columns: list[str] | None
    config: dict[str, Any]
    seed: int
    reproduced_from: str | None
    created_at: datetime
    jobs: list[JobOut] = []
    model_name: str | None = None
    dataset_name: str | None = None


class JobEventOut(ORM):
    seq: int
    ts: datetime
    type: str
    payload: dict[str, Any]


class ResultOut(ORM):
    id: str
    job_id: str
    experiment_id: str
    evaluated_on: str | None
    metrics: dict[str, Any]
    train_metrics: dict[str, Any]
    training: dict[str, Any] | None
    benchmark: dict[str, Any] | None
    timing: dict[str, Any]
    resources: dict[str, Any]
    environment: dict[str, Any]
    model_info: dict[str, Any]
    data_info: dict[str, Any]
    notes: list[Any]
    hardware_key: str | None
    created_at: datetime
