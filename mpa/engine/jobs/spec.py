"""The JobSpec contract between the backend and the engine worker process."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field

from mpa.engine.benchmark.runner import BenchmarkConfig
from mpa.engine.data.split import SplitConfig
from mpa.engine.training.trainer import TrainingConfig
from mpa.engine.types import Task


class JobKind(StrEnum):
    TRAIN = "train"  # train -> evaluate on test split -> optional benchmark
    EVALUATE = "evaluate"  # load existing model -> evaluate -> optional benchmark
    BENCHMARK = "benchmark"  # load existing model -> benchmark only
    PREDICT = "predict"  # load existing model -> one prediction per dataset row, as a CSV file


class DevicePref(StrEnum):
    AUTO = "auto"
    CPU = "cpu"
    MPS = "mps"
    CUDA = "cuda"


class DatasetRef(BaseModel):
    path: Path
    format: str | None = None
    fingerprint: str | None = Field(
        None, description="Expected frame fingerprint; a mismatch aborts the job."
    )
    target: str | None = None
    feature_columns: list[str] | None = None


class ModelRef(BaseModel):
    framework: str
    estimator: str
    params: dict[str, object] = Field(default_factory=dict)
    artifact_path: Path | None = None
    trusted: bool = False


class JobSpec(BaseModel):
    job_id: str
    kind: JobKind
    task: Task
    dataset: DatasetRef
    model: ModelRef
    split: SplitConfig = Field(default_factory=SplitConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    cv_folds: int = Field(
        0, ge=0, le=20, description="Cross-validate on the training rows with this many folds."
    )
    metrics: list[str] | None = None
    benchmark: BenchmarkConfig = Field(default_factory=lambda: BenchmarkConfig(enabled=False))
    seed: int = Field(42, ge=0, le=2**32 - 1)
    device: DevicePref = DevicePref.AUTO
    output_dir: Path
    memory_limit_mb: int | None = Field(None, ge=64)
    resume_from: Path | None = None
