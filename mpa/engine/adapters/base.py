"""The model adapter contract every framework integration implements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mpa.engine.types import Task


class DeviceKind(StrEnum):
    CPU = "cpu"
    MPS = "mps"
    CUDA = "cuda"


@dataclass(frozen=True)
class Capabilities:
    """What a specific model (framework + estimator) can do. The platform never assumes more."""

    trainable: bool
    iterative: bool  # supports epoch-wise training with per-epoch validation/checkpoints
    fine_tunable: bool
    inference: bool
    proba: bool
    tasks: tuple[Task, ...]
    devices: tuple[DeviceKind, ...]
    save_formats: tuple[str, ...]
    load_formats: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["tasks"] = [t.value for t in self.tasks]
        d["devices"] = [x.value for x in self.devices]
        return d


@dataclass
class CatalogueEntry:
    key: str
    display_name: str
    task: Task
    description: str
    default_params: dict[str, Any]
    capabilities: Capabilities


@dataclass
class ModelSpec:
    framework: str
    estimator: str  # catalogue key, or "uploaded"
    task: Task
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelHandle:
    obj: Any
    spec: ModelSpec
    device: DeviceKind = DeviceKind.CPU
    fitted: bool = False
    info: dict[str, Any] = field(default_factory=dict)


Emit = Callable[[str, dict[str, Any]], None]


@dataclass
class FitContext:
    """Everything an adapter needs to train, independent of framework."""

    X_val: pd.DataFrame | None
    y_val: np.ndarray | None
    seed: int
    emit: Emit
    should_stop: Callable[[], bool]
    epochs: int | None = None
    batch_size: int | None = None
    early_stopping: bool = False
    patience: int = 5
    min_delta: float = 0.0
    checkpoint_dir: Path | None = None
    checkpoint_every: int = 0
    resume_from: Path | None = None
    threads: int | None = None


@dataclass
class FitReport:
    epochs_run: int
    best_epoch: int | None
    stopped_early: bool
    history: list[dict[str, Any]]
    checkpoints: list[str]
    notes: list[str] = field(default_factory=list)


class ModelAdapter(ABC):
    framework: str
    display_name: str
    artifact_suffix: str = ".skops"
    artifact_format: str = "skops"

    @classmethod
    @abstractmethod
    def availability(cls) -> tuple[bool, str | None]:
        """(available, reason-if-not). Must not raise if the framework is missing."""

    @abstractmethod
    def catalogue(self) -> list[CatalogueEntry]: ...

    @abstractmethod
    def capabilities(self, spec: ModelSpec) -> Capabilities: ...

    @abstractmethod
    def create(self, spec: ModelSpec, X_example: pd.DataFrame, seed: int | None = None) -> ModelHandle: ...

    @abstractmethod
    def fit(
        self, handle: ModelHandle, X: pd.DataFrame, y: np.ndarray | None, ctx: FitContext
    ) -> FitReport: ...

    @abstractmethod
    def predict(self, handle: ModelHandle, X: pd.DataFrame) -> np.ndarray: ...

    @abstractmethod
    def predict_proba(self, handle: ModelHandle, X: pd.DataFrame) -> np.ndarray | None: ...

    @abstractmethod
    def classes(self, handle: ModelHandle) -> list[Any] | None: ...

    @abstractmethod
    def save(self, handle: ModelHandle, path: Path) -> Path: ...

    @abstractmethod
    def load(self, path: Path, spec: ModelSpec, trust: bool = False) -> ModelHandle: ...

    @abstractmethod
    def inspect_artifact(self, path: Path) -> dict[str, Any]:
        """Describe an artifact *without executing it*: format, untrusted types, whether trust is required."""

    def validate_spec(self, spec: ModelSpec) -> None:  # noqa: B027 - optional hook
        """Raise ConfigError/UnsupportedError if ``spec`` is invalid, without training. Default: no checks."""

    def hyperparams_from_training(
        self, spec: ModelSpec, learning_rate: float | None, optimizer: str | None, loss: str | None
    ) -> dict[str, Any]:
        """Map generic training knobs to model parameters. Default: the adapter exposes none."""
        if any(v is not None for v in (learning_rate, optimizer, loss)):
            from mpa.engine.types import ConfigError

            raise ConfigError(f"{self.display_name} adapter does not accept learning_rate/optimizer/loss.")
        return {}

    @abstractmethod
    def describe(self, handle: ModelHandle) -> dict[str, Any]:
        """Metadata: class, params, learned-parameter counts (with basis), etc."""

    def release(self, handle: ModelHandle) -> None:  # noqa: B027 - optional hook
        """Free framework resources (GPU memory, sessions). Default: nothing to do."""
