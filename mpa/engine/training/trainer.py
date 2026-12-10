"""Framework-independent training orchestration: config, seeding, early stopping, timing."""

from __future__ import annotations

import os
import random
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from mpa.engine.adapters.base import Emit, FitContext, FitReport, ModelAdapter, ModelHandle


class EarlyStoppingConfig(BaseModel):
    enabled: bool = False
    patience: int = Field(5, ge=1, le=1000)
    min_delta: float = Field(0.0, ge=0)


class TrainingConfig(BaseModel):
    epochs: int | None = Field(
        None,
        ge=1,
        le=100_000,
        description="Epoch training (iterative models only). None = the model's native fit.",
    )
    batch_size: int | None = Field(None, ge=1, le=10_000_000)
    learning_rate: float | None = Field(None, gt=0, le=10)
    optimizer: str | None = Field(None, description="Framework optimiser name, e.g. 'adam' or 'sgd' for MLP.")
    loss: str | None = Field(None, description="Framework loss name, e.g. 'log_loss' or 'hinge' for SGD.")
    early_stopping: EarlyStoppingConfig = Field(default_factory=EarlyStoppingConfig)
    checkpoint_every: int = Field(
        0, ge=0, description="Save a checkpoint every N epochs (0 = only best/final)."
    )
    threads: int | None = Field(None, ge=1, le=512)


class EarlyStopping:
    """Tracks a monitored loss (lower is better) and decides when to stop."""

    def __init__(self, patience: int, min_delta: float) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best: float = float("inf")
        self.best_epoch: int | None = None
        self.bad_epochs = 0

    def update(self, epoch: int, value: float) -> bool:
        """Record ``value``; return True if this is a new best."""
        if value < self.best - self.min_delta:
            self.best, self.best_epoch, self.bad_epochs = value, epoch, 0
            return True
        self.bad_epochs += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.bad_epochs >= self.patience


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def run_training(
    adapter: ModelAdapter,
    handle: ModelHandle,
    X_train: pd.DataFrame,
    y_train: np.ndarray | None,
    X_val: pd.DataFrame | None,
    y_val: np.ndarray | None,
    cfg: TrainingConfig,
    seed: int,
    emit: Emit,
    should_stop: Callable[[], bool] = lambda: False,
    checkpoint_dir: Path | None = None,
    resume_from: Path | None = None,
) -> tuple[FitReport, dict[str, Any]]:
    """Run the adapter's real training procedure and time it. Returns (report, timing)."""
    seed_everything(seed)
    ctx = FitContext(
        X_val=X_val,
        y_val=y_val,
        seed=seed,
        emit=emit,
        should_stop=should_stop,
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        early_stopping=cfg.early_stopping.enabled,
        patience=cfg.early_stopping.patience,
        min_delta=cfg.early_stopping.min_delta,
        checkpoint_dir=checkpoint_dir,
        checkpoint_every=cfg.checkpoint_every,
        resume_from=resume_from,
        threads=cfg.threads,
    )
    t_wall, t_cpu = time.perf_counter(), time.process_time()
    report = adapter.fit(handle, X_train, y_train, ctx)
    timing = {
        "train_wall_s": time.perf_counter() - t_wall,
        "train_cpu_s": time.process_time() - t_cpu,
        "n_train_rows": len(X_train),
    }
    return report, timing
