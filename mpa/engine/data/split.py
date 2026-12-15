"""Deterministic, seeded dataset splitting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, Field, model_validator
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

from mpa.engine.types import ConfigError


class SplitConfig(BaseModel):
    test_size: float = Field(0.2, gt=0, lt=1)
    val_size: float = Field(0.0, ge=0, lt=1, description="Fraction of the whole dataset used for validation.")
    stratify: bool = True
    shuffle: bool = True

    @model_validator(mode="after")
    def _check(self) -> SplitConfig:
        if self.test_size + self.val_size >= 0.95:
            raise ValueError("test_size + val_size must leave at least 5% of rows for training")
        return self


@dataclass(frozen=True)
class SplitIndices:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray

    def sizes(self) -> dict[str, int]:
        return {"train": len(self.train), "val": len(self.val), "test": len(self.test)}


def make_split(n_rows: int, cfg: SplitConfig, seed: int, y: np.ndarray | None = None) -> SplitIndices:
    """Split row indices into train/val/test. Identical inputs and seed give identical output."""
    if n_rows < 3:
        raise ConfigError(f"Need at least 3 rows to split, got {n_rows}.")
    idx = np.arange(n_rows)
    strat = y if (cfg.stratify and y is not None and cfg.shuffle) else None
    if strat is not None:
        _, counts = np.unique(strat, return_counts=True)
        if int(np.min(counts)) < 2:
            strat = None  # stratification impossible; fall back explicitly (recorded by caller via sizes)
    try:
        rest, test = train_test_split(
            idx, test_size=cfg.test_size, random_state=seed, shuffle=cfg.shuffle, stratify=strat
        )
        val = np.array([], dtype=int)
        if cfg.val_size > 0:
            rel = cfg.val_size / (1 - cfg.test_size)
            strat_rest = strat[rest] if strat is not None else None
            rest, val = train_test_split(
                rest, test_size=rel, random_state=seed, shuffle=cfg.shuffle, stratify=strat_rest
            )
    except ValueError as exc:
        raise ConfigError(f"Cannot split dataset: {exc}") from exc
    if len(rest) == 0 or len(test) == 0:
        raise ConfigError(
            "Split produced an empty train or test set; use more rows or a different test_size."
        )
    return SplitIndices(train=np.sort(rest), val=np.sort(val), test=np.sort(test))


def make_folds(
    n_rows: int, k: int, seed: int, y: np.ndarray | None = None
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Seeded (train, held-out) index pairs; stratified when ``y`` has at least ``k`` rows per class."""
    if n_rows < 2 * k:
        raise ConfigError(f"{k}-fold cross-validation needs at least {2 * k} training rows, got {n_rows}.")
    stratify = y is not None and int(np.min(np.unique(y, return_counts=True)[1])) >= k
    cls = StratifiedKFold if stratify else KFold
    cv = cls(n_splits=k, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(n_rows), y if stratify else None))
