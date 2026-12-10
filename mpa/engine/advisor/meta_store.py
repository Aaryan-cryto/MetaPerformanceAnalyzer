"""CSV meta-dataset used by the legacy demo pipeline.

Originally ``src/utils/helpers.py::update_meta_dataset``. Fix B3: it appended a row on every run,
so re-running the pipeline duplicated records. Writes are now idempotent upserts keyed on
(dataset_name, model_name, config_hash). The web platform stores this information in its database
instead; this file-based store remains for the CLI demo.
"""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

KEY = ["dataset_name", "model_name", "config_hash"]


def update_meta_dataset(
    dataset_name: str,
    meta_features: dict[str, Any],
    model_name: str,
    performance_metrics: dict[str, Any],
    output_file: str | Path,
    config_hash: str = "default",
) -> int:
    """Insert or replace the record for (dataset, model, config). Returns the row count afterwards."""
    path = Path(output_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "dataset_name": dataset_name,
        "model_name": model_name,
        "config_hash": config_hash,
        **meta_features,
        **performance_metrics,
    }
    new = pd.DataFrame([row])
    if path.exists():
        existing = pd.read_csv(path)
        if "config_hash" not in existing.columns:  # file written by the original version
            existing["config_hash"] = "default"
        mask = (
            (existing["dataset_name"] == dataset_name)
            & (existing["model_name"] == model_name)
            & (existing["config_hash"].astype(str) == config_hash)
        )
        merged = pd.concat([existing[~mask], new], ignore_index=True)
    else:
        merged = new
    # Atomic replace so a crash never leaves a half-written file.
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    merged.to_csv(tmp, index=False)
    Path(tmp).replace(path)
    logger.info("Meta-dataset %s now has %d rows", path, len(merged))
    return len(merged)
