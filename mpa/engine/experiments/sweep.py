"""One-parameter sensitivity sweep. Originally ``src/hyperparameter/sensitivity.py``.

Fix B6: a failed CV evaluation used to be recorded as accuracy 0 and plotted as a real point.
Failures are now recorded with ``status="failed"`` and an error message, and are not plotted.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score

logger = logging.getLogger(__name__)


def run_sensitivity_analysis(
    model: Any,
    param_grid: list[Any],
    X: Any,
    y: Any,
    param_name: str,
    output_dir: str | Path | None = None,
    scoring: str = "accuracy",
    cv_folds: int = 5,
    seed: int = 42,
    n_jobs: int | None = None,
) -> pd.DataFrame:
    """Cross-validate ``model`` for each value of ``param_name``. Returns one row per value."""
    classification = scoring in {"accuracy", "balanced_accuracy", "f1_macro", "f1_weighted", "roc_auc"}
    cv = (StratifiedKFold if classification else KFold)(n_splits=cv_folds, shuffle=True, random_state=seed)
    rows: list[dict[str, Any]] = []
    for val in param_grid:
        est = clone(model).set_params(**{param_name: val})
        try:
            scores = cross_val_score(est, X, y, cv=cv, scoring=scoring, n_jobs=n_jobs, error_score="raise")
            rows.append(
                {
                    param_name: val,
                    f"mean_{scoring}": float(scores.mean()),
                    f"std_{scoring}": float(scores.std()),
                    "status": "ok",
                    "error": None,
                }
            )
        except Exception as exc:
            logger.error("Sweep %s=%r failed: %s", param_name, val, exc)
            rows.append(
                {
                    param_name: val,
                    f"mean_{scoring}": None,
                    f"std_{scoring}": None,
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    df = pd.DataFrame(rows)
    if output_dir is not None:
        from mpa.engine.reporting.plots import plot_sensitivity

        plot_sensitivity(df, param_name, scoring, Path(output_dir))
    return df
