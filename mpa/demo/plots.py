"""Static report plots (PNG). Originally ``src/visualization/dashboard.py``.

Uses the non-interactive Agg backend (safe in worker processes/servers) and the seaborn ``hue``
API to remove the deprecation warnings (B13). The interactive dashboard lives in the web app.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)


def _save(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    logger.info("Saved plot to %s", path)
    return path


def plot_performance_comparison(
    models_performance: dict[str, float],
    output_dir: str | Path,
    filename: str = "model_comparison.png",
    metric: str = "accuracy",
) -> Path:
    names, scores = list(models_performance), list(models_performance.values())
    plt.figure(figsize=(9, 5))
    sns.barplot(x=names, y=scores, hue=names, palette="viridis", legend=False)
    plt.title(f"Measured test {metric} by model")
    plt.ylabel(metric)
    plt.xticks(rotation=30, ha="right")
    return _save(Path(output_dir) / filename)


def plot_predicted_vs_actual(
    y_true: list[float],
    y_pred: list[float],
    output_dir: str | Path,
    filename: str = "pred_vs_actual.png",
    title: str | None = None,
) -> Path:
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, alpha=0.7)
    lo, hi = float(np.min([*y_true, *y_pred])), float(np.max([*y_true, *y_pred]))
    plt.plot([lo, hi], [lo, hi], "r--", linewidth=1)
    plt.title(title or "Advisor: predicted vs actual (held-out datasets)")
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.grid(True, alpha=0.3)
    return _save(Path(output_dir) / filename)


def plot_dataset_difficulty(
    difficulty_scores: list[float],
    datasets: list[str],
    output_dir: str | Path,
    filename: str = "difficulty_dist.png",
) -> Path:
    plt.figure(figsize=(9, 5))
    sns.barplot(x=datasets, y=difficulty_scores, hue=datasets, palette="magma", legend=False)
    plt.axhline(30, color="green", linestyle="--", label="Easy/Medium threshold")
    plt.axhline(60, color="orange", linestyle="--", label="Medium/Hard threshold")
    plt.ylim(0, 100)
    plt.title("Dataset difficulty (heuristic, unvalidated)")
    plt.ylabel("Difficulty (0-100)")
    plt.legend()
    return _save(Path(output_dir) / filename)


def plot_sensitivity(df: pd.DataFrame, param_name: str, scoring: str, output_dir: Path) -> Path:
    ok = df[df["status"] == "ok"]
    plt.figure(figsize=(8, 5))
    x: Any = (
        ok[param_name].astype(str) if not pd.api.types.is_numeric_dtype(ok[param_name]) else ok[param_name]
    )
    mean, std = ok[f"mean_{scoring}"].astype(float), ok[f"std_{scoring}"].astype(float)
    plt.plot(x, mean, marker="o", label=f"Mean CV {scoring}")
    plt.fill_between(x, mean - std, mean + std, alpha=0.2, label="±1 std")
    failed = df[df["status"] == "failed"]
    title = f"Hyperparameter sensitivity: {param_name}"
    if len(failed):
        title += f" ({len(failed)} value(s) failed, not plotted)"
    plt.title(title)
    plt.xlabel(param_name)
    plt.ylabel(scoring)
    plt.grid(True, alpha=0.3)
    plt.legend()
    return _save(output_dir / f"sensitivity_{param_name}.png")
