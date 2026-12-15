"""Ranks models by a (predicted or measured) metric. Originally ``src/recommendation/recommender.py``."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping

logger = logging.getLogger(__name__)

MINIMIZE_METRICS = frozenset(
    {"rmse", "mae", "mse", "mape", "median_ae", "max_error", "log_loss", "davies_bouldin"}
)


class Recommender:
    def __init__(self, metric_to_optimize: str = "accuracy") -> None:
        self.metric_to_optimize = metric_to_optimize
        self.minimize_metrics = MINIMIZE_METRICS

    def recommend(
        self, models_performance: Mapping[str, float | None]
    ) -> tuple[list[tuple[str, float]], str | None]:
        """Return (ranked list, best model). Models with a missing/NaN score are excluded, not ranked last."""
        valid = {
            k: float(v) for k, v in models_performance.items() if v is not None and not math.isnan(float(v))
        }
        if not valid:
            logger.warning("No models with a valid score to recommend.")
            return [], None
        reverse = self.metric_to_optimize.lower() not in self.minimize_metrics
        ranked = sorted(valid.items(), key=lambda x: x[1], reverse=reverse)
        if len(ranked) > 1 and math.isclose(ranked[0][1], ranked[1][1], rel_tol=1e-9, abs_tol=1e-12):
            logger.warning(
                "Top models are tied on %s; the recommendation is not decisive.", self.metric_to_optimize
            )
        return ranked, ranked[0][0]
