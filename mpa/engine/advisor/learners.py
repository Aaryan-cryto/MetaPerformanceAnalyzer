"""Meta-learners that map (dataset meta-features, model identity) -> expected performance.

Merges the original ``src/meta_learning/neural_mlp.py`` (MetaLearnerMLP) and
``src/meta_learning/traditional.py`` (MetaLearnerTraditional) into one module; both classes keep
their original constructor arguments and ``train`` / ``predict`` methods.
"""

from __future__ import annotations

import logging
from typing import Any

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class MetaLearnerMLP:
    """Neural meta-learner: MLP regressor on standardised meta-features."""

    def __init__(
        self,
        hidden_layer_sizes: tuple[int, ...] = (64, 32),
        max_iter: int = 500,
        random_state: int = 42,
        **kwargs: Any,
    ) -> None:
        self.model = Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "mlp",
                    MLPRegressor(
                        hidden_layer_sizes=hidden_layer_sizes,
                        max_iter=max_iter,
                        random_state=random_state,
                        **kwargs,
                    ),
                ),
            ]
        )

    def train(self, X_meta: Any, y_perf: Any) -> MetaLearnerMLP:
        self.model.fit(X_meta, y_perf)
        return self

    def predict(self, X_meta: Any) -> Any:
        return self.model.predict(X_meta)


class MetaLearnerTraditional:
    """Traditional meta-learner: RandomForest (default) or LinearRegression."""

    def __init__(self, model_type: str = "RandomForest", **kwargs: Any) -> None:
        self.model_type = model_type
        if model_type == "LinearRegression":
            self.model: Any = Pipeline([("scale", StandardScaler()), ("lr", LinearRegression(**kwargs))])
        elif model_type == "RandomForest":
            kwargs.setdefault("random_state", 42)
            kwargs.setdefault("n_estimators", 300)
            self.model = RandomForestRegressor(**kwargs)
        else:
            raise ValueError(f"Unknown traditional model_type: {model_type}")

    def train(self, X_meta: Any, y_perf: Any) -> MetaLearnerTraditional:
        self.model.fit(X_meta, y_perf)
        return self

    def predict(self, X_meta: Any) -> Any:
        return self.model.predict(X_meta)


def make_learner(kind: str) -> MetaLearnerMLP | MetaLearnerTraditional:
    if kind == "mlp":
        return MetaLearnerMLP(hidden_layer_sizes=(32, 16), max_iter=2000)
    if kind == "linear":
        return MetaLearnerTraditional("LinearRegression")
    return MetaLearnerTraditional("RandomForest")
