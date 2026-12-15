"""XGBoost and LightGBM, through their scikit-learn interfaces.

On macOS these libraries and scikit-learn each load their own OpenMP runtime; whichever comes second can
crash when it starts threads. They therefore run only in worker processes, which import the boosting
library before scikit-learn (see ``mpa.engine.jobs.worker``). The API process never fits or predicts.
"""

from __future__ import annotations

import importlib.util

import pandas as pd

from mpa.engine.adapters.base import ModelHandle, ModelSpec
from mpa.engine.adapters.sklearn_adapter import SklearnAdapter
from mpa.engine.adapters.sklearn_catalogue import SkEntry
from mpa.engine.types import Task

C, R = Task.CLASSIFICATION, Task.REGRESSION


class _BoostingAdapter(SklearnAdapter):
    @classmethod
    def availability(cls) -> tuple[bool, str | None]:
        if importlib.util.find_spec(cls.framework) is None:
            return False, f"{cls.framework} is not installed (pip install -e '.[boosting]')"
        try:
            importlib.import_module(cls.framework)
        except Exception as exc:  # typically a missing OpenMP runtime on macOS (brew install libomp)
            return False, f"{cls.framework} is installed but cannot be loaded: {str(exc).splitlines()[0]}"
        return True, None

    def create(self, spec: ModelSpec, X_example: pd.DataFrame, seed: int | None = None) -> ModelHandle:
        handle = super().create(spec, X_example, seed)
        # Both libraries reject column names such as "size_[1,5)"; give them a plain array.
        handle.obj.named_steps["prep"].set_output(transform="default")
        return handle


class XGBoostAdapter(_BoostingAdapter):
    framework = "xgboost"
    display_name = "XGBoost"
    entries = {
        "XGBClassifier": SkEntry(
            "XGBClassifier",
            "mpa.engine.adapters.xgboost_models:LabelXGBClassifier",
            C,
            "XGBoost gradient boosted trees.",
        ),
        "XGBRegressor": SkEntry(
            "XGBRegressor", "xgboost:XGBRegressor", R, "XGBoost gradient boosted regression trees."
        ),
    }
    trusted_types = frozenset(
        {
            "mpa.engine.adapters.xgboost_models.LabelXGBClassifier",
            "xgboost.sklearn.XGBRegressor",
            "xgboost.core.Booster",
        }
    )


class LightGBMAdapter(_BoostingAdapter):
    def create(self, spec: ModelSpec, X_example: pd.DataFrame, seed: int | None = None) -> ModelHandle:
        handle = super().create(spec, X_example, seed)
        handle.obj.named_steps["model"].set_params(verbose=-1)  # otherwise it logs a line per tree
        return handle

    framework = "lightgbm"
    display_name = "LightGBM"
    entries = {
        "LGBMClassifier": SkEntry(
            "LGBMClassifier",
            "lightgbm:LGBMClassifier",
            C,
            "LightGBM gradient boosted trees.",
        ),
        "LGBMRegressor": SkEntry(
            "LGBMRegressor",
            "lightgbm:LGBMRegressor",
            R,
            "LightGBM gradient boosted regression trees.",
        ),
    }
    trusted_types = frozenset(
        {
            "lightgbm.sklearn.LGBMClassifier",
            "lightgbm.sklearn.LGBMRegressor",
            "lightgbm.basic.Booster",
            "collections.OrderedDict",
            "collections.defaultdict",
        }
    )
