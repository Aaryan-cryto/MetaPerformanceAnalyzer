"""Optional AutoML baseline. Originally ``src/automl_comparison/automl.py``.

Fix B5: the original compared the meta-learner's *predicted* accuracy with TPOT's *measured*
accuracy and reported a hard-coded ``0.0`` seconds for the system. The comparison is now strictly
measured-vs-measured: callers pass the actual test score and measured time of the selected model.
TPOT (LGPL-3.0) is optional and never bundled; when it is absent the baseline row is marked
unavailable instead of being omitted silently.
"""

from __future__ import annotations

import importlib.util
import logging
import time
from typing import Any

import pandas as pd
from sklearn.metrics import accuracy_score

logger = logging.getLogger(__name__)


def tpot_available() -> bool:
    return importlib.util.find_spec("tpot") is not None


def compare_with_automl(
    X_train: Any,
    y_train: Any,
    X_test: Any,
    y_test: Any,
    system_name: str,
    system_accuracy: float,
    system_time_s: float,
    dataset_name: str = "Dataset",
    max_time_mins: int = 2,
    seed: int = 42,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = [
        {
            "system": system_name,
            "accuracy": system_accuracy,
            "time_s": system_time_s,
            "status": "measured",
            "note": None,
        }
    ]
    if tpot_available():
        from tpot import TPOTClassifier

        tpot = TPOTClassifier(max_time_mins=max_time_mins, random_state=seed)
        t0 = time.perf_counter()
        tpot.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0
        rows.append(
            {
                "system": "TPOT",
                "accuracy": float(accuracy_score(y_test, tpot.predict(X_test))),
                "time_s": elapsed,
                "status": "measured",
                "note": f"max_time_mins={max_time_mins}",
            }
        )
    else:
        rows.append(
            {
                "system": "TPOT",
                "accuracy": None,
                "time_s": None,
                "status": "unavailable",
                "note": "tpot is not installed (optional, LGPL-3.0)",
            }
        )
    df = pd.DataFrame(rows)
    logger.info("AutoML comparison for %s:\n%s", dataset_name, df.to_string(index=False))
    return df
