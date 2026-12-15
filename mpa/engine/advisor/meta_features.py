"""Dataset meta-features for the Advisor (meta-learning).

Originally ``src/meta_features/extractor.py``. Fix B8: it was run on *standardised* data, which made
``mean_variance`` ≈ 1 for every dataset. Extraction must now be given the **raw** frame. The original
keys are still produced; ``SCALE_FREE_FEATURES`` lists the subset the Advisor learns from, because
raw variance is not comparable across datasets.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import entropy, kurtosis, skew

logger = logging.getLogger(__name__)

SCALE_FREE_FEATURES = (
    "log_n_samples",
    "log_n_features",
    "feature_to_sample_ratio",
    "numeric_fraction",
    "missing_pct",
    "mean_skewness",
    "mean_kurtosis",
    "mean_correlation",
    "n_classes",
    "normalized_target_entropy",
    "class_imbalance_ratio",
)


def _finite_mean(values: pd.Series | np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else 0.0


class MetaFeatureExtractor:
    """Extract descriptive, structural and information-theoretic meta-features from a raw dataset."""

    def __init__(self, target_column: str | None = None, max_classes: int = 50) -> None:
        self.target_column = target_column
        self.max_classes = max_classes

    def extract_features(self, df: pd.DataFrame) -> dict[str, Any]:
        X = df.drop(columns=[self.target_column]) if self.target_column else df
        y = df[self.target_column] if self.target_column else None
        n, d = X.shape
        mf: dict[str, Any] = {
            "n_samples": int(n),
            "n_features": int(d),
            "feature_to_sample_ratio": d / n if n else 0.0,
            "log_n_samples": math.log10(n) if n else 0.0,
            "log_n_features": math.log10(d) if d else 0.0,
            "missing_pct": float(X.isna().to_numpy().mean() * 100) if X.size else 0.0,
        }
        numeric_X = X.select_dtypes(include=[np.number])
        mf["numeric_fraction"] = numeric_X.shape[1] / d if d else 0.0
        if not numeric_X.empty and n > 1:
            mf["mean_variance"] = _finite_mean(numeric_X.var())
            cols = [numeric_X[c].dropna().to_numpy(dtype=float) for c in numeric_X.columns]
            mf["mean_skewness"] = _finite_mean(
                [skew(c) if c.size > 2 and c.std() > 0 else np.nan for c in cols]
            )
            mf["mean_kurtosis"] = _finite_mean(
                [kurtosis(c) if c.size > 3 and c.std() > 0 else np.nan for c in cols]
            )
            if numeric_X.shape[1] > 1:
                corr = numeric_X.corr().abs().to_numpy()
                upper = corr[np.triu_indices_from(corr, k=1)]
                mf["mean_correlation"] = _finite_mean(upper)
            else:
                mf["mean_correlation"] = 0.0
        else:
            mf.update(
                {"mean_variance": 0.0, "mean_skewness": 0.0, "mean_kurtosis": 0.0, "mean_correlation": 0.0}
            )

        if y is not None and len(y.dropna()) and y.nunique(dropna=True) <= self.max_classes:
            vc = y.dropna().value_counts(normalize=True)
            k = len(vc)
            mf["n_classes"] = k
            mf["target_entropy"] = float(entropy(vc))
            mf["normalized_target_entropy"] = float(entropy(vc) / math.log(k)) if k > 1 else 0.0
            mf["class_imbalance_ratio"] = float(vc.max() / vc.min())
        else:
            mf.update(
                {
                    "n_classes": 0,
                    "target_entropy": 0.0,
                    "normalized_target_entropy": 0.0,
                    "class_imbalance_ratio": 1.0,
                }
            )
        return mf
