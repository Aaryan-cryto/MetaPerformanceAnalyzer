"""Imported lazily: needs xgboost."""

from __future__ import annotations

from typing import Any

import numpy as np
import xgboost
from sklearn.preprocessing import LabelEncoder


class LabelXGBClassifier(xgboost.XGBClassifier):
    """XGBClassifier accepts only labels 0..k-1; this one accepts any labels and returns them."""

    def fit(self, X: Any, y: Any, **kwargs: Any) -> LabelXGBClassifier:
        self.__dict__.pop("label_encoder_", None)  # XGBoost reads classes_ while fitting and expects 0..k-1
        encoder = LabelEncoder().fit(y)
        super().fit(X, encoder.transform(y), **kwargs)
        self.label_encoder_ = encoder
        return self

    def predict(self, X: Any, **kwargs: Any) -> np.ndarray:
        return np.asarray(self.label_encoder_.inverse_transform(super().predict(X, **kwargs).astype(int)))

    @property
    def classes_(self) -> np.ndarray:
        encoder = self.__dict__.get("label_encoder_")
        return np.asarray(super().classes_ if encoder is None else encoder.classes_)
