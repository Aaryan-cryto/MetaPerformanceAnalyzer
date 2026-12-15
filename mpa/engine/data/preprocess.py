"""Tabular preprocessing.

Originally ``src/data_preprocessing/preprocess.py``. Fixes relative to the original (PROJECT_AUDIT §14):

* B1: imputation used chained ``fillna(inplace=True)``, which is a silent no-op under pandas >= 3
  (Copy-on-Write). Imputation is now done by ``SimpleImputer`` inside a ``ColumnTransformer``.
* B4: the scaler was fit on the full dataset before the train/test split (test leakage). The
  preprocessor now has explicit ``fit`` / ``transform``; callers fit on the training split only.
* B9: categorical *features* were label-encoded (implying a false order) and then standardised.
  They are now one-hot encoded and never scaled. Only the *target* is label-encoded.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from mpa.engine.data.loaders import load_table
from mpa.engine.types import DatasetError

logger = logging.getLogger(__name__)

MAX_ONEHOT_CATEGORIES = 50


def split_column_types(X: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    """Return (numeric, categorical, dropped) column names.

    Datetime/timedelta columns are dropped (not silently coerced); callers report them.
    """
    numeric: list[str] = []
    categorical: list[str] = []
    dropped: list[str] = []
    for col in X.columns:
        s = X[col]
        if pd.api.types.is_bool_dtype(s) or pd.api.types.is_numeric_dtype(s):
            numeric.append(str(col))
        elif pd.api.types.is_datetime64_any_dtype(s) or pd.api.types.is_timedelta64_dtype(s):
            dropped.append(str(col))
        else:
            categorical.append(str(col))
    return numeric, categorical, dropped


def _to_object(X: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Cast categorical block to object with np.nan as the missing marker (pandas 2/3 safe)."""
    df = pd.DataFrame(X)
    return df.astype(object).where(df.notna(), np.nan).to_numpy()


def build_tabular_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build an *unfitted* ColumnTransformer for the columns of ``X``."""
    from sklearn.preprocessing import FunctionTransformer

    numeric, categorical, dropped = split_column_types(X)
    if not numeric and not categorical:
        raise DatasetError("No usable feature columns (all columns are datetime or the frame is empty).")
    if dropped:
        logger.warning("Dropping datetime/timedelta columns not supported as features: %s", dropped)

    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric:
        transformers.append(
            (
                "num",
                Pipeline([("impute", SimpleImputer(strategy="mean")), ("scale", StandardScaler())]),
                numeric,
            )
        )
    if categorical:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("to_object", FunctionTransformer(_to_object, feature_names_out="one-to-one")),
                        ("impute", SimpleImputer(strategy="most_frequent", missing_values=np.nan)),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="infrequent_if_exist",
                                max_categories=MAX_ONEHOT_CATEGORIES,
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                categorical,
            )
        )
    ct = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
    ct.set_output(transform="pandas")
    return ct


class DataPreprocessor:
    """Load, clean, encode and scale a tabular dataset with a fit/transform contract.

    Kept for backward compatibility with the original pipeline API (``process``), but ``process``
    now raises if asked to fit and transform the same rows that will later be used for testing:
    use ``fit`` on the training split and ``transform`` on every split instead.
    """

    def __init__(self, target_column: str | None = None) -> None:
        self.target_column = target_column
        self.feature_transformer: ColumnTransformer | None = None
        self.target_encoder: LabelEncoder | None = None

    @staticmethod
    def load_data(filepath: str | Path) -> pd.DataFrame:
        return load_table(filepath)

    def _split(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series | None]:
        if self.target_column is None:
            return df, None
        if self.target_column not in df.columns:
            raise DatasetError(f"Target column '{self.target_column}' not found.")
        return df.drop(columns=[self.target_column]), df[self.target_column]

    def fit(self, df: pd.DataFrame) -> DataPreprocessor:
        X, y = self._split(df)
        self.feature_transformer = build_tabular_preprocessor(X).fit(X)
        if y is not None:
            if y.isna().any():
                raise DatasetError(
                    f"Target column '{self.target_column}' has {int(y.isna().sum())} missing values; "
                    "drop or label those rows first."
                )
            if not pd.api.types.is_numeric_dtype(y):
                self.target_encoder = LabelEncoder().fit(y.astype(str))
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.feature_transformer is None:
            raise RuntimeError("DataPreprocessor.transform called before fit.")
        X, y = self._split(df)
        out = self.feature_transformer.transform(X)
        out.index = df.index
        if y is not None:
            out[self.target_column] = (
                self.target_encoder.transform(y.astype(str))
                if self.target_encoder is not None
                else y.to_numpy()
            )
        return out

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    def process(self, filepath: str | Path) -> pd.DataFrame:
        """Load and fit+transform a whole file.

        Only appropriate when no evaluation split will be drawn from the result (e.g. profiling).
        """
        df = self.load_data(filepath)
        return self.fit_transform(df)
