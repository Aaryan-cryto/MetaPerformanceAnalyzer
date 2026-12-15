"""Dataset profiling: schema, missing values, duplicates, statistics and target analysis."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from mpa.engine.types import Task

MAX_CLASSES_FOR_CLASSIFICATION = 50


def _clean(v: Any) -> Any:
    """Make numpy/pandas scalars JSON-safe; NaN/inf -> None."""
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v


def infer_task(y: pd.Series) -> Task:
    """Best-effort task suggestion for a target column. The user can always override it."""
    if not pd.api.types.is_numeric_dtype(y) or pd.api.types.is_bool_dtype(y):
        return Task.CLASSIFICATION
    nunique = y.nunique(dropna=True)
    is_integral = bool(np.all(np.mod(y.dropna().to_numpy(dtype=float), 1) == 0))
    if is_integral and nunique <= min(MAX_CLASSES_FOR_CLASSIFICATION, max(2, len(y) // 10)):
        return Task.CLASSIFICATION
    return Task.REGRESSION


def column_profile(s: pd.Series) -> dict[str, Any]:
    n = len(s)
    missing = int(s.isna().sum())
    info: dict[str, Any] = {
        "name": str(s.name),
        "dtype": str(s.dtype),
        "missing": missing,
        "missing_pct": _clean(missing / n * 100 if n else 0.0),
        "unique": int(s.nunique(dropna=True)),
    }
    if pd.api.types.is_bool_dtype(s):
        info["kind"] = "boolean"
    elif pd.api.types.is_numeric_dtype(s):
        info["kind"] = "numeric"
        d = s.dropna().astype(float)
        if len(d):
            info.update(
                {
                    "mean": _clean(d.mean()),
                    "std": _clean(d.std()),
                    "min": _clean(d.min()),
                    "p25": _clean(d.quantile(0.25)),
                    "median": _clean(d.median()),
                    "p75": _clean(d.quantile(0.75)),
                    "max": _clean(d.max()),
                    "skew": _clean(d.skew()),
                    "zeros": int((d == 0).sum()),
                }
            )
            counts, edges = np.histogram(d, bins=min(20, max(1, int(d.nunique()))))
            info["histogram"] = {"counts": counts.tolist(), "edges": [_clean(e) for e in edges.tolist()]}
    elif pd.api.types.is_datetime64_any_dtype(s):
        info["kind"] = "datetime"
        d = s.dropna()
        if len(d):
            info["min"] = str(d.min())
            info["max"] = str(d.max())
    else:
        info["kind"] = "categorical"
        top = s.astype(str)[s.notna()].value_counts().head(10)
        info["top_values"] = [{"value": k, "count": int(v)} for k, v in top.items()]
    return info


def profile_dataframe(df: pd.DataFrame, target: str | None = None) -> dict[str, Any]:
    """Profile a DataFrame. Pure function; no side effects."""
    n_rows, n_cols = df.shape
    dup = int(df.duplicated().sum()) if n_rows else 0
    profile: dict[str, Any] = {
        "n_rows": n_rows,
        "n_columns": n_cols,
        "memory_bytes": int(df.memory_usage(deep=True).sum()),
        "duplicate_rows": dup,
        "duplicate_pct": _clean(dup / n_rows * 100 if n_rows else 0.0),
        "missing_cells": int(df.isna().sum().sum()),
        "missing_pct": _clean(df.isna().sum().sum() / df.size * 100 if df.size else 0.0),
        "columns": [column_profile(df[c]) for c in df.columns],
        "warnings": [],
    }
    warnings: list[str] = profile["warnings"]
    for col in profile["columns"]:
        if col["missing"] == n_rows and n_rows:
            warnings.append(f"Column '{col['name']}' is entirely missing.")
        elif col["unique"] <= 1 and n_rows:
            warnings.append(f"Column '{col['name']}' is constant.")
        if col["kind"] == "categorical" and n_rows and col["unique"] > 0.5 * n_rows and col["unique"] > 50:
            warnings.append(f"Column '{col['name']}' has very high cardinality (likely an identifier).")
    if dup:
        warnings.append(f"{dup} duplicate rows.")

    if target is not None and target in df.columns:
        y = df[target]
        task = infer_task(y.dropna())
        tinfo: dict[str, Any] = {
            "column": target,
            "suggested_task": task.value,
            "missing": int(y.isna().sum()),
        }
        if task == Task.CLASSIFICATION:
            vc = y.dropna().astype(str).value_counts()
            tinfo["classes"] = [{"label": k, "count": int(v)} for k, v in vc.items()]
            tinfo["n_classes"] = len(vc)
            tinfo["imbalance_ratio"] = _clean(vc.max() / vc.min()) if len(vc) else None
            if len(vc) < 2:
                warnings.append("Target has fewer than 2 classes; classification is impossible.")
            elif vc.min() < 2:
                warnings.append("A class has fewer than 2 samples; stratified splitting is impossible.")
        profile["target"] = tinfo
    return profile
