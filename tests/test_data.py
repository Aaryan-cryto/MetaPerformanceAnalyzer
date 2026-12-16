"""Loaders, profiling, splitting and preprocessing (incl. regression tests for audit bugs B1, B4, B9)."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mpa.engine.data.loaders import file_sha256, frame_fingerprint, load_table
from mpa.engine.data.preprocess import DataPreprocessor, build_tabular_preprocessor
from mpa.engine.data.profile import infer_task, profile_dataframe
from mpa.engine.data.split import SplitConfig, make_split
from mpa.engine.types import ConfigError, DatasetError, Task


# ----------------------------------------------------------------------------- loaders
@pytest.mark.parametrize("fmt", ["csv", "tsv", "json", "jsonl", "parquet", "xlsx"])
def test_loaders_roundtrip(tmp_path: Path, iris_df: pd.DataFrame, fmt: str) -> None:
    p = tmp_path / f"d.{fmt}"
    if fmt == "csv":
        iris_df.to_csv(p, index=False)
    elif fmt == "tsv":
        iris_df.to_csv(p, sep="\t", index=False)
    elif fmt == "json":
        iris_df.to_json(p, orient="records")
    elif fmt == "jsonl":
        iris_df.to_json(p, orient="records", lines=True)
    elif fmt == "parquet":
        pytest.importorskip("pyarrow")
        iris_df.to_parquet(p)
    else:
        iris_df.to_excel(p, index=False)
    df = load_table(p)
    assert df.shape == iris_df.shape
    assert list(df.columns) == list(iris_df.columns)


@pytest.mark.parametrize(
    ("name", "content", "msg"),
    [
        ("empty.csv", b"", "empty"),
        ("header_only.csv", b"a,b,c\n", "no rows"),
        ("binary.csv", b"\x00\x01\x02\x03garbage", "binary"),
        ("fake.parquet", b"not a parquet file at all", "signature"),
        ("fake.xlsx", b"plain text pretending", "signature"),
        ("latin1.csv", "a,b\nr\xe9sum\xe9,1\n".encode("latin-1"), "UTF-8"),
        ("dupcols.csv", b"a,a\n1,2\n", "duplicate"),
        ("bad.json", b"{not json", "Could not parse"),
    ],
)
def test_loader_rejects_invalid_files(tmp_path: Path, name: str, content: bytes, msg: str) -> None:
    if name.endswith(".parquet"):
        pytest.importorskip("pyarrow")
    p = tmp_path / name
    p.write_bytes(content)
    with pytest.raises(DatasetError, match=msg):
        load_table(p)


@pytest.mark.parametrize("pad", [0, 1, 2])
def test_long_non_english_text_is_accepted(tmp_path: Path, pad: int) -> None:
    """The first 4096 bytes are checked; a three-byte character across that edge used to be an error."""
    p = tmp_path / "ja.csv"
    p.write_bytes(("x" * pad + "a\n" + "種" * 3000 + "\n").encode())
    assert len(load_table(p)) == 1


def test_unsupported_extension(tmp_path: Path) -> None:
    p = tmp_path / "model.exe"
    p.write_bytes(b"MZ")
    with pytest.raises(DatasetError, match="Unsupported file type"):
        load_table(p)


def test_fingerprint_is_deterministic_and_content_sensitive(iris_df: pd.DataFrame, tmp_path: Path) -> None:
    assert frame_fingerprint(iris_df) == frame_fingerprint(iris_df.copy())
    changed = iris_df.copy()
    changed.iloc[0, 0] += 0.1
    assert frame_fingerprint(changed) != frame_fingerprint(iris_df)
    p = tmp_path / "x.csv"
    iris_df.to_csv(p, index=False)
    assert len(file_sha256(p)) == 64


# ----------------------------------------------------------------------------- profile
def test_profile_reports_missing_duplicates_and_target(mixed_df: pd.DataFrame) -> None:
    df = pd.concat([mixed_df, mixed_df.iloc[:3]], ignore_index=True)
    df["const"] = 1
    prof = profile_dataframe(df, target="target")
    assert prof["n_rows"] == len(df)
    assert prof["duplicate_rows"] >= 3
    cols = {c["name"]: c for c in prof["columns"]}
    assert cols["num"]["missing"] == int(df["num"].isna().sum())
    assert cols["num"]["kind"] == "numeric" and "histogram" in cols["num"]
    assert cols["cat"]["kind"] == "categorical"
    assert any("constant" in w for w in prof["warnings"])
    assert prof["target"]["suggested_task"] == "classification"
    assert prof["target"]["n_classes"] == 2


def test_single_class_target_warns() -> None:
    prof = profile_dataframe(pd.DataFrame({"x": [1, 2, 3], "y": ["a", "a", "a"]}), target="y")
    assert any("fewer than 2 classes" in w for w in prof["warnings"])


def test_infer_task(diabetes_df: pd.DataFrame, iris_df: pd.DataFrame) -> None:
    assert infer_task(diabetes_df["target"]) == Task.REGRESSION
    assert infer_task(iris_df["target"]) == Task.CLASSIFICATION


# ----------------------------------------------------------------------------- split
def test_split_is_deterministic_and_stratified(breast_cancer_df: pd.DataFrame) -> None:
    y = breast_cancer_df["target"].to_numpy()
    cfg = SplitConfig(test_size=0.2, val_size=0.1)
    a, b = make_split(len(y), cfg, 7, y), make_split(len(y), cfg, 7, y)
    assert all(np.array_equal(getattr(a, k), getattr(b, k)) for k in ("train", "val", "test"))
    assert sum(a.sizes().values()) == len(y)
    assert not set(a.train) & set(a.test)
    assert abs(y[a.test].mean() - y.mean()) < 0.03  # stratified
    c = make_split(len(y), cfg, 8, y)
    assert not np.array_equal(a.test, c.test)


def test_split_falls_back_when_stratification_impossible() -> None:
    y = np.array(["a"] * 9 + ["b"])
    s = make_split(10, SplitConfig(test_size=0.3), 0, y)
    assert sum(s.sizes().values()) == 10


def test_split_rejects_tiny_and_invalid() -> None:
    with pytest.raises(ConfigError):
        make_split(2, SplitConfig(), 0)
    with pytest.raises(ValueError):
        SplitConfig(test_size=0.6, val_size=0.4)


# ----------------------------------------------------------------------------- preprocessing
def test_b1_imputation_actually_fills_missing_values(mixed_df: pd.DataFrame) -> None:
    """Regression for B1: the original chained fillna(inplace=True) was a no-op on pandas >= 3."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # also proves no ChainedAssignmentError is raised
        out = DataPreprocessor(target_column="target").fit_transform(mixed_df)
    assert int(out.isna().sum().sum()) == 0


def test_b4_scaler_is_fit_on_training_rows_only(breast_cancer_df: pd.DataFrame) -> None:
    """Regression for B4: statistics must come from the training split, not the full dataset."""
    train, test = breast_cancer_df.iloc[:300], breast_cancer_df.iloc[300:]
    prep = DataPreprocessor(target_column="target").fit(train)
    scaler = prep.feature_transformer.named_transformers_["num"].named_steps["scale"]  # type: ignore[union-attr]
    feats = train.drop(columns=["target"])
    np.testing.assert_allclose(scaler.mean_, feats.mean().to_numpy(), rtol=1e-10)
    assert not np.allclose(scaler.mean_, breast_cancer_df.drop(columns=["target"]).mean().to_numpy())
    out = prep.transform(test)
    assert len(out) == len(test)


def test_b9_categoricals_are_one_hot_and_not_scaled(mixed_df: pd.DataFrame) -> None:
    """Regression for B9: categorical features were label-encoded (false order) and then standardised."""
    prep = DataPreprocessor(target_column="target").fit(mixed_df)
    out = prep.transform(mixed_df)
    cat_cols = [c for c in out.columns if c.startswith("cat_")]
    assert len(cat_cols) == 3
    assert set(np.unique(out[cat_cols].to_numpy())) <= {0.0, 1.0}
    assert set(out["target"].unique()) == {0, 1}  # only the target is label-encoded


def test_unseen_category_at_transform_time(mixed_df: pd.DataFrame) -> None:
    prep = DataPreprocessor(target_column="target").fit(mixed_df)
    new = mixed_df.iloc[:2].copy()
    new["cat"] = "purple"
    out = prep.transform(new)
    assert out.notna().all().all()


def test_missing_target_values_are_rejected(mixed_df: pd.DataFrame) -> None:
    mixed_df.loc[0, "target"] = None
    with pytest.raises(DatasetError, match="missing values"):
        DataPreprocessor(target_column="target").fit(mixed_df)


def test_preprocessor_requires_usable_columns() -> None:
    with pytest.raises(DatasetError):
        build_tabular_preprocessor(pd.DataFrame({"t": pd.to_datetime(["2020-01-01", "2020-01-02"])}))
