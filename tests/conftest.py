"""Shared fixtures. All datasets are real (scikit-learn bundled datasets) or tiny hand-built frames;
no test result is mocked unless the test says so explicitly."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris, load_wine

from mpa.migrations import downgrade, upgrade
from mpa.settings import Settings


@pytest.fixture
def breast_cancer_df() -> pd.DataFrame:
    return load_breast_cancer(as_frame=True).frame


@pytest.fixture
def iris_df() -> pd.DataFrame:
    df = load_iris(as_frame=True).frame
    df["target"] = df["target"].map({0: "setosa", 1: "versicolor", 2: "virginica"})
    return df


@pytest.fixture
def diabetes_df() -> pd.DataFrame:
    return load_diabetes(as_frame=True).frame


@pytest.fixture
def wine_df() -> pd.DataFrame:
    return load_wine(as_frame=True).frame


@pytest.fixture
def mixed_df() -> pd.DataFrame:
    """Mixed types with missing values in numeric, float32 and string columns."""
    rng = np.random.default_rng(0)
    n = 120
    df = pd.DataFrame(
        {
            "num": rng.normal(10, 3, n),
            "f32": rng.normal(0, 1, n).astype("float32"),
            "cat": rng.choice(["red", "green", "blue"], n),
            "flag": rng.choice([True, False], n),
            "target": rng.choice(["yes", "no"], n),
        }
    )
    df.loc[::7, "num"] = np.nan
    df.loc[::11, "f32"] = np.nan
    df.loc[::5, "cat"] = None
    return df


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    url = os.environ.get("MPA_TEST_DATABASE_URL")  # CI also runs the API tests on Postgres
    if url:
        upgrade(url)  # so that downgrade has something to drop on the first test
        downgrade(url, "base")
    return Settings(
        database_url=url,
        home=tmp_path / "mpa_home",
        max_concurrent_jobs=2,
        job_memory_limit_mb=4096,
        max_upload_bytes=20 * 2**20,
    )


@pytest.fixture
def client(settings: Settings) -> Iterator[object]:
    from fastapi.testclient import TestClient

    from mpa.api.app import create_app

    app = create_app(settings)
    with TestClient(app, base_url="http://127.0.0.1:8765") as c:
        yield c


@pytest.fixture
def ds(client: object, breast_cancer_df: pd.DataFrame) -> dict[str, object]:
    from test_api import upload_dataset

    return upload_dataset(client, "breast-cancer", breast_cancer_df)  # type: ignore[arg-type]
