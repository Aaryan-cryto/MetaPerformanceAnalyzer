"""scikit-learn adapter: training (native + epoch), persistence/safe loading, errors."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from mpa.engine.adapters.base import FitContext, ModelHandle, ModelSpec
from mpa.engine.adapters.registry import get_adapter, list_frameworks
from mpa.engine.adapters.sklearn_adapter import SklearnAdapter, count_learned_parameters
from mpa.engine.adapters.sklearn_catalogue import CATALOGUE, get_classification_models
from mpa.engine.training.trainer import EarlyStopping
from mpa.engine.types import Cancelled, ConfigError, Task, UnsupportedError, UntrustedModelError


def _ctx(**kw: Any) -> FitContext:
    events: list[tuple[str, dict[str, Any]]] = kw.pop("events", [])
    base: dict[str, Any] = {
        "X_val": None,
        "y_val": None,
        "seed": 0,
        "emit": lambda t, p: events.append((t, p)),
        "should_stop": lambda: False,
    }
    base.update(kw)
    return FitContext(**base)


@pytest.fixture
def adapter() -> SklearnAdapter:
    a = get_adapter("sklearn")
    assert isinstance(a, SklearnAdapter)
    return a


def _xy(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    return df.drop(columns=["target"]), df["target"].to_numpy()


def test_registry_reports_planned_frameworks_honestly() -> None:
    fw = {f["framework"]: f for f in list_frameworks()}
    assert fw["sklearn"]["status"] == "available"
    assert fw["pytorch"]["status"] in ("available", "unavailable")  # depends on torch being installed
    for name in ("xgboost", "lightgbm", "tensorflow", "transformers"):
        assert fw[name]["status"] == "planned"
    with pytest.raises(UnsupportedError, match="planned"):
        get_adapter("xgboost")
    with pytest.raises(UnsupportedError, match="Unknown"):
        get_adapter("nope")


def test_original_estimators_preserved_in_catalogue() -> None:
    for key in (
        "LogisticRegression",
        "SVC",
        "RandomForestClassifier",
        "LinearRegression",
        "DecisionTreeRegressor",
        "KMeans",
    ):
        assert key in CATALOGUE
    assert set(get_classification_models()) == {"LogisticRegression", "SVM", "RandomForest"}


@pytest.mark.parametrize("key", [k for k, e in CATALOGUE.items() if not e.transductive])
def test_every_catalogue_model_trains_and_predicts(
    adapter: SklearnAdapter, key: str, iris_df: pd.DataFrame, diabetes_df: pd.DataFrame
) -> None:
    e = CATALOGUE[key]
    df = diabetes_df if e.task == Task.REGRESSION else iris_df
    X, y = _xy(df)
    spec = ModelSpec("sklearn", key, e.task, {"max_iter": 300} if key.startswith("MLP") else {})
    h = adapter.create(spec, X, seed=0)
    adapter.fit(h, X, None if e.task == Task.CLUSTERING else y, _ctx())
    pred = adapter.predict(h, X)
    assert len(pred) == len(X)
    assert h.fitted


def test_save_load_roundtrip_identical_predictions(
    adapter: SklearnAdapter, mixed_df: pd.DataFrame, tmp_path: Path
) -> None:
    X, y = _xy(mixed_df)
    spec = ModelSpec("sklearn", "RandomForestClassifier", Task.CLASSIFICATION, {"n_estimators": 20})
    h = adapter.create(spec, X, seed=1)
    adapter.fit(h, X, y, _ctx())
    p = adapter.save(h, tmp_path / "m.skops")
    info = adapter.inspect_artifact(p)
    assert info == {"format": "skops", "requires_trust": False, "untrusted_types": []}
    h2 = adapter.load(p, spec)
    np.testing.assert_array_equal(adapter.predict(h, X), adapter.predict(h2, X))
    np.testing.assert_allclose(adapter.predict_proba(h, X), adapter.predict_proba(h2, X))  # type: ignore[arg-type]


def test_pickle_refused_without_trust_and_loaded_with_trust(
    adapter: SklearnAdapter, iris_df: pd.DataFrame, tmp_path: Path
) -> None:
    X, y = _xy(iris_df)
    est = LogisticRegression(max_iter=500).fit(X, y)
    p = tmp_path / "m.pkl"
    p.write_bytes(pickle.dumps(est))
    spec = ModelSpec("sklearn", "uploaded", Task.CLASSIFICATION)
    assert adapter.inspect_artifact(p)["requires_trust"] is True
    with pytest.raises(UntrustedModelError, match="arbitrary code"):
        adapter.load(p, spec)
    h = adapter.load(p, spec, trust=True)
    assert (adapter.predict(h, X) == est.predict(X)).all()


def test_skops_with_dangerous_function_requires_trust(adapter: SklearnAdapter, tmp_path: Path) -> None:
    """A skops file referencing os.system must be flagged, and must not be loaded without trust."""
    import os

    import skops.io as sio

    evil = Pipeline([("f", FunctionTransformer(os.system))])
    p = tmp_path / "evil.skops"
    sio.dump(evil, p)
    info = adapter.inspect_artifact(p)
    assert info["requires_trust"] is True
    assert any("system" in t for t in info["untrusted_types"])
    with pytest.raises(UntrustedModelError):
        adapter.load(p, ModelSpec("sklearn", "uploaded", Task.CLASSIFICATION))


def test_corrupted_artifact(adapter: SklearnAdapter, tmp_path: Path) -> None:
    p = tmp_path / "broken.skops"
    p.write_bytes(b"PK\x03\x04 not really a zip")
    with pytest.raises(UntrustedModelError):
        adapter.load(p, ModelSpec("sklearn", "uploaded", Task.CLASSIFICATION))
    q = tmp_path / "model.onnx"
    q.write_bytes(b"x")
    with pytest.raises(UnsupportedError):
        adapter.inspect_artifact(q)


def test_loaded_non_estimator_is_rejected(adapter: SklearnAdapter, tmp_path: Path) -> None:
    p = tmp_path / "x.pkl"
    p.write_bytes(pickle.dumps({"not": "a model"}))
    with pytest.raises(UnsupportedError, match="not a scikit-learn estimator"):
        adapter.load(p, ModelSpec("sklearn", "uploaded", Task.CLASSIFICATION), trust=True)


def test_input_dimension_mismatch_for_uploaded_model(adapter: SklearnAdapter, iris_df: pd.DataFrame) -> None:
    X, y = _xy(iris_df)
    est = LogisticRegression(max_iter=500).fit(X.to_numpy(), y)  # fitted without feature names
    h = ModelHandle(est, ModelSpec("sklearn", "uploaded", Task.CLASSIFICATION), fitted=True)
    with pytest.raises(ConfigError, match="expects 4 features"):
        adapter.predict(h, X.iloc[:, :3])
    named = LogisticRegression(max_iter=500).fit(X, y)
    h2 = ModelHandle(named, ModelSpec("sklearn", "uploaded", Task.CLASSIFICATION), fitted=True)
    with pytest.raises(ConfigError, match="lacks"):
        adapter.predict(h2, X.drop(columns=[X.columns[0]]))


@pytest.mark.parametrize(
    ("spec", "msg"),
    [
        (ModelSpec("sklearn", "LogisticRegression", Task.CLASSIFICATION, {"bogus": 1}), "Unknown parameter"),
        (ModelSpec("sklearn", "LogisticRegression", Task.REGRESSION), "is a classification model"),
        (ModelSpec("sklearn", "NoSuchModel", Task.CLASSIFICATION), "Unknown scikit-learn estimator"),
        (ModelSpec("sklearn", "LogisticRegression", Task.CLASSIFICATION, {"C": -5}), "Invalid parameters"),
        (
            ModelSpec("sklearn", "RandomForestClassifier", Task.CLASSIFICATION, {"n_estimators": "x"}),
            "Invalid",
        ),
    ],
)
def test_invalid_specs(adapter: SklearnAdapter, iris_df: pd.DataFrame, spec: ModelSpec, msg: str) -> None:
    with pytest.raises((ConfigError, UnsupportedError), match=msg):
        adapter.create(spec, iris_df.drop(columns=["target"]))


def test_epochs_rejected_for_non_iterative_model(adapter: SklearnAdapter, iris_df: pd.DataFrame) -> None:
    X, y = _xy(iris_df)
    h = adapter.create(ModelSpec("sklearn", "RandomForestClassifier", Task.CLASSIFICATION), X)
    with pytest.raises(ConfigError, match="does not support epoch training"):
        adapter.fit(h, X, y, _ctx(epochs=3))


def test_epoch_training_early_stopping_checkpoints_and_resume(
    adapter: SklearnAdapter, breast_cancer_df: pd.DataFrame, tmp_path: Path
) -> None:
    X, y = _xy(breast_cancer_df)
    Xtr, ytr, Xva, yva = X.iloc[:400], y[:400], X.iloc[400:], y[400:]
    spec = ModelSpec("sklearn", "MLPClassifier", Task.CLASSIFICATION, {"learning_rate_init": 0.05})
    events: list[tuple[str, dict[str, Any]]] = []
    h = adapter.create(spec, Xtr, seed=0)
    rep = adapter.fit(
        h,
        Xtr,
        ytr,
        _ctx(
            X_val=Xva,
            y_val=yva,
            epochs=60,
            batch_size=64,
            early_stopping=True,
            patience=3,
            checkpoint_dir=tmp_path / "ck",
            checkpoint_every=2,
            events=events,
        ),
    )
    epochs = [p for t, p in events if t == "epoch"]
    assert len(epochs) == rep.epochs_run
    assert all("val_loss" in e and e["loss_name"] == "log_loss" for e in epochs)
    assert rep.stopped_early and rep.epochs_run < 60
    assert rep.best_epoch is not None
    assert any("Restored best weights" in n for n in rep.notes)
    assert (tmp_path / "ck" / "final.skops").exists()
    ck = sorted((tmp_path / "ck").glob("epoch_*.skops"))
    assert ck, "periodic checkpoints were written"
    # Resume from the first periodic checkpoint and continue to a later epoch.
    first = ck[0]
    start = int(first.stem.split("_")[1])
    h2 = adapter.create(spec, Xtr, seed=0)
    rep2 = adapter.fit(h2, Xtr, ytr, _ctx(X_val=Xva, y_val=yva, epochs=start + 2, resume_from=first))
    assert rep2.epochs_run == 2
    assert rep2.history[-1]["epoch"] == start + 2
    assert any("Resumed" in n for n in rep2.notes)


def test_epoch_training_requires_validation_for_early_stopping(
    adapter: SklearnAdapter, iris_df: pd.DataFrame
) -> None:
    X, y = _xy(iris_df)
    h = adapter.create(ModelSpec("sklearn", "SGDClassifier", Task.CLASSIFICATION), X)
    with pytest.raises(ConfigError, match="validation split"):
        adapter.fit(h, X, y, _ctx(epochs=5, early_stopping=True))


def test_cancellation_during_training(adapter: SklearnAdapter, breast_cancer_df: pd.DataFrame) -> None:
    X, y = _xy(breast_cancer_df)
    calls = {"n": 0}

    def stop() -> bool:
        calls["n"] += 1
        return calls["n"] > 5

    h = adapter.create(ModelSpec("sklearn", "SGDClassifier", Task.CLASSIFICATION), X)
    with pytest.raises(Cancelled):
        adapter.fit(h, X, y, _ctx(epochs=100, batch_size=16, should_stop=stop))


def test_parameter_counts(adapter: SklearnAdapter, iris_df: pd.DataFrame) -> None:
    X, y = _xy(iris_df)
    lr = LogisticRegression(max_iter=500).fit(X, y)
    c = count_learned_parameters(lr)
    assert c["learned_parameters"] == 3 * 4 + 3 and c["kind"] == "measured"
    h = adapter.create(
        ModelSpec("sklearn", "RandomForestClassifier", Task.CLASSIFICATION, {"n_estimators": 5}), X
    )
    adapter.fit(h, X, y, _ctx())
    assert adapter.describe(h)["parameters"]["tree_nodes"] > 5
    h = adapter.create(ModelSpec("sklearn", "KNeighborsClassifier", Task.CLASSIFICATION), X)
    adapter.fit(h, X, y, _ctx())
    assert adapter.describe(h)["parameters"]["kind"] == "unavailable"


def test_hyperparams_from_training(adapter: SklearnAdapter) -> None:
    mlp = ModelSpec("sklearn", "MLPClassifier", Task.CLASSIFICATION)
    assert adapter.hyperparams_from_training(mlp, 0.01, "sgd", None) == {
        "learning_rate_init": 0.01,
        "solver": "sgd",
    }
    sgd = ModelSpec("sklearn", "SGDClassifier", Task.CLASSIFICATION)
    assert adapter.hyperparams_from_training(sgd, 0.1, None, "hinge") == {
        "eta0": 0.1,
        "learning_rate": "constant",
        "loss": "hinge",
    }
    with pytest.raises(ConfigError):
        adapter.hyperparams_from_training(
            ModelSpec("sklearn", "KNeighborsClassifier", Task.CLASSIFICATION), 0.1, None, None
        )


def test_early_stopping_logic() -> None:
    es = EarlyStopping(patience=2, min_delta=0.01)
    assert es.update(1, 1.0)
    assert not es.update(2, 0.995)  # not better by min_delta
    assert not es.should_stop
    assert not es.update(3, 1.2)
    assert es.should_stop and es.best_epoch == 1


def test_engine_import_prints_nothing_to_stdout() -> None:
    """stdout is the worker's event channel; importing the engine must not write to it."""
    import subprocess
    import sys

    code = "import mpa.engine.jobs.runner, mpa.engine.adapters.registry"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0 and out.stdout == ""
