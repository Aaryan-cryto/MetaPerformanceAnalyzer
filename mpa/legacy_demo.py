"""The original 10-step meta-learning pipeline, rebuilt on the fixed modules.

Run with ``python main.py`` or ``mpa demo``. Differences from the original (see PROJECT_AUDIT.md):
split happens *before* preprocessing (B4); meta-features use raw data (B8); meta-dataset writes are
idempotent (B3); the Advisor refuses to predict without enough datasets instead of printing
identical numbers (B2); the AutoML table compares measured values only (B5); config.yaml is read.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from mpa.engine.adapters.sklearn_catalogue import get_classification_models
from mpa.engine.advisor.advisor import Advisor, Observation
from mpa.engine.advisor.difficulty import DifficultyScorer
from mpa.engine.advisor.meta_features import MetaFeatureExtractor
from mpa.engine.advisor.meta_store import update_meta_dataset
from mpa.engine.advisor.recommender import Recommender
from mpa.engine.data.loaders import frame_fingerprint
from mpa.engine.data.preprocess import DataPreprocessor
from mpa.engine.env import config_hash
from mpa.engine.evaluation.metrics import evaluate_model
from mpa.engine.experiments.automl_baseline import compare_with_automl
from mpa.engine.experiments.sweep import run_sensitivity_analysis
from mpa.engine.reporting.plots import plot_dataset_difficulty, plot_performance_comparison

logger = logging.getLogger("mpa.demo")


def load_config(root: Path) -> dict[str, Any]:
    with (root / "configs" / "config.yaml").open() as fh:
        cfg: dict[str, Any] = yaml.safe_load(fh)
    return cfg


def create_dummy_dataset(path: Path, n_samples: int, n_features: int, seed: int) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        X, y = make_classification(n_samples=n_samples, n_features=n_features, random_state=seed)
        df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(n_features)])
        df["target"] = y
        df.to_csv(path, index=False)
        logger.info("Generated synthetic dataset at %s", path)
    return path


def main(root: Path | None = None) -> dict[str, Any]:
    root = (root or Path.cwd()).resolve()
    cfg = load_config(root)
    demo, params = cfg["demo"], cfg["parameters"]
    seed = int(demo["seed"])
    raw_path = create_dummy_dataset(
        root / cfg["paths"]["data"]["raw"] / "dummy.csv", demo["n_samples"], demo["n_features"], seed
    )
    meta_csv = root / cfg["paths"]["data"]["meta_data"] / "meta_dataset.csv"
    plots = root / cfg["paths"]["outputs"]["plots"]

    logger.info("Step 1-2: load, split, then preprocess (fit on train only)")
    raw = pd.read_csv(raw_path)
    train_df, test_df = train_test_split(
        raw, test_size=demo["test_size"], random_state=seed, stratify=raw["target"]
    )
    prep = DataPreprocessor(target_column="target").fit(train_df)
    tr, te = prep.transform(train_df), prep.transform(test_df)
    X_train, y_train = tr.drop(columns=["target"]), tr["target"]
    X_test, y_test = te.drop(columns=["target"]), te["target"]

    logger.info("Step 3: meta-features from the raw dataset")
    meta = MetaFeatureExtractor(target_column="target").extract_features(raw)
    fingerprint = frame_fingerprint(raw)

    logger.info("Steps 4-6: train, evaluate, record")
    measured: dict[str, float] = {}
    fit_times: dict[str, float] = {}
    for name, cls in get_classification_models().items():
        model = cls(random_state=seed) if "random_state" in cls().get_params() else cls()
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        fit_times[name] = time.perf_counter() - t0
        metrics = evaluate_model(y_test.to_numpy(), model.predict(X_test), task_type="classification")
        measured[name] = float(metrics["accuracy"] or 0.0)
        update_meta_dataset(
            f"dummy_dataset:{fingerprint[:12]}",
            meta,
            name,
            {**metrics, "fit_time_s": fit_times[name]},
            meta_csv,
            config_hash=config_hash({"model": name, "seed": seed, "test_size": demo["test_size"]}),
        )
    logger.info("Measured test accuracy: %s", {k: round(v, 4) for k, v in measured.items()})

    logger.info("Steps 7-9: Advisor (meta-learning) over the recorded meta-dataset")
    history_df = pd.read_csv(meta_csv)
    history = [
        Observation(str(r["dataset_name"]), r.to_dict(), str(r["model_name"]), float(r["accuracy"]))
        for _, r in history_df.iterrows()
        if pd.notna(r.get("accuracy"))
    ]
    adv = Advisor("accuracy", True, int(params["advisor"]["min_datasets"]), params["advisor"]["learner"])
    report = adv.recommend(history, meta, list(measured))
    if report.status == "ok":
        logger.info("Advisor ranking (estimates): %s; validation: %s", report.ranking, report.validation)
    else:
        logger.warning("Advisor: %s", report.message)
    _ranked, best = Recommender("accuracy").recommend(dict(measured.items()))
    logger.info("Best *measured* model on this dataset: %s", best)

    logger.info("Advanced: difficulty heuristic, sensitivity sweep, AutoML baseline")
    difficulty = DifficultyScorer().explain(meta)
    logger.info("Difficulty (heuristic): %.2f (%s)", difficulty["score"], difficulty["category"])
    sweep = run_sensitivity_analysis(
        get_classification_models()["RandomForest"](random_state=seed),
        params["sensitivity_analysis"]["rf_n_estimators"],
        X_train,
        y_train,
        "n_estimators",
        plots,
        cv_folds=params["sensitivity_analysis"]["cv_folds"],
        seed=seed,
    )
    automl = compare_with_automl(
        X_train,
        y_train,
        X_test,
        y_test,
        f"Best measured ({best})",
        measured[best] if best else float("nan"),
        fit_times[best] if best else float("nan"),
        "dummy_dataset",
    )

    logger.info("Step 10: plots")
    plot_performance_comparison(measured, plots)
    plot_dataset_difficulty([difficulty["score"]], ["dummy_dataset"], plots)
    logger.info("Done. Plots in %s", plots)
    return {
        "measured": measured,
        "best": best,
        "advisor": report,
        "difficulty": difficulty,
        "sweep": sweep,
        "automl": automl,
        "meta_rows": len(history_df),
    }
