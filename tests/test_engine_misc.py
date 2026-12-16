"""Benchmark, hardware, environment manifest, Advisor and legacy-module regression tests."""

from __future__ import annotations

import platform
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from mpa.demo.automl_baseline import compare_with_automl
from mpa.demo.meta_store import update_meta_dataset
from mpa.demo.recommender import Recommender
from mpa.demo.sweep import run_sensitivity_analysis
from mpa.engine.adapters.base import FitContext, ModelSpec
from mpa.engine.adapters.registry import get_adapter
from mpa.engine.advisor.advisor import Advisor, Observation
from mpa.engine.advisor.difficulty import DifficultyScorer
from mpa.engine.advisor.meta_features import SCALE_FREE_FEATURES, MetaFeatureExtractor
from mpa.engine.benchmark.runner import BenchmarkConfig, run_benchmark
from mpa.engine.env import build_manifest, config_hash, hardware_key
from mpa.engine.hardware import detect as detect_module
from mpa.engine.hardware.detect import detect, live_utilisation
from mpa.engine.hardware.guard import ResourceMonitor, check_feasibility
from mpa.engine.types import ResourceError, Task


def _fitted(df: pd.DataFrame, key: str = "LogisticRegression") -> Any:
    a = get_adapter("sklearn")
    X, y = df.drop(columns=["target"]), df["target"].to_numpy()
    h = a.create(ModelSpec("sklearn", key, Task.CLASSIFICATION), X, seed=0)
    a.fit(h, X, y, FitContext(None, None, 0, lambda t, p: None, lambda: False))
    return a, h, X


# ----------------------------------------------------------------------------- benchmark
def test_benchmark_measures_and_labels_values(breast_cancer_df: pd.DataFrame) -> None:
    a, h, X = _fitted(breast_cancer_df)
    r = run_benchmark(a, h, X, BenchmarkConfig(warmup=2, repetitions=7, batch_sizes=[1, 64, 1000]), seed=0)
    assert r["model_size_bytes"]["kind"] == "measured" and r["model_size_bytes"]["value"] > 0
    assert r["load_time_s"]["kind"] == "measured"
    assert r["flops"]["kind"] == "unavailable" and r["flops"]["value"] is None
    assert r["parameter_count"]["value"] == X.shape[1] + 1
    assert [b["batch_size"] for b in r["batches"]] == [1, 64, 1000]
    for b in r["batches"]:
        lat = b["latency_s"]
        assert b["repetitions_completed"] == 7
        assert 0 < lat["min"] <= lat["p50"] <= lat["p95"] <= lat["max"]
        assert b["throughput_rows_per_s"]["value"] > 0
    assert r["memory"]["peak_rss_bytes"]["value"] > 0
    assert "sampled with replacement" in r["procedure"]["note"]


def test_benchmark_time_budget_truncates(breast_cancer_df: pd.DataFrame) -> None:
    a, h, X = _fitted(breast_cancer_df, "RandomForestClassifier")
    r = run_benchmark(
        a,
        h,
        X,
        BenchmarkConfig(
            warmup=0,
            repetitions=100000,
            batch_sizes=[32],
            max_seconds_per_batch_size=0.2,
            measure_load_time=False,
        ),
        0,
    )
    b = r["batches"][0]
    assert b["truncated_by_time_budget"] and b["repetitions_completed"] < 100000


# ----------------------------------------------------------------------------- hardware / env
def test_hardware_detection_matches_this_machine() -> None:
    hw = detect()
    assert hw.cpu_cores_logical and hw.cpu_cores_logical >= 1
    assert hw.ram_total_bytes > hw.ram_available_bytes > 0
    assert hw.python_version == platform.python_version()
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        assert hw.apple_silicon
        assert hw.cpu_model and "Apple" in hw.cpu_model
    for acc in hw.accelerators:  # only reported verified if a real allocation succeeded
        if acc.verified:
            assert acc.available
    live = live_utilisation()
    assert 0 <= live["ram_percent"] <= 100


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        (" womp                 1\n powermode            1\n", True),
        (" powermode            0\n", False),
        (" lowpowermode         1\n", True),
        (" sleep                1\n", None),
        (None, None),
    ],
)
def test_low_power_mode_on_macos(
    monkeypatch: pytest.MonkeyPatch, output: str | None, expected: bool | None
) -> None:
    monkeypatch.setattr(detect_module, "_run", lambda cmd: output)
    monkeypatch.setattr(detect_module.platform, "system", lambda: "Darwin")
    assert detect_module.low_power_mode() is expected


def test_feasibility_rejects_oversized_jobs() -> None:
    with pytest.raises(ResourceError):
        check_feasibility(10 * 2**40, None)
    with pytest.raises(ResourceError):
        check_feasibility(200 * 2**20, 100 * 2**20)
    assert check_feasibility(1024, None)["kind"] == "estimated"


def test_resource_monitor_sees_allocation_and_enforces_limit() -> None:
    hits: list[int] = []
    with ResourceMonitor(interval_s=0.01) as mon:
        block = np.ones(50 * 2**20 // 8)  # ~50 MiB
        import time

        time.sleep(0.1)
        del block
    assert mon.summary()["peak_rss_delta_bytes"] > 30 * 2**20
    m2 = ResourceMonitor(interval_s=0.01, memory_limit_bytes=1, on_limit=hits.append).start()
    import time

    time.sleep(0.1)
    m2.stop()
    assert hits, "limit callback fired"


def test_manifest_contents() -> None:
    m = build_manifest(3, {"a": 1}, "fp")
    for k in (
        "python",
        "hardware",
        "packages",
        "seed",
        "config_hash",
        "dataset_fingerprint",
        "device",
        "mpa_version",
    ):
        assert k in m
    assert m["packages"]["scikit-learn"]
    assert m["config_hash"] == config_hash({"a": 1})
    assert "|" in hardware_key(m)


# ----------------------------------------------------------------------------- advisor (B2)
def test_meta_features_use_raw_data_b8(iris_df: pd.DataFrame) -> None:
    """Regression for B8: mean_variance must reflect the raw data, not ~1.0 from standardisation."""
    a = MetaFeatureExtractor("target").extract_features(iris_df)
    scaled = iris_df.copy()
    num = scaled.columns.drop("target")
    scaled[num] = scaled[num] * 100
    b = MetaFeatureExtractor("target").extract_features(scaled)
    assert a["mean_variance"] != pytest.approx(1.0, abs=0.05)
    assert b["mean_variance"] == pytest.approx(a["mean_variance"] * 1e4, rel=1e-6)
    assert a["n_classes"] == 3 and a["normalized_target_entropy"] == pytest.approx(1.0)
    for f in SCALE_FREE_FEATURES:  # scale-free features are invariant to rescaling
        assert a[f] == pytest.approx(b[f], rel=1e-6, abs=1e-9)


def test_advisor_refuses_with_insufficient_data_b2() -> None:
    """Regression for B2: no fabricated identical predictions from a single dataset."""
    hist = [Observation("d1", {"log_n_samples": 2.7}, m, s) for m, s in (("A", 0.9), ("B", 0.8), ("C", 0.85))]
    r = Advisor("accuracy", min_datasets=5).recommend(hist, {"log_n_samples": 2.7})
    assert r.status == "insufficient_data"
    assert r.ranking == []
    assert "at least 5" in r.message


def test_advisor_learns_model_dependent_predictions() -> None:
    rng = np.random.default_rng(0)
    hist = []
    for d in range(8):
        mf = {f: float(rng.normal()) for f in SCALE_FREE_FEATURES}
        mf["log_n_samples"] = 2 + d * 0.3
        for model, base in (("good", 0.9), ("mid", 0.8), ("bad", 0.6)):
            hist.append(Observation(f"d{d}", mf, model, base + 0.01 * rng.normal()))
    r = Advisor("accuracy", min_datasets=5).recommend(hist, {f: 0.0 for f in SCALE_FREE_FEATURES})
    assert r.status == "ok"
    assert [x["model"] for x in r.ranking] == ["good", "mid", "bad"]
    assert len({round(x["predicted"], 6) for x in r.ranking}) == 3  # not one constant
    v = r.validation
    assert v is not None and v["protocol"] == "leave-one-dataset-out" and v["n_folds"] == 8
    assert v["top1_hit_rate"] == 1.0


def test_recommender_excludes_missing_and_handles_minimise() -> None:
    ranked, best = Recommender("rmse").recommend({"a": 3.0, "b": 1.0, "c": None, "d": float("nan")})
    assert best == "b" and [m for m, _ in ranked] == ["b", "a"]
    assert Recommender().recommend({}) == ([], None)


def test_difficulty_is_labelled_heuristic() -> None:
    d = DifficultyScorer().explain(
        {"feature_to_sample_ratio": 0.02, "class_imbalance_ratio": 1.0, "mean_correlation": 0.1}
    )
    assert d["kind"] == "heuristic" and d["category"] == "Easy"
    assert (
        DifficultyScorer().compute_score(
            {"feature_to_sample_ratio": 2, "class_imbalance_ratio": 20, "mean_correlation": 1}
        )[1]
        == "Hard"
    )


def test_meta_store_upserts_b3(tmp_path: Path) -> None:
    """Regression for B3: re-running must not duplicate meta-dataset rows."""
    f = tmp_path / "meta.csv"
    for _ in range(3):
        n = update_meta_dataset("ds", {"n_samples": 5}, "m1", {"accuracy": 0.5}, f, "h1")
    assert n == 1
    assert update_meta_dataset("ds", {"n_samples": 5}, "m2", {"accuracy": 0.6}, f, "h1") == 2
    assert update_meta_dataset("ds", {"n_samples": 5}, "m1", {"accuracy": 0.7}, f, "h1") == 2
    df = pd.read_csv(f)
    assert df.loc[df.model_name == "m1", "accuracy"].item() == 0.7


def test_meta_store_reads_original_format(tmp_path: Path) -> None:
    f = tmp_path / "meta.csv"
    pd.DataFrame([{"dataset_name": "ds", "model_name": "m1", "accuracy": 0.1}]).to_csv(f, index=False)
    assert update_meta_dataset("ds", {}, "m1", {"accuracy": 0.2}, f) == 1


def test_sweep_records_failures_instead_of_zero_b6(iris_df: pd.DataFrame, tmp_path: Path) -> None:
    """Regression for B6: a failed value used to be recorded and plotted as accuracy 0."""
    X, y = iris_df.drop(columns=["target"]), iris_df["target"]
    df = run_sensitivity_analysis(
        RandomForestClassifier(random_state=0),
        [5, -1, 20],
        X,
        y,
        "n_estimators",
        output_dir=tmp_path,
        cv_folds=3,
    )
    bad = df[df.n_estimators == -1].iloc[0]
    assert bad.status == "failed" and pd.isna(bad.mean_accuracy) and bad.error
    assert (df[df.status == "ok"].mean_accuracy > 0.8).all()
    assert (tmp_path / "sensitivity_n_estimators.png").exists()


def test_automl_baseline_is_measured_only_b5(iris_df: pd.DataFrame) -> None:
    """Regression for B5: no hard-coded 0.0 s and no predicted-vs-measured comparison."""
    df = compare_with_automl(None, None, None, None, "Best measured (RF)", 0.93, 0.12)
    sys_row = df.iloc[0]
    assert sys_row.status == "measured" and sys_row.time_s == 0.12
    if shutil.which("tpot") is None:
        assert df.iloc[1].status in {"unavailable", "measured"}
