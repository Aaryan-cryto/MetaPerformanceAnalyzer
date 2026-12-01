"""Metric registry checked against hand-computed values (B7 regression: no placeholder numbers)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from mpa.engine.evaluation.metrics import EvalInputs, evaluate, evaluate_model, metrics_for_task
from mpa.engine.types import Task

# Binary fixture: TP=2, TN=1, FP=1, FN=1 (positive label = 1)
YT = np.array([0, 0, 1, 1, 1])
YP = np.array([0, 1, 1, 1, 0])


def _v(res: dict, name: str) -> float:  # type: ignore[type-arg]
    assert res[name].status == "ok", res[name]
    return float(res[name].value)


def test_binary_classification_hand_computed() -> None:
    r = evaluate(
        EvalInputs(Task.CLASSIFICATION, YT, YP, classes=[0, 1]),
        [
            "accuracy",
            "precision_macro",
            "recall_macro",
            "specificity",
            "mcc",
            "balanced_accuracy",
            "confusion_matrix",
            "per_class",
        ],
    )
    assert _v(r, "accuracy") == pytest.approx(0.6)
    # precision: class0 = 1/2, class1 = 2/3
    assert _v(r, "precision_macro") == pytest.approx((1 / 2 + 2 / 3) / 2)
    # recall: class0 = 1/2, class1 = 2/3
    assert _v(r, "recall_macro") == pytest.approx((1 / 2 + 2 / 3) / 2)
    assert _v(r, "balanced_accuracy") == pytest.approx((1 / 2 + 2 / 3) / 2)
    assert _v(r, "specificity") == pytest.approx(1 / 2)  # TN/(TN+FP) = 1/2
    assert _v(r, "mcc") == pytest.approx((2 * 1 - 1 * 1) / math.sqrt(3 * 3 * 2 * 2))
    assert r["confusion_matrix"].value["matrix"] == [[1, 1], [1, 2]]
    assert [c["support"] for c in r["per_class"].value] == [2, 3]


def test_probability_metrics() -> None:
    proba = np.array([[0.9, 0.1], [0.4, 0.6], [0.2, 0.8], [0.3, 0.7], [0.6, 0.4]])
    r = evaluate(EvalInputs(Task.CLASSIFICATION, YT, YP, proba, [0, 1]), ["roc_auc", "pr_auc", "log_loss"])
    # positives scores {0.8,0.7,0.4}, negatives {0.1,0.6}: pairs won = 2+2+1 = 5 of 6
    assert _v(r, "roc_auc") == pytest.approx(5 / 6)
    assert 0 < _v(r, "pr_auc") <= 1
    assert _v(r, "log_loss") > 0


def test_probability_metrics_unavailable_without_proba() -> None:
    r = evaluate(EvalInputs(Task.CLASSIFICATION, YT, YP, classes=[0, 1]), ["roc_auc"])
    assert r["roc_auc"].status == "unavailable"
    assert "probabilities" in (r["roc_auc"].reason or "")
    assert r["roc_auc"].value is None


def test_multiclass_auc_unavailable_when_class_missing_from_y_true() -> None:
    yt = np.array([0, 0, 1, 1])
    proba = np.full((4, 3), 1 / 3)
    r = evaluate(EvalInputs(Task.CLASSIFICATION, yt, yt, proba, [0, 1, 2]), ["roc_auc"])
    assert r["roc_auc"].status == "unavailable"


def test_regression_hand_computed_and_guards() -> None:
    yt, yp = np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.5, 2.0, 2.0, 5.0])
    r = evaluate(EvalInputs(Task.REGRESSION, yt, yp), ["mae", "mse", "rmse", "r2", "mape", "max_error"])
    assert _v(r, "mae") == pytest.approx((0.5 + 0 + 1 + 1) / 4)
    assert _v(r, "mse") == pytest.approx((0.25 + 0 + 1 + 1) / 4)
    assert _v(r, "rmse") == pytest.approx(math.sqrt(2.25 / 4))
    assert _v(r, "r2") == pytest.approx(1 - 2.25 / 5.0)
    assert _v(r, "mape") == pytest.approx((0.5 / 1 + 0 + 1 / 3 + 1 / 4) / 4)
    assert _v(r, "max_error") == pytest.approx(1.0)
    zero = evaluate(EvalInputs(Task.REGRESSION, np.array([0.0, 1.0]), np.array([0.1, 1.0])), ["mape"])
    assert zero["mape"].status == "unavailable" and "zeros" in (zero["mape"].reason or "")
    const = evaluate(EvalInputs(Task.REGRESSION, np.array([2.0, 2.0]), np.array([1.0, 3.0])), ["r2"])
    assert const["r2"].status == "unavailable"


def test_clustering_metrics_and_single_cluster_is_unavailable_not_minus_one() -> None:
    X = np.array([[0, 0], [0, 1], [10, 10], [10, 11]], dtype=float)
    good = evaluate(EvalInputs(Task.CLUSTERING, y_pred=np.array([0, 0, 1, 1]), X=X))
    assert _v(good, "silhouette") > 0.8
    assert _v(good, "davies_bouldin") >= 0
    one = evaluate(EvalInputs(Task.CLUSTERING, y_pred=np.zeros(4, dtype=int), X=X), ["silhouette"])
    assert one["silhouette"].status == "unavailable"
    assert one["silhouette"].value is None  # the original returned -1 here (B7)


def test_inapplicable_and_unknown_metrics() -> None:
    r = evaluate(
        EvalInputs(Task.REGRESSION, np.array([1.0, 2.0]), np.array([1.0, 2.0])), ["accuracy", "nope"]
    )
    assert r["accuracy"].status == "unavailable" and "not applicable" in (r["accuracy"].reason or "")
    assert r["nope"].status == "unavailable"


def test_default_metric_sets_are_task_specific() -> None:
    cls = {m.name for m in metrics_for_task(Task.CLASSIFICATION, defaults_only=True)}
    reg = {m.name for m in metrics_for_task(Task.REGRESSION, defaults_only=True)}
    assert "accuracy" in cls and "rmse" not in cls
    assert "rmse" in reg and "accuracy" not in reg


def test_legacy_evaluate_model_api() -> None:
    out = evaluate_model(YT, YP, "classification")
    assert set(out) == {"accuracy", "precision", "recall", "f1_score"}
    assert out["accuracy"] == pytest.approx(0.6)
    clus = evaluate_model(np.zeros((4, 2)), np.zeros(4, dtype=int), "clustering")
    assert clus["silhouette"] is None
