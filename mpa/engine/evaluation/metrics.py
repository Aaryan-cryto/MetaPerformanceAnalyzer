"""Task-aware metric registry.

Originally ``src/evaluation/metrics.py`` (accuracy + weighted P/R/F1, RMSE/MAE, silhouette).
Every metric now declares which task it applies to and what inputs it needs. A metric that cannot
be computed is reported with ``status="unavailable"`` and a reason; it is never replaced with a
placeholder number (the original returned -1 for silhouette failures — audit bug B7).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
from sklearn import metrics as skm
from sklearn.preprocessing import label_binarize

from mpa.engine.types import Task

logger = logging.getLogger(__name__)

Status = Literal["ok", "unavailable", "error"]


@dataclass
class EvalInputs:
    task: Task
    y_true: np.ndarray | None = None
    y_pred: np.ndarray | None = None
    y_proba: np.ndarray | None = None  # (n_samples, n_classes), columns ordered as ``classes``
    classes: Sequence[Any] | None = None
    X: np.ndarray | None = None  # feature matrix, required by clustering metrics


@dataclass
class MetricResult:
    name: str
    status: Status
    value: Any = None
    reason: str | None = None
    higher_is_better: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Unavailable(Exception):
    """Raised inside a metric function when the metric does not apply to the given data."""


@dataclass
class Metric:
    name: str
    tasks: frozenset[Task]
    requires: frozenset[str]
    fn: Callable[[EvalInputs], Any]
    higher_is_better: bool | None
    description: str
    scalar: bool = True
    default: bool = True
    aliases: tuple[str, ...] = field(default_factory=tuple)


REGISTRY: dict[str, Metric] = {}


def register(
    name: str,
    tasks: set[Task],
    requires: set[str],
    higher_is_better: bool | None,
    description: str,
    scalar: bool = True,
    default: bool = True,
) -> Callable[[Callable[[EvalInputs], Any]], Callable[[EvalInputs], Any]]:
    def deco(fn: Callable[[EvalInputs], Any]) -> Callable[[EvalInputs], Any]:
        REGISTRY[name] = Metric(
            name, frozenset(tasks), frozenset(requires), fn, higher_is_better, description, scalar, default
        )
        return fn

    return deco


C, R, K = Task.CLASSIFICATION, Task.REGRESSION, Task.CLUSTERING


def _yt(i: EvalInputs) -> np.ndarray:
    assert i.y_true is not None
    return i.y_true


def _yp(i: EvalInputs) -> np.ndarray:
    assert i.y_pred is not None
    return i.y_pred


def _labels(i: EvalInputs) -> list[Any]:
    if i.classes is not None:
        return list(i.classes)
    return sorted(set(np.unique(_yt(i))) | set(np.unique(_yp(i))))


# ---------------------------------------------------------------- classification
@register("accuracy", {C}, {"y_true", "y_pred"}, True, "Fraction of correct predictions.")
def _accuracy(i: EvalInputs) -> float:
    return float(skm.accuracy_score(_yt(i), _yp(i)))


@register("balanced_accuracy", {C}, {"y_true", "y_pred"}, True, "Mean per-class recall; robust to imbalance.")
def _bal_acc(i: EvalInputs) -> float:
    return float(skm.balanced_accuracy_score(_yt(i), _yp(i)))


def _prf(kind: str, avg: str) -> Callable[[EvalInputs], float]:
    fn = {"precision": skm.precision_score, "recall": skm.recall_score, "f1": skm.f1_score}[kind]

    def compute(i: EvalInputs) -> float:
        return float(fn(_yt(i), _yp(i), average=avg, labels=_labels(i), zero_division=0))

    return compute


for _kind in ("precision", "recall", "f1"):
    for _avg in ("macro", "weighted", "micro"):
        register(
            f"{_kind}_{_avg}",
            {C},
            {"y_true", "y_pred"},
            True,
            f"{_kind.capitalize()} with {_avg} averaging over classes (zero_division=0).",
            default=_avg != "micro",
        )(_prf(_kind, _avg))


@register("mcc", {C}, {"y_true", "y_pred"}, True, "Matthews correlation coefficient (-1..1).")
def _mcc(i: EvalInputs) -> float:
    return float(skm.matthews_corrcoef(_yt(i), _yp(i)))


@register(
    "specificity",
    {C},
    {"y_true", "y_pred"},
    True,
    "True-negative rate. Binary: for the positive class (second label). Multiclass: macro one-vs-rest.",
)
def _specificity(i: EvalInputs) -> float:
    labels = _labels(i)
    cm = skm.confusion_matrix(_yt(i), _yp(i), labels=labels)
    total = cm.sum()
    specs = []
    idxs = [1] if len(labels) == 2 else range(len(labels))
    for k in idxs:
        tp = cm[k, k]
        fp = cm[:, k].sum() - tp
        fn = cm[k, :].sum() - tp
        tn = total - tp - fp - fn
        if tn + fp == 0:
            continue
        specs.append(tn / (tn + fp))
    if not specs:
        raise Unavailable("no negatives present for any class")
    return float(np.mean(specs))


def _proba_checks(i: EvalInputs) -> tuple[np.ndarray, list[Any], np.ndarray]:
    assert i.y_proba is not None
    labels = _labels(i)
    y = _yt(i)
    present = np.unique(y)
    if len(present) < 2:
        raise Unavailable("y_true contains a single class")
    if i.y_proba.shape[1] != len(labels):
        raise Unavailable("probability columns do not match class labels")
    return i.y_proba, labels, y


@register("roc_auc", {C}, {"y_true", "y_proba"}, True, "ROC-AUC (binary) or macro one-vs-rest ROC-AUC.")
def _roc_auc(i: EvalInputs) -> float:
    proba, labels, y = _proba_checks(i)
    if len(labels) == 2:
        return float(skm.roc_auc_score(y, proba[:, 1]))
    if len(np.unique(y)) != len(labels):
        raise Unavailable("not every class appears in y_true; multiclass ROC-AUC undefined")
    return float(skm.roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=labels))


@register(
    "pr_auc",
    {C},
    {"y_true", "y_proba"},
    True,
    "Average precision (area under PR curve), macro for multiclass.",
)
def _pr_auc(i: EvalInputs) -> float:
    proba, labels, y = _proba_checks(i)
    if len(labels) == 2:
        return float(skm.average_precision_score(y == labels[1], proba[:, 1]))
    yb = label_binarize(y, classes=labels)
    keep = yb.sum(axis=0) > 0
    return float(skm.average_precision_score(yb[:, keep], proba[:, keep], average="macro"))


@register("log_loss", {C}, {"y_true", "y_proba"}, False, "Cross-entropy of predicted probabilities.")
def _log_loss(i: EvalInputs) -> float:
    proba, labels, y = _proba_checks(i)
    return float(skm.log_loss(y, proba, labels=labels))


@register(
    "confusion_matrix",
    {C},
    {"y_true", "y_pred"},
    None,
    "Rows = true label, columns = predicted.",
    scalar=False,
)
def _cm(i: EvalInputs) -> dict[str, Any]:
    labels = _labels(i)
    return {
        "labels": [str(x) for x in labels],
        "matrix": skm.confusion_matrix(_yt(i), _yp(i), labels=labels).tolist(),
    }


@register(
    "per_class", {C}, {"y_true", "y_pred"}, None, "Precision/recall/F1/support per class.", scalar=False
)
def _per_class(i: EvalInputs) -> list[dict[str, Any]]:
    labels = _labels(i)
    p, r, f, s = skm.precision_recall_fscore_support(_yt(i), _yp(i), labels=labels, zero_division=0)
    return [
        {"label": str(lbl), "precision": float(a), "recall": float(b), "f1": float(c), "support": int(d)}
        for lbl, a, b, c, d in zip(labels, p, r, f, s, strict=True)
    ]


# ---------------------------------------------------------------- regression
@register("mae", {R}, {"y_true", "y_pred"}, False, "Mean absolute error.")
def _mae(i: EvalInputs) -> float:
    return float(skm.mean_absolute_error(_yt(i), _yp(i)))


@register("mse", {R}, {"y_true", "y_pred"}, False, "Mean squared error.")
def _mse(i: EvalInputs) -> float:
    return float(skm.mean_squared_error(_yt(i), _yp(i)))


@register("rmse", {R}, {"y_true", "y_pred"}, False, "Root mean squared error.")
def _rmse(i: EvalInputs) -> float:
    return float(np.sqrt(skm.mean_squared_error(_yt(i), _yp(i))))


@register("r2", {R}, {"y_true", "y_pred"}, True, "Coefficient of determination.")
def _r2(i: EvalInputs) -> float:
    y = _yt(i)
    if len(y) < 2 or np.all(y == y[0]):
        raise Unavailable("R² is undefined for fewer than 2 samples or a constant target")
    return float(skm.r2_score(y, _yp(i)))


@register("mape", {R}, {"y_true", "y_pred"}, False, "Mean absolute percentage error (fraction, not %).")
def _mape(i: EvalInputs) -> float:
    y = _yt(i)
    if np.any(np.abs(y) < 1e-12):
        raise Unavailable("y_true contains zeros; MAPE is mathematically undefined")
    return float(skm.mean_absolute_percentage_error(y, _yp(i)))


@register("median_ae", {R}, {"y_true", "y_pred"}, False, "Median absolute error.")
def _medae(i: EvalInputs) -> float:
    return float(skm.median_absolute_error(_yt(i), _yp(i)))


@register("max_error", {R}, {"y_true", "y_pred"}, False, "Largest absolute residual.")
def _maxerr(i: EvalInputs) -> float:
    return float(skm.max_error(_yt(i), _yp(i)))


# ---------------------------------------------------------------- clustering
def _cluster_checks(i: EvalInputs) -> tuple[np.ndarray, np.ndarray]:
    assert i.X is not None
    labels = _yp(i)
    k = len(np.unique(labels))
    if k < 2 or k > len(labels) - 1:
        raise Unavailable(
            f"requires 2 <= n_clusters <= n_samples-1 (got {k} clusters, {len(labels)} samples)"
        )
    return i.X, labels


@register(
    "silhouette",
    {K},
    {"X", "y_pred"},
    True,
    "Mean silhouette coefficient (-1..1); seeded 5000-row sample above 5000.",
)
def _silhouette(i: EvalInputs) -> float:
    X, labels = _cluster_checks(i)
    if len(labels) > 5000:  # O(n^2) memory; documented, seeded subsample
        return float(skm.silhouette_score(X, labels, sample_size=5000, random_state=0))
    return float(skm.silhouette_score(X, labels))


@register("davies_bouldin", {K}, {"X", "y_pred"}, False, "Davies-Bouldin index (lower is better).")
def _db(i: EvalInputs) -> float:
    X, labels = _cluster_checks(i)
    return float(skm.davies_bouldin_score(X, labels))


@register("calinski_harabasz", {K}, {"X", "y_pred"}, True, "Calinski-Harabasz variance ratio.")
def _ch(i: EvalInputs) -> float:
    X, labels = _cluster_checks(i)
    return float(skm.calinski_harabasz_score(X, labels))


@register(
    "adjusted_rand", {K}, {"y_true", "y_pred"}, True, "Agreement with ground-truth labels (chance-adjusted)."
)
def _ari(i: EvalInputs) -> float:
    return float(skm.adjusted_rand_score(_yt(i), _yp(i)))


@register("normalized_mutual_info", {K}, {"y_true", "y_pred"}, True, "NMI with ground-truth labels.")
def _nmi(i: EvalInputs) -> float:
    return float(skm.normalized_mutual_info_score(_yt(i), _yp(i)))


# ---------------------------------------------------------------- API
def metrics_for_task(task: Task, defaults_only: bool = False) -> list[Metric]:
    return [m for m in REGISTRY.values() if task in m.tasks and (m.default or not defaults_only)]


def _available_inputs(i: EvalInputs) -> set[str]:
    return {k for k in ("y_true", "y_pred", "y_proba", "X") if getattr(i, k) is not None}


def evaluate(inputs: EvalInputs, names: Sequence[str] | None = None) -> dict[str, MetricResult]:
    """Compute the requested metrics (default: all default metrics for the task)."""
    selected = list(names) if names else [m.name for m in metrics_for_task(inputs.task, defaults_only=True)]
    have = _available_inputs(inputs)
    out: dict[str, MetricResult] = {}
    for name in selected:
        m = REGISTRY.get(name)
        if m is None:
            out[name] = MetricResult(name, "unavailable", reason="unknown metric")
            continue
        if inputs.task not in m.tasks:
            out[name] = MetricResult(
                name,
                "unavailable",
                reason=f"not applicable to {inputs.task.value}",
                higher_is_better=m.higher_is_better,
            )
            continue
        missing = m.requires - have
        if missing:
            reason = (
                "model does not provide probabilities"
                if missing == {"y_proba"}
                else f"missing {sorted(missing)}"
            )
            out[name] = MetricResult(name, "unavailable", reason=reason, higher_is_better=m.higher_is_better)
            continue
        try:
            out[name] = MetricResult(name, "ok", m.fn(inputs), higher_is_better=m.higher_is_better)
        except Unavailable as exc:
            out[name] = MetricResult(
                name, "unavailable", reason=str(exc), higher_is_better=m.higher_is_better
            )
        except Exception as exc:
            logger.exception("Metric %s failed", name)
            out[name] = MetricResult(name, "error", reason=f"{type(exc).__name__}: {exc}")
    return out


# ---------------------------------------------------------------- legacy API (original signature)
def evaluate_model(y_true_or_X: Any, y_pred_or_labels: Any, task_type: str) -> dict[str, float | None]:
    """Original unified evaluation function. Returns scalar metrics; unavailable ones are ``None``.

    Kept so the original pipeline (``main.py``) and meta-dataset keep working.
    """
    task = Task(task_type)
    if task == Task.CLUSTERING:
        inputs = EvalInputs(task, X=np.asarray(y_true_or_X), y_pred=np.asarray(y_pred_or_labels))
        names = ["silhouette", "davies_bouldin", "calinski_harabasz"]
    elif task == Task.CLASSIFICATION:
        inputs = EvalInputs(task, y_true=np.asarray(y_true_or_X), y_pred=np.asarray(y_pred_or_labels))
        names = ["accuracy", "precision_weighted", "recall_weighted", "f1_weighted"]
    else:
        inputs = EvalInputs(task, y_true=np.asarray(y_true_or_X), y_pred=np.asarray(y_pred_or_labels))
        names = ["rmse", "mae"]
    res = evaluate(inputs, names)
    legacy_names = {"precision_weighted": "precision", "recall_weighted": "recall", "f1_weighted": "f1_score"}
    return {legacy_names.get(k, k): (v.value if v.status == "ok" else None) for k, v in res.items()}
