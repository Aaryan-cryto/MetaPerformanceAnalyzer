"""Executes one JobSpec in-process. The worker wraps this in a subprocess with limits and signals."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from mpa.engine.adapters.base import DeviceKind, ModelAdapter, ModelHandle, ModelSpec
from mpa.engine.adapters.registry import get_adapter
from mpa.engine.benchmark.runner import run_benchmark
from mpa.engine.data.loaders import detect_format, frame_fingerprint, load_table
from mpa.engine.data.split import SplitIndices, make_folds, make_split
from mpa.engine.env import build_manifest
from mpa.engine.evaluation.metrics import EvalInputs, evaluate
from mpa.engine.hardware.guard import check_feasibility
from mpa.engine.jobs.events import to_jsonable
from mpa.engine.jobs.spec import DevicePref, JobKind, JobSpec
from mpa.engine.training.trainer import run_training
from mpa.engine.types import Cancelled, ConfigError, DatasetError, Task, UnsupportedError

logger = logging.getLogger(__name__)

Emit = Callable[[str, dict[str, Any]], None]

# Rough in-memory expansion of on-disk size when loaded into pandas, used only for the up-front
# feasibility check (labelled "estimated").
_EXPANSION = {"parquet": 8.0, "excel": 6.0}
_TRAIN_METRIC_MAX_ROWS = 10_000
_PREDICT_CHUNK = 10_000
PREDICTIONS_FILE = "predictions.csv"


def select_device(adapter: ModelAdapter, spec: ModelSpec, pref: DevicePref) -> dict[str, Any]:
    supported = adapter.capabilities(spec).devices
    if pref == DevicePref.AUTO:
        # Capabilities list only accelerators that are present; the adapter verifies placement later.
        for kind in (DeviceKind.MPS, DeviceKind.CUDA, DeviceKind.CPU):
            if kind in supported:
                return {"requested": "auto", "used": kind.value, "verified": kind == DeviceKind.CPU}
        raise UnsupportedError(f"No usable device for {spec.estimator}.")
    wanted = DeviceKind(pref.value)
    if wanted not in supported:
        raise ConfigError(
            f"{adapter.display_name} model '{spec.estimator}' supports {[d.value for d in supported]}; "
            f"'{pref.value}' was requested."
        )
    return {"requested": pref.value, "used": wanted.value, "verified": wanted == DeviceKind.CPU}


def _prepare_frame(spec: JobSpec, emit: Emit) -> tuple[pd.DataFrame, np.ndarray | None, dict[str, Any]]:
    fmt = spec.dataset.format or detect_format(spec.dataset.path)
    size = spec.dataset.path.stat().st_size
    feas = check_feasibility(
        int(size * _EXPANSION.get(fmt, 4.0)), (spec.memory_limit_mb or 0) * 2**20 or None
    )
    emit("resource", {"stage": "feasibility", **feas})
    df = load_table(spec.dataset.path, fmt)
    fp = frame_fingerprint(df)
    if spec.dataset.fingerprint and spec.dataset.fingerprint != fp:
        raise DatasetError("Dataset content changed since it was registered (fingerprint mismatch).")
    info: dict[str, Any] = {"rows_loaded": len(df), "fingerprint": fp, "format": fmt}
    if spec.kind == JobKind.PREDICT:  # every row, in order; a target column, if any, is just another column
        info["n_rows"], info["n_features"] = df.shape
        return df, None, info
    target = spec.dataset.target
    if spec.task != Task.CLUSTERING:
        if not target:
            raise ConfigError(f"A target column is required for {spec.task.value}.")
        if target not in df.columns:
            raise DatasetError(f"Target column '{target}' not found in dataset.")
        missing = int(df[target].isna().sum())
        if missing:
            df = df[df[target].notna()]
            info["rows_dropped_missing_target"] = missing
            emit(
                "log",
                {
                    "level": "WARNING",
                    "logger": "mpa.runner",
                    "message": f"Dropped {missing} rows with a missing target.",
                },
            )
    feats = spec.dataset.feature_columns or [c for c in df.columns if c != target]
    unknown = [c for c in feats if c not in df.columns]
    if unknown:
        raise DatasetError(f"Feature columns not in dataset: {unknown[:10]}")
    if target and target in feats:
        raise ConfigError("The target column cannot also be a feature.")
    X = df[feats].reset_index(drop=True)
    y: np.ndarray | None = None
    if target and target in df.columns:
        ys = df[target].reset_index(drop=True)
        if spec.task == Task.CLASSIFICATION:
            y = ys.to_numpy() if pd.api.types.is_numeric_dtype(ys) else ys.astype(str).to_numpy()
            if len(np.unique(y)) < 2:
                raise DatasetError("Classification needs at least 2 classes in the target.")
        elif spec.task == Task.REGRESSION:
            if not pd.api.types.is_numeric_dtype(ys):
                raise DatasetError(f"Regression target '{target}' is not numeric.")
            y = ys.to_numpy(dtype=float)
        else:
            y = ys.astype(str).to_numpy()  # optional ground truth for clustering metrics
    info["n_rows"], info["n_features"] = len(X), X.shape[1]
    return X, y, info


def _transformed(handle: ModelHandle, X: pd.DataFrame) -> np.ndarray:
    obj = handle.obj
    if isinstance(obj, Pipeline) and len(obj.steps) > 1:
        return np.asarray(obj[:-1].transform(X), dtype=float)
    return np.asarray(X.select_dtypes("number").to_numpy(), dtype=float)


def _evaluate(
    adapter: ModelAdapter,
    handle: ModelHandle,
    task: Task,
    X: pd.DataFrame,
    y: np.ndarray | None,
    names: list[str] | None,
) -> dict[str, Any]:
    if task == Task.CLUSTERING:
        if "train_labels" in handle.info:  # transductive: labels exist only for the fitted rows
            raise UnsupportedError("transductive")
        labels = adapter.predict(handle, X)
        inputs = EvalInputs(task, y_true=y, y_pred=labels, X=_transformed(handle, X))
    else:
        inputs = EvalInputs(
            task,
            y_true=y,
            y_pred=adapter.predict(handle, X),
            y_proba=adapter.predict_proba(handle, X) if task == Task.CLASSIFICATION else None,
            classes=adapter.classes(handle),
        )
    return {k: v.to_dict() for k, v in evaluate(inputs, names).items()}


def _cross_validate(
    adapter: ModelAdapter,
    mspec: ModelSpec,
    device: str,
    X: pd.DataFrame,
    y: np.ndarray,
    spec: JobSpec,
    emit: Emit,
    should_stop: Callable[[], bool],
) -> dict[str, Any]:
    """Refit on each fold of the *training* rows; the test split stays untouched."""
    values: dict[str, list[float]] = {}
    strat = y if spec.task == Task.CLASSIFICATION else None
    folds = make_folds(len(X), spec.cv_folds, spec.seed, strat)
    for i, (tr, te) in enumerate(folds, 1):
        emit(
            "progress", {"stage": "cross-validate", "fraction": (i - 1) / len(folds), "message": f"fold {i}"}
        )
        X_fold = X.iloc[tr].reset_index(drop=True)
        handle = adapter.create(mspec, X_fold, seed=spec.seed)
        handle.device = DeviceKind(device)
        # Per-epoch events of the folds would be indistinguishable from the final model's: not forwarded.
        run_training(
            adapter,
            handle,
            X_fold,
            y[tr],
            None,
            None,
            spec.training,
            spec.seed,
            lambda _t, _p: None,
            should_stop,
        )
        scored = _evaluate(adapter, handle, spec.task, X.iloc[te].reset_index(drop=True), y[te], spec.metrics)
        for name, m in scored.items():
            if m["status"] == "ok" and isinstance(m["value"], float):
                values.setdefault(name, []).append(m["value"])
        adapter.release(handle)
    return {
        "folds": len(folds),
        "metrics": {
            k: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)), "values": v}
            for k, v in values.items()
            if len(v) == len(folds)  # a mean over fewer folds would not be comparable
        },
    }


def _predict_to_csv(
    adapter: ModelAdapter,
    handle: ModelHandle,
    X: pd.DataFrame,
    path: Path,
    emit: Emit,
    should_stop: Callable[[], bool],
) -> dict[str, Any]:
    """Write every input row with its prediction (and class probabilities); return the first rows."""

    def new(name: str) -> str:  # never overwrite a column of the input
        while name in X.columns:
            name += "_"
        return name

    preview: dict[str, Any] = {}
    for start in range(0, len(X), _PREDICT_CHUNK):
        if should_stop():
            raise Cancelled("Cancelled during prediction.")
        part = X.iloc[start : start + _PREDICT_CHUNK]
        columns = {new("prediction"): adapter.predict(handle, part)}
        proba = adapter.predict_proba(handle, part) if handle.spec.task == Task.CLASSIFICATION else None
        if proba is not None:
            for label, p in zip(adapter.classes(handle) or [], proba.T, strict=True):
                columns[new(f"probability_{label}")] = p
        out = pd.concat([part, pd.DataFrame(columns, index=part.index)], axis=1)
        out.to_csv(path, index=False, mode="a" if start else "w", header=not start, encoding="utf-8")
        if not start:
            head = out.head(20).astype(object)
            preview = {
                "columns": list(out.columns),
                "rows": head.where(head.notna(), None).to_numpy().tolist(),
            }
        done = min(len(X), start + _PREDICT_CHUNK)
        emit(
            "progress", {"stage": "predict", "fraction": done / len(X), "message": f"{done} of {len(X)} rows"}
        )
    return preview


def run_job(spec: JobSpec, emit: Emit, should_stop: Callable[[], bool] = lambda: False) -> dict[str, Any]:
    t_job = time.perf_counter()
    spec.output_dir.mkdir(parents=True, exist_ok=True)
    emit("status", {"state": "running", "kind": spec.kind.value})

    adapter = get_adapter(spec.model.framework)
    mspec = ModelSpec(spec.model.framework, spec.model.estimator, spec.task, dict(spec.model.params))
    device = select_device(adapter, mspec, spec.device)
    emit("log", {"level": "INFO", "logger": "mpa.runner", "message": f"Device: {device}"})

    emit("progress", {"stage": "data", "fraction": 0.0, "message": "Loading dataset"})
    X, y, data_info = _prepare_frame(spec, emit)
    if spec.kind == JobKind.PREDICT:
        everything, none = np.arange(len(X)), np.array([], dtype=int)
        split = SplitIndices(train=none, val=none, test=everything)
    else:
        strat = y if spec.task == Task.CLASSIFICATION else None
        split = make_split(len(X), spec.split, spec.seed, strat)
        data_info["split"] = split.sizes()
    emit("progress", {"stage": "data", "fraction": 1.0, "message": f"Split {split.sizes()}"})

    def sub(idx: np.ndarray) -> tuple[pd.DataFrame, np.ndarray | None]:
        return X.iloc[idx].reset_index(drop=True), (y[idx] if y is not None else None)

    X_tr, y_tr = sub(split.train)
    X_va, y_va = sub(split.val)
    X_te, y_te = sub(split.test)

    result: dict[str, Any] = {
        "job_id": spec.job_id,
        "kind": spec.kind.value,
        "task": spec.task.value,
        "data": data_info,
        "artifacts": {},
        "notes": [],
    }
    timing: dict[str, Any] = {}
    model_path = spec.output_dir / f"model{adapter.artifact_suffix}"

    if spec.kind == JobKind.TRAIN:
        if not adapter.capabilities(mspec).trainable:
            raise UnsupportedError(f"{spec.model.estimator} is not trainable.")
        mspec.params.update(
            adapter.hyperparams_from_training(
                mspec, spec.training.learning_rate, spec.training.optimizer, spec.training.loss
            )
        )
        handle = adapter.create(mspec, X_tr, seed=spec.seed)
        handle.device = DeviceKind(device["used"])
        report, timing = run_training(
            adapter,
            handle,
            X_tr,
            y_tr if spec.task != Task.CLUSTERING else None,
            X_va if len(X_va) else None,
            y_va if len(X_va) else None,
            spec.training,
            spec.seed,
            emit,
            should_stop,
            checkpoint_dir=spec.output_dir / "checkpoints",
            resume_from=spec.resume_from,
        )
        result["training"] = {
            "epochs_run": report.epochs_run,
            "best_epoch": report.best_epoch,
            "stopped_early": report.stopped_early,
            "history": report.history,
            "checkpoints": report.checkpoints,
            "notes": report.notes,
        }
        adapter.save(handle, model_path)
        result["artifacts"]["model"] = str(model_path)
        emit("artifact", {"name": "model", "path": str(model_path), "bytes": model_path.stat().st_size})
    else:
        if spec.model.artifact_path is None:
            raise ConfigError(f"{spec.kind.value} jobs need a model artifact.")
        t0 = time.perf_counter()
        handle = adapter.load(spec.model.artifact_path, mspec, trust=spec.model.trusted)
        handle.info["trusted"] = spec.model.trusted
        handle.device = DeviceKind(device["used"])
        timing["load_wall_s"] = time.perf_counter() - t0
        model_path = spec.model.artifact_path
        result["notes"].append("Model was loaded, not trained, in this job.")

    if spec.kind in (JobKind.TRAIN, JobKind.EVALUATE):
        emit("progress", {"stage": "evaluate", "fraction": 0.0, "message": "Evaluating on test split"})
        t0 = time.perf_counter()
        try:
            result["metrics"] = _evaluate(adapter, handle, spec.task, X_te, y_te, spec.metrics)
            result["evaluated_on"] = "test"
        except UnsupportedError as exc:
            if str(exc) != "transductive":
                raise
            labels = handle.info["train_labels"]
            inputs = EvalInputs(spec.task, y_true=y_tr, y_pred=labels, X=_transformed(handle, X_tr))
            result["metrics"] = {k: v.to_dict() for k, v in evaluate(inputs, spec.metrics).items()}
            result["evaluated_on"] = "train"
            result["notes"].append(
                "Transductive clustering model: metrics computed on the rows it was fitted on."
            )
        timing["evaluate_wall_s"] = time.perf_counter() - t0
        if spec.kind == JobKind.TRAIN and result.get("evaluated_on") == "test":
            n = min(len(X_tr), _TRAIN_METRIC_MAX_ROWS)
            idx = np.random.default_rng(spec.seed).permutation(len(X_tr))[:n]
            tr = _evaluate(
                adapter,
                handle,
                spec.task,
                X_tr.iloc[idx],
                y_tr[idx] if y_tr is not None else None,
                spec.metrics,
            )
            result["train_metrics"] = {
                k: v["value"] for k, v in tr.items() if v["status"] == "ok" and isinstance(v["value"], float)
            }
            if n < len(X_tr):
                result["notes"].append(f"Train metrics computed on a seeded sample of {n} rows.")
        for name, m in result["metrics"].items():
            emit("metric", {"name": name, **m})

    if spec.cv_folds and spec.kind == JobKind.TRAIN:
        if y_tr is None or spec.task == Task.CLUSTERING:
            raise ConfigError("Cross-validation needs a supervised task.")
        t0 = time.perf_counter()
        result["training"]["cross_validation"] = _cross_validate(
            adapter, mspec, device["used"], X_tr, y_tr, spec, emit, should_stop
        )
        timing["cross_validate_wall_s"] = time.perf_counter() - t0

    if spec.kind == JobKind.PREDICT:
        t0 = time.perf_counter()
        path = spec.output_dir / PREDICTIONS_FILE
        data_info["preview"] = _predict_to_csv(adapter, handle, X, path, emit, should_stop)
        result["artifacts"]["predictions"] = str(path)
        timing["predict_wall_s"] = time.perf_counter() - t0
    elif spec.benchmark.enabled:
        emit("progress", {"stage": "benchmark", "fraction": 0.0, "message": "Benchmarking inference"})
        bench_X = X_te if len(X_te) else X_tr
        result["benchmark"] = run_benchmark(
            adapter,
            handle,
            bench_X,
            spec.benchmark,
            spec.seed,
            emit,
            should_stop,
            artifact_path=model_path if model_path.exists() else None,
        )

    # Report where the model actually ran (an adapter may have fallen back to CPU), not what was requested.
    device["used"] = handle.device.value
    device["verified"] = bool(handle.info.get("device_verified", handle.device == DeviceKind.CPU))
    if handle.info.get("fallback_from"):
        device["fallback_from"] = handle.info["fallback_from"]
        result["notes"].append(f"Fell back from {handle.info['fallback_from']} to {handle.device.value}.")
    result["device"] = dict(device)
    result["model"] = adapter.describe(handle)
    result["capabilities"] = adapter.capabilities(mspec).to_dict()
    timing["job_wall_s"] = time.perf_counter() - t_job
    result["timing"] = {
        k: {"value": v, "unit": "s" if k.endswith("_s") else None, "kind": "measured"}
        for k, v in timing.items()
    }
    result["environment"] = build_manifest(
        spec.seed,
        json.loads(spec.model_dump_json(exclude={"output_dir", "job_id"})),
        data_info["fingerprint"],
        device,
    )
    adapter.release(handle)
    (spec.output_dir / "result.json").write_text(json.dumps(to_jsonable(result), indent=2), encoding="utf-8")
    return result
