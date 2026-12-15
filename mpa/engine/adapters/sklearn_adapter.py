"""scikit-learn adapter.

Models are trained as ``Pipeline([("prep", ColumnTransformer), ("model", estimator)])`` so a saved
artifact is self-contained (raw feature frame in, predictions out). Persistence uses ``skops``,
whose loader only instantiates allow-listed types; pickle/joblib is refused unless explicitly
trusted (see docs/architecture.md §2.2).
"""

from __future__ import annotations

import copy
import importlib.util
import json
import logging
import pickle
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from sklearn import metrics as skm
from sklearn.base import BaseEstimator
from sklearn.pipeline import Pipeline

from mpa.engine.adapters.base import (
    Capabilities,
    CatalogueEntry,
    DeviceKind,
    FitContext,
    FitReport,
    ModelAdapter,
    ModelHandle,
    ModelSpec,
)
from mpa.engine.adapters.sklearn_catalogue import CATALOGUE, SkEntry
from mpa.engine.data.preprocess import build_tabular_preprocessor
from mpa.engine.training.trainer import EarlyStopping
from mpa.engine.types import Cancelled, ConfigError, Task, UnsupportedError, UntrustedModelError

logger = logging.getLogger(__name__)

# Types allowed when loading skops artifacts. Anything outside this list makes the artifact
# "untrusted" and requires explicit user approval.
_TRUSTED_PREFIXES = ("sklearn.", "numpy.", "scipy.sparse.", "scipy.special.")
_TRUSTED_EXACT = frozenset(
    {
        "mpa.engine.data.preprocess._to_object",
        "builtins.object",
        "builtins.str",
        "builtins.float",
        "builtins.int",
        "builtins.bool",
    }
)
_PICKLE_SUFFIXES = {".pkl", ".pickle", ".joblib"}


def _is_trusted_type(name: str) -> bool:
    return name in _TRUSTED_EXACT or name.startswith(_TRUSTED_PREFIXES)


def count_learned_parameters(est: Any) -> dict[str, Any]:
    """Count learned numeric parameters from fitted attributes. Basis is reported, never guessed."""
    if isinstance(est, Pipeline):
        est = est.steps[-1][1]
    arrays: list[np.ndarray] = []
    basis: list[str] = []
    for attr in (
        "coef_",
        "intercept_",
        "cluster_centers_",
        "support_vectors_",
        "dual_coef_",
        "means_",
        "covariances_",
        "weights_",
        "theta_",
        "var_",
        "class_prior_",
    ):
        v = getattr(est, attr, None)
        if isinstance(v, np.ndarray):
            arrays.append(v)
            basis.append(attr)
    for attr in ("coefs_", "intercepts_"):
        v = getattr(est, attr, None)
        if isinstance(v, list):
            arrays.extend(a for a in v if isinstance(a, np.ndarray))
            basis.append(attr)
    tree_nodes: int | None = None
    tree = getattr(est, "tree_", None)
    if tree is not None:
        tree_nodes = int(tree.node_count)
    elif hasattr(est, "estimators_"):
        ests = np.ravel(np.asarray(est.estimators_, dtype=object))
        counts = [int(e.tree_.node_count) for e in ests if hasattr(e, "tree_")]
        tree_nodes = sum(counts) if counts else None
    elif hasattr(est, "_predictors"):  # HistGradientBoosting
        tree_nodes = sum(len(p.nodes) for it in est._predictors for p in it)
    n = int(sum(a.size for a in arrays)) if arrays else None
    if n is None and tree_nodes is None:
        return {
            "learned_parameters": None,
            "tree_nodes": None,
            "kind": "unavailable",
            "basis": "estimator exposes no countable fitted arrays (e.g. instance-based model)",
        }
    return {
        "learned_parameters": n,
        "tree_nodes": tree_nodes,
        "kind": "measured",
        "basis": "+".join(basis) if basis else "tree node count",
    }


class SklearnAdapter(ModelAdapter):
    framework = "sklearn"
    display_name = "scikit-learn"
    entries: ClassVar[Mapping[str, SkEntry]] = CATALOGUE
    trusted_types: ClassVar[frozenset[str]] = frozenset()  # allow-listed in addition to the module-level list

    @classmethod
    def availability(cls) -> tuple[bool, str | None]:
        if importlib.util.find_spec("sklearn") is None:
            return False, "scikit-learn is not installed"
        return True, None

    # ------------------------------------------------------------------ catalogue / capabilities
    def _caps(self, e: SkEntry | None, est: Any | None = None) -> Capabilities:
        if e is None:  # uploaded estimator: introspect
            task = Task.CLASSIFICATION
            proba = bool(est is not None and hasattr(est, "predict_proba"))
            return Capabilities(
                trainable=False,
                iterative=False,
                fine_tunable=False,
                inference=True,
                proba=proba,
                tasks=(task, Task.REGRESSION, Task.CLUSTERING),
                devices=(DeviceKind.CPU,),
                save_formats=("skops",),
                load_formats=("skops", "pickle(trusted)"),
            )
        cls = e.cls()
        proba = hasattr(cls, "predict_proba") and e.task == Task.CLASSIFICATION
        return Capabilities(
            trainable=True,
            iterative=e.iterative,
            fine_tunable=e.iterative,
            inference=not e.transductive,
            proba=proba,
            tasks=(e.task,),
            devices=(DeviceKind.CPU,),
            save_formats=("skops",),
            load_formats=("skops", "pickle(trusted)"),
        )

    def catalogue(self) -> list[CatalogueEntry]:
        return [
            CatalogueEntry(e.key, e.key, e.task, e.description, dict(e.default_params), self._caps(e))
            for e in self.entries.values()
        ]

    def capabilities(self, spec: ModelSpec) -> Capabilities:
        return self._caps(self.entries.get(spec.estimator))

    # ------------------------------------------------------------------ construction
    def _make_estimator(self, spec: ModelSpec, seed: int | None = None) -> BaseEstimator:
        e = self.entries.get(spec.estimator)
        if e is None:
            raise UnsupportedError(f"Unknown {self.display_name} estimator '{spec.estimator}'.")
        if spec.task != e.task:
            raise ConfigError(f"{e.key} is a {e.task.value} model, not {spec.task.value}.")
        params = {**e.default_params, **spec.params}
        params = {
            k: tuple(v) if k == "hidden_layer_sizes" and isinstance(v, list) else v for k, v in params.items()
        }
        est = e.cls()()
        valid = est.get_params()
        unknown = sorted(set(params) - set(valid))
        if unknown:
            raise ConfigError(f"Unknown parameter(s) for {e.key}: {unknown}")
        if seed is not None and "random_state" in valid and "random_state" not in spec.params:
            params["random_state"] = seed
        try:
            est.set_params(**params)
            # Validate value types/ranges now (sklearn otherwise only checks them inside fit()).
            if hasattr(est, "_parameter_constraints"):  # scikit-learn's own estimators declare them
                est._validate_params()
        except (ValueError, TypeError) as exc:
            raise ConfigError(f"Invalid parameters for {e.key}: {exc}") from exc
        return est

    def validate_spec(self, spec: ModelSpec) -> None:
        self._make_estimator(spec)

    def hyperparams_from_training(
        self, spec: ModelSpec, learning_rate: float | None, optimizer: str | None, loss: str | None
    ) -> dict[str, Any]:
        """Map generic training knobs onto estimator parameters; reject knobs the model lacks."""
        e = self.entries.get(spec.estimator)
        valid = e.cls()().get_params() if e else {}
        out: dict[str, Any] = {}
        if learning_rate is not None:
            if "learning_rate_init" in valid:
                out["learning_rate_init"] = learning_rate
            elif "eta0" in valid:
                out["eta0"], out["learning_rate"] = learning_rate, "constant"
            elif "learning_rate" in valid and not isinstance(valid["learning_rate"], str):
                out["learning_rate"] = learning_rate
            else:
                raise ConfigError(f"{spec.estimator} has no learning-rate parameter.")
        if optimizer is not None:
            if "solver" not in valid:
                raise ConfigError(f"{spec.estimator} has no optimiser choice.")
            out["solver"] = optimizer
        if loss is not None:
            if "loss" not in valid:
                raise ConfigError(f"{spec.estimator} has no configurable loss.")
            out["loss"] = loss
        return out

    def create(self, spec: ModelSpec, X_example: pd.DataFrame, seed: int | None = None) -> ModelHandle:
        est = self._make_estimator(spec, seed)
        pipe = Pipeline([("prep", build_tabular_preprocessor(X_example)), ("model", est)])
        return ModelHandle(obj=pipe, spec=spec)

    # ------------------------------------------------------------------ training
    def fit(self, handle: ModelHandle, X: pd.DataFrame, y: np.ndarray | None, ctx: FitContext) -> FitReport:
        pipe: Pipeline = handle.obj
        est = pipe.named_steps["model"]
        e = self.entries.get(handle.spec.estimator)
        if e is None:
            raise UnsupportedError("Uploaded models cannot be retrained; use evaluate/benchmark.")
        if ctx.threads is not None and "n_jobs" in est.get_params():
            est.set_params(n_jobs=ctx.threads)
        if handle.spec.task != Task.CLUSTERING and y is None:
            raise ConfigError("A target column is required for supervised training.")
        if ctx.epochs is not None:
            if not e.iterative:
                raise ConfigError(
                    f"{e.key} does not support epoch training; leave epochs empty to use its native fit."
                )
            return self._fit_epochs(handle, X, y, ctx)
        if ctx.should_stop():
            raise Cancelled("Cancelled before training started.")
        ctx.emit("progress", {"stage": "fit", "message": f"Fitting {e.key} (native fit)", "fraction": 0.0})
        if e.transductive:
            pipe.fit(X)
            handle.info["train_labels"] = pipe.named_steps["model"].labels_
        else:
            pipe.fit(X, y) if y is not None and handle.spec.task != Task.CLUSTERING else pipe.fit(X)
        handle.fitted = True
        history = self._native_history(est)
        for row in history:
            ctx.emit("epoch", row)
        notes = ["Native fit: the estimator ran its own optimisation loop."]
        if history:
            notes.append("Per-iteration losses reported by the estimator after fitting (loss_curve_).")
        # No checkpoint here: saving inside fit would be counted as training time; the caller saves the model.
        ckpts: list[str] = []
        ctx.emit("progress", {"stage": "fit", "message": "Fit complete", "fraction": 1.0})
        return FitReport(
            epochs_run=len(history) or 1,
            best_epoch=None,
            stopped_early=False,
            history=history,
            checkpoints=ckpts,
            notes=notes,
        )

    @staticmethod
    def _native_history(est: Any) -> list[dict[str, Any]]:
        curve = getattr(est, "loss_curve_", None)
        if not curve:
            return []
        vals = getattr(est, "validation_scores_", None) or []
        return [
            {
                "epoch": i + 1,
                "train_loss": float(v),
                "val_score": float(vals[i]) if i < len(vals) else None,
                "source": "estimator.loss_curve_",
            }
            for i, v in enumerate(curve)
        ]

    def _loss(
        self, est: Any, task: Task, Xt: Any, y: np.ndarray | None, classes: np.ndarray | None
    ) -> tuple[str, float]:
        if task == Task.CLASSIFICATION:
            assert y is not None
            if hasattr(est, "predict_proba"):
                try:
                    return "log_loss", float(skm.log_loss(y, est.predict_proba(Xt), labels=classes))
                except (AttributeError, ValueError):
                    pass
            return "error_rate", float(1.0 - skm.accuracy_score(y, est.predict(Xt)))
        if task == Task.REGRESSION:
            assert y is not None
            return "mse", float(skm.mean_squared_error(y, est.predict(Xt)))
        return "inertia_per_sample", float(-est.score(Xt) / max(1, len(Xt)))

    def _fit_epochs(
        self, handle: ModelHandle, X: pd.DataFrame, y: np.ndarray | None, ctx: FitContext
    ) -> FitReport:
        task = handle.spec.task
        pipe: Pipeline = handle.obj
        start_epoch = 1
        history: list[dict[str, Any]] = []
        notes: list[str] = []
        if ctx.resume_from is not None:
            resumed = self.load(ctx.resume_from, handle.spec, trust=False)
            pipe = resumed.obj
            meta_path = ctx.resume_from.with_suffix(".json")
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
            start_epoch = int(meta.get("epoch", 0)) + 1
            history = list(meta.get("history", []))
            notes.append(f"Resumed from checkpoint {ctx.resume_from.name} at epoch {start_epoch}.")
            prep = pipe.named_steps["prep"]
        else:
            prep = pipe.named_steps["prep"].fit(X, y)
        est = pipe.named_steps["model"]
        if "early_stopping" in est.get_params() and est.get_params()["early_stopping"]:
            est.set_params(early_stopping=False)
            notes.append(
                "Estimator-internal early_stopping disabled; platform early stopping is used instead."
            )
        if est.get_params().get("solver") == "lbfgs":
            raise ConfigError("solver='lbfgs' does not support epoch training; use 'adam' or 'sgd'.")
        # Keep the transformer's pandas output so feature names stay consistent between partial_fit and predict.
        Xt = prep.transform(X).astype(float)
        Xv = prep.transform(ctx.X_val).astype(float) if ctx.X_val is not None and len(ctx.X_val) else None
        yv = ctx.y_val if Xv is not None else None
        classes = np.unique(y) if task == Task.CLASSIFICATION and y is not None else None
        rng = np.random.default_rng(ctx.seed)
        bs = ctx.batch_size or len(Xt)
        stopper = EarlyStopping(ctx.patience, ctx.min_delta)
        best_est: Any = None
        checkpoints: list[str] = []
        stopped_early = False
        assert ctx.epochs is not None
        last_epoch = start_epoch - 1
        if ctx.early_stopping and Xv is None:
            raise ConfigError("Early stopping needs a validation split (set split.val_size > 0).")
        for epoch in range(start_epoch, ctx.epochs + 1):
            order = rng.permutation(len(Xt))
            for b in range(0, len(order), bs):
                if ctx.should_stop():
                    raise Cancelled(f"Cancelled during epoch {epoch}.")
                idx = order[b : b + bs]
                if task == Task.CLUSTERING:
                    est.partial_fit(Xt.iloc[idx])
                elif task == Task.CLASSIFICATION and not hasattr(est, "classes_"):
                    assert y is not None
                    est.partial_fit(Xt.iloc[idx], y[idx], classes=classes)
                else:
                    assert y is not None
                    est.partial_fit(Xt.iloc[idx], y[idx])
            loss_name, train_loss = self._loss(est, task, Xt, y, classes)
            row: dict[str, Any] = {"epoch": epoch, "loss_name": loss_name, "train_loss": train_loss}
            monitored = train_loss
            if Xv is not None:
                _, val_loss = self._loss(est, task, Xv, yv, classes)
                row["val_loss"] = val_loss
                monitored = val_loss
            improved = stopper.update(epoch, monitored)
            if improved:
                best_est = copy.deepcopy(est)
            row["best"] = improved
            history.append(row)
            ctx.emit("epoch", {**row, "epochs_total": ctx.epochs})
            ctx.emit(
                "progress",
                {"stage": "train", "fraction": epoch / ctx.epochs, "message": f"epoch {epoch}/{ctx.epochs}"},
            )
            last_epoch = epoch
            if ctx.checkpoint_dir is not None and ctx.checkpoint_every and epoch % ctx.checkpoint_every == 0:
                checkpoints.append(
                    self._checkpoint(
                        prep, est, handle.spec, ctx.checkpoint_dir, f"epoch_{epoch}", epoch, history
                    )
                )
            if ctx.early_stopping and stopper.should_stop:
                stopped_early = True
                notes.append(
                    f"Early stopping after epoch {epoch} (no improvement for {ctx.patience} epochs)."
                )
                break
        if ctx.early_stopping and best_est is not None:
            est = best_est
            notes.append(f"Restored best weights from epoch {stopper.best_epoch}.")
        handle.obj = Pipeline([("prep", prep), ("model", est)])
        handle.fitted = True
        if ctx.checkpoint_dir is not None:
            checkpoints.append(
                self._checkpoint(prep, est, handle.spec, ctx.checkpoint_dir, "final", last_epoch, history)
            )
        return FitReport(
            epochs_run=last_epoch - start_epoch + 1,
            best_epoch=stopper.best_epoch,
            stopped_early=stopped_early,
            history=history,
            checkpoints=checkpoints,
            notes=notes,
        )

    def _checkpoint(
        self,
        prep: Any,
        est: Any,
        spec: ModelSpec,
        d: Path,
        name: str,
        epoch: int,
        history: list[dict[str, Any]],
    ) -> str:
        d.mkdir(parents=True, exist_ok=True)
        path = self.save(
            ModelHandle(Pipeline([("prep", prep), ("model", est)]), spec, fitted=True), d / f"{name}.skops"
        )
        (d / f"{name}.json").write_text(json.dumps({"epoch": epoch, "history": history}), encoding="utf-8")
        return str(path)

    # ------------------------------------------------------------------ inference
    def _features_for(self, handle: ModelHandle, X: pd.DataFrame) -> pd.DataFrame | np.ndarray:
        obj = handle.obj
        names = getattr(obj, "feature_names_in_", None)
        if names is not None:
            missing = [c for c in names if c not in X.columns]
            if missing:
                raise ConfigError(f"Model expects columns that the dataset lacks: {missing[:10]}")
            return X[list(names)]
        if isinstance(obj, Pipeline):
            return X
        n_in = getattr(obj, "n_features_in_", None)
        if n_in is not None and n_in != X.shape[1]:
            raise ConfigError(f"Model expects {n_in} features, dataset provides {X.shape[1]}.")
        return X.to_numpy()

    def predict(self, handle: ModelHandle, X: pd.DataFrame) -> np.ndarray:
        if not hasattr(handle.obj, "predict"):
            raise UnsupportedError(f"{type(handle.obj).__name__} cannot predict on new data (transductive).")
        return np.asarray(handle.obj.predict(self._features_for(handle, X)))

    def predict_proba(self, handle: ModelHandle, X: pd.DataFrame) -> np.ndarray | None:
        if not hasattr(handle.obj, "predict_proba"):
            return None
        try:
            return np.asarray(handle.obj.predict_proba(self._features_for(handle, X)))
        except (AttributeError, NotImplementedError):
            return None

    def classes(self, handle: ModelHandle) -> list[Any] | None:
        c = getattr(handle.obj, "classes_", None)
        return list(c) if c is not None else None

    # ------------------------------------------------------------------ persistence
    def save(self, handle: ModelHandle, path: Path) -> Path:
        import skops.io as sio

        path.parent.mkdir(parents=True, exist_ok=True)
        sio.dump(handle.obj, path)
        return path

    def inspect_artifact(self, path: Path) -> dict[str, Any]:
        suffix = path.suffix.lower()
        if suffix in _PICKLE_SUFFIXES:
            return {
                "format": "pickle",
                "requires_trust": True,
                "untrusted_types": ["<opaque pickle stream>"],
                "warning": "Pickle/joblib files can execute arbitrary code when loaded.",
            }
        if suffix != ".skops":
            raise UnsupportedError(
                f"Unsupported scikit-learn artifact '{suffix}'. Use .skops (or trusted .pkl/.joblib)."
            )
        if not zipfile.is_zipfile(path):
            raise UntrustedModelError("File is not a valid skops archive.")
        import skops.io as sio

        try:
            types = sio.get_untrusted_types(file=path)
        except Exception as exc:
            raise UntrustedModelError(f"Could not read skops archive: {exc}") from exc
        untrusted = [t for t in types if not _is_trusted_type(t) and t not in self.trusted_types]
        return {"format": "skops", "requires_trust": bool(untrusted), "untrusted_types": untrusted}

    def load(self, path: Path, spec: ModelSpec, trust: bool = False) -> ModelHandle:
        info = self.inspect_artifact(path)
        if info["format"] == "pickle":
            if not trust:
                raise UntrustedModelError(
                    "Refusing to load a pickle/joblib file without explicit trust (it can execute arbitrary code)."
                )
            if path.suffix.lower() == ".joblib":
                import joblib

                obj = joblib.load(path)
            else:
                with path.open("rb") as fh:
                    obj = pickle.load(fh)  # noqa: S301 - explicitly trusted by the user, recorded in DB
        else:
            import skops.io as sio

            if info["untrusted_types"] and not trust:
                raise UntrustedModelError(
                    f"Artifact contains types outside the allow-list: {info['untrusted_types'][:10]}"
                )
            all_types = sio.get_untrusted_types(file=path)
            obj = sio.load(path, trusted=all_types if (trust or not info["untrusted_types"]) else None)
        if not isinstance(obj, BaseEstimator):
            raise UnsupportedError(f"Loaded object is {type(obj).__name__}, not a scikit-learn estimator.")
        return ModelHandle(
            obj=obj, spec=spec, fitted=True, info={"loaded_from": str(path), "format": info["format"]}
        )

    # ------------------------------------------------------------------ metadata
    def describe(self, handle: ModelHandle) -> dict[str, Any]:
        obj = handle.obj
        est = obj.steps[-1][1] if isinstance(obj, Pipeline) else obj
        params = {
            k: v
            for k, v in est.get_params(deep=False).items()
            if isinstance(v, str | int | float | bool | type(None) | list | tuple)
        }
        return {
            "framework": self.framework,
            "class": f"{type(est).__module__}.{type(est).__name__}",
            "params": {k: list(v) if isinstance(v, tuple) else v for k, v in params.items()},
            "pipeline": [name for name, _ in obj.steps] if isinstance(obj, Pipeline) else None,
            "n_features_in": int(getattr(obj, "n_features_in_", 0)) or None,
            "parameters": count_learned_parameters(obj) if handle.fitted else None,
            "device": handle.device.value,
        }
