"""PyTorch adapter: tabular MLPs on CPU, Apple GPU (MPS) or CUDA.

* Placement is verified (a parameter's device is checked after ``.to(device)``); the job reports
  the device actually used.
* If the GPU raises an unsupported-operation error, training falls back to CPU and says so.
* On an out-of-memory error the batch size is halved and the epoch retried (down to 1).
* Artifacts are a zip of ``prep.skops`` (allow-listed sklearn preprocessing), ``net.pt``
  (tensors only, loaded with ``weights_only=True``) and ``meta.json``. No pickle of code.
``torch`` is imported lazily so scikit-learn jobs never pay for it.
"""

from __future__ import annotations

import gc
import importlib.util
import io
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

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
from mpa.engine.adapters.sklearn_adapter import _is_trusted_type
from mpa.engine.data.preprocess import build_tabular_preprocessor
from mpa.engine.training.trainer import EarlyStopping
from mpa.engine.types import (
    Cancelled,
    ConfigError,
    ResourceError,
    Task,
    UnsupportedError,
    UntrustedModelError,
)

CATALOGUE: dict[str, tuple[Task, str]] = {
    "TorchMLPClassifier": (Task.CLASSIFICATION, "Feed-forward network (PyTorch), cross-entropy loss."),
    "TorchMLPRegressor": (
        Task.REGRESSION,
        "Feed-forward network (PyTorch), MSE loss on standardised target.",
    ),
}
DEFAULTS: dict[str, Any] = {
    "hidden_layers": [128, 64],
    "dropout": 0.1,
    "activation": "relu",
    "lr": 1e-3,
    "optimizer": "adam",
    "weight_decay": 0.0,
}
ACTIVATIONS = ("relu", "gelu", "tanh")
OPTIMIZERS = ("adam", "adamw", "sgd")
_MEMBERS = {"prep.skops", "net.pt", "meta.json"}
_PREDICT_BATCH = 4096
_MAX_UNPACKED = 2 * 2**30  # a small zip can unpack to far more than the upload limit


def _params(spec: ModelSpec) -> dict[str, Any]:
    p = {**DEFAULTS, **spec.params}
    unknown = sorted(set(p) - set(DEFAULTS))
    if unknown:
        raise ConfigError(f"Unknown parameter(s) for {spec.estimator}: {unknown}")
    hl = p["hidden_layers"]
    if (
        not isinstance(hl, list | tuple)
        or not 1 <= len(hl) <= 8
        or not all(isinstance(h, int) and 1 <= h <= 4096 for h in hl)
    ):
        raise ConfigError("hidden_layers must be 1-8 integers between 1 and 4096.")
    if not 0 <= float(p["dropout"]) < 0.9:
        raise ConfigError("dropout must be in [0, 0.9).")
    if p["activation"] not in ACTIVATIONS:
        raise ConfigError(f"activation must be one of {ACTIVATIONS}.")
    if p["optimizer"] not in OPTIMIZERS:
        raise ConfigError(f"optimizer must be one of {OPTIMIZERS}.")
    if not 0 < float(p["lr"]) <= 10 or float(p["weight_decay"]) < 0:
        raise ConfigError("lr must be in (0, 10] and weight_decay >= 0.")
    return p


def _build_net(n_in: int, n_out: int, p: dict[str, Any]) -> Any:
    import torch.nn as nn

    act = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh}[p["activation"]]
    layers: list[Any] = []
    width = n_in
    for h in p["hidden_layers"]:
        layers += [nn.Linear(width, h), act(), nn.Dropout(float(p["dropout"]))]
        width = h
    layers.append(nn.Linear(width, n_out))
    return nn.Sequential(*layers)


def _is_oom(exc: BaseException) -> bool:
    return "out of memory" in str(exc).lower()


def _is_unsupported_on_device(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return isinstance(exc, NotImplementedError) or ("mps" in msg and "not" in msg and "support" in msg)


class TorchAdapter(ModelAdapter):
    framework = "pytorch"
    display_name = "PyTorch"
    artifact_suffix = ".zip"
    artifact_format = "mpa-torch"

    @classmethod
    def availability(cls) -> tuple[bool, str | None]:
        if importlib.util.find_spec("torch") is None:
            return False, "torch is not installed (pip install -e '.[torch]')"
        return True, None

    # ------------------------------------------------------------------ capabilities
    @staticmethod
    def _devices() -> tuple[DeviceKind, ...]:
        import torch

        devs = [DeviceKind.CPU]
        if torch.backends.mps.is_available():
            devs.append(DeviceKind.MPS)
        if torch.cuda.is_available():
            devs.append(DeviceKind.CUDA)
        return tuple(devs)

    def _caps(self, task: Task) -> Capabilities:
        return Capabilities(
            trainable=True,
            iterative=True,
            fine_tunable=True,
            inference=True,
            proba=task == Task.CLASSIFICATION,
            tasks=(task,),
            devices=self._devices(),
            save_formats=(self.artifact_format,),
            load_formats=(self.artifact_format,),
        )

    def catalogue(self) -> list[CatalogueEntry]:
        return [CatalogueEntry(k, k, t, d, dict(DEFAULTS), self._caps(t)) for k, (t, d) in CATALOGUE.items()]

    def capabilities(self, spec: ModelSpec) -> Capabilities:
        return self._caps(CATALOGUE[spec.estimator][0] if spec.estimator in CATALOGUE else spec.task)

    def validate_spec(self, spec: ModelSpec) -> None:
        if spec.estimator not in CATALOGUE:
            raise UnsupportedError(
                f"Unknown PyTorch model '{spec.estimator}'. Available: {sorted(CATALOGUE)}"
            )
        if CATALOGUE[spec.estimator][0] != spec.task:
            raise ConfigError(
                f"{spec.estimator} is a {CATALOGUE[spec.estimator][0].value} model, not {spec.task.value}."
            )
        _params(spec)

    def hyperparams_from_training(
        self, spec: ModelSpec, learning_rate: float | None, optimizer: str | None, loss: str | None
    ) -> dict[str, Any]:
        if loss is not None:
            raise ConfigError("The loss is fixed for PyTorch MLPs (cross-entropy / MSE).")
        out: dict[str, Any] = {}
        if learning_rate is not None:
            out["lr"] = learning_rate
        if optimizer is not None:
            out["optimizer"] = optimizer
        return out

    # ------------------------------------------------------------------ construction / device
    def create(self, spec: ModelSpec, X_example: pd.DataFrame, seed: int | None = None) -> ModelHandle:
        self.validate_spec(spec)
        obj = {
            "prep": build_tabular_preprocessor(X_example),
            "net": None,
            "classes": None,
            "y_mean": 0.0,
            "y_std": 1.0,
            "n_in": None,
            "params": _params(spec),
        }
        return ModelHandle(obj=obj, spec=spec, info={"seed": seed or 0})

    def _place(self, handle: ModelHandle) -> Any:
        """Move the network to ``handle.device`` and verify where it actually is."""
        import torch

        dev = torch.device(handle.device.value)
        net = handle.obj["net"].to(dev)
        handle.obj["net"] = net
        actual = next(net.parameters()).device.type
        handle.info["device_verified"] = actual == handle.device.value
        if not handle.info["device_verified"]:
            raise ResourceError(f"Requested {handle.device.value} but parameters are on {actual}.")
        return dev

    def _fallback_to_cpu(self, handle: ModelHandle, exc: BaseException, notes: list[str], where: str) -> None:
        notes.append(
            f"{handle.device.value.upper()} could not run this model ({type(exc).__name__}: "
            f"{str(exc)[:200]}); fell back to CPU {where}."
        )
        handle.info["fallback_from"] = handle.device.value
        handle.device = DeviceKind.CPU
        self._place(handle)

    # ------------------------------------------------------------------ training
    def _step(self, net: Any, opt: Any, loss_fn: Any, xb: Any, yb: Any) -> float:
        """One optimisation step (separate so tests can inject device errors)."""
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(net(xb), yb)
        loss.backward()
        opt.step()
        return float(loss.detach())

    def _make_opt(self, net: Any, p: dict[str, Any]) -> Any:
        import torch

        cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW, "sgd": torch.optim.SGD}[p["optimizer"]]
        return cls(net.parameters(), lr=float(p["lr"]), weight_decay=float(p["weight_decay"]))

    def _eval_loss(self, handle: ModelHandle, X: np.ndarray, y: np.ndarray, loss_fn: Any) -> float:
        import torch

        net, dev = handle.obj["net"], torch.device(handle.device.value)
        net.eval()
        total, n = 0.0, 0
        with torch.no_grad():
            for b in range(0, len(X), _PREDICT_BATCH):
                xb = torch.from_numpy(X[b : b + _PREDICT_BATCH]).to(dev)
                yb = torch.from_numpy(y[b : b + _PREDICT_BATCH]).to(dev)
                total += float(loss_fn(net(xb), yb)) * len(xb)
                n += len(xb)
        net.train()
        return total / max(n, 1)

    def _targets(self, handle: ModelHandle, y: np.ndarray) -> np.ndarray:
        o = handle.obj
        if handle.spec.task == Task.CLASSIFICATION:
            idx = np.searchsorted(o["classes"], y)
            if np.any(idx >= len(o["classes"])) or np.any(
                o["classes"][np.minimum(idx, len(o["classes"]) - 1)] != y
            ):
                raise ConfigError("Validation labels contain classes not present in the training split.")
            return idx.astype(np.int64)
        return ((y.astype(np.float64) - o["y_mean"]) / o["y_std"]).astype(np.float32).reshape(-1, 1)

    def fit(self, handle: ModelHandle, X: pd.DataFrame, y: np.ndarray | None, ctx: FitContext) -> FitReport:
        import torch

        if y is None:
            raise ConfigError("A target column is required for supervised training.")
        o, task = handle.obj, handle.spec.task
        p = o["params"]
        torch.manual_seed(ctx.seed)
        if ctx.threads is not None:
            torch.set_num_threads(ctx.threads)
        notes: list[str] = []
        history: list[dict[str, Any]] = []
        start_epoch = 1
        if ctx.resume_from is not None:
            resumed = self.load(ctx.resume_from, handle.spec)
            handle.obj = o = resumed.obj
            meta = (
                json.loads(ctx.resume_from.with_suffix(".json").read_text(encoding="utf-8"))
                if ctx.resume_from.with_suffix(".json").exists()
                else {}
            )
            start_epoch, history = int(meta.get("epoch", 0)) + 1, list(meta.get("history", []))
            notes.append(f"Resumed from checkpoint {ctx.resume_from.name} at epoch {start_epoch}.")
        else:
            o["prep"].fit(X, y)
            if task == Task.CLASSIFICATION:
                o["classes"] = np.unique(y)
                if len(o["classes"]) < 2:
                    raise ConfigError("Classification needs at least 2 classes in the training split.")
            else:
                o["y_mean"], o["y_std"] = float(np.mean(y)), float(np.std(y) or 1.0)
        # np.array copies: pandas 3 hands out read-only arrays, which torch.from_numpy warns about.
        Xt = np.array(o["prep"].transform(X), dtype=np.float32)
        yt = self._targets(handle, np.asarray(y))
        o["n_in"] = Xt.shape[1]
        if o["net"] is None:
            o["net"] = _build_net(Xt.shape[1], len(o["classes"]) if task == Task.CLASSIFICATION else 1, p)
        Xv = yv = None
        if ctx.X_val is not None and len(ctx.X_val):
            Xv, yv = (
                np.array(o["prep"].transform(ctx.X_val), dtype=np.float32),
                self._targets(handle, np.asarray(ctx.y_val)),
            )
        if ctx.early_stopping and Xv is None:
            raise ConfigError("Early stopping needs a validation split (set split.val_size > 0).")
        loss_fn = torch.nn.CrossEntropyLoss() if task == Task.CLASSIFICATION else torch.nn.MSELoss()

        dev = self._place(handle)
        opt = self._make_opt(o["net"], p)
        epochs = ctx.epochs or 20
        bs = min(ctx.batch_size or 256, len(Xt))
        if ctx.epochs is None:
            notes.append("No epochs given: trained for the default 20 epochs.")
        rng = np.random.default_rng(ctx.seed)
        stopper = EarlyStopping(ctx.patience, ctx.min_delta)
        best_state: dict[str, Any] | None = None
        checkpoints: list[str] = []
        stopped_early = False
        last_epoch = start_epoch - 1
        o["net"].train()
        for epoch in range(start_epoch, epochs + 1):
            order = rng.permutation(len(Xt))
            while True:  # retried after a device fallback or a batch-size reduction
                try:
                    batch_losses = []
                    for b in range(0, len(order), bs):
                        if ctx.should_stop():
                            raise Cancelled(f"Cancelled during epoch {epoch}.")
                        idx = order[b : b + bs]
                        xb = torch.from_numpy(Xt[idx]).to(dev)
                        yb = torch.from_numpy(yt[idx]).to(dev)
                        batch_losses.append(self._step(o["net"], opt, loss_fn, xb, yb))
                    break
                except Cancelled:
                    raise
                except (RuntimeError, NotImplementedError) as exc:
                    if _is_oom(exc):
                        if bs == 1:
                            raise ResourceError("Out of memory even with batch size 1.") from exc
                        bs = max(1, bs // 2)
                        notes.append(
                            f"Out of memory at epoch {epoch}; batch size reduced to {bs} and epoch retried."
                        )
                        if handle.device == DeviceKind.MPS:
                            torch.mps.empty_cache()
                        continue
                    if handle.device != DeviceKind.CPU and _is_unsupported_on_device(exc):
                        self._fallback_to_cpu(handle, exc, notes, f"at epoch {epoch}")
                        dev = torch.device("cpu")
                        opt = self._make_opt(o["net"], p)
                        notes.append("Optimizer state was reset by the device change.")
                        continue
                    raise
            row: dict[str, Any] = {
                "epoch": epoch,
                "loss_name": "cross_entropy" if task == Task.CLASSIFICATION else "mse_standardised",
                "train_loss": float(np.mean(batch_losses)),
                "batch_size": bs,
                "device": handle.device.value,
            }
            monitored = row["train_loss"]
            if Xv is not None:
                row["val_loss"] = self._eval_loss(handle, Xv, yv, loss_fn)  # type: ignore[arg-type]
                monitored = row["val_loss"]
            improved = stopper.update(epoch, monitored)
            if improved:
                best_state = {k: v.detach().to("cpu").clone() for k, v in o["net"].state_dict().items()}
            row["best"] = improved
            history.append(row)
            ctx.emit("epoch", {**row, "epochs_total": epochs})
            ctx.emit(
                "progress",
                {"stage": "train", "fraction": epoch / epochs, "message": f"epoch {epoch}/{epochs}"},
            )
            last_epoch = epoch
            if ctx.checkpoint_dir is not None and ctx.checkpoint_every and epoch % ctx.checkpoint_every == 0:
                checkpoints.append(
                    self._checkpoint(handle, ctx.checkpoint_dir, f"epoch_{epoch}", epoch, history)
                )
            if ctx.early_stopping and stopper.should_stop:
                stopped_early = True
                notes.append(
                    f"Early stopping after epoch {epoch} (no improvement for {ctx.patience} epochs)."
                )
                break
        if ctx.early_stopping and best_state is not None:
            o["net"].load_state_dict(best_state)
            notes.append(f"Restored best weights from epoch {stopper.best_epoch}.")
        o["net"].eval()
        handle.fitted = True
        if handle.device == DeviceKind.MPS:
            handle.info["mps_driver_allocated_bytes"] = int(torch.mps.driver_allocated_memory())
        if ctx.checkpoint_dir is not None and ctx.checkpoint_every:
            checkpoints.append(self._checkpoint(handle, ctx.checkpoint_dir, "final", last_epoch, history))
        return FitReport(
            epochs_run=last_epoch - start_epoch + 1,
            best_epoch=stopper.best_epoch,
            stopped_early=stopped_early,
            history=history,
            checkpoints=checkpoints,
            notes=notes,
        )

    def _checkpoint(
        self, handle: ModelHandle, d: Path, name: str, epoch: int, history: list[dict[str, Any]]
    ) -> str:
        d.mkdir(parents=True, exist_ok=True)
        path = self.save(handle, d / f"{name}{self.artifact_suffix}")
        path.with_suffix(".json").write_text(
            json.dumps({"epoch": epoch, "history": history}), encoding="utf-8"
        )
        return str(path)

    # ------------------------------------------------------------------ inference
    def _forward(self, handle: ModelHandle, X: pd.DataFrame) -> np.ndarray:
        import torch

        o = handle.obj
        if o["net"] is None:
            raise ConfigError("Model has not been trained.")
        if next(o["net"].parameters()).device.type != handle.device.value:
            self._place(handle)
        dev = torch.device(handle.device.value)
        missing = [c for c in o["prep"].feature_names_in_ if c not in X.columns]
        if missing:
            raise ConfigError(f"Model expects columns that the dataset lacks: {missing[:10]}")
        Xt = np.array(o["prep"].transform(X), dtype=np.float32)
        if Xt.shape[1] != o["n_in"]:
            raise ConfigError(f"Model expects {o['n_in']} transformed features, got {Xt.shape[1]}.")
        outs = []
        with torch.no_grad():
            for b in range(0, len(Xt), _PREDICT_BATCH):
                outs.append(o["net"](torch.from_numpy(Xt[b : b + _PREDICT_BATCH]).to(dev)).cpu().numpy())
        return np.concatenate(outs) if outs else np.empty((0, 1), dtype=np.float32)

    def predict(self, handle: ModelHandle, X: pd.DataFrame) -> np.ndarray:
        out = self._forward(handle, X)
        o = handle.obj
        if handle.spec.task == Task.CLASSIFICATION:
            return np.asarray(o["classes"][np.argmax(out, axis=1)])
        return out[:, 0].astype(np.float64) * o["y_std"] + o["y_mean"]

    def predict_proba(self, handle: ModelHandle, X: pd.DataFrame) -> np.ndarray | None:
        if handle.spec.task != Task.CLASSIFICATION:
            return None
        z = self._forward(handle, X).astype(np.float64)
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def classes(self, handle: ModelHandle) -> list[Any] | None:
        c = handle.obj["classes"]
        return list(c) if c is not None else None

    # ------------------------------------------------------------------ persistence
    def save(self, handle: ModelHandle, path: Path) -> Path:
        import skops.io as sio
        import torch

        o = handle.obj
        buf = io.BytesIO()
        torch.save({k: v.detach().to("cpu") for k, v in o["net"].state_dict().items()}, buf)
        classes = o["classes"].tolist() if o["classes"] is not None else None
        meta = {
            "format_version": 1,
            "estimator": handle.spec.estimator,
            "task": handle.spec.task.value,
            "params": o["params"],
            "n_in": o["n_in"],
            "classes": classes,
            "y_mean": o["y_mean"],
            "y_std": o["y_std"],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("prep.skops", sio.dumps(o["prep"]))
            z.writestr("net.pt", buf.getvalue())
            z.writestr("meta.json", json.dumps(meta))
        return path

    def inspect_artifact(self, path: Path) -> dict[str, Any]:
        import skops.io as sio

        if not zipfile.is_zipfile(path):
            raise UntrustedModelError("Not a valid PyTorch model archive.")
        with zipfile.ZipFile(path) as z:
            names = set(z.namelist())
            if names != _MEMBERS:
                raise UntrustedModelError(f"Unexpected archive contents: {sorted(names)}")
            if sum(i.file_size for i in z.infolist()) > _MAX_UNPACKED:
                raise UntrustedModelError("The archive unpacks to more than 2 GiB.")
            untrusted = [
                t for t in sio.get_untrusted_types(data=z.read("prep.skops")) if not _is_trusted_type(t)
            ]
        return {
            "format": self.artifact_format,
            "requires_trust": bool(untrusted),
            "untrusted_types": untrusted,
        }

    def load(self, path: Path, spec: ModelSpec, trust: bool = False) -> ModelHandle:
        import skops.io as sio
        import torch

        info = self.inspect_artifact(path)
        if info["untrusted_types"] and not trust:
            raise UntrustedModelError(
                f"Artifact contains types outside the allow-list: {info['untrusted_types'][:10]}"
            )
        with zipfile.ZipFile(path) as z:
            meta = json.loads(z.read("meta.json"))
            prep_bytes = z.read("prep.skops")
            state = torch.load(io.BytesIO(z.read("net.pt")), weights_only=True, map_location="cpu")
        prep = sio.loads(prep_bytes, trusted=sio.get_untrusted_types(data=prep_bytes))
        n_out = len(meta["classes"]) if meta["classes"] is not None else 1
        net = _build_net(meta["n_in"], n_out, meta["params"])
        net.load_state_dict(state)
        net.eval()
        obj = {
            "prep": prep,
            "net": net,
            "classes": np.asarray(meta["classes"]) if meta["classes"] is not None else None,
            "y_mean": meta["y_mean"],
            "y_std": meta["y_std"],
            "n_in": meta["n_in"],
            "params": meta["params"],
        }
        return ModelHandle(
            obj=obj, spec=spec, fitted=True, info={"loaded_from": str(path), "format": self.artifact_format}
        )

    # ------------------------------------------------------------------ metadata / cleanup
    def describe(self, handle: ModelHandle) -> dict[str, Any]:
        o = handle.obj
        n = sum(int(t.numel()) for t in o["net"].parameters()) if o["net"] is not None else None
        return {
            "framework": self.framework,
            "class": f"torch.nn.Sequential ({handle.spec.estimator})",
            "params": o["params"],
            "n_features_in": o["n_in"],
            "parameters": {
                "learned_parameters": n,
                "tree_nodes": None,
                "kind": "measured" if n else "unavailable",
                "basis": "sum of tensor elements",
            },
            "device": handle.device.value,
            "device_verified": handle.info.get("device_verified"),
            "fallback_from": handle.info.get("fallback_from"),
            "mps_driver_allocated_bytes": handle.info.get("mps_driver_allocated_bytes"),
        }

    def release(self, handle: ModelHandle) -> None:
        handle.obj["net"] = None
        gc.collect()
        if handle.device == DeviceKind.MPS:
            import torch

            torch.mps.empty_cache()
