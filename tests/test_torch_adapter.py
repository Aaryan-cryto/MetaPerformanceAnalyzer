"""PyTorch adapter: real training on CPU and Apple GPU (MPS), safe persistence, fallbacks.

Two tests inject a fault into one training step (marked INJECTED FAULT) because unsupported-op
and out-of-memory errors cannot be triggered on demand on real hardware; everything else is real.
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from mpa.engine.adapters.base import DeviceKind, FitContext, ModelSpec
from mpa.engine.adapters.registry import get_adapter
from mpa.engine.adapters.torch_adapter import TorchAdapter
from mpa.engine.jobs.runner import select_device
from mpa.engine.jobs.spec import DevicePref
from mpa.engine.types import (
    Cancelled,
    ConfigError,
    ResourceError,
    Task,
    UnsupportedError,
    UntrustedModelError,
)

MPS = torch.backends.mps.is_available()
DEVICES = [DeviceKind.CPU] + ([DeviceKind.MPS] if MPS else [])
CLS = ModelSpec("pytorch", "TorchMLPClassifier", Task.CLASSIFICATION)


@pytest.fixture
def adapter() -> TorchAdapter:
    a = get_adapter("pytorch")
    assert isinstance(a, TorchAdapter)
    return a


def _ctx(**kw: Any) -> FitContext:
    base: dict[str, Any] = {
        "X_val": None,
        "y_val": None,
        "seed": 0,
        "emit": lambda t, p: None,
        "should_stop": lambda: False,
    }
    base.update(kw)
    return FitContext(**base)


def _split(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    X, y = df.drop(columns=["target"]), df["target"].to_numpy()
    return X.iloc[:400], y[:400], X.iloc[400:], y[400:]


@pytest.mark.parametrize("device", DEVICES, ids=lambda d: d.value)
def test_trains_on_device_and_verifies_placement(
    adapter: TorchAdapter, breast_cancer_df: pd.DataFrame, device: DeviceKind, tmp_path: Path
) -> None:
    Xtr, ytr, Xte, yte = _split(breast_cancer_df)
    h = adapter.create(CLS, Xtr, seed=0)
    h.device = device
    rep = adapter.fit(h, Xtr, ytr, _ctx(epochs=30))
    assert h.info["device_verified"] is True
    assert next(h.obj["net"].parameters()).device.type == device.value
    assert rep.epochs_run == 30 and all(r["device"] == device.value for r in rep.history)
    assert (adapter.predict(h, Xte) == yte).mean() > 0.9
    proba = adapter.predict_proba(h, Xte)
    assert proba is not None and np.allclose(proba.sum(axis=1), 1)
    # 30 inputs -> 128 -> 64 -> 2 outputs, weights + biases
    assert (
        adapter.describe(h)["parameters"]["learned_parameters"] == 30 * 128 + 128 + 128 * 64 + 64 + 64 * 2 + 2
    )
    p = adapter.save(h, tmp_path / "m.zip")
    assert adapter.inspect_artifact(p) == {
        "format": "mpa-torch",
        "requires_trust": False,
        "untrusted_types": [],
    }
    h2 = adapter.load(p, CLS)
    h2.device = device
    np.testing.assert_allclose(adapter.predict_proba(h2, Xte), proba, atol=1e-5)


def test_regression(adapter: TorchAdapter, diabetes_df: pd.DataFrame) -> None:
    X, y = diabetes_df.drop(columns=["target"]), diabetes_df["target"].to_numpy()
    spec = ModelSpec("pytorch", "TorchMLPRegressor", Task.REGRESSION)
    h = adapter.create(spec, X, seed=0)
    adapter.fit(h, X.iloc[:350], y[:350], _ctx(epochs=100))
    from sklearn.metrics import r2_score

    assert r2_score(y[350:], adapter.predict(h, X.iloc[350:])) > 0.3
    assert adapter.predict_proba(h, X.iloc[350:]) is None


def test_same_seed_same_model_on_cpu(adapter: TorchAdapter, breast_cancer_df: pd.DataFrame) -> None:
    Xtr, ytr, Xte, _ = _split(breast_cancer_df)
    outs = []
    for _ in range(2):
        h = adapter.create(CLS, Xtr, seed=3)
        adapter.fit(h, Xtr, ytr, _ctx(epochs=5, seed=3))
        outs.append(adapter.predict_proba(h, Xte))
    np.testing.assert_array_equal(outs[0], outs[1])


def test_early_stopping_checkpoint_and_resume(
    adapter: TorchAdapter, breast_cancer_df: pd.DataFrame, tmp_path: Path
) -> None:
    Xtr, ytr, Xva, yva = _split(breast_cancer_df)
    h = adapter.create(CLS, Xtr, seed=0)
    rep = adapter.fit(
        h,
        Xtr,
        ytr,
        _ctx(
            X_val=Xva,
            y_val=yva,
            epochs=300,
            early_stopping=True,
            patience=3,
            checkpoint_dir=tmp_path,
            checkpoint_every=2,
        ),
    )
    assert rep.stopped_early and rep.best_epoch is not None and rep.epochs_run < 300
    assert any("Restored best weights" in n for n in rep.notes)
    first = sorted(tmp_path.glob("epoch_*.zip"))[0]
    start = int(first.stem.split("_")[1])
    h2 = adapter.create(CLS, Xtr, seed=0)
    rep2 = adapter.fit(h2, Xtr, ytr, _ctx(epochs=start + 3, resume_from=first))
    assert rep2.epochs_run == 3 and rep2.history[-1]["epoch"] == start + 3


def test_cancellation(adapter: TorchAdapter, breast_cancer_df: pd.DataFrame) -> None:
    Xtr, ytr, _, _ = _split(breast_cancer_df)
    calls = {"n": 0}

    def stop() -> bool:
        calls["n"] += 1
        return calls["n"] > 3

    h = adapter.create(CLS, Xtr, seed=0)
    with pytest.raises(Cancelled):
        adapter.fit(h, Xtr, ytr, _ctx(epochs=100, batch_size=16, should_stop=stop))


@pytest.mark.skipif(not MPS, reason="needs an Apple GPU")
def test_unsupported_op_falls_back_to_cpu(
    adapter: TorchAdapter, breast_cancer_df: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    # INJECTED FAULT: the first training step raises the error MPS raises for an unsupported operator.
    real, state = TorchAdapter._step, {"raised": False}

    def flaky(self: TorchAdapter, *a: Any) -> float:
        if not state["raised"]:
            state["raised"] = True
            raise NotImplementedError(
                "The operator 'aten::foo' is not currently implemented for the MPS device"
            )
        return real(self, *a)

    monkeypatch.setattr(TorchAdapter, "_step", flaky)
    Xtr, ytr, Xte, yte = _split(breast_cancer_df)
    h = adapter.create(CLS, Xtr, seed=0)
    h.device = DeviceKind.MPS
    rep = adapter.fit(h, Xtr, ytr, _ctx(epochs=20))
    assert h.device == DeviceKind.CPU and h.info["fallback_from"] == "mps"
    assert next(h.obj["net"].parameters()).device.type == "cpu"
    assert any("fell back to CPU" in n for n in rep.notes)
    assert (adapter.predict(h, Xte) == yte).mean() > 0.9


def test_out_of_memory_halves_batch_size(
    adapter: TorchAdapter, breast_cancer_df: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    # INJECTED FAULT: steps with a batch larger than 64 rows raise the out-of-memory error.
    real = TorchAdapter._step

    def tight(self: TorchAdapter, net: Any, opt: Any, loss_fn: Any, xb: Any, yb: Any) -> float:
        if len(xb) > 64:
            raise RuntimeError("MPS backend out of memory (simulated)")
        return float(real(self, net, opt, loss_fn, xb, yb))

    monkeypatch.setattr(TorchAdapter, "_step", tight)
    Xtr, ytr, _, _ = _split(breast_cancer_df)
    h = adapter.create(CLS, Xtr, seed=0)
    rep = adapter.fit(h, Xtr, ytr, _ctx(epochs=3, batch_size=256))
    assert rep.history[-1]["batch_size"] == 64
    assert sum("batch size reduced" in n for n in rep.notes) == 2  # 256 -> 128 -> 64

    def always(self: TorchAdapter, *a: Any) -> float:
        raise RuntimeError("out of memory")

    monkeypatch.setattr(TorchAdapter, "_step", always)
    h = adapter.create(CLS, Xtr, seed=0)
    with pytest.raises(ResourceError, match="batch size 1"):
        adapter.fit(h, Xtr, ytr, _ctx(epochs=1, batch_size=4))


@pytest.mark.parametrize(
    ("params", "task", "msg"),
    [
        ({"hidden_layers": [0]}, Task.CLASSIFICATION, "hidden_layers"),
        ({"activation": "swish"}, Task.CLASSIFICATION, "activation"),
        ({"bogus": 1}, Task.CLASSIFICATION, "Unknown parameter"),
        ({}, Task.REGRESSION, "is a classification model"),
    ],
)
def test_invalid_specs(adapter: TorchAdapter, params: dict[str, Any], task: Task, msg: str) -> None:
    with pytest.raises(ConfigError, match=msg):
        adapter.validate_spec(ModelSpec("pytorch", "TorchMLPClassifier", task, params))
    with pytest.raises(UnsupportedError):
        adapter.validate_spec(ModelSpec("pytorch", "Nope", Task.CLASSIFICATION))
    with pytest.raises(ConfigError, match="loss is fixed"):
        adapter.hyperparams_from_training(CLS, None, None, "hinge")


def test_device_selection_is_honest(adapter: TorchAdapter) -> None:
    auto = select_device(adapter, CLS, DevicePref.AUTO)
    assert auto["used"] == ("mps" if MPS else "cpu")
    assert auto["verified"] is (not MPS)  # an accelerator only counts as verified after placement
    if not torch.cuda.is_available():
        with pytest.raises(ConfigError, match="'cuda' was requested"):
            select_device(adapter, CLS, DevicePref.CUDA)


def test_malicious_archives_are_rejected(
    adapter: TorchAdapter, breast_cancer_df: pd.DataFrame, tmp_path: Path
) -> None:
    Xtr, ytr, _, _ = _split(breast_cancer_df)
    h = adapter.create(CLS, Xtr, seed=0)
    adapter.fit(h, Xtr, ytr, _ctx(epochs=1))
    good = adapter.save(h, tmp_path / "m.zip")
    with zipfile.ZipFile(good) as z:
        parts = {n: z.read(n) for n in z.namelist()}

    extra = tmp_path / "extra.zip"
    with zipfile.ZipFile(extra, "w") as z:
        for n, b in parts.items():
            z.writestr(n, b)
        z.writestr("payload.py", b"import os")
    with pytest.raises(UntrustedModelError, match="Unexpected archive contents"):
        adapter.load(extra, CLS)

    class Evil:
        def __reduce__(self) -> tuple[Any, ...]:
            return (print, ("pwned",))

    buf = io.BytesIO()
    torch.save({"x": Evil()}, buf)
    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as z:
        z.writestr("prep.skops", parts["prep.skops"])
        z.writestr("meta.json", parts["meta.json"])
        z.writestr("net.pt", buf.getvalue())
    with pytest.raises(Exception, match=r"(?i)weights_only|unpickl"):  # refused, never executed
        adapter.load(evil, CLS)


@pytest.mark.slow
@pytest.mark.skipif(not MPS, reason="needs an Apple GPU")
def test_worker_job_runs_on_mps_and_reports_it(tmp_path: Path, breast_cancer_df: pd.DataFrame) -> None:
    data = tmp_path / "d.csv"
    breast_cancer_df.to_csv(data, index=False)
    spec = {
        "job_id": "t",
        "kind": "train",
        "task": "classification",
        "dataset": {"path": str(data), "target": "target"},
        "model": {"framework": "pytorch", "estimator": "TorchMLPClassifier"},
        "training": {"epochs": 10},
        "device": "mps",
        "benchmark": {"enabled": True, "repetitions": 5, "batch_sizes": [1, 64]},
        "output_dir": str(tmp_path / "out"),
    }
    (tmp_path / "s.json").write_text(json.dumps(spec))
    p = subprocess.run(
        [sys.executable, "-m", "mpa.engine.jobs.worker", str(tmp_path / "s.json")],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert p.returncode == 0, p.stdout[-2000:]
    res = json.loads((tmp_path / "out" / "result.json").read_text())
    assert res["device"] == {"requested": "mps", "used": "mps", "verified": True}
    assert res["environment"]["device"]["used"] == "mps"
    assert res["metrics"]["accuracy"]["value"] > 0.85
    assert res["benchmark"]["device"] == "mps" and res["benchmark"]["batches"][0]["latency_s"]["p50"] > 0
    assert res["model"]["mps_driver_allocated_bytes"] > 0
    assert (tmp_path / "out" / "model.zip").exists()
