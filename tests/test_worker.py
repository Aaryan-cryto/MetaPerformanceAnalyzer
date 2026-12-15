"""Worker subprocess: event protocol, exit codes, memory limit, cancellation, failures."""

from __future__ import annotations

import json
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from mpa.engine.jobs.events import parse_event

pytestmark = pytest.mark.slow


def _spec(tmp: Path, df: pd.DataFrame, **over: Any) -> Path:
    data = tmp / "data.csv"
    df.to_csv(data, index=False)
    spec: dict[str, Any] = {
        "job_id": "j1",
        "kind": "train",
        "task": "classification",
        "dataset": {"path": str(data), "target": "target"},
        "model": {"framework": "sklearn", "estimator": "LogisticRegression"},
        "benchmark": {"enabled": True, "repetitions": 3, "batch_sizes": [1, 16], "warmup": 1},
        "seed": 1,
        "output_dir": str(tmp / "out"),
    }
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(spec.get(k), dict):
            spec[k] = {**spec[k], **v}
        else:
            spec[k] = v
    p = tmp / "spec.json"
    p.write_text(json.dumps(spec))
    return p


def _run(spec: Path, timeout: float = 120) -> tuple[int, list[dict[str, Any]], str]:
    proc = subprocess.run(
        [sys.executable, "-m", "mpa.engine.jobs.worker", str(spec)],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    events = [e for e in (parse_event(line) for line in proc.stdout.splitlines()) if e]
    bad = [line for line in proc.stdout.splitlines() if line.strip() and parse_event(line) is None]
    assert not bad, f"non-protocol output on stdout: {bad[:3]}"
    return proc.returncode, events, proc.stderr


def test_successful_train_job(tmp_path: Path, breast_cancer_df: pd.DataFrame) -> None:
    code, events, _ = _run(_spec(tmp_path, breast_cancer_df))
    assert code == 0
    types = [e["type"] for e in events]
    assert types[0] == "status" and "result" in types and types[-1] == "status"
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
    result = next(e["payload"] for e in events if e["type"] == "result")
    assert result["metrics"]["accuracy"]["status"] == "ok" and result["metrics"]["accuracy"]["value"] > 0.9
    assert result["environment"]["dataset_fingerprint"] == result["data"]["fingerprint"]
    assert result["benchmark"]["batches"][0]["latency_s"]["kind"] == "measured"
    assert result["resources"]["peak_rss_bytes"] > 0
    assert (tmp_path / "out" / "model.skops").exists()
    assert json.loads((tmp_path / "out" / "result.json").read_text())["job_id"] == "j1"


def test_reproducibility_same_seed_same_metrics(tmp_path: Path, wine_df: pd.DataFrame) -> None:
    runs = []
    for i in range(2):
        d = tmp_path / str(i)
        d.mkdir()
        code, events, _ = _run(
            _spec(
                d,
                wine_df,
                model={"estimator": "RandomForestClassifier", "params": {"n_estimators": 30}},
                benchmark={"enabled": False},
            )
        )
        assert code == 0
        runs.append(next(e["payload"] for e in events if e["type"] == "result"))
    assert runs[0]["metrics"] == runs[1]["metrics"]
    assert runs[0]["data"]["split"] == runs[1]["data"]["split"]


def test_invalid_spec_exit_code(tmp_path: Path) -> None:
    p = tmp_path / "spec.json"
    p.write_text('{"kind": "nonsense"}')
    code, events, _ = _run(p)
    assert code == 2 and events[-1]["type"] == "error" and events[-1]["payload"]["code"] == "invalid_spec"


@pytest.mark.parametrize(
    ("over", "code_name"),
    [
        ({"dataset": {"target": "missing_col"}}, "dataset_error"),
        ({"model": {"estimator": "LinearRegression"}}, "invalid_config"),
        ({"model": {"params": {"C": -5}}}, "invalid_config"),
        ({"dataset": {"fingerprint": "deadbeef"}}, "dataset_error"),
        ({"model": {"framework": "tensorflow"}}, "unsupported"),
        ({"device": "mps"}, "invalid_config"),
    ],
)
def test_failures_are_reported_not_hidden(
    tmp_path: Path, iris_df: pd.DataFrame, over: dict[str, Any], code_name: str
) -> None:
    code, events, _ = _run(_spec(tmp_path, iris_df, **over))
    assert code == 1
    err = [e for e in events if e["type"] == "error"]
    assert err and err[-1]["payload"]["code"] == code_name
    assert not any(e["type"] == "result" for e in events)


def test_memory_limit_kills_job(tmp_path: Path, breast_cancer_df: pd.DataFrame) -> None:
    code, events, _ = _run(_spec(tmp_path, breast_cancer_df, memory_limit_mb=64))
    assert code == 137
    assert events[-1]["type"] == "error" and events[-1]["payload"]["code"] == "insufficient_resources"


@pytest.mark.skipif(
    sys.platform == "win32", reason="Windows SIGTERM is TerminateProcess; it cannot be caught"
)
def test_sigterm_cancels_cooperatively(tmp_path: Path, breast_cancer_df: pd.DataFrame) -> None:
    big = pd.concat([breast_cancer_df] * 40, ignore_index=True)
    spec = _spec(
        tmp_path,
        big,
        model={"estimator": "SGDClassifier"},
        training={"epochs": 100000, "batch_size": 8},
        benchmark={"enabled": False},
    )
    proc = subprocess.Popen(
        [sys.executable, "-m", "mpa.engine.jobs.worker", str(spec)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    for line in proc.stdout:  # wait until training has started
        ev = parse_event(line)
        if ev and ev["type"] == "epoch":
            break
    proc.send_signal(signal.SIGTERM)
    out, _ = proc.communicate(timeout=60)
    events = [e for e in (parse_event(x) for x in out.splitlines()) if e]
    assert proc.returncode == 130
    assert events[-1]["type"] == "error" and events[-1]["payload"]["code"] == "cancelled"


def test_legacy_demo_runs_and_is_idempotent(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    shutil.copytree(root / "configs", tmp_path / "configs")
    shutil.copy(root / "main.py", tmp_path / "main.py")
    rows = []
    for _ in range(2):
        t0 = time.time()
        r = subprocess.run(
            [sys.executable, str(tmp_path / "main.py")], cwd="/", capture_output=True, text=True, timeout=300
        )
        assert r.returncode == 0, r.stderr[-2000:]
        assert time.time() - t0 < 300
        rows.append(len(pd.read_csv(tmp_path / "data/meta_data/meta_dataset.csv")))
        assert "needs results on at least" in r.stderr  # Advisor refuses instead of fabricating
        assert "FutureWarning" not in r.stderr
    assert rows == [3, 3]
    assert (tmp_path / "outputs/plots/model_comparison.png").exists()
