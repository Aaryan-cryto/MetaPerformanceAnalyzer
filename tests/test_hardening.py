"""Regressions for the 2026-12-15 audit: concurrency, access control, data leakage, cleanup, resume."""

from __future__ import annotations

import io
import itertools
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import psutil
import pytest
from fastapi.testclient import TestClient
from test_api import create_experiment, create_model, result_for, upload_dataset, wait_job

from mpa.api.app import create_app
from mpa.api.db import Job
from mpa.settings import Settings

pytestmark = pytest.mark.slow
A = "/api/v1"
TOKEN = "unit-test-token-1234"


def _wait_stage(c: Any, job_id: str, stage: str) -> None:
    deadline = time.time() + 60
    while time.time() < deadline:
        j = c.get(f"{A}/jobs/{job_id}").json()
        if j["stage"] == stage:
            return
        assert j["status"] in ("queued", "running"), j
        time.sleep(0.05)
    raise AssertionError(f"job never reached {stage}")


def _noise(df: pd.DataFrame) -> pd.DataFrame:
    """Coin-flip labels: no model can honestly score well above 0.5 on unseen rows."""
    return df.assign(target=np.random.default_rng(0).integers(0, 2, len(df)))


# ------------------------------------------------------------------ access control
def test_other_sites_cannot_use_the_server(client: TestClient) -> None:
    assert client.get(f"{A}/system/info", headers={"host": "evil.example:8765"}).status_code == 400
    evil = client.post(f"{A}/models", json={}, headers={"origin": "https://evil.example"})
    assert evil.status_code == 403 and evil.json()["code"] == "forbidden_origin"
    same = client.post(f"{A}/models", json={}, headers={"origin": "http://127.0.0.1:8765"})
    dev = client.post(f"{A}/models", json={}, headers={"origin": "http://localhost:5173"})
    assert same.status_code == dev.status_code == 422  # reached validation


def test_token_protects_everything_but_health(tmp_path: Path) -> None:
    static = tmp_path / "web"
    static.mkdir()
    (static / "index.html").write_text("app")
    s = Settings(home=tmp_path / "h", api_token=TOKEN)  # type: ignore[arg-type]
    app = create_app(s, start_scheduler=False, static_dir=static)
    with TestClient(app, base_url="http://127.0.0.1") as c:
        assert c.get(f"{A}/system/health").status_code == 200
        for path in ("/", f"{A}/datasets", f"{A}/openapi.json"):
            r = c.get(path)
            assert r.status_code == 401 and r.headers["www-authenticate"].startswith("Basic")
            assert c.get(path, auth=("anyone", TOKEN)).status_code == 200
            assert c.get(path, headers={"authorization": f"Bearer {TOKEN}"}).status_code == 200
            assert c.get(path, auth=("anyone", TOKEN + "x")).status_code == 401
            assert c.get(path, headers={"authorization": "Basic !!!"}).status_code == 401
        missing = c.get(f"{A}/no-such-route", auth=("x", TOKEN))
        assert missing.status_code == 404  # not the web app's index.html
        assert c.get("/some/page", auth=("x", TOKEN)).text == "app"


def test_hosted_mode_refuses_to_start_without_a_token(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="MPA_API_TOKEN"):
        create_app(Settings(home=tmp_path, mode="hosted"), start_scheduler=False)  # type: ignore[arg-type]


def test_home_expands_tilde() -> None:
    assert Settings(home="~/x").home == Path.home() / "x"  # type: ignore[arg-type]


# ------------------------------------------------------------------ uploads
def test_parallel_uploads_do_not_block_each_other(client: TestClient, breast_cancer_df: pd.DataFrame) -> None:
    """An upload used to hold the database write lock while it was analysed (31 s freeze)."""
    big = pd.concat([breast_cancer_df] * 100, ignore_index=True)
    took: dict[str, float] = {}

    def up(name: str, df: pd.DataFrame) -> None:
        t = time.perf_counter()
        upload_dataset(client, name, df)
        took[name] = time.perf_counter() - t

    threads = [
        threading.Thread(target=up, args=(f"d{i}", big if i % 2 else breast_cancer_df)) for i in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(took) == 4 and max(took.values()) < 20, took


# ------------------------------------------------------------------ scheduler
def test_timeout_is_reported_as_timeout(tmp_path: Path, breast_cancer_df: pd.DataFrame) -> None:
    s = Settings(home=tmp_path / "h", job_timeout_s=4)
    with TestClient(create_app(s), base_url="http://127.0.0.1") as c:
        dv = upload_dataset(c, "d", breast_cancer_df)["versions"][0]["id"]
        m = create_model(c, "sgd", "SGDClassifier")
        e = create_experiment(
            c, name="t", model_id=m["id"], dataset_version_id=dv, training={"epochs": 100000, "batch_size": 8}
        )
        j = wait_job(c, e["jobs"][0]["id"])
        assert (j["status"], j["error_code"]) == ("failed", "timeout")


def test_second_server_on_same_home_is_refused(client: TestClient, settings: Settings) -> None:
    """It used to mark the first server's running jobs as orphaned."""
    with pytest.raises(RuntimeError, match="already using"), TestClient(create_app(settings)):
        pass


def test_cancel_before_the_worker_is_registered(client: TestClient, ds: dict[str, Any]) -> None:
    m = create_model(client, "sgd", "SGDClassifier")
    sched = client.app.state.scheduler  # type: ignore[attr-defined]
    factory = client.app.state.session_factory  # type: ignore[attr-defined]
    real = sched._claim_next

    def claim_then_cancel() -> str | None:
        job_id = real()
        if job_id:
            assert sched.cancel(job_id) == "cancelling"  # the worker does not exist yet
        return job_id

    sched._claim_next = claim_then_cancel
    e = create_experiment(
        client,
        name="c",
        model_id=m["id"],
        dataset_version_id=ds["versions"][0]["id"],
        training={"epochs": 100000, "batch_size": 8},
    )
    assert wait_job(client, e["jobs"][0]["id"], timeout=30)["status"] == "cancelled"
    with factory() as s:
        assert s.get(Job, e["jobs"][0]["id"]).cancel_requested


def test_a_job_keeps_its_slot_until_its_end_is_recorded(
    client: TestClient, ds: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The slot used to be freed first, so for a moment more jobs than allowed were shown as running."""
    sched = client.app.state.scheduler  # type: ignore[attr-defined]
    real = sched._finish

    def slow_finish(*args: Any) -> None:
        time.sleep(1)
        real(*args)

    monkeypatch.setattr(sched, "_finish", slow_finish)
    m = create_model(client, "lr", "LogisticRegression")
    body = {"model_id": m["id"], "dataset_version_id": ds["versions"][0]["id"]}
    jobs = [create_experiment(client, name=f"s{i}", **body)["jobs"][0]["id"] for i in range(3)]
    seen = 0
    while any(client.get(f"{A}/jobs/{j}").json()["status"] in ("queued", "running") for j in jobs):
        seen = max(seen, client.get(f"{A}/jobs", params={"status": "running"}).json()["total"])
        time.sleep(0.02)
    assert seen == 2  # the limit in the test settings


def test_jobs_finishing_together_get_different_model_versions(
    client: TestClient, ds: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both used to pick the same version number; one job then failed although its training had worked.
    Only Postgres shows it: SQLite lets one writer in at a time."""
    real = shutil.copy2

    def slow_copy(src: Any, dst: Any) -> Any:
        time.sleep(1.5)  # keeps the first job between choosing its number and saving it
        return real(src, dst)

    monkeypatch.setattr("mpa.api.scheduler.shutil.copy2", slow_copy)
    m = create_model(client, "lr", "LogisticRegression")
    body = {"model_id": m["id"], "dataset_version_id": ds["versions"][0]["id"]}
    exps = [create_experiment(client, name=f"p{i}", **body) for i in range(2)]
    assert [wait_job(client, e["jobs"][0]["id"])["status"] for e in exps] == ["succeeded"] * 2
    versions = client.get(f"{A}/models/{m['id']}").json()["versions"]
    assert [v["version"] for v in versions] == [1, 2]


def test_lost_event_does_not_leave_the_job_running(client: TestClient, ds: dict[str, Any]) -> None:
    sched = client.app.state.scheduler  # type: ignore[attr-defined]
    real = sched._store_event

    def flaky(rj: Any, etype: str, payload: dict[str, Any]) -> None:
        if etype == "metric":
            raise OSError("injected: database unavailable")
        real(rj, etype, payload)

    sched._store_event = flaky
    m = create_model(client, "lr", "LogisticRegression")
    e = create_experiment(client, name="x", model_id=m["id"], dataset_version_id=ds["versions"][0]["id"])
    assert wait_job(client, e["jobs"][0]["id"])["status"] == "succeeded"


def test_workers_die_with_a_killed_server(tmp_path: Path, breast_cancer_df: pd.DataFrame) -> None:
    port = 18931
    env = {**os.environ, "MPA_HOME": str(tmp_path / "h"), "MPA_DATABASE_URL": ""}
    env.pop("MPA_DATABASE_URL")
    cmd = [sys.executable, "-m", "mpa.cli", "serve", "--port", str(port)]
    srv = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=30) as c:
            for _ in range(150):
                try:
                    c.get(f"{A}/system/health")
                    break
                except httpx.TransportError:
                    time.sleep(0.2)
            dv = upload_dataset(c, "d", breast_cancer_df)["versions"][0]["id"]  # type: ignore[arg-type]
            m = create_model(c, "sgd", "SGDClassifier")  # type: ignore[arg-type]
            e = create_experiment(
                c,  # type: ignore[arg-type]
                name="k",
                model_id=m["id"],
                dataset_version_id=dv,
                training={"epochs": 100000, "batch_size": 8},
            )
            _wait_stage(c, e["jobs"][0]["id"], "train")
        workers = psutil.Process(srv.pid).children()
        assert workers
        srv.kill()
        _gone, alive = psutil.wait_procs(workers, timeout=10)
        assert not alive
    finally:
        srv.kill()
        srv.wait()


def test_names_in_any_language(client: TestClient, iris_df: pd.DataFrame) -> None:
    """Job files used the system's legacy encoding on Windows, which cannot hold these names."""
    df = iris_df.rename(columns={"target": "種類", "sepal length (cm)": "длина — µm"})
    df["種類"] = df["種類"].map({"setosa": "सेटोसा", "versicolor": "ß", "virginica": "バージニカ"})
    dv = upload_dataset(client, "アイリス", df, target="種類")["versions"][0]["id"]
    m = create_model(client, "модель", "LogisticRegression")
    e = create_experiment(client, name="実験", model_id=m["id"], dataset_version_id=dv)
    j = wait_job(client, e["jobs"][0]["id"])
    assert j["status"] == "succeeded", j
    r = result_for(client, e["id"])
    assert set(r["metrics"]["confusion_matrix"]["value"]["labels"]) == {"सेटोसा", "ß", "バージニカ"}
    assert "実験" in client.get(f"{A}/results/{r['id']}/report").text


# ------------------------------------------------------------------ honest evaluation
def test_evaluate_refuses_to_score_training_rows(client: TestClient, breast_cancer_df: pd.DataFrame) -> None:
    """With another seed, most 'test' rows were training rows: 0.88 accuracy on coin-flip labels."""
    dv = upload_dataset(client, "noise", _noise(breast_cancer_df))["versions"][0]["id"]
    m = create_model(client, "dt", "DecisionTreeClassifier")
    t = create_experiment(client, name="t", model_id=m["id"], dataset_version_id=dv)
    wait_job(client, t["jobs"][0]["id"])
    body = {"name": "e", "kind": "evaluate", "model_id": m["id"], "dataset_version_id": dv}
    for other in ({"seed": 7}, {"split": {"test_size": 0.4}}):
        r = client.post(f"{A}/experiments", json={**body, **other})
        assert r.status_code == 422 and "seed=42, test_size=0.2" in r.json()["detail"], r.text
    same = create_experiment(client, **body, split={"test_size": 0.2, "val_size": 0.1})
    wait_job(client, same["jobs"][0]["id"])
    acc = [result_for(client, x["id"])["metrics"]["accuracy"]["value"] for x in (t, same)]
    assert acc[0] == acc[1] < 0.65
    other_data = upload_dataset(client, "real", breast_cancer_df)["versions"][0]["id"]
    assert client.post(
        f"{A}/experiments", json={**body, "dataset_version_id": other_data, "seed": 7}
    ).is_success


def test_cross_validation(client: TestClient, breast_cancer_df: pd.DataFrame) -> None:
    dv = upload_dataset(client, "noise", _noise(breast_cancer_df))["versions"][0]["id"]
    m = create_model(client, "dt", "DecisionTreeClassifier")
    base = {"name": "cv", "model_id": m["id"], "dataset_version_id": dv}
    for bad in (
        {"cv_folds": 1},
        {"cv_folds": 3, "split": {"val_size": 0.2}, "training": {"early_stopping": {"enabled": True}}},
    ):
        assert client.post(f"{A}/experiments", json={**base, **bad}).status_code == 422
    e = create_experiment(client, **base, cv_folds=4)
    assert wait_job(client, e["jobs"][0]["id"])["status"] == "succeeded"
    cv = result_for(client, e["id"])["training"]["cross_validation"]
    acc = cv["metrics"]["accuracy"]
    assert cv["folds"] == 4 and len(acc["values"]) == 4
    assert acc["mean"] == pytest.approx(np.mean(acc["values"])) and 0.35 < acc["mean"] < 0.65


# ------------------------------------------------------------------ deleting and resuming
def test_delete_finished_experiment_then_model_then_dataset(
    client: TestClient, ds: dict[str, Any], settings: Settings
) -> None:
    """Deleting an experiment with a result used to fail with HTTP 500, so nothing could be deleted."""
    m = create_model(client, "my model/1", "LogisticRegression")
    e = create_experiment(client, name="x", model_id=m["id"], dataset_version_id=ds["versions"][0]["id"])
    wait_job(client, e["jobs"][0]["id"])
    v = client.get(f"{A}/models/{m['id']}").json()["versions"][0]
    dl = client.get(f"{A}/models/versions/{v['id']}/download")
    assert len(dl.content) == v["size_bytes"] and "my_model_1-v1.skops" in dl.headers["content-disposition"]
    for path in (f"experiments/{e['id']}", f"models/{m['id']}", f"datasets/{ds['id']}"):
        assert client.delete(f"{A}/{path}").status_code == 204
    assert client.get(f"{A}/results").json()["total"] == 0
    left = [
        p for d in ("jobs", "artifacts", "datasets") for p in (settings.home / d).rglob("*") if p.is_file()
    ]
    assert left == []


def test_resume_continues_from_the_last_checkpoint(client: TestClient, ds: dict[str, Any]) -> None:
    m = create_model(client, "sgd", "SGDClassifier")
    body = {"name": "r", "model_id": m["id"], "dataset_version_id": ds["versions"][0]["id"]}
    e = create_experiment(client, **body, training={"epochs": 400, "batch_size": 8, "checkpoint_every": 5})
    jid = e["jobs"][0]["id"]
    _wait_stage(client, jid, "train")
    assert client.post(f"{A}/experiments/{e['id']}/resume").status_code == 409  # still running
    while not client.get(f"{A}/jobs/{jid}/events", params={"types": "epoch", "after": 0}).json()[7:]:
        time.sleep(0.05)
    client.post(f"{A}/jobs/{jid}/cancel")
    assert wait_job(client, jid)["status"] == "cancelled"
    r = client.post(f"{A}/experiments/{e['id']}/resume")
    assert r.status_code == 201, r.text
    assert wait_job(client, r.json()["jobs"][0]["id"])["status"] == "succeeded"
    tr = result_for(client, r.json()["id"])["training"]
    assert [h["epoch"] for h in tr["history"]] == list(range(1, 401))
    assert 0 < tr["epochs_run"] < 400
    plain = create_experiment(client, **{**body, "name": "n"}, training={"epochs": 100000, "batch_size": 8})
    _wait_stage(client, plain["jobs"][0]["id"], "train")
    client.post(f"{A}/jobs/{plain['jobs'][0]['id']}/cancel")
    wait_job(client, plain["jobs"][0]["id"])
    assert client.post(f"{A}/experiments/{plain['id']}/resume").status_code == 409  # no checkpoint


# ------------------------------------------------------------------ more frameworks
@pytest.mark.parametrize("framework", ["xgboost", "lightgbm"])
def test_boosting_frameworks_end_to_end(
    client: TestClient, framework: str, breast_cancer_df: pd.DataFrame, diabetes_df: pd.DataFrame
) -> None:
    """Through the worker on purpose: fitting in this process could crash it (see boosting_adapter)."""
    status = {f["framework"]: f for f in client.get(f"{A}/models/frameworks").json()}[framework]
    if not status["installed"]:
        pytest.skip(status["reason"])
    prefix = {"xgboost": "XGB", "lightgbm": "LGBM"}[framework]
    # Text labels, a missing value, a category, and a column name both libraries reject.
    clf = breast_cancer_df.assign(
        target=breast_cancer_df["target"].map({0: "bad", 1: "good"}),
        **{"size_[1,5)<": np.where(breast_cancer_df.index % 2, "a", "b")},
    )
    clf.iloc[3, 0] = np.nan
    for df, task, metric, floor in (
        (clf, "classification", "accuracy", 0.9),
        (diabetes_df, "regression", "r2", 0.15),
    ):
        dv = upload_dataset(client, task, df)["versions"][0]["id"]
        name = f"{prefix}{'Classifier' if task == 'classification' else 'Regressor'}"
        r = client.post(
            f"{A}/models",
            json={
                "name": name,
                "framework": framework,
                "estimator": name,
                "task": task,
                "params": {"n_estimators": 40},
            },
        )
        assert r.status_code == 201, r.text
        body = {"model_id": r.json()["id"], "dataset_version_id": dv, "benchmark": {"repetitions": 3}}
        t = create_experiment(client, name="t", **body)
        j = wait_job(client, t["jobs"][0]["id"])
        assert j["status"] == "succeeded", j
        e = create_experiment(client, name="e", kind="evaluate", **body)
        j = wait_job(client, e["jobs"][0]["id"])
        assert j["status"] == "succeeded", j
        a, b = (result_for(client, x["id"])["metrics"][metric]["value"] for x in (t, e))
        assert a == b > floor
    bad = client.post(
        f"{A}/models",
        json={
            "name": "b",
            "framework": framework,
            "estimator": name,
            "task": "regression",
            "params": {"nope": 1},
        },
    )
    assert bad.status_code == 422


def test_pytorch_archive_can_be_uploaded_and_evaluated(client: TestClient, ds: dict[str, Any]) -> None:
    pytest.importorskip("torch")
    m = create_model(client, "net", "TorchMLPClassifier", params={"hidden_layers": [16]})
    dv = ds["versions"][0]["id"]
    t = create_experiment(
        client, name="t", model_id=m["id"], dataset_version_id=dv, training={"epochs": 5}, device="cpu"
    )
    assert wait_job(client, t["jobs"][0]["id"])["status"] == "succeeded"
    v = client.get(f"{A}/models/{m['id']}").json()["versions"][0]
    data = client.get(f"{A}/models/versions/{v['id']}/download").content
    r = client.post(
        f"{A}/models/upload",
        data={"name": "up", "task": "classification", "framework": "pytorch"},
        files={"file": ("net.zip", data)},
    )
    assert r.status_code == 201, r.text
    e = create_experiment(
        client, name="e", kind="evaluate", model_id=r.json()["id"], dataset_version_id=dv, device="cpu"
    )
    assert wait_job(client, e["jobs"][0]["id"])["status"] == "succeeded"


# ------------------------------------------------------------------ Advisor
def test_tradeoff_needs_enough_measured_datasets(
    client: TestClient, ds: dict[str, Any], settings: Settings
) -> None:
    """One measured dataset (the first minutes of a collection run) used to give HTTP 500."""
    from mpa.engine.advisor.tradeoff import runs_filename
    from mpa.engine.env import build_manifest, hardware_key

    lines = (Path(__file__).parent / "fixtures/meta_runs_cc18_small.jsonl").read_text().splitlines()
    first = json.loads(lines[0])["dataset_id"]
    path = settings.home / "meta_runs" / runs_filename(hardware_key(build_manifest(0, {}, None)))
    path.parent.mkdir()
    path.write_text("\n".join(x for x in lines if json.loads(x)["dataset_id"] == first))
    r = client.get(f"{A}/advisor/tradeoff", params={"dataset_version_id": ds["versions"][0]["id"]})
    assert r.status_code == 422 and "at least 5" in r.json()["detail"]


def test_checks_store_the_prediction_first_and_run_alone(
    client: TestClient, ds: dict[str, Any], settings: Settings
) -> None:
    from mpa.engine.advisor.tradeoff import TARGETS, runs_filename
    from mpa.engine.env import build_manifest, hardware_key

    path = settings.home / "meta_runs" / runs_filename(hardware_key(build_manifest(0, {}, None)))
    path.parent.mkdir()
    shutil.copy(Path(__file__).parent / "fixtures/meta_runs_cc18_small.jsonl", path)
    dv = ds["versions"][0]["id"]
    assert (
        client.post(f"{A}/advisor/checks", json={"dataset_version_id": dv, "models": ["Nope"]}).status_code
        == 422
    )
    names = ["LogisticRegression", "GaussianNB"]
    r = client.post(f"{A}/advisor/checks", json={"dataset_version_id": dv, "models": names})
    assert r.status_code == 201, r.text
    other = create_experiment(
        client,
        name="other",
        model_id=create_model(client, "dt", "DecisionTreeClassifier")["id"],
        dataset_version_id=dv,
    )
    before = client.get(f"{A}/advisor/checks", params={"dataset_version_id": dv}).json()["checks"]
    assert len(before) == 2 and set(before[0]["predicted"]) == set(TARGETS)
    for job in [c["job_id"] for c in r.json()] + [other["jobs"][0]["id"]]:
        assert wait_job(client, job)["status"] == "succeeded"
    spans = [client.get(f"{A}/jobs/{c['job_id']}").json() for c in r.json()]
    spans.append(client.get(f"{A}/jobs/{other['jobs'][0]['id']}").json())
    for a, b in itertools.pairwise(spans):  # one at a time, although the limit is two
        assert a["finished_at"] <= b["started_at"]
    after = client.get(f"{A}/advisor/checks").json()
    assert [c["predicted"] for c in after["checks"]] == [c["predicted"] for c in before]
    assert all(v > 0 for c in after["checks"] for v in c["measured"].values())
    assert after["inside_interval"]["bal_acc"]["of"] == 2
    again = client.post(f"{A}/advisor/checks", json={"dataset_version_id": dv, "models": names[:1]}).json()
    wait_job(client, again[0]["job_id"])
    assert client.get(f"{A}/models", params={"q": "(defaults)"}).json()["total"] == 2  # the model is reused


# ------------------------------------------------------------------ predicting on new data
@pytest.mark.parametrize("framework", ["sklearn", "pytorch"])
def test_predict_on_new_rows(client: TestClient, framework: str, iris_df: pd.DataFrame) -> None:
    if framework == "pytorch":
        pytest.importorskip("torch")
    dv = upload_dataset(client, "iris", iris_df)["versions"][0]["id"]
    estimator = "LogisticRegression" if framework == "sklearn" else "TorchMLPClassifier"
    m = create_model(client, "m", estimator)
    body = {"model_id": m["id"], "device": "cpu"}
    early = client.post(
        f"{A}/experiments", json={**body, "name": "p", "kind": "predict", "dataset_version_id": dv}
    )
    assert early.status_code == 422  # nothing trained yet
    t = create_experiment(client, name="t", **body, dataset_version_id=dv)
    assert wait_job(client, t["jobs"][0]["id"])["status"] == "succeeded"

    new = (
        iris_df.drop(columns="target").iloc[[140, 0]].assign(prediction="mine", note="a, b")
    )  # two rows, no target
    new_dv = upload_dataset(client, "new", new, target=None)["versions"][0]["id"]
    p = create_experiment(client, name="new rows", kind="predict", **body, dataset_version_id=new_dv)
    j = wait_job(client, p["jobs"][0]["id"])
    assert j["status"] == "succeeded", j
    res = result_for(client, p["id"])
    r = client.get(f"{A}/results/{res['id']}/predictions")
    assert "new_rows-predictions.csv" in r.headers["content-disposition"]
    got = pd.read_csv(io.StringIO(r.text))
    assert list(got["prediction_"]) == ["virginica", "setosa"]
    assert list(got["prediction"]) == ["mine"] * 2 and list(got["note"]) == ["a, b"] * 2
    assert np.allclose(
        got[[f"probability_{c}" for c in ("setosa", "versicolor", "virginica")]].sum(axis=1), 1
    )
    assert res["data_info"]["preview"]["columns"] == list(got.columns)
    assert client.get(f"{A}/results/{result_for(client, t['id'])['id']}/predictions").status_code == 404
    assert client.get(f"{A}/results/summaries").status_code == 200

    bad_dv = upload_dataset(client, "bad", new.iloc[:, 1:], target=None)["versions"][0]["id"]
    bad = create_experiment(client, name="b", kind="predict", **body, dataset_version_id=bad_dv)
    j = wait_job(client, bad["jobs"][0]["id"])
    assert j["status"] == "failed" and "lacks" in j["error_message"], j
