"""API integration tests: real HTTP app, real SQLite DB, real scheduler and worker subprocesses."""

from __future__ import annotations

import pickle
import time
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from mpa.settings import Settings

pytestmark = pytest.mark.slow


# ----------------------------------------------------------------------------- helpers
def _csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode()


def upload_dataset(
    c: TestClient, name: str, df: pd.DataFrame, target: str | None = "target", filename: str = "data.csv"
) -> dict[str, Any]:
    data = {"name": name}
    if target:
        data["target_column"] = target
    r = c.post("/api/v1/datasets", data=data, files={"file": (filename, _csv(df), "text/csv")})
    assert r.status_code == 201, r.text
    return r.json()


def create_model(
    c: TestClient,
    name: str,
    estimator: str,
    task: str = "classification",
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    framework = "pytorch" if estimator.startswith("Torch") else "sklearn"
    r = c.post(
        "/api/v1/models",
        json={
            "name": name,
            "framework": framework,
            "estimator": estimator,
            "task": task,
            "params": params or {},
        },
    )
    assert r.status_code == 201, r.text
    return r.json()


def create_experiment(c: TestClient, **body: Any) -> dict[str, Any]:
    r = c.post("/api/v1/experiments", json=body)
    assert r.status_code == 201, r.text
    return r.json()


def wait_job(c: TestClient, job_id: str, timeout: float = 120) -> dict[str, Any]:
    deadline = time.time() + timeout
    while time.time() < deadline:
        j = c.get(f"/api/v1/jobs/{job_id}").json()
        if j["status"] in ("succeeded", "failed", "cancelled"):
            return j
        time.sleep(0.2)
    raise AssertionError(f"job {job_id} did not finish: {j}")


def result_for(c: TestClient, experiment_id: str) -> dict[str, Any]:
    items = c.get("/api/v1/results", params={"experiment_id": experiment_id}).json()["items"]
    assert len(items) == 1
    return items[0]


@pytest.fixture
def ds(client: TestClient, breast_cancer_df: pd.DataFrame) -> dict[str, Any]:
    return upload_dataset(client, "breast-cancer", breast_cancer_df)


# ----------------------------------------------------------------------------- system
def test_health_info_openapi(client: TestClient) -> None:
    h = client.get("/api/v1/system/health")
    assert h.status_code == 200 and h.json()["db"] == "ok"
    assert "X-Request-ID" in h.headers
    info = client.get("/api/v1/system/info").json()
    assert info["mode"] == "local"
    assert client.get("/api/v1/openapi.json").status_code == 200
    hw = client.get("/api/v1/hardware").json()
    assert hw["ram_total_bytes"] > 0
    assert client.get("/api/v1/hardware/live").json()["ram_total_bytes"] > 0
    metrics = client.get("/api/v1/metrics", params={"task": "regression"}).json()
    assert {"rmse", "mape"} <= {m["name"] for m in metrics}


def test_errors_are_problem_json(client: TestClient) -> None:
    r = client.get("/api/v1/models/doesnotexist")
    assert r.status_code == 404
    assert r.headers["content-type"].startswith("application/problem+json")
    body = r.json()
    assert body["code"] == "not_found" and body["request_id"]
    v = client.post("/api/v1/models", json={"name": ""})
    assert v.status_code == 422 and v.json()["code"] == "validation_error"


# ----------------------------------------------------------------------------- datasets
def test_dataset_upload_profile_preview_versions(client: TestClient, mixed_df: pd.DataFrame) -> None:
    d = upload_dataset(client, "mixed", mixed_df)
    v = d["versions"][0]
    assert v["n_rows"] == len(mixed_df) and v["target_column"] == "target"
    detail = client.get(f"/api/v1/datasets/versions/{v['id']}").json()
    assert detail["profile"]["missing_cells"] == int(mixed_df.isna().sum().sum())
    assert detail["meta_features"]["n_classes"] == 2
    assert detail["difficulty"]["kind"] == "heuristic"
    prev = client.get(f"/api/v1/datasets/versions/{v['id']}/preview", params={"rows": 5}).json()
    assert len(prev["rows"]) == 5 and prev["total_rows"] == len(mixed_df)
    sp = client.post(f"/api/v1/datasets/versions/{v['id']}/split-preview", json={"test_size": 0.25}).json()
    assert sum(sp["sizes"].values()) == len(mixed_df) and "class_balance" in sp
    r = client.post(
        f"/api/v1/datasets/{d['id']}/versions",
        data={"target_column": "target"},
        files={"file": ("v2.csv", _csv(mixed_df.iloc[:50]), "text/csv")},
    )
    assert r.status_code == 201 and r.json()["version"] == 2


@pytest.mark.parametrize(
    ("filename", "content", "status", "code"),
    [
        ("evil.exe", b"MZ....", 415, "unsupported_media_type"),
        ("empty.csv", b"", 422, "empty_file"),
        ("bad.parquet", b"definitely not parquet", 422, "dataset_error"),
        ("bin.csv", b"\x00\x00\x00", 422, "dataset_error"),
    ],
)
def test_dataset_upload_rejections(
    client: TestClient, filename: str, content: bytes, status: int, code: str
) -> None:
    r = client.post("/api/v1/datasets", data={"name": f"x-{filename}"}, files={"file": (filename, content)})
    assert r.status_code == status, r.text
    assert r.json()["code"] == code
    assert client.get("/api/v1/datasets").json()["total"] == 0  # nothing half-created


def test_upload_size_limit_and_path_traversal(tmp_path: Path, breast_cancer_df: pd.DataFrame) -> None:
    from mpa.api.app import create_app

    s = Settings(home=tmp_path / "h", max_upload_bytes=1024)
    with TestClient(create_app(s, start_scheduler=False)) as c:
        r = c.post(
            "/api/v1/datasets", data={"name": "big"}, files={"file": ("big.csv", _csv(breast_cancer_df))}
        )
        assert r.status_code == 413
        small = pd.DataFrame({"a": [1, 2, 3], "target": [0, 1, 0]})
        r = c.post(
            "/api/v1/datasets",
            data={"name": "trav", "target_column": "target"},
            files={"file": ("../../../../etc/passwd.csv", _csv(small))},
        )
        assert r.status_code == 201
        stored = Path(c.get(f"/api/v1/datasets/{r.json()['id']}").json()["versions"][0]["original_filename"])
        assert stored.name == "passwd.csv" and ".." not in str(stored)
        files = list((s.home / "datasets").rglob("*"))
        assert all(str(f).startswith(str(s.home)) for f in files)
    assert not (s.home / "quarantine").exists() or not any((s.home / "quarantine").iterdir())


def test_bad_target_column_rejected(client: TestClient, iris_df: pd.DataFrame) -> None:
    r = client.post(
        "/api/v1/datasets",
        data={"name": "i", "target_column": "nope"},
        files={"file": ("i.csv", _csv(iris_df))},
    )
    assert r.status_code == 422 and "not found" in r.json()["detail"]


# ----------------------------------------------------------------------------- models
def test_model_registration_validation(client: TestClient) -> None:
    m = create_model(client, "lr", "LogisticRegression", params={"C": 0.5})
    assert m["capabilities"]["trainable"] and m["capabilities"]["proba"]
    assert (
        client.post(
            "/api/v1/models", json={"name": "lr", "estimator": "LogisticRegression", "task": "classification"}
        ).status_code
        == 409
    )
    bad = client.post(
        "/api/v1/models",
        json={"name": "b", "estimator": "LogisticRegression", "task": "classification", "params": {"C": -1}},
    )
    assert bad.status_code == 422 and bad.json()["code"] == "invalid_config"
    wrong = client.post("/api/v1/models", json={"name": "w", "estimator": "Ridge", "task": "classification"})
    assert wrong.status_code == 422
    fw = client.get("/api/v1/models/frameworks").json()
    assert {f["framework"]: f["status"] for f in fw}["xgboost"] == "planned"
    cat = client.get("/api/v1/models/catalogue", params={"task": "clustering"}).json()
    assert {c["key"] for c in cat} >= {"KMeans", "MiniBatchKMeans"}


def test_model_upload_safety(client: TestClient, iris_df: pd.DataFrame) -> None:
    X, y = iris_df.drop(columns=["target"]), iris_df["target"]
    blob = pickle.dumps(LogisticRegression(max_iter=500).fit(X, y))
    r = client.post(
        "/api/v1/models/upload", data={"name": "p", "task": "classification"}, files={"file": ("m.pkl", blob)}
    )
    assert r.status_code == 422 and r.json()["code"] == "untrusted_model"
    r = client.post(
        "/api/v1/models/upload",
        data={"name": "p", "task": "classification", "trusted": "true"},
        files={"file": ("m.pkl", blob)},
    )
    assert r.status_code == 201
    assert r.json()["versions"][0]["trusted"] is True
    r = client.post(
        "/api/v1/models/upload",
        data={"name": "q", "task": "classification"},
        files={"file": ("m.exe", b"MZ")},
    )
    assert r.status_code == 415


def test_pickle_uploads_disabled_in_hosted_mode(tmp_path: Path, iris_df: pd.DataFrame) -> None:
    from mpa.api.app import create_app

    s = Settings(home=tmp_path / "h", mode="hosted")  # type: ignore[arg-type]
    with TestClient(create_app(s, start_scheduler=False)) as c:
        r = c.post(
            "/api/v1/models/upload",
            data={"name": "p", "task": "classification", "trusted": "true"},
            files={"file": ("m.pkl", pickle.dumps({"x": 1}))},
        )
        assert r.status_code == 422 and "disabled" in r.json()["detail"]


# ----------------------------------------------------------------------------- experiments end to end
def test_train_evaluate_benchmark_compare_report_reproduce(client: TestClient, ds: dict[str, Any]) -> None:
    dv = ds["versions"][0]["id"]
    lr = create_model(client, "lr", "LogisticRegression")
    mlp = create_model(client, "mlp", "MLPClassifier", params={"hidden_layer_sizes": [16]})

    e1 = create_experiment(
        client,
        name="lr-train",
        model_id=lr["id"],
        dataset_version_id=dv,
        benchmark={"enabled": True, "repetitions": 5, "batch_sizes": [1, 32]},
        seed=3,
    )
    e2 = create_experiment(
        client,
        name="mlp-train",
        model_id=mlp["id"],
        dataset_version_id=dv,
        split={"test_size": 0.2, "val_size": 0.2},
        training={
            "epochs": 30,
            "batch_size": 32,
            "learning_rate": 0.01,
            "early_stopping": {"enabled": True, "patience": 3},
        },
        benchmark={"enabled": True, "repetitions": 5, "batch_sizes": [1]},
        seed=3,
    )
    for e in (e1, e2):
        j = wait_job(client, e["jobs"][0]["id"])
        assert j["status"] == "succeeded", j
        assert j["progress"] == 1.0

    r1, r2 = result_for(client, e1["id"]), result_for(client, e2["id"])
    assert r1["metrics"]["accuracy"]["value"] > 0.9
    assert r1["metrics"]["roc_auc"]["status"] == "ok"
    assert r1["evaluated_on"] == "test" and r1["environment"]["seed"] == 3
    assert r2["training"]["epochs_run"] >= 1 and r2["training"]["history"][0]["val_loss"] is not None

    events = client.get(f"/api/v1/jobs/{e2['jobs'][0]['id']}/events", params={"types": "epoch"}).json()
    assert len(events) == r2["training"]["epochs_run"]

    # Training produced a new model version, which can now be evaluated and benchmarked.
    m = client.get(f"/api/v1/models/{lr['id']}").json()
    assert len(m["versions"]) == 1 and m["versions"][0]["source"] == "trained"
    ev = create_experiment(
        client, name="lr-eval", kind="evaluate", model_id=lr["id"], dataset_version_id=dv, seed=3
    )
    assert wait_job(client, ev["jobs"][0]["id"])["status"] == "succeeded"
    rev = result_for(client, ev["id"])
    assert any("loaded, not trained" in n for n in rev["notes"])
    bm = create_experiment(
        client,
        name="lr-bench",
        kind="benchmark",
        model_id=lr["id"],
        dataset_version_id=dv,
        benchmark={"enabled": False, "repetitions": 3, "batch_sizes": [8]},
    )
    assert wait_job(client, bm["jobs"][0]["id"])["status"] == "succeeded"
    rbm = result_for(client, bm["id"])
    assert rbm["benchmark"]["batches"][0]["batch_size"] == 8 and rbm["metrics"] == {}

    cmp = client.get("/api/v1/results/compare", params={"ids": f"{r1['id']},{r2['id']}"}).json()
    assert len(cmp["rows"]) == 2 and "accuracy" in cmp["metric_names"]
    assert cmp["warnings"] == []  # same machine, same dataset, same task
    assert cmp["rows"][0]["latency_p50_batch1_s"] > 0

    md = client.get(f"/api/v1/results/{r1['id']}/report", params={"format": "markdown"})
    assert md.status_code == 200 and "# Experiment report" in md.text and "accuracy" in md.text
    assert client.get(f"/api/v1/results/{r1['id']}/report", params={"format": "html"}).text.startswith(
        "<!doctype"
    )
    assert client.get(f"/api/v1/results/{r1['id']}/report", params={"format": "json"}).json()["summary"]

    rep = client.post(f"/api/v1/experiments/{e1['id']}/reproduce").json()
    assert rep["reproduced_from"] == e1["id"]
    assert wait_job(client, rep["jobs"][0]["id"])["status"] == "succeeded"
    r1b = result_for(client, rep["id"])
    assert {k: v["value"] for k, v in r1b["metrics"].items()} == {
        k: v["value"] for k, v in r1["metrics"].items()
    }

    summary = client.get("/api/v1/system/summary").json()
    assert summary["counts"]["experiments"] == 5
    assert summary["counts"]["results"] == 5
    assert summary["counts"]["training_jobs"] == 3
    assert summary["counts"]["jobs_by_status"] == {"succeeded": 5}


def test_regression_and_clustering_experiments(
    client: TestClient, diabetes_df: pd.DataFrame, iris_df: pd.DataFrame
) -> None:
    d = upload_dataset(client, "diabetes", diabetes_df)
    i = upload_dataset(client, "iris", iris_df, target=None)
    ridge = create_model(client, "ridge", "Ridge", "regression")
    km = create_model(client, "km", "KMeans", "clustering", {"n_clusters": 3})
    agg = create_model(client, "agg", "AgglomerativeClustering", "clustering")
    er = create_experiment(client, name="r", model_id=ridge["id"], dataset_version_id=d["versions"][0]["id"])
    feats = [c for c in iris_df.columns if c != "target"]
    ek = create_experiment(
        client,
        name="k",
        model_id=km["id"],
        dataset_version_id=i["versions"][0]["id"],
        feature_columns=feats,
        target_column="target",
    )
    ea = create_experiment(
        client, name="a", model_id=agg["id"], dataset_version_id=i["versions"][0]["id"], feature_columns=feats
    )
    for e in (er, ek, ea):
        assert wait_job(client, e["jobs"][0]["id"])["status"] == "succeeded"
    rr = result_for(client, er["id"])["metrics"]
    assert rr["r2"]["status"] == "ok" and "accuracy" not in rr
    rk = result_for(client, ek["id"])["metrics"]
    assert rk["silhouette"]["status"] == "ok" and rk["adjusted_rand"]["value"] > 0.5
    ra = result_for(client, ea["id"])
    assert ra["evaluated_on"] == "train" and any("Transductive" in n for n in ra["notes"])


@pytest.mark.parametrize(
    ("body", "msg"),
    [
        ({"metrics": ["rmse"]}, "not applicable"),
        ({"target_column": "nope"}, "not in the dataset"),
        ({"training": {"epochs": 5}}, "does not support epoch training"),
        ({"kind": "evaluate"}, "no trained or uploaded version"),
        ({"training": {"early_stopping": {"enabled": True}}}, "val_size"),
        ({"training": {"learning_rate": 0.1}}, "no learning-rate parameter"),
        ({"feature_columns": ["target"]}, "cannot also be a feature"),
    ],
)
def test_experiment_validation(
    client: TestClient, ds: dict[str, Any], body: dict[str, Any], msg: str
) -> None:
    rf = create_model(client, "rf", "RandomForestClassifier")
    r = client.post(
        "/api/v1/experiments",
        json={"name": "x", "model_id": rf["id"], "dataset_version_id": ds["versions"][0]["id"], **body},
    )
    assert r.status_code == 422, r.text
    assert msg in r.json()["detail"]
    assert client.get("/api/v1/experiments").json()["total"] == 0


def test_failed_job_is_reported(client: TestClient, breast_cancer_df: pd.DataFrame) -> None:
    d = upload_dataset(client, "bc", breast_cancer_df)
    m = create_model(client, "lr", "LogisticRegression")
    # Tamper with the stored file after registration: the fingerprint guard must fail the job loudly.
    from mpa.api.db import DatasetVersion

    app = client.app  # type: ignore[attr-defined]
    with app.state.session_factory() as s:
        dv = s.get(DatasetVersion, d["versions"][0]["id"])
        path = Path(dv.path)
    pd.concat([breast_cancer_df.iloc[:100]]).to_csv(path, index=False)
    e = create_experiment(client, name="x", model_id=m["id"], dataset_version_id=d["versions"][0]["id"])
    j = wait_job(client, e["jobs"][0]["id"])
    assert j["status"] == "failed" and j["error_code"] == "dataset_error"
    assert "fingerprint" in j["error_message"]
    assert client.get("/api/v1/results", params={"experiment_id": e["id"]}).json()["total"] == 0


def test_cancel_running_and_queued_jobs(client: TestClient, breast_cancer_df: pd.DataFrame) -> None:
    big = pd.concat([breast_cancer_df] * 30, ignore_index=True)
    d = upload_dataset(client, "big", big)
    m = create_model(client, "sgd", "SGDClassifier")
    exps = [
        create_experiment(
            client,
            name=f"long{i}",
            model_id=m["id"],
            dataset_version_id=d["versions"][0]["id"],
            training={"epochs": 100000, "batch_size": 4},
        )
        for i in range(3)
    ]
    jobs = [e["jobs"][0]["id"] for e in exps]
    deadline = time.time() + 60
    while time.time() < deadline:
        if client.get(f"/api/v1/jobs/{jobs[0]}").json()["stage"] == "train":
            break
        time.sleep(0.2)
    queued = client.post(f"/api/v1/jobs/{jobs[2]}/cancel").json()  # 3rd job is queued (max 2 concurrent)
    assert queued["status"] == "cancelled"
    for jid in jobs[:2]:
        client.post(f"/api/v1/jobs/{jid}/cancel")
    for jid in jobs:
        j = wait_job(client, jid, timeout=60)
        assert j["status"] == "cancelled", j
    assert client.delete(f"/api/v1/experiments/{exps[0]['id']}").status_code == 204


def test_concurrent_submissions_respect_limit(client: TestClient, wine_df: pd.DataFrame) -> None:
    d = upload_dataset(client, "wine", wine_df)
    m = create_model(client, "rf", "RandomForestClassifier", params={"n_estimators": 50})
    ids = [
        create_experiment(
            client, name=f"c{i}", model_id=m["id"], dataset_version_id=d["versions"][0]["id"], seed=i
        )["jobs"][0]["id"]
        for i in range(6)
    ]
    max_running = 0
    deadline = time.time() + 120
    while time.time() < deadline:
        running = client.get("/api/v1/jobs", params={"status": "running"}).json()["total"]
        max_running = max(max_running, running)
        done = client.get("/api/v1/jobs", params={"status": "succeeded,failed,cancelled"}).json()["total"]
        if done == 6:
            break
        time.sleep(0.05)
    assert max_running <= 2
    assert all(client.get(f"/api/v1/jobs/{j}").json()["status"] == "succeeded" for j in ids)


def test_sse_stream_delivers_events_and_end(client: TestClient, ds: dict[str, Any]) -> None:
    m = create_model(client, "lr", "LogisticRegression")
    e = create_experiment(client, name="s", model_id=m["id"], dataset_version_id=ds["versions"][0]["id"])
    jid = e["jobs"][0]["id"]
    types: list[str] = []
    with client.stream("GET", f"/api/v1/jobs/{jid}/stream") as resp:
        assert resp.headers["content-type"].startswith("text/event-stream")
        for line in resp.iter_lines():
            if line.startswith("event: "):
                types.append(line[7:])
                if line == "event: end":
                    break
    assert "progress" in types and "metric" in types and types[-1] == "end"


def test_delete_conflicts_and_orphan_recovery(client: TestClient, ds: dict[str, Any]) -> None:
    m = create_model(client, "lr", "LogisticRegression")
    e = create_experiment(client, name="x", model_id=m["id"], dataset_version_id=ds["versions"][0]["id"])
    wait_job(client, e["jobs"][0]["id"])
    assert client.delete(f"/api/v1/models/{m['id']}").status_code == 409
    assert client.delete(f"/api/v1/datasets/{ds['id']}").status_code == 409
    from mpa.api.db import Job

    app = client.app  # type: ignore[attr-defined]
    with app.state.session_factory() as s:
        s.add(Job(experiment_id=e["id"], status="running"))
        s.commit()
    assert app.state.scheduler.recover_orphans() == 1
    orphan = client.get("/api/v1/jobs", params={"status": "failed"}).json()["items"][0]
    assert orphan["error_code"] == "orphaned"


def test_advisor_endpoint_insufficient_data(client: TestClient, ds: dict[str, Any]) -> None:
    r = client.get("/api/v1/advisor/recommend", params={"dataset_version_id": ds["versions"][0]["id"]})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "insufficient_data" and body["ranking"] == []


def test_migrations_up_down_up(tmp_path: Path) -> None:
    import sqlite3

    from mpa.migrations import downgrade, upgrade

    url = f"sqlite:///{tmp_path / 'm.db'}"
    upgrade(url)
    tables = {r[0] for r in sqlite3.connect(tmp_path / "m.db").execute("select name from sqlite_master")}
    assert {"models", "datasets", "experiments", "jobs", "results", "metric_values"} <= tables
    downgrade(url, "base")
    upgrade(url)


def test_pytorch_train_on_accelerator_then_evaluate(client: TestClient, ds: dict[str, Any]) -> None:
    torch = pytest.importorskip("torch")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    m = create_model(client, "torch-mlp", "TorchMLPClassifier", params={"hidden_layers": [32]})
    r = client.post(
        "/api/v1/models",
        json={
            "name": "bad",
            "framework": "pytorch",
            "estimator": "TorchMLPClassifier",
            "task": "classification",
            "params": {"activation": "swish"},
        },
    )
    assert r.status_code == 422
    dv = ds["versions"][0]["id"]
    e = create_experiment(
        client,
        name="torch",
        model_id=m["id"],
        dataset_version_id=dv,
        device=device,
        training={"epochs": 15, "learning_rate": 0.005},
    )
    assert wait_job(client, e["jobs"][0]["id"])["status"] == "succeeded"
    res = result_for(client, e["id"])
    assert res["environment"]["device"]["used"] == device and res["environment"]["device"]["verified"]
    assert res["metrics"]["accuracy"]["value"] > 0.85
    ver = client.get(f"/api/v1/models/{m['id']}").json()["versions"][0]
    assert ver["format"] == "mpa-torch"
    ev = create_experiment(
        client, name="torch-eval", kind="evaluate", model_id=m["id"], dataset_version_id=dv, device=device
    )
    assert wait_job(client, ev["jobs"][0]["id"])["status"] == "succeeded"
    assert result_for(client, ev["id"])["metrics"]["accuracy"]["value"] == res["metrics"]["accuracy"]["value"]


def test_tradeoff_advisor_endpoint(client: TestClient, ds: dict[str, Any], settings: Settings) -> None:
    import shutil

    from mpa.engine.advisor.tradeoff import runs_filename
    from mpa.engine.env import build_manifest, hardware_key

    url, dv = "/api/v1/advisor/tradeoff", ds["versions"][0]["id"]
    r = client.get(url, params={"dataset_version_id": dv})
    assert r.status_code == 422 and "No measurements for this device" in r.json()["detail"]

    # Real CC18 measurements (tests/fixtures), placed as this device's file
    runs = settings.home / "meta_runs"
    runs.mkdir()
    fixture = Path(__file__).parent / "fixtures" / "meta_runs_cc18_small.jsonl"
    shutil.copy(fixture, runs / runs_filename(hardware_key(build_manifest(0, {}, None))))

    body = client.get(url, params={"dataset_version_id": dv}).json()
    cands = body["candidates"]
    assert len(cands) == 9 and body["pick"] == cands[0]["model"]  # no budget: highest predicted accuracy
    for c in cands:
        for k in ("balanced_accuracy", "latency_batch1_ms", "memory_mb", "train_s"):
            assert c[k]["kind"] == "estimated" and c[k]["lo"] <= c[k]["pred"] <= c[k]["hi"]
    assert any(c["pareto"] for c in cands)

    tight = client.get(url, params={"dataset_version_id": dv, "latency_budget_ms": 1e-6}).json()
    assert (
        tight["abstained"]
        and tight["pick"] is None
        and not any(c["fits_budget"] for c in tight["candidates"])
    )

    picked = client.get(url, params={"dataset_version_id": dv, "memory_budget_mb": 1e6}).json()
    assert picked["pick"] is not None
    fit = next(c for c in picked["candidates"] if c["model"] == picked["pick"])
    assert fit["fits_budget"]
