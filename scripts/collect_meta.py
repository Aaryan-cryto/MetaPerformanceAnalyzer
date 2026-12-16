"""Collect the meta-dataset defined in docs/problem-statement.md §4.

One isolated worker process per (dataset, model), run strictly one at a time (parallel jobs would
contaminate each other's timings). Appends one JSON line per job to <out>/<hardware>.jsonl and
skips pairs already recorded, so it can be stopped and resumed.

Usage: python scripts/collect_meta.py [--data data/openml_cc18] [--out data/meta_runs] [--limit N]
"""

import argparse
import json
import math
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

from mpa.engine.advisor.meta_features import MetaFeatureExtractor
from mpa.engine.advisor.tradeoff import (
    MEASURE_BENCHMARK,
    MEASURE_SEED,
    MEASURE_SPLIT,
    measured_targets,
    runs_filename,
)
from mpa.engine.env import build_manifest, hardware_key
from mpa.engine.hardware.detect import low_power_mode
from mpa.engine.jobs.events import to_jsonable

PROTOCOL_VERSION = 1
MODELS = [
    "LogisticRegression",
    "GaussianNB",
    "KNeighborsClassifier",
    "DecisionTreeClassifier",
    "RandomForestClassifier",
    "ExtraTreesClassifier",
    "HistGradientBoostingClassifier",
    "MLPClassifier",
    "SVC",
    "XGBClassifier",
    "LGBMClassifier",
]
FRAMEWORKS = {"XGBClassifier": "xgboost", "LGBMClassifier": "lightgbm"}  # the others are scikit-learn
TIMEOUT_S = 900
MAX_LATENCY_DRIFT = 0.05  # log10; the retest noise was 0.017
MEMORY_LIMIT_MB = 8192


def to_row(r: dict) -> dict:
    m, bench = r["metrics"], r.get("benchmark") or {}
    return {
        **measured_targets(r),
        "accuracy": m["accuracy"]["value"],
        "model_size_bytes": (bench.get("model_size_bytes") or {}).get("value"),
        "n_params": (bench.get("parameter_count") or {}).get("value"),
        "split": r["data"]["split"],
        "fingerprint": r["data"]["fingerprint"],
        "packages": r["environment"]["packages"],
        "git_sha": r["environment"]["mpa_git_sha"],
    }


def run_one(path: Path, target: str, model: str, workdir: Path) -> dict:
    spec = {
        "job_id": f"{path.stem}-{model}",
        "kind": "train",
        "task": "classification",
        "dataset": {"path": str(path), "target": target},
        "model": {"framework": FRAMEWORKS.get(model, "sklearn"), "estimator": model},
        "split": MEASURE_SPLIT,
        "metrics": ["balanced_accuracy", "accuracy"],
        "benchmark": MEASURE_BENCHMARK,
        "seed": MEASURE_SEED,
        "output_dir": str(workdir / "out"),
        "memory_limit_mb": MEMORY_LIMIT_MB,
    }
    spec_path = workdir / "spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "mpa.engine.jobs.worker", str(spec_path)],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "elapsed_s": time.perf_counter() - t0}
    elapsed = time.perf_counter() - t0
    events = [json.loads(line) for line in proc.stdout.splitlines() if line.startswith("{")]
    result = next((e["payload"] for e in events if e["type"] == "result"), None)
    if proc.returncode != 0 or result is None:
        err = next((e["payload"] for e in reversed(events) if e["type"] == "error"), {})
        return {
            "status": "failed",
            "exit_code": proc.returncode,
            "error_code": err.get("code"),
            "error": str(err.get("message"))[:500],
            "elapsed_s": elapsed,
        }
    return {"status": "ok", "elapsed_s": elapsed, **to_row(result)}


def check(data: Path, entries: list, recorded: list[dict]) -> bool:
    """Measure known pairs again: may new rows be added to the old ones? (docs/problem-statement.md §11)"""
    old = {(r["dataset_id"], r["model"]): r for r in recorded if r["status"] == "ok"}
    diffs: dict[str, list[float]] = {t: [] for t in ("lat1_s", "lat256_row_s", "mem_bytes", "train_s")}
    for model in ("LogisticRegression", "HistGradientBoostingClassifier"):
        for ds_id, info in entries[:12]:
            if (ds_id, model) not in old:
                continue
            with tempfile.TemporaryDirectory(prefix="mpa-collect-") as tmp:
                new = run_one(data / info["file"], info["target"], model, Path(tmp))
            for t, d in diffs.items():
                d.append(math.log10(new[t] / old[ds_id, model][t]))
    if not diffs["lat1_s"]:
        sys.exit("Nothing to compare: there are no recorded rows for these models yet.")
    for t, d in diffs.items():
        size = statistics.median(map(abs, d))
        print(f"{t:13} median change {statistics.median(d):+.3f} log10, median size {size:.3f}")
    ok = statistics.median(map(abs, diffs["lat1_s"])) <= MAX_LATENCY_DRIFT
    print("OK to add rows." if ok else "Latency has drifted: close other programs, plug in, and try again.")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/openml_cc18")
    ap.add_argument("--out", default="data/meta_runs")
    ap.add_argument("--limit", type=int, help="only the N smallest datasets (pilot)")
    ap.add_argument("--check", action="store_true", help="only compare this machine with the recorded rows")
    args = ap.parse_args()

    if low_power_mode():
        sys.exit("Low power mode is on: every timing would be too slow. Turn it off and start again.")

    data = Path(args.data)
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    entries = sorted(manifest.items(), key=lambda kv: kv[1]["rows"] * kv[1]["columns"])  # small first
    if args.limit:
        entries = entries[: args.limit]

    env = build_manifest(0, {}, None)
    hw_key = hardware_key(env)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    out_file = out / runs_filename(hw_key)
    recorded = []
    if out_file.exists():
        recorded = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines()]
    if args.check:
        sys.exit(0 if check(data, entries, recorded) else 1)
    done = {(r["dataset_id"], r["model"]) for r in recorded}

    total = len(entries) * len(MODELS)
    i = 0
    for ds_id, info in entries:
        path = data / info["file"]
        mf = None
        for model in MODELS:
            i += 1
            if (ds_id, model) in done:
                continue
            if mf is None:  # meta-features from the raw data, once per dataset
                mf = to_jsonable(MetaFeatureExtractor(info["target"]).extract_features(pd.read_parquet(path)))
            with tempfile.TemporaryDirectory(prefix="mpa-collect-") as tmp:
                res = run_one(path, info["target"], model, Path(tmp))
            row = {
                "protocol_version": PROTOCOL_VERSION,
                "dataset_id": ds_id,
                "dataset": info["name"],
                "task_id": info["task_id"],
                "model": model,
                "seed": MEASURE_SEED,
                "meta_features": mf,
                "hardware_key": hw_key,
                "hardware": env["hardware"],
                **res,
            }
            with out_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(to_jsonable(row)) + "\n")
            print(
                f"[{i}/{total}] {info['name']} {model}: {res['status']} "
                f"bal_acc={res.get('bal_acc')} {res['elapsed_s']:.1f}s",
                flush=True,
            )
    print(f"done -> {out_file}")


if __name__ == "__main__":
    main()
