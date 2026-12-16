"""Download the OpenML-CC18 benchmark suite (72 classification datasets) as Parquet + a manifest.

Usage: python scripts/fetch_openml_cc18.py [out_dir]   (default: data/openml_cc18)
Each dataset keeps its OpenML id, licence and citation in manifest.json; re-runs skip finished files.
"""

import json
import sys
from pathlib import Path

import openml

out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/openml_cc18")
out.mkdir(parents=True, exist_ok=True)
manifest_path = out / "manifest.json"
manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

suite = openml.study.get_suite(99)  # OpenML-CC18
for i, task_id in enumerate(suite.tasks, 1):
    task = openml.tasks.get_task(task_id, download_splits=False)
    ds = openml.datasets.get_dataset(task.dataset_id, download_data=True, download_qualities=False)
    path = out / f"{ds.dataset_id}_{ds.name}.parquet"
    if str(ds.dataset_id) in manifest and path.exists():
        continue
    X, y, _, _ = ds.get_data(target=task.target_name, dataset_format="dataframe")
    X[task.target_name] = y
    X.to_parquet(path)
    manifest[str(ds.dataset_id)] = {
        "name": ds.name,
        "task_id": task_id,
        "target": task.target_name,
        "file": path.name,
        "rows": len(X),
        "columns": X.shape[1],
        "licence": ds.licence,
        "citation": ds.citation,
        "url": f"https://www.openml.org/d/{ds.dataset_id}",
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )  # save progress after each dataset
    print(f"[{i}/{len(suite.tasks)}] {ds.name}: {X.shape}", flush=True)

assert len(manifest) == len(suite.tasks), f"only {len(manifest)}/{len(suite.tasks)} datasets saved"
print(f"done: {len(manifest)} datasets in {out}")
