"""Environment manifest recorded with every result, so experiments are interpretable and reproducible."""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import subprocess
from datetime import UTC, datetime
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import mpa
from mpa.engine.hardware.detect import detect, low_power_mode

TRACKED_PACKAGES = (
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "skops",
    "torch",
    "tensorflow",
    "xgboost",
    "lightgbm",
    "transformers",
)


def package_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for p in TRACKED_PACKAGES:
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = None
    return out


@lru_cache(maxsize=1)
def git_sha() -> str | None:
    root = Path(mpa.__file__).resolve().parent.parent
    git = shutil.which("git")
    if not (root / ".git").exists() or git is None:
        return None
    try:
        out = subprocess.run(
            [git, "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        dirty = subprocess.run(
            [git, "-C", str(root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")


def config_hash(config: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()[:16]


def build_manifest(
    seed: int, config: dict[str, Any], dataset_fingerprint: str | None, device: dict[str, Any] | None = None
) -> dict[str, Any]:
    hw = detect(probe_accelerators=False).to_dict()
    return {
        "created_at": datetime.now(UTC).isoformat(),
        "mpa_version": mpa.__version__,
        "mpa_git_sha": git_sha(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "hardware": {
            k: hw[k]
            for k in (
                "os",
                "os_version",
                "arch",
                "cpu_model",
                "cpu_cores_physical",
                "cpu_cores_logical",
                "ram_total_bytes",
                "apple_silicon",
                "gpu_name",
                "gpu_cores",
            )
        },
        "low_power_mode": low_power_mode(),
        "packages": package_versions(),
        "seed": seed,
        "config": config,
        "config_hash": config_hash(config),
        "dataset_fingerprint": dataset_fingerprint,
        "device": device or {"requested": "cpu", "used": "cpu", "verified": True},
    }


def hardware_key(manifest: dict[str, Any]) -> str:
    """Short identifier used to flag comparisons across different hardware."""
    h = manifest.get("hardware", {})
    return f"{h.get('cpu_model')}|{h.get('cpu_cores_logical')}c|{(h.get('ram_total_bytes') or 0) // 2**30}GiB|{h.get('os')}"
