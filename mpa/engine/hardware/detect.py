"""Hardware detection. Platform specifics are isolated in small helpers; nothing is assumed.

Accelerator availability is reported per framework and only if the framework is installed.
For PyTorch MPS/CUDA, availability is *verified* by allocating a tiny tensor on the device.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import psutil


@dataclass
class Accelerator:
    kind: str  # "mps" | "cuda" | "metal"
    framework: str
    name: str | None
    available: bool
    verified: bool
    detail: str | None = None


@dataclass
class HardwareProfile:
    os: str
    os_version: str
    arch: str
    cpu_model: str | None
    cpu_cores_physical: int | None
    cpu_cores_logical: int | None
    ram_total_bytes: int
    ram_available_bytes: int
    disk_free_bytes: int | None
    python_version: str
    python_implementation: str
    apple_silicon: bool
    gpu_name: str | None = None
    gpu_cores: int | None = None
    accelerators: list[Accelerator] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _run(cmd: list[str], timeout: float = 5.0) -> str | None:
    exe = shutil.which(cmd[0])
    if exe is None:
        return None
    try:
        out = subprocess.run([exe, *cmd[1:]], capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _cpu_model() -> str | None:
    system = platform.system()
    if system == "Darwin":
        return _run(["sysctl", "-n", "machdep.cpu.brand_string"])
    if system == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.lower().startswith(("model name", "hardware")):
                    return line.split(":", 1)[1].strip()
        except OSError:
            return None
    return platform.processor() or None


def _is_apple_silicon() -> bool:
    if platform.system() != "Darwin":
        return False
    if platform.machine() == "arm64":
        return True
    # x86_64 Python under Rosetta on an Apple Silicon Mac
    return _run(["sysctl", "-n", "hw.optional.arm64"]) == "1"


@lru_cache(maxsize=1)
def _mac_gpu() -> tuple[str | None, int | None]:
    raw = _run(["system_profiler", "SPDisplaysDataType", "-json"], timeout=10)
    if not raw:
        return None, None
    try:
        gpus = json.loads(raw).get("SPDisplaysDataType", [])
    except json.JSONDecodeError:
        return None, None
    if not gpus:
        return None, None
    g = gpus[0]
    cores = g.get("sppci_cores")
    return g.get("sppci_model") or g.get("_name"), int(cores) if str(cores).isdigit() else None


def _torch_accelerators() -> list[Accelerator]:
    if importlib.util.find_spec("torch") is None:
        return []
    try:
        import torch
    except Exception as exc:  # broken install
        return [Accelerator("unknown", "pytorch", None, False, False, f"torch import failed: {exc}")]
    accs: list[Accelerator] = []
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_built():
        ok = bool(mps_backend.is_available())
        verified, detail = False, None
        if ok:
            try:
                verified = str((torch.ones(2, device="mps") * 2).device).startswith("mps")
            except Exception as exc:
                detail = f"allocation failed: {exc}"
        accs.append(
            Accelerator("mps", "pytorch", "Apple GPU (Metal Performance Shaders)", ok, verified, detail)
        )
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            name = torch.cuda.get_device_name(i)
            try:
                verified = str(torch.ones(1, device=f"cuda:{i}").device).startswith("cuda")
            except Exception:
                verified = False
            accs.append(Accelerator("cuda", "pytorch", name, True, verified))
    return accs


def _tensorflow_accelerators() -> list[Accelerator]:
    if importlib.util.find_spec("tensorflow") is None:
        return []
    try:
        import tensorflow as tf
    except Exception as exc:
        return [Accelerator("unknown", "tensorflow", None, False, False, f"tensorflow import failed: {exc}")]
    gpus = tf.config.list_physical_devices("GPU")
    kind = "metal" if platform.system() == "Darwin" else "cuda"
    return [
        Accelerator(kind, "tensorflow", g.name, True, False, "listed by TensorFlow; not yet exercised")
        for g in gpus
    ]


def detect(storage_path: Path | None = None, probe_accelerators: bool = True) -> HardwareProfile:
    vm = psutil.virtual_memory()
    disk = None
    with contextlib.suppress(OSError):
        disk = shutil.disk_usage(storage_path or Path.home()).free
    apple = _is_apple_silicon()
    gpu_name, gpu_cores = _mac_gpu() if platform.system() == "Darwin" else (None, None)
    accs: list[Accelerator] = []
    if probe_accelerators:
        accs = _torch_accelerators() + _tensorflow_accelerators()
    return HardwareProfile(
        os=platform.system(),
        os_version=(platform.mac_ver()[0] or platform.release())
        if platform.system() == "Darwin"
        else platform.release(),
        arch=platform.machine(),
        cpu_model=_cpu_model(),
        cpu_cores_physical=psutil.cpu_count(logical=False),
        cpu_cores_logical=psutil.cpu_count(logical=True),
        ram_total_bytes=int(vm.total),
        ram_available_bytes=int(vm.available),
        disk_free_bytes=disk,
        python_version=platform.python_version(),
        python_implementation=platform.python_implementation(),
        apple_silicon=apple,
        gpu_name=gpu_name,
        gpu_cores=gpu_cores,
        accelerators=accs,
    )


def live_utilisation() -> dict[str, Any]:
    """Point-in-time system utilisation (cheap; safe to poll)."""
    vm = psutil.virtual_memory()
    load = os.getloadavg() if hasattr(os, "getloadavg") else None
    return {
        "cpu_percent": psutil.cpu_percent(interval=None),
        "cpu_percent_per_core": psutil.cpu_percent(interval=None, percpu=True),
        "ram_used_bytes": int(vm.total - vm.available),
        "ram_total_bytes": int(vm.total),
        "ram_percent": float(vm.percent),
        "load_average": list(load) if load else None,
        "gpu": None,  # no portable, permission-free API for Apple GPU utilisation; reported as unavailable
        "gpu_note": "GPU utilisation is not exposed without elevated privileges on macOS",
        "python_executable": sys.executable,
    }
