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
    kind: str  # "mps" | "cuda"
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
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
        # ARM kernels list part numbers only; lscpu translates them ("Neoverse-N2", "Cortex-A76").
        for line in (_run(["lscpu"]) or "").splitlines():
            if line.startswith("Model name:") and not line.endswith((":", "-")):
                return line.split(":", 1)[1].strip()
    if sys.platform == "win32":
        import winreg

        with (
            contextlib.suppress(OSError),
            winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            ) as key,
        ):
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
    return platform.processor() or platform.machine() or None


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


def low_power_mode() -> bool | None:
    """Whether the system is slowing the processor to save energy; None where that cannot be read.

    Re-measured latencies were about 1.4 times longer in it (docs/problem-statement.md §11): not comparable."""
    if platform.system() == "Darwin":
        for line in (_run(["pmset", "-g"]) or "").splitlines():
            key, _, value = line.strip().partition(" ")
            if key in ("powermode", "lowpowermode"):  # powermode: 0 automatic, 1 low, 2 high
                return value.strip() == "1"
    if platform.system() == "Linux":
        with contextlib.suppress(OSError):
            return (
                Path("/sys/firmware/acpi/platform_profile").read_text(encoding="utf-8").strip() == "low-power"
            )
    return None


def detect(storage_path: Path | None = None, probe_accelerators: bool = True) -> HardwareProfile:
    vm = psutil.virtual_memory()
    disk = None
    with contextlib.suppress(OSError):
        disk = shutil.disk_usage(storage_path or Path.home()).free
    apple = _is_apple_silicon()
    gpu_name, gpu_cores = _mac_gpu() if platform.system() == "Darwin" else (None, None)
    accs: list[Accelerator] = []
    if probe_accelerators:
        accs = _torch_accelerators()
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
        "gpu": None,  # no portable, permission-free API; reported as unavailable
        "gpu_note": "GPU utilisation is not measured: there is no permission-free way that works on every system",
        "python_executable": sys.executable,
    }
