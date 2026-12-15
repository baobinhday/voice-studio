"""Hardware capability detector for macOS Apple Silicon, Windows/Linux CUDA, ROCm, and CPU."""

from __future__ import annotations

import platform
import subprocess
import sys
from typing import Any, Literal

import psutil
from pydantic import BaseModel

SIXTEEN_GIB = 16 * 1024**3


class HardwareProfile(BaseModel):
    """Detected host hardware and recommended inference routing."""

    os: str
    arch: str
    accelerators: list[str]
    preferred_device: str
    preferred_drivers: list[str]
    total_ram_bytes: int
    available_ram_bytes: int
    vram_bytes: int | None = None
    recommended_slot_mode: Literal["dual", "single"]


def _no_window_kwargs() -> dict[str, Any]:
    if sys.platform == "win32" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        return {"creationflags": subprocess.CREATE_NO_WINDOW}
    return {}


def _detect_nvidia_vram_bytes() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
            **_no_window_kwargs(),
        )
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        return None

    lines = [line.strip() for line in out.splitlines() if line.strip()]
    if not lines:
        return None
    try:
        mib = max(int(line.split()[0]) for line in lines)
    except ValueError:
        return None
    return mib * 1024 * 1024


def _has_rocm() -> bool:
    try:
        res = subprocess.run(
            ["rocminfo"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            check=False,
        )
        return res.returncode == 0
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        return False


def detect_hardware() -> HardwareProfile:
    """Detect OS, CPU architecture, accelerators, memory, and slot mode."""
    sys_name = platform.system().lower()
    machine = platform.machine().lower()
    vm = psutil.virtual_memory()

    accelerators: list[str] = ["cpu"]
    preferred_device = "cpu"
    preferred_drivers = ["onnx-gguf", "transformers"]
    vram_bytes: int | None = None

    if sys_name == "darwin" and machine in {"arm64", "aarch64"}:
        accelerators = ["mlx", "mps", "cpu"]
        preferred_device = "mps"
        preferred_drivers = ["mlx-audio", "transformers", "onnx-gguf"]
        effective_memory = vm.total
    elif sys_name == "darwin" and machine in {"x86_64", "amd64"}:
        accelerators = ["cpu"]
        preferred_device = "cpu"
        preferred_drivers = ["onnx-gguf", "faster-whisper", "vieneu-tts", "zerotts", "transformers"]
        effective_memory = vm.total
    else:
        vram_bytes = _detect_nvidia_vram_bytes()
        if vram_bytes is not None:
            accelerators = ["cuda", "cpu"]
            preferred_device = "cuda"
            preferred_drivers = ["transformers", "onnx-gguf"]
            effective_memory = vram_bytes
        elif sys_name == "linux" and _has_rocm():
            accelerators = ["rocm", "cpu"]
            preferred_device = "cuda"  # PyTorch ROCm uses cuda device namespace
            preferred_drivers = ["transformers", "onnx-gguf"]
            effective_memory = vm.total
        else:
            effective_memory = vm.total

    slot_mode: Literal["dual", "single"] = "dual" if effective_memory >= SIXTEEN_GIB else "single"

    return HardwareProfile(
        os=sys_name,
        arch=machine,
        accelerators=accelerators,
        preferred_device=preferred_device,
        preferred_drivers=preferred_drivers,
        total_ram_bytes=vm.total,
        available_ram_bytes=vm.available,
        vram_bytes=vram_bytes,
        recommended_slot_mode=slot_mode,
    )
