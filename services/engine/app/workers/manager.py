"""Isolated uv environment provisioner and JSON-RPC 2.0 subprocess worker client."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import yaml
from voice_studio_sdk import AdapterManifest

from ..config import Settings
from ..core.hardware import HardwareProfile
from ..media.audio_ops import subprocess_no_window_kwargs

SAFE_ENV_KEYS = (
    "PATH",
    "HOME",
    "USERPROFILE",
    "SYSTEMROOT",
    "LOCALAPPDATA",
    "APPDATA",
    "PROGRAMDATA",
    "TMPDIR",
    "TEMP",
    "TMP",
    "VOICE_STUDIO_UV_BIN",
    "VOICE_STUDIO_FFMPEG_BIN",
    "VOICE_STUDIO_FFPROBE_BIN",
    "VOICE_STUDIO_SDK_DIR",
    "UV_CACHE_DIR",
    "UV_PYTHON_INSTALL_DIR",
    "ZEROTTS_VOICES_HOME",
)


def build_sanitized_env(settings: Settings) -> dict[str, str]:
    """Build minimal allowlisted environment for worker subprocesses (strips tokens/keys)."""
    env: dict[str, str] = {}
    for key in SAFE_ENV_KEYS:
        if key in os.environ:
            env[key] = os.environ[key]
    env["HF_HOME"] = str(settings.hf_home)
    env["VOICE_STUDIO_DATA_DIR"] = str(settings.data_dir)
    env["PYTHONUNBUFFERED"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["OMP_NUM_THREADS"] = "4"
    if sys.platform == "darwin":
        # Prevent PyTorch MPS unified memory allocator from exhausting macOS system RAM
        env["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.7"
        env["PYTORCH_MPS_LOW_WATERMARK_RATIO"] = "0.35"
    elif sys.platform == "linux":
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:128"
    elif sys.platform == "win32":
        env["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
    return env


def resolve_uv_binary() -> str:
    """Locate uv binary from env override, PATH, or common install locations."""
    explicit = os.environ.get("VOICE_STUDIO_UV_BIN", "").strip()
    if explicit and Path(explicit).is_file():
        return explicit

    found = shutil.which("uv")
    if found:
        return found

    uv_name = "uv.exe" if sys.platform == "win32" else "uv"
    candidates = [
        Path.home() / ".local" / "bin" / uv_name,
        Path.home() / ".cargo" / "bin" / uv_name,
    ]
    if sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app_data:
            candidates.append(Path(local_app_data) / "uv" / uv_name)

    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return uv_name


def _venv_python_path(venv_dir: Path) -> Path:
    if sys.platform == "win32":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


class DriverSpec:
    """Resolved manifest and adapter entrypoint for a driver or user plugin."""

    def __init__(self, manifest: AdapterManifest, adapter_path: Path, is_builtin: bool) -> None:
        self.manifest = manifest
        self.adapter_path = adapter_path
        self.is_builtin = is_builtin


def load_driver_registry(settings: Settings) -> dict[str, DriverSpec]:
    """Scan built-in drivers and user adapters."""
    registry: dict[str, DriverSpec] = {}
    sources = [(settings.drivers_dir, True), (settings.adapters_dir, False)]
    for root, is_builtin in sources:
        if not root.exists():
            continue
        for folder in sorted(root.iterdir()):
            manifest_file = folder / "manifest.yaml"
            adapter_file = folder / "adapter.py"
            if not manifest_file.is_file() or not adapter_file.is_file():
                continue
            raw = yaml.safe_load(manifest_file.read_text(encoding="utf-8")) or {}
            manifest = AdapterManifest.model_validate(raw)
            registry[manifest.id] = DriverSpec(
                manifest=manifest,
                adapter_path=adapter_file,
                is_builtin=is_builtin,
            )
    return registry


class EnvProvisioner:
    """Creates and updates isolated uv virtual environments per driver/adapter."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._locks: dict[str, asyncio.Lock] = {}

    def _lock_for(self, env_id: str) -> asyncio.Lock:
        if env_id not in self._locks:
            self._locks[env_id] = asyncio.Lock()
        return self._locks[env_id]

    def is_env_ready(self, driver: DriverSpec) -> bool:
        """Return True if the isolated driver venv matches the declared manifest version."""
        venv_dir = self._settings.envs_dir / driver.manifest.id
        python_exe = _venv_python_path(venv_dir)
        marker = venv_dir / ".provisioned"
        return (
            python_exe.exists()
            and marker.exists()
            and marker.read_text(encoding="utf-8").strip() == driver.manifest.version
        )

    async def ensure_env(self, driver: DriverSpec, hardware: HardwareProfile) -> Path:
        """Return python executable inside an isolated uv venv, creating it if missing."""
        env_id = driver.manifest.id
        async with self._lock_for(env_id):
            venv_dir = self._settings.envs_dir / env_id
            python_exe = _venv_python_path(venv_dir)
            marker = venv_dir / ".provisioned"
            if (
                python_exe.exists()
                and marker.exists()
                and marker.read_text(encoding="utf-8").strip() == driver.manifest.version
            ):
                return python_exe

            if venv_dir.exists():
                shutil.rmtree(venv_dir, ignore_errors=True)

            uv_bin = resolve_uv_binary()
            await _run_cmd([uv_bin, "venv", str(venv_dir), "--python", driver.manifest.python])

            packages = self._select_packages(driver.manifest, hardware)
            install_cmd = [
                uv_bin,
                "pip",
                "install",
                "--python",
                str(python_exe),
                "--upgrade",
            ]
            index_url = self._pytorch_index_url(hardware)
            if index_url:
                install_cmd.extend(["--extra-index-url", index_url])

            if self._settings.sdk_dir.exists():
                install_cmd.append(str(self._settings.sdk_dir))
            install_cmd.extend(packages)

            await _run_cmd(install_cmd)
            marker.write_text(driver.manifest.version, encoding="utf-8")
            return python_exe

    @staticmethod
    def adapt_packages_for_hardware(
        packages: list[str],
        hardware: HardwareProfile,
    ) -> list[str]:
        """Adjust driver package specs for platform constraints (e.g. macOS Intel PyTorch)."""
        is_macos_intel = (
            hardware.os.lower() == "darwin"
            and hardware.arch.lower() in {"x86_64", "amd64"}
        )
        if not is_macos_intel:
            return list(packages)

        adapted: list[str] = []
        has_torch = False
        has_numpy = False
        for pkg in packages:
            stripped = pkg.strip()
            lowered = stripped.lower()
            if lowered == "torch":
                adapted.append("torch==2.2.2")
                has_torch = True
            elif lowered == "torchaudio":
                adapted.append("torchaudio==2.2.2")
                has_torch = True
            elif lowered == "numpy":
                adapted.append("numpy<2")
                has_numpy = True
            else:
                if lowered.startswith(("torch==", "torch>=", "torch<=", "torchaudio")):
                    has_torch = True
                if lowered.startswith("numpy"):
                    has_numpy = True
                adapted.append(stripped)

        if has_torch and not has_numpy:
            adapted.append("numpy<2")
        return adapted

    @staticmethod
    def _select_packages(manifest: AdapterManifest, hardware: HardwareProfile) -> list[str]:
        deps = manifest.dependencies
        selected: list[str] = list(deps.get("common", []))
        for acc in hardware.accelerators:
            if acc in deps:
                selected.extend(deps[acc])
                break
        return EnvProvisioner.adapt_packages_for_hardware(selected, hardware)

    @staticmethod
    def _pytorch_index_url(hardware: HardwareProfile) -> str | None:
        if hardware.os == "darwin":
            return None
        if "cuda" in hardware.accelerators:
            return "https://download.pytorch.org/whl/cu124"
        if "rocm" in hardware.accelerators:
            return "https://download.pytorch.org/whl/rocm6.2"
        return None


async def _run_cmd(cmd: list[str]) -> None:
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        **subprocess_no_window_kwargs(),
    )
    _, stderr = await proc.communicate()
    if proc.returncode != 0:
        err_text = stderr.decode("utf-8", errors="replace").strip()
        if len(err_text) > 1200:
            err_text = f"...{err_text[-1200:]}"
        raise RuntimeError(f"Command failed ({' '.join(cmd[:4])}): {err_text}")


class WorkerProcess:
    """Manages one isolated adapter subprocess over newline-delimited JSON-RPC 2.0."""

    def __init__(
        self,
        python_exe: Path,
        adapter_path: Path,
        env: dict[str, str],
        extra_pythonpath: Path | None = None,
    ) -> None:
        self._python_exe = python_exe
        self._adapter_path = adapter_path
        self._env = dict(env)
        if extra_pythonpath is not None:
            existing = self._env.get("PYTHONPATH", "")
            self._env["PYTHONPATH"] = (
                f"{extra_pythonpath}{os.pathsep}{existing}" if existing else str(extra_pythonpath)
            )
        self._proc: asyncio.subprocess.Process | None = None
        self._rpc_lock = asyncio.Lock()
        self._next_id = 1

    @property
    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    async def start(self) -> None:
        """Spawn the worker subprocess and verify connectivity via ping."""
        if self.is_alive:
            return
        self._proc = await asyncio.create_subprocess_exec(
            str(self._python_exe),
            "-m",
            "voice_studio_sdk.worker_runner",
            "--adapter",
            str(self._adapter_path),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=self._env,
            **subprocess_no_window_kwargs(),
        )
        await self.call("ping", {}, timeout=30.0)

    async def call(
        self,
        method: str,
        params: dict[str, Any],
        timeout: float = 120.0,
    ) -> dict[str, Any]:
        """Send a single JSON-RPC request and await the matching response."""
        async with self._rpc_lock:
            if not self.is_alive or self._proc is None:
                raise RuntimeError("Worker subprocess is not running")
            if self._proc.stdin is None or self._proc.stdout is None:
                raise RuntimeError("Worker subprocess pipes unavailable")

            req_id = self._next_id
            self._next_id += 1
            payload = json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
            self._proc.stdin.write((payload + "\n").encode("utf-8"))
            await self._proc.stdin.drain()

            line_bytes = await asyncio.wait_for(self._proc.stdout.readline(), timeout=timeout)
            if not line_bytes:
                stderr_tail = ""
                if self._proc.stderr is not None:
                    with contextlib.suppress(Exception):
                        raw_err = await asyncio.wait_for(self._proc.stderr.read(), timeout=1.0)
                        stderr_tail = raw_err.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"Worker exited unexpectedly during '{method}': {stderr_tail}")

            response = json.loads(line_bytes.decode("utf-8"))
            if "error" in response and response["error"] is not None:
                err = response["error"]
                raise RuntimeError(f"Worker RPC error ({method}): {err.get('message', err)}")
            return dict(response.get("result") or {})

    async def terminate(self) -> None:
        """Gracefully shutdown and reap the worker subprocess."""
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        if proc.returncode is None:
            with contextlib.suppress(Exception):
                if proc.stdin is not None:
                    msg = json.dumps({"jsonrpc": "2.0", "id": 0, "method": "shutdown", "params": {}})
                    proc.stdin.write((msg + "\n").encode("utf-8"))
                    await proc.stdin.drain()
            try:
                await asyncio.wait_for(proc.wait(), timeout=3.0)
            except TimeoutError:
                proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except TimeoutError:
                    proc.kill()
                    await proc.wait()
