"""Isolated uv environment provisioner and JSON-RPC 2.0 subprocess worker client."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import shutil
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import psutil
import yaml
from voice_studio_sdk import AdapterManifest

from ..config import Settings
from ..core.hardware import HardwareProfile
from ..media.audio_ops import subprocess_no_window_kwargs
from .runtimes import (
    detect_local_model_format,
    is_format_compatible_with_native_binary,
    is_vieneu_v3_onnx_dir,
    resolve_espeak_ng_dylib,
    resolve_native_binary,
    resolve_ort_dylib,
)

logger = logging.getLogger(__name__)

NotificationCallback = Callable[[str, dict[str, Any]], None]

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
    "VOICE_STUDIO_RUNTIMES_DIR",
    "VOICE_STUDIO_NATIVE_WORKERS_DIR",
    "ORT_DYLIB_PATH",
    "ESPEAK_NG_DYLIB_PATH",
    "ESPEAK_NG_DATA_PATH",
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
    env["VOICE_STUDIO_RUNTIMES_DIR"] = str(settings.runtimes_dir)
    ort_dylib = resolve_ort_dylib(settings)
    if ort_dylib is not None:
        env["ORT_DYLIB_PATH"] = str(ort_dylib)
    espeak_lib, espeak_data = resolve_espeak_ng_dylib(settings)
    if espeak_lib is not None:
        env["ESPEAK_NG_DYLIB_PATH"] = str(espeak_lib)
    if espeak_data is not None:
        env["ESPEAK_NG_DATA_PATH"] = str(espeak_data)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    if sys.platform in ("win32", "darwin"):
        env["USE_HUB_KERNELS"] = "0"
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
    """Resolved manifest and optional Python adapter entrypoint for a driver or user plugin."""

    def __init__(
        self,
        manifest: AdapterManifest,
        adapter_path: Path | None,
        is_builtin: bool,
    ) -> None:
        self.manifest = manifest
        self.adapter_path = adapter_path
        self.is_builtin = is_builtin


def resolve_effective_native_binary_name(
    driver: DriverSpec,
    model_dir: str | Path | None,
) -> str | None:
    """Route VieNeu-TTS v3 Turbo/Nano ONNX dirs to vs-worker-onnx; keep GGUF on vs-worker-gguf."""
    if (
        driver.manifest.id == "vieneu-tts"
        and model_dir is not None
        and is_vieneu_v3_onnx_dir(model_dir)
    ):
        return "vs-worker-onnx"
    binary_name = (driver.manifest.native_binary or "").strip()
    return binary_name or None


def resolve_native_binary_for_driver(
    driver: DriverSpec,
    model_dir: str | Path | None,
    settings: Settings,
) -> Path | None:
    """Return compiled native binary path if driver supports native execution for model_dir."""
    if driver.manifest.runtime not in {"native", "hybrid"}:
        return None
    binary_name = resolve_effective_native_binary_name(driver, model_dir)
    if not binary_name:
        return None
    binary_path = resolve_native_binary(binary_name, settings)
    if binary_path is None:
        return None
    if model_dir is not None:
        fmt = detect_local_model_format(model_dir)
        if fmt != "unknown" and not is_format_compatible_with_native_binary(binary_name, fmt):
            return None
        if fmt == "unknown" and driver.manifest.runtime == "hybrid":
            return None
    elif driver.manifest.runtime == "hybrid":
        return None
    return binary_path


def load_driver_registry(settings: Settings) -> dict[str, DriverSpec]:
    """Scan built-in drivers and user adapters (native drivers may omit adapter.py)."""
    registry: dict[str, DriverSpec] = {}
    sources = [(settings.drivers_dir, True), (settings.adapters_dir, False)]
    for root, is_builtin in sources:
        if not root.exists():
            continue
        for folder in sorted(root.iterdir()):
            manifest_file = folder / "manifest.yaml"
            if not manifest_file.is_file():
                continue
            raw = yaml.safe_load(manifest_file.read_text(encoding="utf-8")) or {}
            manifest = AdapterManifest.model_validate(raw)
            adapter_file = folder / "adapter.py"
            has_adapter = adapter_file.is_file()
            if manifest.runtime != "native" and not has_adapter:
                continue
            registry[manifest.id] = DriverSpec(
                manifest=manifest,
                adapter_path=adapter_file if has_adapter else None,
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

    @staticmethod
    def _env_provision_marker_value(
        manifest_version: str,
        hardware: HardwareProfile | None,
    ) -> str:
        if hardware is not None and hardware.os.lower() != "darwin":
            accs = {a.lower() for a in hardware.accelerators}
            if "cuda" in accs:
                return f"{manifest_version}|cuda-v2"
            if "rocm" in accs:
                return f"{manifest_version}|rocm-v2"
        return manifest_version

    def is_env_ready(
        self,
        driver: DriverSpec,
        model_dir: str | Path | None = None,
        hardware: HardwareProfile | None = None,
    ) -> bool:
        """Return True if a compatible native binary exists or the driver venv matches manifest version."""
        if resolve_native_binary_for_driver(driver, model_dir, self._settings) is not None:
            return True
        venv_dir = self._settings.envs_dir / driver.manifest.id
        python_exe = _venv_python_path(venv_dir)
        marker = venv_dir / ".provisioned"
        expected = self._env_provision_marker_value(driver.manifest.version, hardware)
        return (
            python_exe.exists()
            and marker.exists()
            and marker.read_text(encoding="utf-8").strip() == expected
        )

    async def ensure_env(
        self,
        driver: DriverSpec,
        hardware: HardwareProfile,
        model_dir: str | Path | None = None,
    ) -> Path:
        """Return native binary (skipping uv venv) or python executable inside an isolated uv venv."""
        native_bin = resolve_native_binary_for_driver(driver, model_dir, self._settings)
        if native_bin is not None:
            return native_bin
        env_id = driver.manifest.id
        async with self._lock_for(env_id):
            venv_dir = self._settings.envs_dir / env_id
            python_exe = _venv_python_path(venv_dir)
            marker = venv_dir / ".provisioned"
            expected_marker = self._env_provision_marker_value(driver.manifest.version, hardware)
            if (
                python_exe.exists()
                and marker.exists()
                and marker.read_text(encoding="utf-8").strip() == expected_marker
            ):
                return python_exe

            if venv_dir.exists():
                shutil.rmtree(venv_dir, ignore_errors=True)

            uv_bin = resolve_uv_binary()
            await _run_cmd([uv_bin, "venv", str(venv_dir), "--python", driver.manifest.python])

            packages = self._select_packages(driver.manifest, hardware)

            def _build_cmd(use_torch_backend: bool) -> list[str]:
                cmd = [
                    uv_bin,
                    "pip",
                    "install",
                    "--python",
                    str(python_exe),
                    "--upgrade",
                ]
                if hardware.os.lower() != "darwin":
                    accs = {a.lower() for a in hardware.accelerators}
                    if "cuda" in accs or "rocm" in accs:
                        if use_torch_backend:
                            cmd.extend(["--torch-backend", "auto"])
                        else:
                            for url in self._pytorch_index_urls(hardware):
                                cmd.extend(["--extra-index-url", url])
                            cmd.extend(["--index-strategy", "unsafe-best-match"])

                if driver.adapter_path is not None:
                    excludes_file = driver.adapter_path.parent / "excludes.txt"
                    if excludes_file.is_file():
                        cmd.extend(["--excludes", str(excludes_file)])
                    overrides_file = driver.adapter_path.parent / "overrides.txt"
                    if overrides_file.is_file():
                        cmd.extend(["--overrides", str(overrides_file)])
                if self._settings.sdk_dir.exists():
                    cmd.append(str(self._settings.sdk_dir))
                cmd.extend(packages)
                return cmd

            try:
                await _run_cmd(_build_cmd(use_torch_backend=True))
            except RuntimeError as exc:
                msg_low = str(exc).lower()
                if (
                    "--torch-backend" in msg_low
                    or "no solution found" in msg_low
                    or "unsatisfiable" in msg_low
                ):
                    await _run_cmd(_build_cmd(use_torch_backend=False))
                else:
                    raise
            marker.write_text(expected_marker, encoding="utf-8")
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
    def _pytorch_index_urls(hardware: HardwareProfile) -> list[str]:
        if hardware.os.lower() == "darwin":
            return []
        accs = {a.lower() for a in hardware.accelerators}
        if "cuda" in accs:
            return [
                "https://download.pytorch.org/whl/cu128",
                "https://download.pytorch.org/whl/cu126",
                "https://download.pytorch.org/whl/cu124",
            ]
        if "rocm" in accs:
            return [
                "https://download.pytorch.org/whl/rocm6.4",
                "https://download.pytorch.org/whl/rocm6.2",
            ]
        return []

    @staticmethod
    def _pytorch_index_url(hardware: HardwareProfile) -> str | None:
        urls = EnvProvisioner._pytorch_index_urls(hardware)
        return urls[0] if urls else None


async def _run_cmd(cmd: list[str]) -> None:
    env = {**os.environ, "UV_NO_CONFIG": "1"}
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        env=env,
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
    """Manages one isolated Python or native worker subprocess over newline-delimited JSON-RPC 2.0."""

    def __init__(
        self,
        python_exe: Path | None = None,
        adapter_path: Path | None = None,
        env: dict[str, str] | None = None,
        extra_pythonpath: Path | None = None,
        *,
        native_binary: Path | None = None,
        native_args: list[str] | None = None,
    ) -> None:
        if native_binary is None and (python_exe is None or adapter_path is None):
            raise ValueError("WorkerProcess requires either native_binary or (python_exe, adapter_path)")
        self._native_binary = native_binary
        self._native_args = list(native_args or [])
        self._python_exe = python_exe
        self._adapter_path = adapter_path
        self._env = dict(env or {})
        if extra_pythonpath is not None and native_binary is None:
            existing = self._env.get("PYTHONPATH", "")
            self._env["PYTHONPATH"] = (
                f"{extra_pythonpath}{os.pathsep}{existing}" if existing else str(extra_pythonpath)
            )
        self._proc: asyncio.subprocess.Process | None = None
        self._rpc_lock = asyncio.Lock()
        self._next_id = 1

    @property
    def runtime_kind(self) -> Literal["python", "native"]:
        return "native" if self._native_binary is not None else "python"

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    @property
    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    def rss_bytes(self) -> int:
        """Return current resident set size (RSS) bytes of this worker process, or 0 if unavailable."""
        proc_pid = self.pid
        if proc_pid is None or not self.is_alive:
            return 0
        try:
            return int(psutil.Process(proc_pid).memory_info().rss)
        except (psutil.Error, OSError):
            return 0

    async def start(self) -> None:
        """Spawn the worker subprocess and verify connectivity via ping."""
        if self.is_alive:
            return
        if self._native_binary is not None:
            cmd = [str(self._native_binary), *self._native_args]
        else:
            assert self._python_exe is not None and self._adapter_path is not None
            cmd = [
                str(self._python_exe),
                "-m",
                "voice_studio_sdk.worker_runner",
                "--adapter",
                str(self._adapter_path),
            ]
        self._proc = await asyncio.create_subprocess_exec(
            *cmd,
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
        on_notification: NotificationCallback | None = None,
    ) -> dict[str, Any]:
        """Send a JSON-RPC request, dispatch any streaming notifications, and await matching response."""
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

            deadline = time.monotonic() + timeout
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Worker RPC call '{method}' timed out after {timeout}s")

                line_bytes = await asyncio.wait_for(self._proc.stdout.readline(), timeout=remaining)
                if not line_bytes:
                    stderr_tail = ""
                    if self._proc.stderr is not None:
                        with contextlib.suppress(Exception):
                            raw_err = await asyncio.wait_for(self._proc.stderr.read(), timeout=1.0)
                            stderr_tail = raw_err.decode("utf-8", errors="replace").strip()
                    raise RuntimeError(f"Worker exited unexpectedly during '{method}': {stderr_tail}")

                message = json.loads(line_bytes.decode("utf-8"))
                # One-way JSON-RPC notification (e.g. notifications/progress, notifications/audio_chunk)
                if "method" in message and message.get("id") is None:
                    if on_notification is not None:
                        notif_params = message.get("params")
                        on_notification(
                            str(message["method"]),
                            dict(notif_params) if isinstance(notif_params, dict) else {},
                        )
                    continue

                if "error" in message and message["error"] is not None:
                    err = message["error"]
                    raise RuntimeError(f"Worker RPC error ({method}): {err.get('message', err)}")
                return dict(message.get("result") or {})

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


def _can_python_adapter_load_format(driver_id: str, fmt: str) -> bool:
    return (driver_id, fmt) not in {
        ("kokoro", "onnx"),
        ("faster-whisper", "ggml_whisper"),
    }


async def acquire_driver_worker(
    state: Any,
    record: Any,
    driver: DriverSpec,
    *,
    task_type: Literal["tts", "stt", "music", "stem", "svc"],
    exclusive: bool = False,
    estimated_ram_bytes: int = 0,
    job_id: str | None = None,
    pin_native_stt: bool = True,
    loading_progress: float = 0.65,
    provisioning_progress: float = 0.15,
    loading_stage: str = "loading",
    provisioning_stage: str = "provisioning",
) -> WorkerProcess:
    """Acquire a worker preferring native binary when compatible, with transparent hybrid fallback."""
    config = {
        "task_type": task_type,
        "hf_repo_id": record.hf_repo_id,
        "trust_remote_code": record.trust_remote_code_approved,
    }
    local_fmt = detect_local_model_format(record.local_path)
    python_compatible = _can_python_adapter_load_format(driver.manifest.id, local_fmt)
    native_bin = resolve_native_binary_for_driver(driver, record.local_path, state.settings)
    already_loaded = state.pool.get_loaded_worker(record.id) is not None
    event_bus = getattr(state, "event_bus", None)

    def _emit_model_loading(loading: bool, stage: str | None = None) -> None:
        if event_bus is None or already_loaded:
            return
        payload: dict[str, Any] = {
            "model_id": record.id,
            "repo_id": record.hf_repo_id,
            "task_type": task_type,
            "loading": loading,
        }
        if stage is not None:
            payload["stage"] = stage
        event_bus.publish("model.loading", payload)

    initial_stage = (
        "loading"
        if (native_bin is not None or state.provisioner.is_env_ready(driver))
        else "provisioning"
    )
    _emit_model_loading(True, initial_stage)
    try:
        if native_bin is not None:
            if job_id and not already_loaded:
                state.queue.update_progress(job_id, loading_progress, {"stage": loading_stage})
            try:
                return await state.pool.acquire(
                    model_id=record.id,
                    hf_repo_id=record.hf_repo_id,
                    task_type=task_type,
                    driver_id=record.driver_id,
                    model_dir=record.local_path,
                    device=state.hardware.preferred_device,
                    native_binary=native_bin,
                    runtime_kind="native",
                    pinned=(pin_native_stt and task_type == "stt"),
                    config=config,
                    exclusive=exclusive,
                    estimated_ram_bytes=estimated_ram_bytes,
                )
            except Exception as native_exc:
                if (
                    driver.manifest.runtime != "hybrid"
                    or driver.adapter_path is None
                    or not python_compatible
                ):
                    raise
                logger.warning(
                    "Native worker '%s' failed for %s; falling back to Python worker: %s",
                    native_bin.name,
                    record.hf_repo_id,
                    native_exc,
                )
        elif driver.manifest.runtime == "hybrid" and not python_compatible:
            raise RuntimeError(
                f"Model '{record.hf_repo_id}' ({local_fmt}) requires native worker binary "
                f"'{driver.manifest.native_binary or 'unknown'}', which was not found"
            )

        if driver.adapter_path is None:
            raise RuntimeError(
                f"Native driver '{driver.manifest.id}' requires binary "
                f"'{driver.manifest.native_binary or 'unknown'}' (not found)"
            )

        if not state.provisioner.is_env_ready(driver):
            _emit_model_loading(True, "provisioning")
            if job_id:
                state.queue.update_progress(job_id, provisioning_progress, {"stage": provisioning_stage})
        python_exe = await state.provisioner.ensure_env(driver, state.hardware)
        _emit_model_loading(True, "loading")
        if job_id and not already_loaded:
            state.queue.update_progress(job_id, loading_progress, {"stage": loading_stage})

        return await state.pool.acquire(
            model_id=record.id,
            hf_repo_id=record.hf_repo_id,
            task_type=task_type,
            driver_id=record.driver_id,
            model_dir=record.local_path,
            device=state.hardware.preferred_device,
            python_exe=python_exe,
            adapter_path=driver.adapter_path,
            config=config,
            extra_pythonpath=state.settings.sdk_dir / "src",
            exclusive=exclusive,
            estimated_ram_bytes=estimated_ram_bytes,
        )
    finally:
        _emit_model_loading(False)
