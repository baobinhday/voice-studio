"""Isolated JSON-RPC 2.0 subprocess runner for Voice Studio adapters.

All diagnostic output and third-party print() calls are redirected to stderr so
stdout remains a clean newline-delimited JSON-RPC channel.
"""

from __future__ import annotations

import argparse
import contextlib
import faulthandler
import gc
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any, Final

from .schemas import (
    MusicGenerationRequest,
    StemSeparationRequest,
    SynthesisRequest,
    TranscriptionRequest,
    VoiceConversionRequest,
)


_TORCH_IMPORT_ERROR: str | None = None
_SYNTH_CALL_COUNT: int = 0


def _is_cuda_kernel_incompatible_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "no kernel image" in msg
        or "cudaerrornokernelimagefordevice" in msg
        or "not compatible with the current pytorch installation" in msg
    )


def _import_torch_if_installed() -> Any | None:
    """Import torch at most once when installed, surfacing real DLL/OSError failures."""
    global _TORCH_IMPORT_ERROR
    if importlib.util.find_spec("torch") is None:
        return None
    if _TORCH_IMPORT_ERROR is not None:
        raise RuntimeError(_TORCH_IMPORT_ERROR)
    if "torch" in sys.modules:
        return sys.modules["torch"]
    try:
        import torch  # type: ignore[import-not-found]
    except (ImportError, OSError) as exc:
        msg = f"Failed to import PyTorch ('torch'): {type(exc).__name__}: {exc}"
        low = str(exc).lower()
        if sys.platform == "win32" and any(
            marker in low for marker in ("dll", "winerror", "_c", "c10", "fbgemm", "shm", "vcruntime")
        ):
            msg += (
                " On Windows, install or repair Microsoft Visual C++ Redistributable (x64), "
                "then delete '%USERPROFILE%\\.voice-studio\\envs\\<driver>' to rebuild the Python environment."
            )
        _TORCH_IMPORT_ERROR = msg
        raise RuntimeError(msg) from exc
    return torch


def _patch_torch_jit_compat() -> None:
    """Restore eager-mode no-op shims for torch.jit APIs removed in PyTorch 2.16+."""
    torch = _import_torch_if_installed()
    if torch is None:
        return
    jit = getattr(torch, "jit", None)
    if jit is None:
        return

    def _identity(obj: Any = None, *_args: Any, **_kwargs: Any) -> Any:
        return obj if obj is not None else (lambda fn: fn)

    shims: dict[str, Any] = {
        "script": _identity,
        "script_method": lambda fn: fn,
        "ignore": _identity,
        "unused": lambda fn: fn,
        "export": lambda fn: fn,
        "annotate": lambda _typ, val: val,
        "is_scripting": lambda: False,
        "is_tracing": lambda: False,
        "Final": Final,
    }
    if hasattr(torch, "nn") and hasattr(torch.nn, "Module"):
        shims["ScriptModule"] = torch.nn.Module

    for name, fallback in shims.items():
        if not hasattr(jit, name):
            setattr(jit, name, fallback)


def _configure_hub_kernels_env() -> None:
    """Disable transformers hub/Liger Triton kernels on platforms lacking triton."""
    if "USE_HUB_KERNELS" in os.environ:
        return
    if sys.platform in ("win32", "darwin") or importlib.util.find_spec("triton") is None:
        os.environ["USE_HUB_KERNELS"] = "0"


def _load_adapter_instance(adapter_path: Path) -> Any:
    _configure_hub_kernels_env()
    spec = importlib.util.spec_from_file_location("voice_studio_user_adapter", adapter_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load adapter module from {adapter_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    adapter_cls = getattr(module, "Adapter", None)
    if adapter_cls is None:
        raise RuntimeError(f"Adapter class 'Adapter' not found in {adapter_path}")
    return adapter_cls()


def _configure_utf8_stdio() -> None:
    """Force UTF-8 on worker stdio streams so non-ASCII text never hits Windows cp1252."""
    for stream in (sys.stdin, sys.__stdout__, sys.stdout):
        if stream is not None and hasattr(stream, "reconfigure"):
            with contextlib.suppress(Exception):
                stream.reconfigure(encoding="utf-8")
    if sys.stderr is not None and hasattr(sys.stderr, "reconfigure"):
        with contextlib.suppress(Exception):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def _sanitize_surrogates(value: Any) -> Any:
    """Replace lone UTF-16 surrogates so JSON-RPC stdout encoding never fails."""
    if isinstance(value, str):
        try:
            value.encode("utf-8")
            return value
        except UnicodeEncodeError:
            return value.encode("utf-8", errors="replace").decode("utf-8")
    if isinstance(value, dict):
        return {_sanitize_surrogates(k): _sanitize_surrogates(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_surrogates(item) for item in value]
    if isinstance(value, tuple):
        return [_sanitize_surrogates(item) for item in value]
    return value


def _write_response(
    req_id: Any,
    result: Any = None,
    error: dict[str, Any] | None = None,
) -> None:
    payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id}
    if error is not None:
        payload["error"] = error
    else:
        payload["result"] = result
    clean = _sanitize_surrogates(payload)
    sys.__stdout__.write(json.dumps(clean, ensure_ascii=False) + "\n")
    sys.__stdout__.flush()


def _release_accelerator_memory() -> None:
    """Reclaim Python and MLX/PyTorch GPU allocator caches between inference calls."""
    gc.collect()

    mlx_core = sys.modules.get("mlx.core")
    if mlx_core is not None:
        with contextlib.suppress(Exception):
            clear_fn = getattr(mlx_core, "clear_cache", None)
            if callable(clear_fn):
                clear_fn()
            else:
                metal_mod = getattr(mlx_core, "metal", None)
                if metal_mod is not None and callable(getattr(metal_mod, "clear_cache", None)):
                    metal_mod.clear_cache()

    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        with contextlib.suppress(Exception):
            if hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()
            elif hasattr(torch_mod, "mps") and torch_mod.backends.mps.is_available():
                torch_mod.mps.empty_cache()


def _resolve_effective_device(requested: str) -> str:
    """Fall back from CUDA/MPS to CPU when PyTorch is installed without that backend."""
    dev = (requested or "cpu").strip() or "cpu"
    low = dev.lower()
    if low == "cuda" or low.startswith("cuda:"):
        torch = _import_torch_if_installed()
        if torch is None:
            return dev
        if not hasattr(torch, "cuda") or not torch.cuda.is_available():
            print(
                f"[voice-studio-worker] Requested device '{dev}' unavailable in installed PyTorch; falling back to 'cpu'.",
                file=sys.stderr,
                flush=True,
            )
            return "cpu"
        try:
            probe = torch.zeros(1, device=dev)
            _ = (probe + 1).item()
            torch.cuda.synchronize()
        except Exception as exc:
            print(
                f"[voice-studio-worker] CUDA kernel smoke test failed on '{dev}' ({type(exc).__name__}: {exc}); falling back to 'cpu'.",
                file=sys.stderr,
                flush=True,
            )
            return "cpu"
    elif low == "mps":
        torch = _import_torch_if_installed()
        if torch is None:
            return dev
        mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
        if mps_backend is None or not mps_backend.is_available():
            print(
                "[voice-studio-worker] Requested device 'mps' unavailable in installed PyTorch; falling back to 'cpu'.",
                file=sys.stderr,
                flush=True,
            )
            return "cpu"
    return dev


def _dispatch(adapter: Any, method: str, params: dict[str, Any]) -> tuple[Any, bool]:
    global _SYNTH_CALL_COUNT
    if method == "ping":
        return {"status": "ok"}, False

    if method == "load":
        _patch_torch_jit_compat()
        effective_device = _resolve_effective_device(params.get("device", "cpu"))
        try:
            adapter.load(
                model_dir=params["model_dir"],
                device=effective_device,
                config=params.get("config", {}),
            )
        except Exception as exc:
            if effective_device.lower().startswith("cuda") and _is_cuda_kernel_incompatible_error(exc):
                print(
                    f"[voice-studio-worker] CUDA load failed ({exc}); clearing cache and retrying on 'cpu'.",
                    file=sys.stderr,
                    flush=True,
                )
                _release_accelerator_memory()
                adapter.load(
                    model_dir=params["model_dir"],
                    device="cpu",
                    config=params.get("config", {}),
                )
            else:
                raise
        return {"loaded": True}, False

    if method == "synthesize":
        req = SynthesisRequest.model_validate(params)
        try:
            res = adapter.synthesize(req)
            return res.model_dump(), False
        finally:
            _SYNTH_CALL_COUNT += 1
            if _SYNTH_CALL_COUNT % 50 == 0:
                _release_accelerator_memory()

    if method == "transcribe":
        req = TranscriptionRequest.model_validate(params)
        try:
            res = adapter.transcribe(req)
            return res.model_dump(), False
        finally:
            _release_accelerator_memory()

    if method == "generate_music":
        req = MusicGenerationRequest.model_validate(params)
        try:
            res = adapter.generate_music(req)
            return res.model_dump(), False
        finally:
            _release_accelerator_memory()

    if method == "separate_stems":
        req = StemSeparationRequest.model_validate(params)
        try:
            res = adapter.separate_stems(req)
            return res.model_dump(), False
        finally:
            _release_accelerator_memory()

    if method == "convert_voice":
        req = VoiceConversionRequest.model_validate(params)
        try:
            res = adapter.convert_voice(req)
            return res.model_dump(), False
        finally:
            _release_accelerator_memory()

    if method == "unload":
        try:
            adapter.unload()
        finally:
            _release_accelerator_memory()
        return {"unloaded": True}, False

    if method == "list_voices":
        voices = adapter.list_voices() if hasattr(adapter, "list_voices") else []
        return {"voices": voices}, False

    if method == "shutdown":
        with contextlib.suppress(Exception):
            adapter.unload()
        return {"shutdown": True}, True

    raise ValueError(f"Unknown RPC method: {method}")


def run_worker_loop(adapter_path: Path) -> int:
    """Run the blocking stdin/stdout JSON-RPC 2.0 worker loop."""
    _configure_utf8_stdio()
    with contextlib.suppress(Exception):
        faulthandler.enable(file=sys.stderr, all_threads=False)
    _configure_hub_kernels_env()
    with contextlib.redirect_stdout(sys.stderr):
        adapter = _load_adapter_instance(adapter_path)

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue

        req_id: Any = None
        try:
            msg = json.loads(line)
            req_id = msg.get("id")
            method = msg.get("method", "")
            params = msg.get("params") or {}
            with contextlib.redirect_stdout(sys.stderr):
                result, should_exit = _dispatch(adapter, method, params)
            _write_response(req_id, result=result)
            if should_exit:
                return 0
        except SystemExit as exc:
            tb_text = traceback.format_exc()
            file_lines = [ln.strip() for ln in tb_text.splitlines() if ln.strip().startswith('File "')]
            last_frame = file_lines[-1] if file_lines else ""
            msg = f"Worker adapter called sys.exit({exc.code})"
            if last_frame:
                msg += f" at {last_frame}"
            _write_response(
                req_id,
                error={
                    "code": -32000,
                    "message": msg,
                    "traceback": tb_text,
                },
            )
        except Exception as exc:
            _write_response(
                req_id,
                error={
                    "code": -32000,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                },
            )
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Voice Studio JSON-RPC Worker Runner")
    parser.add_argument("--adapter", required=True, help="Path to adapter.py")
    args = parser.parse_args()
    raise SystemExit(run_worker_loop(Path(args.adapter)))


if __name__ == "__main__":
    main()
