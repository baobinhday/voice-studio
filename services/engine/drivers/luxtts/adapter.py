"""Curated LuxTTS (ZipVoice 48kHz fast CPU voice cloning) driver adapter."""

from __future__ import annotations

import contextlib
import gc
import inspect
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import wave
import zipfile
from pathlib import Path
from typing import Any, Final

from voice_studio_sdk import BaseTTSAdapter, SynthesisRequest, SynthesisResult

LUXTTS_REPO_URL = "https://github.com/ysharma3501/LuxTTS.git"
LUXTTS_ZIP_URL = "https://github.com/ysharma3501/LuxTTS/archive/refs/heads/master.zip"


def _call_filtered(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Invoke callable with only the keyword arguments present in its signature."""
    try:
        params = inspect.signature(fn).parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            filtered = {k: v for k, v in kwargs.items() if v is not None}
        else:
            filtered = {k: v for k, v in kwargs.items() if v is not None and k in params}
    except (ValueError, TypeError):
        filtered = {k: v for k, v in kwargs.items() if v is not None}
    return fn(*args, **filtered)


def _patch_torch_jit_compat() -> None:
    """Restore eager-mode no-op shims for torch.jit APIs removed in PyTorch 2.16+."""
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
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


def _clear_torch_cache() -> None:
    with contextlib.suppress(ImportError, RuntimeError):
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()


def _resolve_device(device: str) -> str:
    req = (device or "cpu").strip().lower()
    with contextlib.suppress(ImportError):
        import torch  # type: ignore[import-not-found]

        if req.startswith("cuda") and torch.cuda.is_available():
            return "cuda"
        if (
            req in {"mps", "mlx"}
            and hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        ):
            return "mps"
    return "cpu"


def _safe_extract_zip(zip_path: Path, dst_dir: Path) -> None:
    """Extract archive entries into dst_dir while blocking Zip Slip traversal."""
    dst_root = dst_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_path = Path(member.filename)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise RuntimeError(f"Unsafe archive entry in LuxTTS zip: {member.filename}")
            target = (dst_root / member_path).resolve()
            if target != dst_root and dst_root not in target.parents:
                raise RuntimeError(f"Archive path escapes target dir: {member.filename}")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member, "r") as src, target.open("wb") as out:
                    shutil.copyfileobj(src, out)


def _ensure_luxtts_repo() -> Path:
    data_dir = Path(os.environ.get("VOICE_STUDIO_DATA_DIR") or Path.home() / ".voice-studio")
    repo_dir = data_dir / "runtime_repos" / "LuxTTS"
    marker = repo_dir / "zipvoice" / "luxvoice.py"
    if not marker.is_file():
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        cloned = False
        if shutil.which("git") is not None:
            with contextlib.suppress(subprocess.SubprocessError, OSError):
                if repo_dir.exists():
                    shutil.rmtree(repo_dir, ignore_errors=True)
                res = subprocess.run(
                    ["git", "clone", "--depth", "1", LUXTTS_REPO_URL, str(repo_dir)],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                cloned = res.returncode == 0 and marker.is_file()
        if not cloned:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                zip_file = tmp_dir / "luxtts.zip"
                extract_dir = tmp_dir / "extracted"
                extract_dir.mkdir(parents=True, exist_ok=True)
                urllib.request.urlretrieve(LUXTTS_ZIP_URL, str(zip_file))  # noqa: S310
                _safe_extract_zip(zip_file, extract_dir)
                candidates = [
                    p for p in extract_dir.iterdir() if (p / "zipvoice" / "luxvoice.py").is_file()
                ]
                if not candidates:
                    raise RuntimeError("LuxTTS source archive missing zipvoice/luxvoice.py")
                if repo_dir.exists():
                    shutil.rmtree(repo_dir, ignore_errors=True)
                shutil.move(str(candidates[0]), str(repo_dir))
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    return repo_dir


class Adapter(BaseTTSAdapter):
    """Adapter for YatharthS/LuxTTS fast 48kHz zero-shot English voice cloning."""

    def __init__(self) -> None:
        self._model: Any = None
        self._prompt_cache: dict[tuple[str, int], Any] = {}

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        _patch_torch_jit_compat()
        _ensure_luxtts_repo()
        from zipvoice.luxvoice import LuxTTS  # type: ignore[import-not-found]

        resolved_device = _resolve_device(device)
        threads = max(2, (os.cpu_count() or 4) // 2)
        kwargs: dict[str, Any] = {"device": resolved_device}
        if resolved_device == "cpu":
            kwargs["threads"] = threads
        try:
            self._model = _call_filtered(LuxTTS, model_dir, **kwargs)
        except TypeError:
            self._model = _call_filtered(
                LuxTTS,
                model_path_or_repo_id=model_dir,
                **kwargs,
            )
        self._prompt_cache.clear()

    def _get_encoded_prompt(self, sample_path: str) -> Any:
        stat = Path(sample_path).stat()
        key = (sample_path, stat.st_mtime_ns)
        cached = self._prompt_cache.get(key)
        if cached is not None:
            return cached
        encoded = _call_filtered(self._model.encode_prompt, sample_path, rms=0.01)
        if len(self._prompt_cache) >= 8:
            self._prompt_cache.clear()
        self._prompt_cache[key] = encoded
        return encoded

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        if self._model is None:
            raise RuntimeError("LuxTTS model is not loaded")
        if not req.voice_sample_path:
            raise ValueError(
                "LuxTTS requires a Voice Clone reference sample (3+ seconds). "
                "Please select or create a cloned voice in the Voice dropdown."
            )
        import numpy as np

        ctx: Any = contextlib.nullcontext()
        with contextlib.suppress(ImportError):
            import torch  # type: ignore[import-not-found]

            ctx = torch.inference_mode()

        encoded_prompt = self._get_encoded_prompt(req.voice_sample_path)
        with ctx:
            raw_wav = _call_filtered(
                self._model.generate_speech,
                req.text,
                encoded_prompt,
                num_steps=4,
                speed=float(req.speed or 1.0),
                return_smooth=True,
            )

        if hasattr(raw_wav, "detach"):
            arr = raw_wav.detach().cpu().numpy()
        else:
            arr = np.asarray(raw_wav)
        arr = np.asarray(arr, dtype=np.float32).squeeze()
        if arr.ndim > 1:
            arr = arr.mean(axis=0)
        arr = np.clip(arr, -1.0, 1.0)
        pcm16 = (arr * 32767.0).astype(np.int16)
        sr = int(getattr(self._model, "sample_rate", 48000))
        out = Path(req.output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm16.tobytes())
        return SynthesisResult(
            audio_path=req.output_path,
            sample_rate=sr,
            duration_sec=float(len(pcm16) / max(sr, 1)),
        )

    def unload(self) -> None:
        self._model = None
        self._prompt_cache.clear()
        gc.collect()
        _clear_torch_cache()
