"""HeartMuLa isolated 48kHz multilingual song generation driver (via heartlib)."""

from __future__ import annotations

import contextlib
import gc
import inspect
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from voice_studio_sdk import BaseMusicAdapter, MusicGenerationRequest, MusicGenerationResult

logger = logging.getLogger(__name__)


def _clear_torch_memory() -> None:
    """Collect Python garbage and release cached PyTorch CUDA/MPS buffers."""
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    with contextlib.suppress(Exception):
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None and cuda.is_available():
            cuda.empty_cache()
    with contextlib.suppress(Exception):
        backends = getattr(torch_mod, "backends", None)
        mps_backend = getattr(backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available() and hasattr(torch_mod, "mps"):
            torch_mod.mps.empty_cache()


def _is_oom_error(exc_or_msg: Any) -> bool:
    """Return True when an error indicates CUDA/MPS/ROCm or host memory exhaustion."""
    msg = str(exc_or_msg).lower()
    return (
        "out of memory" in msg
        or "mps backend out of memory" in msg
        or "cuda out of memory" in msg
        or "hip out of memory" in msg
    )


def _select_torch_dtype(torch_mod: Any, torch_dev: Any) -> Any:
    """Pick optimal half-precision dtype for CUDA/MPS and float32 for CPU."""
    if torch_dev.type == "cuda":
        is_bf16 = getattr(torch_mod.cuda, "is_bf16_supported", None)
        if callable(is_bf16) and not is_bf16():
            return torch_mod.float16
        return torch_mod.bfloat16
    if torch_dev.type == "mps":
        return torch_mod.bfloat16
    return torch_mod.float32


def _resolve_torch_device(device: str) -> Any:
    import torch  # type: ignore[import-not-found]

    req = device.lower()
    if req == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if req in {"mps", "mlx"} and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        return
    try:
        dst.symlink_to(src, target_is_directory=src.is_dir())
    except OSError:
        if src.is_dir():
            if os.name == "nt":
                with contextlib.suppress(subprocess.SubprocessError, OSError):
                    subprocess.run(
                        ["cmd", "/c", "mklink", "/J", str(dst), str(src)],
                        check=True,
                        capture_output=True,
                    )
                    return
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)


def _prepare_heartmula_ckpt_root(model_dir: Path) -> Path:
    """Ensure HeartMuLaGen tokenizer/config + HeartCodec-oss + HeartMuLa-oss-3B layout exists."""
    if (model_dir / "HeartCodec-oss").is_dir() and (model_dir / "HeartMuLa-oss-3B").is_dir():
        return model_dir

    from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

    data_dir = Path(os.environ.get("VOICE_STUDIO_DATA_DIR") or Path.home() / ".voice-studio")
    ckpt_root = data_dir / "heartmula_ckpt"
    ckpt_root.mkdir(parents=True, exist_ok=True)

    # 1. Core HeartMuLa-oss-3B weights from user's downloaded HF repo
    _link_or_copy(model_dir, ckpt_root / "HeartMuLa-oss-3B")

    # 2. Gen config & tokenizer from HeartMuLa/HeartMuLaGen
    if not (ckpt_root / "tokenizer.json").is_file():
        gen_dir = Path(snapshot_download(repo_id="HeartMuLa/HeartMuLaGen", cache_dir=os.environ.get("HF_HOME")))
        for fname in ("gen_config.json", "tokenizer.json"):
            candidate = gen_dir / fname
            if candidate.is_file():
                _link_or_copy(candidate, ckpt_root / fname)

    # 3. Codec weights from HeartMuLa/HeartCodec-oss
    if not (ckpt_root / "HeartCodec-oss").exists():
        codec_dir = Path(
            snapshot_download(repo_id="HeartMuLa/HeartCodec-oss", cache_dir=os.environ.get("HF_HOME"))
        )
        _link_or_copy(codec_dir, ckpt_root / "HeartCodec-oss")

    return ckpt_root


class Adapter(BaseMusicAdapter):
    """Adapter wrapping `heartlib.HeartMuLaGenPipeline` for 48kHz vocal/BGM songs."""

    def __init__(self) -> None:
        self._pipeline: Any = None
        self._device: Any = None

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        import torch  # type: ignore[import-not-found]
        from heartlib import HeartMuLaGenPipeline  # type: ignore[import-not-found]

        torch_dev = _resolve_torch_device(device)
        dtype = _select_torch_dtype(torch, torch_dev)
        ckpt_root = _prepare_heartmula_ckpt_root(Path(model_dir))

        try:
            self._pipeline = HeartMuLaGenPipeline.from_pretrained(
                pretrained_path=str(ckpt_root),
                device=torch_dev,
                dtype=dtype,
                version="3B",
            )
            self._device = torch_dev
        except Exception as exc:
            if torch_dev.type in {"cuda", "mps"} and _is_oom_error(exc):
                logger.warning(
                    "HeartMuLa %s out of memory during load; retrying on CPU: %s",
                    torch_dev.type.upper(),
                    exc,
                )
                _clear_torch_memory()
                cpu_dev = torch.device("cpu")
                self._pipeline = HeartMuLaGenPipeline.from_pretrained(
                    pretrained_path=str(ckpt_root),
                    device=cpu_dev,
                    dtype=torch.float32,
                    version="3B",
                )
                self._device = cpu_dev
            else:
                raise
        _clear_torch_memory()

    def generate_music(self, req: MusicGenerationRequest) -> MusicGenerationResult:
        if self._pipeline is None:
            raise RuntimeError("HeartMuLa model is not loaded")

        import numpy as np  # type: ignore[import-not-found]
        import soundfile as sf  # type: ignore[import-not-found]
        import torch  # type: ignore[import-not-found]

        tags = req.style_tags.strip() or req.prompt.strip() or "pop, melodic"
        lyrics = "[Instrumental]" if req.instrumental else (req.lyrics.strip() or f"[Verse]\n{req.prompt.strip()}")

        call_sig = inspect.signature(self._pipeline).parameters
        raw_kwargs: dict[str, Any] = {
            "tags": tags,
            "lyrics": lyrics,
            "cfg_scale": 1.5,
            "max_duration": float(req.duration_sec),
        }
        filtered = {k: v for k, v in raw_kwargs.items() if k in call_sig}
        try:
            with torch.inference_mode():
                audio_out = self._pipeline(**filtered)

            if hasattr(audio_out, "detach"):
                arr = audio_out.detach().cpu().numpy()
            else:
                arr = np.asarray(audio_out, dtype=np.float32)
            arr = np.squeeze(arr).astype(np.float32)
            if arr.ndim == 2 and arr.shape[0] <= 2 and arr.shape[1] > arr.shape[0]:
                arr = arr.T
            arr = np.clip(arr, -1.0, 1.0)

            sr = 48000
            out_path = Path(req.output_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_path), arr, sr, subtype="PCM_16")
            n_frames = arr.shape[0] if arr.ndim >= 1 else len(arr)
            dur = round(float(n_frames / max(sr, 1)), 3)
            return MusicGenerationResult(
                audio_path=str(out_path),
                sample_rate=sr,
                duration_sec=dur,
                seed=req.seed,
                lyrics=lyrics,
                style_tags=tags,
            )
        finally:
            _clear_torch_memory()

    def unload(self) -> None:
        self._pipeline = None
        self._device = None
        _clear_torch_memory()
