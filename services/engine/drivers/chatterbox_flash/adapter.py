"""Curated ResembleAI Chatterbox Flash (Block-Diffusion) TTS adapter."""

from __future__ import annotations

import contextlib
import gc
import inspect
import platform
import wave
from pathlib import Path
from typing import Any

from voice_studio_sdk import BaseTTSAdapter, SynthesisRequest, SynthesisResult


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


def _clear_torch_cache() -> None:
    with contextlib.suppress(ImportError, RuntimeError):
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()


class Adapter(BaseTTSAdapter):
    """Adapter for ResembleAI/chatterbox-flash supporting MLX (Apple Silicon), CUDA, and CPU."""

    def __init__(self) -> None:
        self._model: Any = None
        self._backend: str = "torch"

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        from chatterbox_flash import ChatterboxFlashTTS  # type: ignore[import-not-found]

        mlx_available = False
        with contextlib.suppress(ImportError):
            from chatterbox_flash import MLX_AVAILABLE  # type: ignore[import-not-found]

            mlx_available = bool(MLX_AVAILABLE)

        is_apple_silicon = platform.system() == "Darwin" and platform.machine() == "arm64"
        if device == "mlx" or (is_apple_silicon and mlx_available and device in ("mps", "cpu")):
            self._backend = "mlx"
            torch_device = "cpu"
        elif device == "cuda":
            self._backend = "torch"
            torch_device = "cuda"
        else:
            self._backend = "torch"
            torch_device = "cpu"

        if hasattr(ChatterboxFlashTTS, "from_local"):
            self._model = ChatterboxFlashTTS.from_local(model_dir, device=torch_device)
        else:
            self._model = ChatterboxFlashTTS.from_pretrained(model_dir, device=torch_device)

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        if self._model is None:
            raise RuntimeError("Chatterbox Flash model is not loaded.")

        sample_path = (req.voice_sample_path or "").strip()
        if not sample_path or not Path(sample_path).is_file():
            raise RuntimeError(
                "Chatterbox Flash requires a reference voice audio clip to synthesize."
            )

        import numpy as np
        import soundfile as sf  # type: ignore[import-not-found]

        extra = req.extra_params or {}
        temperature = extra.get("temperature")
        ctx: Any = contextlib.nullcontext()
        with contextlib.suppress(ImportError):
            import torch  # type: ignore[import-not-found]

            ctx = torch.inference_mode()

        with ctx:
            wav_obj = _call_filtered(
                self._model.generate,
                req.text,
                audio_prompt_path=sample_path,
                backend=self._backend,
                temperature=(float(temperature) if temperature is not None else None),
            )

        if hasattr(wav_obj, "detach"):
            wav_np = wav_obj.detach().cpu().float().numpy()
        else:
            wav_np = np.asarray(wav_obj, dtype=np.float32)
        wav_np = np.asarray(wav_np, dtype=np.float32).squeeze()
        if wav_np.ndim > 1:
            wav_np = wav_np.mean(axis=0)

        sr = int(getattr(self._model, "sr", 24000))
        speed = float(req.speed or 1.0)
        if abs(speed - 1.0) > 0.02 and wav_np.size > 0:
            with contextlib.suppress(Exception):
                import librosa  # type: ignore[import-not-found]

                wav_np = librosa.effects.time_stretch(wav_np, rate=max(0.5, min(2.0, speed)))

        wav_np = np.clip(wav_np, -1.0, 1.0)
        out_path = Path(req.output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), wav_np, sr, subtype="PCM_16")

        with wave.open(str(out_path), "rb") as wf:
            duration = wf.getnframes() / float(wf.getframerate() or sr)

        return SynthesisResult(
            audio_path=str(out_path),
            sample_rate=sr,
            duration_sec=duration,
        )

    def unload(self) -> None:
        self._model = None
        gc.collect()
        _clear_torch_cache()
