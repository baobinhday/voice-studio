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


def _ensure_perth_watermarker() -> None:
    """Install a pass-through watermarker fallback when resemble-perth fails silently to import."""
    with contextlib.suppress(ImportError):
        import perth  # type: ignore[import-not-found]

        if getattr(perth, "PerthImplicitWatermarker", None) is None:

            class _NoopWatermarker:
                def apply_watermark(self, wav: Any, sample_rate: Any = None) -> Any:
                    return wav

            perth.PerthImplicitWatermarker = _NoopWatermarker


def _punc_norm(text: str) -> str:
    """Normalize punctuation and whitespace while preserving standard sentence cadence."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return "You need to add some text for me to talk."
    if cleaned[0].islower():
        cleaned = cleaned[0].upper() + cleaned[1:]
    for old_seq, new_seq in (
        ("…", ", "),
        (":", ","),
        ("—", "-"),
        ("–", "-"),
        (" ,", ","),
        ("“", '"'),
        ("”", '"'),
        ("‘", "'"),
        ("’", "'"),
    ):
        cleaned = cleaned.replace(old_seq, new_seq)
    cleaned = " ".join(cleaned.split()).replace(" ,", ",").rstrip(" ")
    if not any(cleaned.endswith(p) for p in (".", "!", "?", "-", ",")):
        cleaned += "."
    return cleaned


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
        _ensure_perth_watermarker()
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
        cfg_scale = extra.get("cfg_scale")
        num_steps = extra.get("num_steps")
        n_cfm_timesteps = extra.get("n_cfm_timesteps")
        normalized_text = _punc_norm(req.text)
        ctx: Any = contextlib.nullcontext()
        with contextlib.suppress(ImportError):
            import torch  # type: ignore[import-not-found]

            ctx = torch.inference_mode()

        with ctx:
            wav_obj = _call_filtered(
                self._model.generate,
                normalized_text,
                audio_prompt_path=sample_path,
                backend=self._backend,
                temperature=(float(temperature) if temperature is not None else None),
                cfg_scale=(float(cfg_scale) if cfg_scale is not None else None),
                num_steps=(int(num_steps) if num_steps is not None else None),
                n_cfm_timesteps=(int(n_cfm_timesteps) if n_cfm_timesteps is not None else None),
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
