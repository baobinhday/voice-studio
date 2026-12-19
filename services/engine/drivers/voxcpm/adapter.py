"""Curated VoxCPM2 driver adapter (isolated uv venv)."""

from __future__ import annotations

import contextlib
import gc
import inspect
import wave
from pathlib import Path
from typing import Any

from voice_studio_sdk import BaseTTSAdapter, SynthesisRequest, SynthesisResult


def _call_filtered(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Invoke callable with only the keyword arguments present in its signature."""
    try:
        sig = inspect.signature(fn)
        params = sig.parameters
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
    """Adapter for OpenBMB VoxCPM2 48kHz multilingual cloning and voice design."""

    def __init__(self) -> None:
        self._model: Any = None

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        from voxcpm import VoxCPM  # type: ignore[import-not-found]

        self._model = _call_filtered(
            VoxCPM.from_pretrained,
            model_dir,
            load_denoiser=False,
            low_cpu_mem_usage=True,
        )

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        if self._model is None:
            raise RuntimeError("VoxCPM2 model is not loaded")
        import numpy as np

        ctx: Any = contextlib.nullcontext()
        with contextlib.suppress(ImportError):
            import torch  # type: ignore[import-not-found]

            ctx = torch.inference_mode()

        design_prompt = (req.extra_params or {}).get("voice_design_prompt")
        text_input = f"{design_prompt}: {req.text}" if design_prompt else req.text
        with ctx:
            wav = _call_filtered(
                self._model.generate,
                text=text_input,
                prompt_wav_path=req.voice_sample_path,
                prompt_text=req.reference_text,
                cfg_value=2.0,
                inference_timesteps=10,
            )
        if hasattr(wav, "detach"):
            arr = wav.detach().cpu().numpy().squeeze().astype(np.float32)
        else:
            arr = np.asarray(wav, dtype=np.float32).squeeze()

        arr = np.clip(arr, -1.0, 1.0)
        pcm16 = (arr * 32767.0).astype(np.int16)
        tts_model = getattr(self._model, "tts_model", None)
        sr = int(getattr(tts_model, "sample_rate", 48000))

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
        gc.collect()
        _clear_torch_cache()
