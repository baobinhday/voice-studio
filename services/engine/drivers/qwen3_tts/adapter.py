"""Curated Qwen3-TTS driver adapter (isolated uv venv)."""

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
        params = inspect.signature(fn).parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            filtered = {k: v for k, v in kwargs.items() if v is not None}
        else:
            filtered = {k: v for k, v in kwargs.items() if v is not None and k in params}
    except (ValueError, TypeError):
        filtered = {k: v for k, v in kwargs.items() if v is not None}
    return fn(*args, **filtered)


def _select_torch_dtype(device: str) -> Any:
    import torch  # type: ignore[import-not-found]

    dev = device.lower()
    if dev.startswith("cuda"):
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if dev == "mps":
        return torch.bfloat16
    return torch.float32


def _clear_torch_cache() -> None:
    with contextlib.suppress(ImportError, RuntimeError):
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()


class Adapter(BaseTTSAdapter):
    """Curated adapter supporting Qwen3-TTS Voice Cloning & Voice Design."""

    def __init__(self) -> None:
        self._model: Any = None

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        from qwen_tts import Qwen3TTSModel  # type: ignore[import-not-found]

        dtype = None
        with contextlib.suppress(ImportError, RuntimeError):
            dtype = _select_torch_dtype(device)
        self._model = _call_filtered(
            Qwen3TTSModel.from_pretrained,
            model_dir,
            device_map=device,
            torch_dtype=dtype,
            dtype=dtype,
            low_cpu_mem_usage=True,
        )

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        if self._model is None:
            raise RuntimeError("Qwen3-TTS model is not loaded")
        import numpy as np

        ctx: Any = contextlib.nullcontext()
        with contextlib.suppress(ImportError):
            import torch  # type: ignore[import-not-found]

            ctx = torch.inference_mode()

        design_prompt = (req.extra_params or {}).get("voice_design_prompt")
        with ctx:
            if design_prompt and hasattr(self._model, "generate_voice_design"):
                wavs, sr = self._model.generate_voice_design(
                    text=req.text,
                    language=req.language or "Auto",
                    instruct=design_prompt,
                )
            elif req.voice_sample_path and hasattr(self._model, "generate_voice_clone"):
                wavs, sr = self._model.generate_voice_clone(
                    text=req.text,
                    language=req.language or "Auto",
                    ref_audio=req.voice_sample_path,
                    ref_text=req.reference_text,
                )
            else:
                wavs, sr = self._model.generate_custom_voice(
                    text=req.text,
                    language=req.language or "Auto",
                )

        arr = np.asarray(wavs[0], dtype=np.float32).squeeze()
        arr = np.clip(arr, -1.0, 1.0)
        pcm16 = (arr * 32767.0).astype(np.int16)
        out = Path(req.output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sr))
            wf.writeframes(pcm16.tobytes())
        return SynthesisResult(
            audio_path=req.output_path,
            sample_rate=int(sr),
            duration_sec=float(len(pcm16) / max(int(sr), 1)),
        )

    def unload(self) -> None:
        self._model = None
        gc.collect()
        _clear_torch_cache()
