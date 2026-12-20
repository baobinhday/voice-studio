"""Curated OmniVoice driver adapter (isolated uv venv)."""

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
    """Adapter for k2-fsa/OmniVoice multilingual cloning and voice design."""

    def __init__(self) -> None:
        self._model: Any = None

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        import torch  # type: ignore[import-not-found]
        from omnivoice import OmniVoice  # type: ignore[import-not-found]

        dev = device.lower()
        dtype = torch.float16 if (dev.startswith("cuda") or dev == "mps") else torch.float32
        self._model = _call_filtered(
            OmniVoice.from_pretrained,
            model_dir,
            device_map=device,
            dtype=dtype,
            low_cpu_mem_usage=True,
            load_asr=False,
        )

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        if self._model is None:
            raise RuntimeError("OmniVoice model is not loaded")
        import numpy as np

        ctx: Any = contextlib.nullcontext()
        with contextlib.suppress(ImportError):
            import torch  # type: ignore[import-not-found]

            ctx = torch.inference_mode()

        extra = req.extra_params or {}
        design_prompt = str(extra.get("voice_design_prompt") or "").strip() or None
        if design_prompt is None:
            raw_emo = str(extra.get("emotion") or "").strip().lower()
            if raw_emo and raw_emo != "neutral":
                design_prompt = f"Speak with a {raw_emo} tone."
        with ctx:
            wav_out = _call_filtered(
                self._model.generate,
                text=req.text,
                ref_audio=req.voice_sample_path,
                ref_text=req.reference_text,
                instruct=design_prompt,
                language=req.language,
                speed=req.speed,
            )
        first = wav_out[0] if isinstance(wav_out, (list, tuple)) else wav_out
        if hasattr(first, "detach"):
            arr = first.detach().cpu().numpy().squeeze().astype(np.float32)
        else:
            arr = np.asarray(first, dtype=np.float32).squeeze()

        arr = np.clip(arr, -1.0, 1.0)
        pcm16 = (arr * 32767.0).astype(np.int16)
        sr = int(getattr(self._model, "sample_rate", 24000))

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
