"""Curated Kokoro-82M driver adapter (isolated uv venv)."""

from __future__ import annotations

import contextlib
import gc
import wave
from pathlib import Path
from typing import Any

from voice_studio_sdk import BaseTTSAdapter, SynthesisRequest, SynthesisResult

KOKORO_PRESETS: list[dict[str, Any]] = [
    {"id": "af_heart", "name": "Heart (Female US)", "description": "Warm expressive US English", "language": "en", "is_default": True},
    {"id": "af_bella", "name": "Bella (Female US)", "description": "Clear US English", "language": "en", "is_default": False},
    {"id": "af_nicole", "name": "Nicole (Female US)", "description": "Soft conversational US English", "language": "en", "is_default": False},
    {"id": "af_sarah", "name": "Sarah (Female US)", "description": "Calm narration US English", "language": "en", "is_default": False},
    {"id": "af_sky", "name": "Sky (Female US)", "description": "Bright US English", "language": "en", "is_default": False},
    {"id": "am_adam", "name": "Adam (Male US)", "description": "Deep US English", "language": "en", "is_default": False},
    {"id": "am_michael", "name": "Michael (Male US)", "description": "Steady US English", "language": "en", "is_default": False},
    {"id": "bf_emma", "name": "Emma (Female UK)", "description": "British English", "language": "en", "is_default": False},
    {"id": "bm_george", "name": "George (Male UK)", "description": "British English", "language": "en", "is_default": False},
]


class Adapter(BaseTTSAdapter):
    """Adapter for hexgrad/Kokoro-82M fast multilingual synthesis."""

    def __init__(self) -> None:
        self._pipeline: Any = None

    def list_voices(self) -> list[dict[str, Any]]:
        return list(KOKORO_PRESETS)

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        from kokoro import KPipeline  # type: ignore[import-not-found]

        lang_code = str(config.get("lang_code", "a"))
        self._pipeline = KPipeline(lang_code=lang_code, repo_id=model_dir, device=device)

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        if self._pipeline is None:
            raise RuntimeError("Kokoro pipeline is not loaded")
        import numpy as np

        voice = str(
            (req.extra_params or {}).get("preset_voice_id")
            or (req.extra_params or {}).get("kokoro_voice")
            or "af_heart"
        )
        ctx: Any = contextlib.nullcontext()
        with contextlib.suppress(ImportError):
            import torch  # type: ignore[import-not-found]

            ctx = torch.inference_mode()

        with ctx:
            chunks = [
                np.asarray(audio, dtype=np.float32)
                for _gs, _ps, audio in self._pipeline(req.text, voice=voice, speed=req.speed)
            ]
        if not chunks:
            raise RuntimeError("Kokoro generated empty audio")
        merged = np.clip(np.concatenate(chunks), -1.0, 1.0)
        pcm16 = (merged * 32767.0).astype(np.int16)
        sr = 24000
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
            duration_sec=float(len(pcm16) / sr),
        )

    def unload(self) -> None:
        self._pipeline = None
        gc.collect()
        with contextlib.suppress(ImportError, RuntimeError):
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif hasattr(torch, "mps") and torch.backends.mps.is_available():
                torch.mps.empty_cache()
