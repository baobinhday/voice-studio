"""Minimal example User Adapter Plugin implementing a pure-tone WAV generator."""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path
from typing import Any

from voice_studio_sdk import BaseTTSAdapter, SynthesisRequest, SynthesisResult


class Adapter(BaseTTSAdapter):
    """Example adapter generating a clean sine-wave WAV matching text length."""

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        _ = (model_dir, device, config)

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        sr = 24000
        duration = max(0.3, min(3.0, len(req.text) * 0.04 / max(req.speed, 0.5)))
        num_samples = int(sr * duration)
        samples = [
            int(8000 * math.sin(2.0 * math.pi * 440.0 * i / sr))
            for i in range(num_samples)
        ]
        out = Path(req.output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(struct.pack("<" + "h" * num_samples, *samples))
        return SynthesisResult(audio_path=str(out), sample_rate=sr, duration_sec=duration)

    def unload(self) -> None:
        pass
