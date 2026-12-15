"""Curated Faster-Whisper STT driver adapter (isolated uv venv)."""

from __future__ import annotations

import gc
from typing import Any

from voice_studio_sdk import BaseSTTAdapter, TranscriptionRequest, TranscriptionResult


class Adapter(BaseSTTAdapter):
    """High-speed CTranslate2 Whisper STT adapter."""

    def __init__(self) -> None:
        self._model: Any = None

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]

        compute_type = "float16" if device == "cuda" else "int8"
        fw_device = "cuda" if device == "cuda" else "cpu"
        self._model = WhisperModel(model_dir, device=fw_device, compute_type=compute_type)

    def transcribe(self, req: TranscriptionRequest) -> TranscriptionResult:
        if self._model is None:
            raise RuntimeError("Faster-Whisper model is not loaded")
        seg_iter, info = self._model.transcribe(
            req.audio_path,
            language=req.language,
            task=req.task,
            vad_filter=True,
        )
        segments: list[dict[str, Any]] = []
        texts: list[str] = []
        for seg in seg_iter:
            txt = seg.text.strip()
            texts.append(txt)
            segments.append({"start": float(seg.start), "end": float(seg.end), "text": txt})
        return TranscriptionResult(
            text=" ".join(texts).strip(),
            language=getattr(info, "language", req.language),
            segments=segments,
        )

    def unload(self) -> None:
        self._model = None
        gc.collect()
