"""Universal Hugging Face Transformers driver adapter (runs inside isolated uv venv)."""

from __future__ import annotations

import contextlib
import gc
import wave
from pathlib import Path
from typing import Any

from voice_studio_sdk import (
    BaseSTTAdapter,
    BaseTTSAdapter,
    SynthesisRequest,
    SynthesisResult,
    TranscriptionRequest,
    TranscriptionResult,
)


def _write_wav(path: Path, audio: Any, sample_rate: int) -> float:
    import numpy as np

    arr = np.asarray(audio, dtype=np.float32).squeeze()
    arr = np.clip(arr, -1.0, 1.0)
    pcm16 = (arr * 32767.0).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return float(len(pcm16) / max(sample_rate, 1))


class Adapter(BaseTTSAdapter, BaseSTTAdapter):
    """Unified Transformers pipeline adapter for TTS and STT models."""

    def __init__(self) -> None:
        self._pipe: Any = None
        self._task: str = "tts"

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        import torch
        from transformers import pipeline

        task_type = config.get("task_type", "tts")
        self._task = task_type
        hf_task = "automatic-speech-recognition" if task_type == "stt" else "text-to-speech"
        trust_remote = bool(config.get("trust_remote_code", False))
        dtype = torch.float16 if device in {"cuda", "mps"} else torch.float32
        self._pipe = pipeline(
            hf_task,
            model=model_dir,
            device=device if device != "cpu" else -1,
            torch_dtype=dtype,
            model_kwargs={"low_cpu_mem_usage": True},
            trust_remote_code=trust_remote,
        )

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        if self._pipe is None:
            raise RuntimeError("Transformers TTS pipeline is not loaded")
        import torch

        with torch.inference_mode():
            out = self._pipe(req.text)
        audio = out["audio"]
        sample_rate = int(out["sampling_rate"])
        duration = _write_wav(Path(req.output_path), audio, sample_rate)
        gc.collect()
        with contextlib.suppress(RuntimeError):
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif hasattr(torch, "mps") and torch.backends.mps.is_available():
                torch.mps.empty_cache()
        return SynthesisResult(
            audio_path=req.output_path,
            sample_rate=sample_rate,
            duration_sec=duration,
        )

    def transcribe(self, req: TranscriptionRequest) -> TranscriptionResult:
        if self._pipe is None:
            raise RuntimeError("Transformers STT pipeline is not loaded")
        import torch

        kwargs: dict[str, Any] = {"return_timestamps": True, "chunk_length_s": 30}
        if req.language:
            kwargs["generate_kwargs"] = {"language": req.language, "task": req.task}
        with torch.inference_mode():
            try:
                out = self._pipe(req.audio_path, **kwargs)
            except TypeError:
                kwargs.pop("chunk_length_s", None)
                out = self._pipe(req.audio_path, **kwargs)
        chunks = out.get("chunks") or []
        segments = [
            {
                "start": float((c.get("timestamp") or [0.0, 0.0])[0] or 0.0),
                "end": float((c.get("timestamp") or [0.0, 0.0])[1] or 0.0),
                "text": str(c.get("text", "")).strip(),
            }
            for c in chunks
        ]
        return TranscriptionResult(
            text=str(out.get("text", "")).strip(),
            language=req.language,
            segments=segments,
        )

    def unload(self) -> None:
        self._pipe = None
        gc.collect()
        import contextlib

        with contextlib.suppress(ImportError, RuntimeError):
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif hasattr(torch, "mps") and torch.backends.mps.is_available():
                torch.mps.empty_cache()
