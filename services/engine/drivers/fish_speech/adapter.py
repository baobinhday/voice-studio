"""Curated Fish Speech / OpenAudio multilingual cloning adapter (isolated uv venv)."""

from __future__ import annotations

import gc
import inspect
import wave
from pathlib import Path
from typing import Any

from voice_studio_sdk import BaseTTSAdapter, SynthesisRequest, SynthesisResult


def _call_filtered(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Invoke callable with only keyword arguments accepted by its signature."""
    try:
        params = inspect.signature(fn).parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            filtered = {k: v for k, v in kwargs.items() if v is not None}
        else:
            filtered = {k: v for k, v in kwargs.items() if v is not None and k in params}
    except (ValueError, TypeError):
        filtered = {k: v for k, v in kwargs.items() if v is not None}
    return fn(*args, **filtered)


def _find_decoder_checkpoint(root: Path) -> Path | None:
    for path in sorted(root.rglob("*.pth")):
        if "codec" in path.name.lower() or "vqgan" in path.name.lower() or "firefly" in path.name.lower():
            return path
    return None


class Adapter(BaseTTSAdapter):
    """Adapter for fishaudio/openaudio & fish-speech models."""

    def __init__(self) -> None:
        self._engine: Any = None
        self._sample_rate: int = 44100

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        import torch  # type: ignore[import-not-found]
        from fish_speech.inference_engine import TTSInferenceEngine  # type: ignore[import-not-found]
        from fish_speech.models.text2semantic.inference import (  # type: ignore[import-not-found]
            launch_thread_safe_queue,
        )
        from fish_speech.models.vqgan.inference import (  # type: ignore[import-not-found]
            load_model as load_decoder_model,
        )

        root = Path(model_dir)
        precision = torch.bfloat16 if device.startswith("cuda") else torch.float32
        llama_queue = _call_filtered(
            launch_thread_safe_queue,
            checkpoint_path=root,
            device=device,
            precision=precision,
            compile=False,
        )
        decoder_ckpt = _find_decoder_checkpoint(root)
        decoder_model = _call_filtered(
            load_decoder_model,
            config_name="modded_dac_vq",
            checkpoint_path=str(decoder_ckpt) if decoder_ckpt else str(root),
            device=device,
        )
        self._sample_rate = int(getattr(decoder_model, "sample_rate", 44100))
        self._engine = _call_filtered(
            TTSInferenceEngine,
            llama_queue=llama_queue,
            decoder_model=decoder_model,
            precision=precision,
            compile=False,
        )

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        if self._engine is None:
            raise RuntimeError("Fish Speech engine is not loaded")
        import numpy as np
        from fish_speech.utils.schema import (  # type: ignore[import-not-found]
            ServeReferenceAudio,
            ServeTTSRequest,
        )

        references: list[Any] = []
        if req.voice_sample_path:
            audio_bytes = Path(req.voice_sample_path).read_bytes()
            references.append(
                ServeReferenceAudio(
                    audio=audio_bytes,
                    text=req.reference_text or "",
                )
            )

        tts_req = _call_filtered(
            ServeTTSRequest,
            text=req.text,
            references=references,
            format="wav",
            streaming=False,
        )

        segments: list[np.ndarray] = []
        sr = self._sample_rate
        for item in self._engine.inference(tts_req):
            code = getattr(item, "code", None)
            if code == "error":
                raise RuntimeError(str(getattr(item, "error", "Fish Speech inference failed")))
            audio = getattr(item, "audio", None)
            if isinstance(audio, tuple) and len(audio) == 2 and audio[1] is not None:
                sr = int(audio[0]) or sr
                chunk = np.asarray(audio[1], dtype=np.float32).squeeze()
                if chunk.size > 0:
                    segments.append(chunk)

        if not segments:
            raise RuntimeError("Fish Speech produced no audio output")

        arr = np.concatenate(segments) if len(segments) > 1 else segments[0]
        arr = np.clip(arr, -1.0, 1.0)
        pcm16 = (arr * 32767.0).astype(np.int16)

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
        self._engine = None
        gc.collect()
