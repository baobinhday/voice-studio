"""Curated F5-TTS zero-shot voice cloning adapter (isolated uv venv)."""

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


def _find_first(root: Path, suffixes: tuple[str, ...]) -> Path | None:
    if not root.is_dir():
        return None
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in suffixes:
            return path
    return None


class Adapter(BaseTTSAdapter):
    """Adapter for SWivid/F5-TTS zero-shot voice cloning."""

    def __init__(self) -> None:
        self._model: Any = None
        self._device: str = "cpu"

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        from f5_tts.api import F5TTS  # type: ignore[import-not-found]

        self._device = device
        root = Path(model_dir)
        ckpt_file = _find_first(root, (".safetensors", ".pt", ".ckpt"))
        vocab_file = next(iter(sorted(root.rglob("vocab.txt"))), None) if root.is_dir() else None

        self._model = _call_filtered(
            F5TTS,
            model="F5TTS_v1_Base",
            ckpt_file=str(ckpt_file) if ckpt_file else None,
            vocab_file=str(vocab_file) if vocab_file else None,
            device=device,
        )

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        if self._model is None:
            raise RuntimeError("F5-TTS model is not loaded")
        if not req.voice_sample_path:
            raise ValueError("F5-TTS requires a reference voice audio clip to synthesize.")
        import numpy as np

        result = _call_filtered(
            self._model.infer,
            ref_file=req.voice_sample_path,
            ref_text=req.reference_text or "",
            gen_text=req.text,
            speed=req.speed,
        )
        wav = result[0] if isinstance(result, tuple) else result
        sr = int(result[1]) if isinstance(result, tuple) and len(result) > 1 and result[1] else 24000

        if hasattr(wav, "detach"):
            arr = wav.detach().cpu().numpy().squeeze().astype(np.float32)
        else:
            arr = np.asarray(wav, dtype=np.float32).squeeze()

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
        self._model = None
        gc.collect()
