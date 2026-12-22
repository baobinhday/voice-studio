"""Nari Labs Dia2 (1B / 2B) streaming dialogue TTS adapter (isolated uv venv, torch>=2.8.0)."""

from __future__ import annotations

import contextlib
import gc
import wave
from pathlib import Path
from typing import Any

from voice_studio_sdk import BaseTTSAdapter, SynthesisRequest, SynthesisResult

DEFAULT_SAMPLE_RATE = 24000


def _ensure_dia_speaker_tags(text: str) -> str:
    """Ensure Dia2 text includes explicit [S1]/[S2] speaker markers."""
    cleaned = text.strip()
    if not cleaned:
        return cleaned
    if "[S1]" in cleaned or "[S2]" in cleaned:
        return cleaned
    return f"[S1] {cleaned}"


def _flush_cache(torch: Any) -> None:
    gc.collect()
    with contextlib.suppress(RuntimeError, AttributeError):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class Adapter(BaseTTSAdapter):
    """Adapter for nari-labs/Dia2-1B and nari-labs/Dia2-2B streaming dialogue models."""

    def __init__(self) -> None:
        self._model: Any = None
        self._sample_rate: int = DEFAULT_SAMPLE_RATE

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        import torch  # type: ignore[import-not-found]
        from dia2 import Dia2  # type: ignore[import-not-found]

        target_dev = "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"
        dtype = "bfloat16" if target_dev == "cuda" else "float32"

        root = Path(model_dir)
        cfg_path = root / "config.json"
        weights_path = root / "model.safetensors"
        if cfg_path.is_file() and weights_path.is_file() and hasattr(Dia2, "from_local"):
            self._model = Dia2.from_local(
                config_path=str(cfg_path),
                weights_path=str(weights_path),
                device=target_dev,
                dtype=dtype,
            )
        else:
            repo_id = str(config.get("hf_repo_id") or model_dir)
            self._model = Dia2.from_repo(repo_id, device=target_dev, dtype=dtype)

        sr = getattr(self._model, "sample_rate", None)
        if callable(sr):
            with contextlib.suppress(Exception):
                sr = sr()
        if sr:
            self._sample_rate = int(sr)

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        if self._model is None:
            raise RuntimeError("Dia2 model is not loaded")

        import numpy as np
        import torch  # type: ignore[import-not-found]

        script = _ensure_dia_speaker_tags(req.text)
        extra = req.extra_params or {}
        gen_kwargs: dict[str, Any] = {
            "cfg_scale": float(extra.get("cfg_scale") or 2.0),
            "temperature": float(extra.get("temperature") or 0.8),
        }
        if req.voice_sample_path:
            gen_kwargs["prefix_speaker_1"] = req.voice_sample_path

        with torch.inference_mode():
            result = self._model.generate(script, **gen_kwargs)

        wf_obj = getattr(result, "waveform", result)
        sr = int(getattr(result, "sample_rate", self._sample_rate) or self._sample_rate)
        if hasattr(wf_obj, "detach"):
            wf_obj = wf_obj.detach().float().cpu().numpy()
        arr = np.asarray(wf_obj, dtype=np.float32).squeeze()
        if arr.size == 0:
            raise RuntimeError("Dia2 produced empty audio output")

        if req.speed and abs(float(req.speed) - 1.0) > 0.02:
            with contextlib.suppress(ImportError):
                import librosa  # type: ignore[import-not-found]

                rate = max(0.5, min(float(req.speed), 2.0))
                arr = librosa.effects.time_stretch(arr, rate=rate)

        arr = np.clip(arr, -1.0, 1.0)
        pcm16 = (arr * 32767.0).astype(np.int16)

        out = Path(req.output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm16.tobytes())

        _flush_cache(torch)
        return SynthesisResult(
            audio_path=req.output_path,
            sample_rate=sr,
            duration_sec=float(len(pcm16) / max(sr, 1)),
        )

    def unload(self) -> None:
        self._model = None
        with contextlib.suppress(ImportError):
            import torch  # type: ignore[import-not-found]

            _flush_cache(torch)
        gc.collect()
