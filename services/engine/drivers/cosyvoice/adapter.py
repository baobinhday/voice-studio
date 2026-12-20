"""Curated FunAudioLLM CosyVoice 2 adapter (isolated uv venv)."""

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


class Adapter(BaseTTSAdapter):
    """Adapter for FunAudioLLM CosyVoice / CosyVoice 2."""

    def __init__(self) -> None:
        self._model: Any = None

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        from cosyvoice.cli.cosyvoice import (  # type: ignore[import-not-found]
            CosyVoice,
            CosyVoice2,
        )

        use_fp16 = device.startswith("cuda")
        try:
            self._model = _call_filtered(
                CosyVoice2,
                model_dir,
                load_jit=False,
                load_trt=False,
                fp16=use_fp16,
            )
        except (ValueError, RuntimeError, KeyError, OSError, TypeError):
            self._model = _call_filtered(
                CosyVoice,
                model_dir,
                load_jit=False,
                load_trt=False,
                fp16=use_fp16,
            )

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        if self._model is None:
            raise RuntimeError("CosyVoice model is not loaded")
        import numpy as np

        extra = req.extra_params or {}
        design_prompt = str(extra.get("voice_design_prompt") or "").strip()
        if not design_prompt:
            raw_emo = str(extra.get("emotion") or "").strip().lower()
            if raw_emo and raw_emo != "neutral":
                design_prompt = f"Speak with a {raw_emo} tone."
        prompt_wav = req.voice_sample_path
        prompt_text = (req.reference_text or "").strip()

        if design_prompt and prompt_wav and hasattr(self._model, "inference_instruct2"):
            outputs = _call_filtered(
                self._model.inference_instruct2,
                req.text,
                design_prompt,
                prompt_wav,
                stream=False,
                speed=req.speed,
            )
        elif prompt_wav and prompt_text and hasattr(self._model, "inference_zero_shot"):
            outputs = _call_filtered(
                self._model.inference_zero_shot,
                req.text,
                prompt_text,
                prompt_wav,
                stream=False,
                speed=req.speed,
            )
        elif prompt_wav and hasattr(self._model, "inference_cross_lingual"):
            outputs = _call_filtered(
                self._model.inference_cross_lingual,
                req.text,
                prompt_wav,
                stream=False,
                speed=req.speed,
            )
        elif hasattr(self._model, "inference_sft"):
            speakers = getattr(self._model, "list_available_spks", list)()
            speaker_id = req.voice_id or (speakers[0] if speakers else "中文女")
            outputs = _call_filtered(
                self._model.inference_sft,
                req.text,
                speaker_id,
                stream=False,
                speed=req.speed,
            )
        else:
            raise ValueError("CosyVoice requires a reference voice clip or available preset speaker.")

        chunks: list[np.ndarray] = []
        for item in outputs:
            tensor = item.get("tts_speech") if isinstance(item, dict) else item
            if tensor is None:
                continue
            if hasattr(tensor, "detach"):
                arr = tensor.detach().cpu().numpy().squeeze().astype(np.float32)
            else:
                arr = np.asarray(tensor, dtype=np.float32).squeeze()
            if arr.size > 0:
                chunks.append(arr)

        if not chunks:
            raise RuntimeError("CosyVoice produced no audio output")

        full_arr = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
        full_arr = np.clip(full_arr, -1.0, 1.0)
        pcm16 = (full_arr * 32767.0).astype(np.int16)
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
