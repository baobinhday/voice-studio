"""Curated Kyutai Pocket TTS driver adapter (100M CPU-fast, isolated uv venv)."""

from __future__ import annotations

import gc
import inspect
import os
import wave
from collections import OrderedDict
from pathlib import Path
from typing import Any

from voice_studio_sdk import BaseTTSAdapter, SynthesisRequest, SynthesisResult

DEFAULT_SAMPLE_RATE = 24000
_MAX_VOICE_STATE_CACHE = 16

POCKET_TTS_VOICES: tuple[dict[str, Any], ...] = (
    {"id": "alba", "name": "Alba", "gender": "female", "language": "en", "description": "Casual, natural English female voice.", "is_default": True},
    {"id": "marius", "name": "Marius", "gender": "male", "language": "en", "description": "Expressive English male voice.", "is_default": False},
    {"id": "javert", "name": "Javert", "gender": "male", "language": "en", "description": "Rich, articulate English male voice.", "is_default": False},
    {"id": "jean", "name": "Jean", "gender": "male", "language": "en", "description": "Relaxed English male voice.", "is_default": False},
    {"id": "fantine", "name": "Fantine", "gender": "female", "language": "en", "description": "Gentle English female voice.", "is_default": False},
    {"id": "cosette", "name": "Cosette", "gender": "female", "language": "en", "description": "Warm, expressive English female voice.", "is_default": False},
    {"id": "eponine", "name": "Eponine", "gender": "female", "language": "en", "description": "Clear English female voice.", "is_default": False},
    {"id": "azelma", "name": "Azelma", "gender": "female", "language": "en", "description": "Bright English female voice.", "is_default": False},
    {"id": "estelle", "name": "Estelle", "gender": "female", "language": "fr", "description": "Natural French female voice.", "is_default": False},
    {"id": "juergen", "name": "Juergen", "gender": "male", "language": "de", "description": "Natural German male voice.", "is_default": False},
    {"id": "lola", "name": "Lola", "gender": "female", "language": "es", "description": "Natural Spanish female voice.", "is_default": False},
    {"id": "giovanni", "name": "Giovanni", "gender": "male", "language": "it", "description": "Natural Italian male voice.", "is_default": False},
    {"id": "rafael", "name": "Rafael", "gender": "male", "language": "pt", "description": "Natural Portuguese male voice.", "is_default": False},
    {"id": "daan", "name": "Daan", "gender": "male", "language": "nl", "description": "Natural Dutch male voice.", "is_default": False},
)

_VOICE_LANG_MAP: dict[str, str] = {v["id"]: v["language"] for v in POCKET_TTS_VOICES}

_LANG_MAP: dict[str, str] = {
    "en": "english",
    "english": "english",
    "fr": "french",
    "french": "french",
    "de": "german",
    "german": "german",
    "es": "spanish",
    "spanish": "spanish",
    "it": "italian",
    "italian": "italian",
    "pt": "portuguese",
    "portuguese": "portuguese",
    "nl": "dutch",
    "dutch": "dutch",
}


def _normalize_language(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = raw.strip().lower().replace("_", "-")
    if not cleaned or cleaned == "auto":
        return None
    if cleaned in _LANG_MAP:
        return _LANG_MAP[cleaned]
    short = cleaned.split("-", 1)[0]
    return _LANG_MAP.get(short)


def _call_filtered(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Invoke callable with only the keyword arguments accepted by its signature."""
    try:
        params = inspect.signature(fn).parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            filtered = {k: v for k, v in kwargs.items() if v is not None}
        else:
            filtered = {k: v for k, v in kwargs.items() if v is not None and k in params}
    except (ValueError, TypeError):
        filtered = {k: v for k, v in kwargs.items() if v is not None}
    return fn(*args, **filtered)


def _save_wav(path: Path, audio: Any, sr: int) -> float:
    import numpy as np

    if hasattr(audio, "detach"):
        arr = audio.detach().cpu().numpy()
    else:
        arr = np.asarray(audio)
    arr = np.asarray(arr, dtype=np.float32).squeeze()
    if arr.ndim > 1:
        arr = arr.reshape(-1)
    arr = np.clip(arr, -1.0, 1.0)
    pcm16 = (arr * 32767.0).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return float(len(pcm16) / max(sr, 1))


class Adapter(BaseTTSAdapter):
    """Adapter for Kyutai Pocket TTS (~100M CPU-fast speech synthesis)."""

    def __init__(self) -> None:
        self._model_dir: Path | None = None
        self._models: dict[str, Any] = {}
        self._voice_state_cache: OrderedDict[tuple[str, str, int], Any] = OrderedDict()
        self._synth_calls: int = 0

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        _ = device
        from pocket_tts import TTSModel  # type: ignore[import-not-found]

        hf_token = str((config or {}).get("hf_token") or "").strip()
        if hf_token and not os.environ.get("HF_TOKEN"):
            os.environ["HF_TOKEN"] = hf_token

        self._model_dir = Path(model_dir) if model_dir else None
        self._models.clear()
        self._voice_state_cache.clear()
        self._models["english"] = _call_filtered(TTSModel.load_model, language="english")

    def _get_model_for_language(self, language: str) -> Any:
        if language in self._models:
            return self._models[language]
        from pocket_tts import TTSModel  # type: ignore[import-not-found]

        loaded = _call_filtered(TTSModel.load_model, language=language)
        self._models[language] = loaded
        return loaded

    def list_voices(self) -> list[dict[str, Any]]:
        return [dict(v) for v in POCKET_TTS_VOICES]

    def _get_cached_state(self, model: Any, language: str, prompt_ref: str, mtime_ns: int = 0) -> Any:
        cache_key = (language, prompt_ref, mtime_ns)
        cached = self._voice_state_cache.get(cache_key)
        if cached is not None:
            self._voice_state_cache.move_to_end(cache_key)
            return cached
        state = model.get_state_for_audio_prompt(prompt_ref)
        self._voice_state_cache[cache_key] = state
        while len(self._voice_state_cache) > _MAX_VOICE_STATE_CACHE:
            self._voice_state_cache.popitem(last=False)
        return state

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        if not self._models:
            raise RuntimeError("Kyutai Pocket TTS model is not loaded")

        extra = req.extra_params or {}
        preset_id = str(
            extra.get("preset_voice_id")
            or extra.get("speaker_id")
            or "alba"
        ).strip().lower()

        target_lang = _normalize_language(req.language)
        if target_lang is None:
            voice_lang = _VOICE_LANG_MAP.get(preset_id, "en")
            target_lang = _LANG_MAP.get(voice_lang, "english")

        model = self._get_model_for_language(target_lang)

        if req.voice_sample_path:
            if not getattr(model, "has_voice_cloning", True):
                raise ValueError(
                    "Kyutai Pocket TTS voice cloning requires the gated weights from "
                    "'kyutai/pocket-tts'. Accept terms at https://huggingface.co/kyutai/pocket-tts "
                    "and set your Hugging Face Token in Settings."
                )
            sample_path = Path(req.voice_sample_path)
            try:
                mtime_ns = sample_path.stat().st_mtime_ns
            except OSError:
                mtime_ns = 0
            voice_state = self._get_cached_state(model, target_lang, str(sample_path), mtime_ns)
        else:
            prompt_ref = preset_id or "alba"
            if self._model_dir is not None:
                local_emb = (
                    self._model_dir
                    / "languages"
                    / target_lang
                    / "embeddings"
                    / f"{prompt_ref}.safetensors"
                )
                if local_emb.is_file():
                    prompt_ref = str(local_emb)
            voice_state = self._get_cached_state(model, target_lang, prompt_ref, 0)

        audio = model.generate_audio(voice_state, req.text)
        sr = int(getattr(model, "sample_rate", DEFAULT_SAMPLE_RATE))
        duration = _save_wav(Path(req.output_path), audio, sr)
        self._synth_calls += 1
        if self._synth_calls % 50 == 0:
            gc.collect()
        return SynthesisResult(
            audio_path=req.output_path,
            sample_rate=sr,
            duration_sec=duration,
        )

    def unload(self) -> None:
        self._models.clear()
        self._voice_state_cache.clear()
        self._model_dir = None
        self._synth_calls = 0
        gc.collect()
