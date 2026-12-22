"""Libra-TTS 0.3B multilingual TTS adapter (isolated uv venv; MLX / CUDA / ONNX)."""

from __future__ import annotations

import contextlib
import gc
import platform
import sys
from pathlib import Path
from typing import Any

from voice_studio_sdk import BaseTTSAdapter, SynthesisRequest, SynthesisResult

DEFAULT_VOICE = "nina"
DEFAULT_SAMPLE_RATE = 24000

_PRESET_VOICES: list[dict[str, Any]] = [
    {"id": "nina", "name": "Nina", "language": "en", "gender": "female", "is_default": True},
    {"id": "sofia", "name": "Sofia", "language": "en", "gender": "female"},
    {"id": "aliya", "name": "Aliya", "language": "en", "gender": "female"},
    {"id": "omar", "name": "Omar", "language": "en", "gender": "male"},
    {"id": "jon", "name": "Jon", "language": "en", "gender": "male"},
    {"id": "bob", "name": "Bob", "language": "en", "gender": "male"},
    {"id": "maya", "name": "Maya", "language": "en", "gender": "female"},
    {"id": "sam", "name": "Sam", "language": "en", "gender": "male"},
]

_VALID_STYLES: tuple[str, ...] = (
    "warm",
    "cheerful",
    "excited",
    "sad",
    "frightened",
    "calm",
    "serious",
    "wry",
    "tender",
    "whispering",
    "dramatic",
    "documentary",
)

_STYLE_ALIASES: dict[str, str | None] = {
    "neutral": None,
    "happy": "cheerful",
    "cheerful": "cheerful",
    "energetic": "excited",
    "excited": "excited",
    "advertisement": "excited",
    "promo": "excited",
    "surprised": "excited",
    "warm": "warm",
    "serious": "serious",
    "angry": "serious",
    "story": "documentary",
    "storytelling": "documentary",
    "narration": "documentary",
    "documentary": "documentary",
    "dramatic": "dramatic",
    "sad": "sad",
    "crying": "sad",
    "sobbing": "sad",
    "fear": "frightened",
    "fearful": "frightened",
    "frightened": "frightened",
    "scared": "frightened",
    "afraid": "frightened",
    "calm": "calm",
    "sarcastic": "wry",
    "wry": "wry",
    "tender": "tender",
    "whisper": "whispering",
    "whispering": "whispering",
}

_SUPPORTED_LANGUAGES: set[str] = {
    "en",
    "zh",
    "ja",
    "ko",
    "de",
    "fr",
    "es",
    "it",
    "pt",
    "ru",
    "ar",
    "hi",
    "pa",
    "bn",
    "ur",
    "id",
}


def _resolve_backend(model_dir: str, device: str) -> str:
    root = Path(model_dir)
    has_safetensors = (root / "model.safetensors").is_file() and (root / "codec.safetensors").is_file()
    has_onnx = (root / "onnx" / "talker.onnx").is_file()

    if sys.platform == "darwin" and platform.machine() == "arm64" and has_safetensors:
        with contextlib.suppress(ImportError):
            import mlx.core  # type: ignore[import-not-found]  # noqa: F401
            return "mlx"

    if device == "cuda" and has_safetensors:
        with contextlib.suppress(ImportError):
            import torch  # type: ignore[import-not-found]
            if torch.cuda.is_available():
                return "cuda"

    if has_onnx:
        return "onnx"
    return "auto"


def _resolve_language(language: str | None) -> str:
    if not language:
        return "auto"
    raw = str(language).strip().lower()
    if not raw or raw == "auto":
        return "auto"
    base = raw.replace("_", "-").split("-", 1)[0]
    return base if base in _SUPPORTED_LANGUAGES else "auto"


def _match_style_candidate(
    raw: Any,
    cfg_styles: dict[str, list[str]] | None = None,
) -> tuple[bool, str | None]:
    if raw is None:
        return False, None
    cleaned = str(raw).strip().strip("[]()<>").strip().lower()
    if not cleaned:
        return False, None
    if cleaned == "neutral":
        return True, None
    if cleaned in _VALID_STYLES:
        return True, cleaned
    if cfg_styles:
        for style_name, phrasings in cfg_styles.items():
            if style_name in _VALID_STYLES and any(cleaned == p.strip().lower() for p in phrasings):
                return True, style_name
    if cleaned in _STYLE_ALIASES:
        return True, _STYLE_ALIASES[cleaned]

    for style_name in _VALID_STYLES:
        if style_name in cleaned:
            return True, style_name
    for alias, mapped in _STYLE_ALIASES.items():
        if alias != "neutral" and alias in cleaned:
            return True, mapped
    return False, None


def _resolve_style_and_pace(
    extra: dict[str, Any],
    speed: float,
    cfg_styles: dict[str, list[str]] | None = None,
) -> tuple[str | None, str | None]:
    style: str | None = None
    for key in ("style", "delivery_tag", "voice_design_prompt", "emotion"):
        matched, resolved = _match_style_candidate(extra.get(key), cfg_styles)
        if matched:
            style = resolved
            break

    pace: str | None = None
    raw_pace = str(extra.get("pace") or "").strip().lower()
    if raw_pace in {"slow", "fast"}:
        pace = raw_pace
    else:
        prompt_low = str(extra.get("voice_design_prompt") or "").strip().lower()
        if "slow" in prompt_low:
            pace = "slow"
        elif "fast" in prompt_low or "quick" in prompt_low:
            pace = "fast"
        elif speed <= 0.85:
            pace = "slow"
        elif speed >= 1.15:
            pace = "fast"

    # Libra-TTS Config.style_text() raises ValueError when pace is set without a style.
    if pace is not None and style is None:
        style = "calm"
    return style, pace


class Adapter(BaseTTSAdapter):
    """Adapter for Ekam/Libra-TTS 0.3B multilingual TTS."""

    def __init__(self) -> None:
        self._tts: Any = None
        self._voices: list[dict[str, Any]] = list(_PRESET_VOICES)

    def list_voices(self) -> list[dict[str, Any]]:
        return list(self._voices)

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        del config
        from libra_tts import LibraTTS  # type: ignore[import-not-found]

        backend = _resolve_backend(model_dir, device)
        self._tts = LibraTTS(model=model_dir, backend=backend, compile=False)

        cfg_voices = getattr(getattr(self._tts, "cfg", None), "voices", None)
        if isinstance(cfg_voices, dict) and cfg_voices:
            default_voice = getattr(self._tts.cfg, "default_voice", DEFAULT_VOICE)
            parsed: list[dict[str, Any]] = []
            for name, meta in cfg_voices.items():
                if not isinstance(meta, dict):
                    continue
                vid = str(meta.get("name") or name).strip().lower()
                if not vid:
                    continue
                entry: dict[str, Any] = {
                    "id": vid,
                    "name": str(meta.get("display") or vid.title()),
                    "language": "en",
                    "gender": str(meta.get("gender") or ""),
                }
                if vid == str(default_voice).strip().lower():
                    entry["is_default"] = True
                parsed.append(entry)
            if parsed:
                self._voices = parsed

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        if self._tts is None:
            raise RuntimeError("Libra-TTS model is not loaded")
        import numpy as np
        import soundfile as sf  # type: ignore[import-not-found]

        text = req.text.strip()
        if not text:
            raise RuntimeError("Input text is empty")

        extra = req.extra_params or {}
        raw_voice = str(extra.get("preset_voice_id") or extra.get("voice") or DEFAULT_VOICE).strip().lower()
        if raw_voice in {"default", "__default__", ""}:
            raw_voice = DEFAULT_VOICE
        valid_ids = {v["id"] for v in self._voices}
        voice = raw_voice if raw_voice in valid_ids else DEFAULT_VOICE

        lang = _resolve_language(req.language)
        cfg_styles = getattr(getattr(self._tts, "cfg", None), "styles", None)
        style, pace = _resolve_style_and_pace(extra, float(req.speed or 1.0), cfg_styles)
        seed = int(extra.get("seed") or 0)

        wav = self._tts.synthesize(
            text,
            voice=voice,
            lang=lang,
            style=style,
            pace=pace,
            seed=seed,
        )
        audio = np.asarray(wav, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            raise RuntimeError("Libra-TTS generated empty audio")

        sample_rate = int(getattr(self._tts, "sample_rate", DEFAULT_SAMPLE_RATE) or DEFAULT_SAMPLE_RATE)
        sf.write(req.output_path, audio, sample_rate, subtype="PCM_16")
        return SynthesisResult(
            audio_path=req.output_path,
            sample_rate=sample_rate,
            duration_sec=float(audio.size) / float(sample_rate),
        )

    def unload(self) -> None:
        self._tts = None
        gc.collect()
        with contextlib.suppress(Exception):
            import mlx.core as mx  # type: ignore[import-not-found]
            mx.clear_cache()
        with contextlib.suppress(Exception):
            import torch  # type: ignore[import-not-found]
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
