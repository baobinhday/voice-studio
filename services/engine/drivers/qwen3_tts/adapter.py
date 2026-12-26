# Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
"""Curated Qwen3-TTS driver adapter (isolated uv venv)."""

from __future__ import annotations

import contextlib
import gc
import inspect
import wave
from pathlib import Path
from typing import Any

from voice_studio_sdk import BaseTTSAdapter, SynthesisRequest, SynthesisResult

QWEN3_CUSTOM_VOICES: tuple[dict[str, Any], ...] = (
    {
        "id": "Vivian",
        "name": "Vivian",
        "gender": "female",
        "language": "zh",
        "description": "Bright, slightly edgy young female voice (native Chinese).",
        "is_default": True,
    },
    {
        "id": "Serena",
        "name": "Serena",
        "gender": "female",
        "language": "zh",
        "description": "Warm, gentle young female voice (native Chinese).",
        "is_default": False,
    },
    {
        "id": "Uncle_Fu",
        "name": "Uncle Fu",
        "gender": "male",
        "language": "zh",
        "description": "Seasoned male voice with a low, mellow timbre (native Chinese).",
        "is_default": False,
    },
    {
        "id": "Dylan",
        "name": "Dylan",
        "gender": "male",
        "language": "zh",
        "description": "Youthful Beijing male voice with clear, natural timbre.",
        "is_default": False,
    },
    {
        "id": "Eric",
        "name": "Eric",
        "gender": "male",
        "language": "zh",
        "description": "Lively Chengdu male voice with a slightly husky brightness.",
        "is_default": False,
    },
    {
        "id": "Ryan",
        "name": "Ryan",
        "gender": "male",
        "language": "en",
        "description": "Dynamic male voice with strong rhythmic drive (native English).",
        "is_default": False,
    },
    {
        "id": "Aiden",
        "name": "Aiden",
        "gender": "male",
        "language": "en",
        "description": "Sunny American male voice with a clear midrange.",
        "is_default": False,
    },
    {
        "id": "Ono_Anna",
        "name": "Ono Anna",
        "gender": "female",
        "language": "ja",
        "description": "Playful Japanese female voice with a light, nimble timbre.",
        "is_default": False,
    },
    {
        "id": "Sohee",
        "name": "Sohee",
        "gender": "female",
        "language": "ko",
        "description": "Warm Korean female voice with rich emotion.",
        "is_default": False,
    },
)

_CUSTOM_VOICE_BY_LOW: dict[str, dict[str, Any]] = {
    v["id"].lower(): v for v in QWEN3_CUSTOM_VOICES
}

_LANG_MAP: dict[str, str] = {
    "en": "English",
    "zh": "Chinese",
    "ja": "Japanese",
    "ko": "Korean",
    "de": "German",
    "fr": "French",
    "ru": "Russian",
    "pt": "Portuguese",
    "es": "Spanish",
    "it": "Italian",
    "vi": "Vietnamese",
    "auto": "Auto",
}


_SUPPORTED_BY_LOW: dict[str, str] = {v.lower(): v for v in _LANG_MAP.values()}


def _normalize_language(raw: str | None) -> str:
    if not raw:
        return "Auto"
    cleaned = raw.strip()
    if not cleaned:
        return "Auto"
    lowered = cleaned.lower()
    if lowered in _LANG_MAP:
        return _LANG_MAP[lowered]
    if lowered in _SUPPORTED_BY_LOW:
        return _SUPPORTED_BY_LOW[lowered]
    short = lowered.split("-", 1)[0].split("_", 1)[0]
    if short in _LANG_MAP:
        return _LANG_MAP[short]
    if short in _SUPPORTED_BY_LOW:
        return _SUPPORTED_BY_LOW[short]
    return "Auto"


def _detect_variant(repo_id: str, model_dir: str) -> str:
    hint = f"{repo_id} {model_dir}".strip().lower()
    if "voicedesign" in hint or "voice-design" in hint:
        return "voicedesign"
    if (
        "gwen-tts" in hint
        or "-base" in hint
        or "/base" in hint
        or "_base" in hint
        or hint.rstrip("/\\").endswith("base")
    ):
        return "base"
    return "customvoice"


def _call_filtered(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Invoke callable with only the keyword arguments present in its signature."""
    try:
        params = inspect.signature(fn).parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            filtered = {k: v for k, v in kwargs.items() if v is not None}
        else:
            filtered = {k: v for k, v in kwargs.items() if v is not None and k in params}
    except (ValueError, TypeError):
        filtered = {k: v for k, v in kwargs.items() if v is not None}
    return fn(*args, **filtered)


def _select_torch_dtype(device: str) -> Any:
    import torch  # type: ignore[import-not-found]

    dev = device.lower()
    if dev.startswith("cuda"):
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if dev == "mps":
        return torch.bfloat16
    return torch.float32


def _clear_torch_cache() -> None:
    with contextlib.suppress(ImportError, RuntimeError):
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()


class Adapter(BaseTTSAdapter):
    """Curated adapter supporting Qwen3-TTS Base, CustomVoice & VoiceDesign."""

    def __init__(self) -> None:
        self._model: Any = None
        self._variant: str = "customvoice"
        self._is_06b: bool = False
        self._is_gwen_vi: bool = False

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        from qwen_tts import Qwen3TTSModel  # type: ignore[import-not-found]

        repo_id = str((config or {}).get("hf_repo_id") or "")
        hint = f"{repo_id} {model_dir}".lower()
        self._variant = _detect_variant(repo_id, model_dir)
        self._is_06b = "0.6b" in hint
        self._is_gwen_vi = "gwen-tts" in hint

        dtype = None
        with contextlib.suppress(ImportError, RuntimeError):
            dtype = _select_torch_dtype(device)
        self._model = _call_filtered(
            Qwen3TTSModel.from_pretrained,
            model_dir,
            device_map=device,
            torch_dtype=dtype,
            dtype=dtype,
            low_cpu_mem_usage=True,
        )

    def list_voices(self) -> list[dict[str, Any]]:
        if self._variant != "customvoice":
            return []
        if self._model is not None and hasattr(self._model, "get_supported_speakers"):
            with contextlib.suppress(Exception):
                supported = list(self._model.get_supported_speakers() or [])
                if supported:
                    voices: list[dict[str, Any]] = []
                    for idx, raw_id in enumerate(supported):
                        sid = str(raw_id).strip()
                        if not sid:
                            continue
                        meta = _CUSTOM_VOICE_BY_LOW.get(sid.lower())
                        if meta is not None:
                            # Keep the preset id: the model reports its speakers in lowercase, and
                            # a second spelling would be saved as a second voice.
                            voices.append(dict(meta))
                        else:
                            voices.append(
                                {
                                    "id": sid,
                                    "name": sid.replace("_", " "),
                                    "gender": "",
                                    "language": "auto",
                                    "description": f"Built-in Qwen3-TTS speaker ({sid}).",
                                    "is_default": idx == 0,
                                }
                            )
                    if voices:
                        return voices
        return [dict(v) for v in QWEN3_CUSTOM_VOICES]

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        if self._model is None:
            raise RuntimeError("Qwen3-TTS model is not loaded")
        import numpy as np

        ctx: Any = contextlib.nullcontext()
        with contextlib.suppress(ImportError):
            import torch  # type: ignore[import-not-found]

            ctx = torch.inference_mode()

        extra = req.extra_params or {}
        lang = _normalize_language(req.language)
        if self._is_gwen_vi and lang == "Auto":
            lang = "Vietnamese"
        design_prompt = str(extra.get("voice_design_prompt") or "").strip()
        if (
            not design_prompt
            and self._variant != "base"
            and not req.voice_sample_path
            and not (self._variant == "customvoice" and self._is_06b)
        ):
            raw_emo = str(extra.get("emotion") or "").strip().lower()
            if raw_emo and raw_emo != "neutral":
                design_prompt = f"Speak with a {raw_emo} tone."
        preset_voice_id = str(extra.get("preset_voice_id") or "").strip()

        with ctx:
            if self._variant == "voicedesign" or (
                design_prompt
                and hasattr(self._model, "generate_voice_design")
                and self._variant != "customvoice"
            ):
                wavs, sr = _call_filtered(
                    self._model.generate_voice_design,
                    text=req.text,
                    language=lang,
                    instruct=design_prompt or "A clear, natural studio narrator voice.",
                )
            elif self._variant == "base":
                if not req.voice_sample_path:
                    raise ValueError(
                        "Qwen3-TTS Base requires a Voice Clone sample. "
                        "Please select or create a cloned voice in the Voice dropdown."
                    )
                wavs, sr = _call_filtered(
                    self._model.generate_voice_clone,
                    text=req.text,
                    language=lang,
                    ref_audio=req.voice_sample_path,
                    ref_text=req.reference_text,
                    x_vector_only_mode=(not bool(req.reference_text)),
                )
            elif req.voice_sample_path and hasattr(self._model, "generate_voice_clone"):
                wavs, sr = _call_filtered(
                    self._model.generate_voice_clone,
                    text=req.text,
                    language=lang,
                    ref_audio=req.voice_sample_path,
                    ref_text=req.reference_text,
                    x_vector_only_mode=(not bool(req.reference_text)),
                )
            else:
                meta = _CUSTOM_VOICE_BY_LOW.get(preset_voice_id.lower())
                speaker = meta["id"] if meta is not None else (preset_voice_id or "Vivian")
                wavs, sr = _call_filtered(
                    self._model.generate_custom_voice,
                    text=req.text,
                    language=lang,
                    speaker=speaker,
                    instruct=None if self._is_06b else (design_prompt or None),
                )

        arr = np.asarray(wavs[0], dtype=np.float32).squeeze()
        arr = np.clip(arr, -1.0, 1.0)
        pcm16 = (arr * 32767.0).astype(np.int16)
        out = Path(req.output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sr))
            wf.writeframes(pcm16.tobytes())
        return SynthesisResult(
            audio_path=req.output_path,
            sample_rate=int(sr),
            duration_sec=float(len(pcm16) / max(int(sr), 1)),
        )

    def unload(self) -> None:
        self._model = None
        gc.collect()
        _clear_torch_cache()
