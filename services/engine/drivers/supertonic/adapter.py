"""Python fallback adapter for Supertone Supertonic 3 ONNX TTS (isolated uv venv)."""

from __future__ import annotations

import gc
import wave
from pathlib import Path
from typing import Any

from voice_studio_sdk import BaseTTSAdapter, SynthesisRequest, SynthesisResult

SUPERTONIC_AVAILABLE_LANGS = {
    "en", "ko", "ja", "ar", "bg", "cs", "da", "de", "el", "es", "et", "fi",
    "fr", "hi", "hr", "hu", "id", "it", "lt", "lv", "nl", "pl", "pt", "ro",
    "ru", "sk", "sl", "sv", "tr", "uk", "vi", "na",
}

SUPERTONIC_PRESETS: list[dict[str, Any]] = [
    {"id": f"F{i}", "name": f"F{i} (Female {i})", "description": "Supertonic 3 preset style (Female, 31 languages)", "language": "multi", "is_default": i == 1}
    for i in range(1, 6)
] + [
    {"id": f"M{i}", "name": f"M{i} (Male {i})", "description": "Supertonic 3 preset style (Male, 31 languages)", "language": "multi", "is_default": False}
    for i in range(1, 6)
]


def _normalize_lang(raw: str | None) -> str:
    if not raw:
        return "na"
    low = raw.strip().lower()
    if not low or low == "auto":
        return "na"
    primary = low.replace("_", "-").split("-", 1)[0]
    return primary if primary in SUPERTONIC_AVAILABLE_LANGS else "na"


class Adapter(BaseTTSAdapter):
    """Fallback adapter powered by the official `supertonic` ONNX package."""

    def __init__(self) -> None:
        self._tts: Any = None
        self._model_dir: Path | None = None
        self._sample_rate: int = 44100

    def list_voices(self) -> list[dict[str, Any]]:
        if self._model_dir is not None:
            style_dir = self._model_dir / "voice_styles"
            if style_dir.is_dir():
                files = sorted(style_dir.glob("*.json"))
                if files:
                    has_f1 = any(f.stem == "F1" for f in files)
                    out: list[dict[str, Any]] = []
                    for idx, f in enumerate(files):
                        vid = f.stem
                        gender = "Female" if vid.upper().startswith("F") else ("Male" if vid.upper().startswith("M") else "Neutral")
                        out.append({
                            "id": vid,
                            "name": f"{vid} ({gender})",
                            "description": f"Supertonic 3 preset style ({gender}, 31 languages)",
                            "language": "multi",
                            "is_default": (vid == "F1") if has_f1 else (idx == 0),
                        })
                    return out
        return list(SUPERTONIC_PRESETS)

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        from supertonic import TTS  # type: ignore[import-not-found]

        root = Path(model_dir)
        self._model_dir = root
        try:
            self._tts = TTS(model_dir=str(root), auto_download=False)
        except TypeError:
            self._tts = TTS(auto_download=False)
        self._sample_rate = int(getattr(self._tts, "sample_rate", 44100) or 44100)

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        if self._tts is None:
            raise RuntimeError("Supertonic 3 TTS engine is not loaded")
        import numpy as np

        extra = req.extra_params or {}
        voice_name = str(extra.get("preset_voice_id") or extra.get("voice") or "F1").strip()
        if not voice_name or voice_name.lower() in {"default", "__default__"}:
            voice_name = "F1"

        style = self._tts.get_voice_style(voice_name=voice_name)
        lang = _normalize_lang(req.language)
        speed = float(req.speed) if req.speed and req.speed > 0 else 1.05
        speed = max(0.5, min(speed, 2.0))
        steps = int(extra.get("steps") or extra.get("total_step") or 8)
        steps = max(2, min(steps, 20))

        wav, _dur = self._tts.synthesize(
            text=req.text,
            voice_style=style,
            total_steps=steps,
            speed=speed,
            lang=lang,
        )
        arr = np.asarray(wav, dtype=np.float32).squeeze()
        if arr.size == 0:
            raise RuntimeError("Supertonic 3 generated empty audio")
        arr = np.clip(arr, -1.0, 1.0)
        pcm16 = (arr * 32767.0).astype(np.int16)

        out = Path(req.output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self._sample_rate)
            wf.writeframes(pcm16.tobytes())

        return SynthesisResult(
            audio_path=req.output_path,
            sample_rate=self._sample_rate,
            duration_sec=float(len(pcm16) / max(self._sample_rate, 1)),
        )

    def unload(self) -> None:
        self._tts = None
        gc.collect()
