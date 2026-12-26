"""Microsoft VibeVoice-ASR long-form (60-min) diarization STT adapter (isolated uv venv)."""

from __future__ import annotations

import contextlib
import gc
import json
import re
from pathlib import Path
from typing import Any

from voice_studio_sdk import BaseSTTAdapter, TranscriptionRequest, TranscriptionResult

_JSON_ARRAY_RE = re.compile(r"\[.*\]", re.DOTALL)


def _clear_device_cache(torch: Any) -> None:
    gc.collect()
    with contextlib.suppress(RuntimeError, AttributeError):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()


def _parse_vibevoice_asr_output(raw_text: str) -> tuple[str, list[dict[str, Any]]]:
    """Parse VibeVoice-ASR JSON turn array into normalized segments + readable text."""
    cleaned = raw_text.strip()
    if not cleaned:
        return "", []
    match = _JSON_ARRAY_RE.search(cleaned)
    if not match:
        return cleaned, []
    try:
        parsed = json.loads(match.group(0))
    except ValueError:
        return cleaned, []
    if not isinstance(parsed, list):
        return cleaned, []

    segments: list[dict[str, Any]] = []
    lines: list[str] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        content = str(item.get("Content") or item.get("content") or item.get("text") or "").strip()
        if not content:
            continue
        speaker = item.get("Speaker")
        if speaker is None:
            speaker = item.get("speaker")
        label = f"[Speaker {speaker}] {content}" if speaker is not None else content
        start = float(item.get("Start") if item.get("Start") is not None else (item.get("start") or 0.0))
        end = float(item.get("End") if item.get("End") is not None else (item.get("end") or start))
        segments.append({"start": start, "end": end, "text": label})
        lines.append(label)
    if not segments:
        return cleaned, []
    return "\n".join(lines), segments


class Adapter(BaseSTTAdapter):
    """Adapter for microsoft/VibeVoice-ASR-HF (60-min single-pass, diarization, 50+ languages)."""

    def __init__(self) -> None:
        self._processor: Any = None
        self._model: Any = None
        self._device: str = "cpu"
        self._dtype: Any = None

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        del config
        import torch  # type: ignore[import-not-found]
        from transformers import (  # type: ignore[import-not-found]
            AutoProcessor,
            VibeVoiceAsrForConditionalGeneration,
        )

        if device == "cuda" and torch.cuda.is_available():
            target_dev, dtype = "cuda", torch.bfloat16
        elif device == "mps" and hasattr(torch, "mps") and torch.backends.mps.is_available():
            target_dev, dtype = "mps", torch.float16
        else:
            target_dev, dtype = "cpu", torch.float32

        self._device = target_dev
        self._dtype = dtype
        self._processor = AutoProcessor.from_pretrained(model_dir)
        self._model = VibeVoiceAsrForConditionalGeneration.from_pretrained(
            model_dir,
            torch_dtype=dtype,
        ).to(target_dev)
        self._model.eval()

    def transcribe(self, req: TranscriptionRequest) -> TranscriptionResult:
        if self._model is None or self._processor is None:
            raise RuntimeError("VibeVoice-ASR model is not loaded")
        import torch  # type: ignore[import-not-found]

        if not Path(req.audio_path).is_file():
            raise RuntimeError(f"Audio file not found: {req.audio_path}")

        if hasattr(self._processor, "apply_transcription_request"):
            inputs = self._processor.apply_transcription_request(audio=req.audio_path)
        else:
            import librosa  # type: ignore[import-not-found]

            sr = getattr(getattr(self._processor, "feature_extractor", None), "sampling_rate", 24000)
            audio, _ = librosa.load(req.audio_path, sr=sr, mono=True)
            inputs = self._processor(audio=audio, sampling_rate=sr, return_tensors="pt")

        inputs = inputs.to(self._device, self._dtype)
        with torch.inference_mode():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=32768,
                do_sample=False,
            )

        prompt_len = inputs["input_ids"].shape[1]
        generated_ids = output_ids[:, prompt_len:]

        segments: list[dict[str, Any]] = []
        text = ""
        try:
            parsed = self._processor.decode(generated_ids, return_format="parsed")[0]
            if isinstance(parsed, list):
                text, segments = _parse_vibevoice_asr_output(json.dumps(parsed, ensure_ascii=False))
        except Exception:  # noqa: BLE001, S110 - fall back to parsing the raw text below
            pass

        if not segments:
            raw_decoded = self._processor.decode(generated_ids)[0]
            text, segments = _parse_vibevoice_asr_output(str(raw_decoded))

        lang = req.language.strip() if req.language and req.language.lower() != "auto" else None
        return TranscriptionResult(text=text, language=lang, segments=segments)

    def unload(self) -> None:
        self._model = None
        self._processor = None
        with contextlib.suppress(ImportError):
            import torch  # type: ignore[import-not-found]

            _clear_device_cache(torch)
