"""Microsoft VibeVoice Realtime 0.5B streaming TTS adapter (isolated uv venv)."""

from __future__ import annotations

import contextlib
import copy
import gc
import os
import re
import urllib.request
from pathlib import Path
from typing import Any

from voice_studio_sdk import BaseTTSAdapter, SynthesisRequest, SynthesisResult

DEFAULT_VOICE = "en-Emma_woman"
DEFAULT_SAMPLE_RATE = 24000
_VOICE_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_VOICE_BASE_URL = (
    "https://raw.githubusercontent.com/microsoft/VibeVoice/main/demo/voices/streaming_model"
)

_PRESET_VOICES: list[dict[str, Any]] = [
    {"id": "en-Emma_woman", "name": "Emma (EN)", "language": "en", "gender": "female", "is_default": True},
    {"id": "en-Grace_woman", "name": "Grace (EN)", "language": "en", "gender": "female"},
    {"id": "en-Carter_man", "name": "Carter (EN)", "language": "en", "gender": "male"},
    {"id": "en-Davis_man", "name": "Davis (EN)", "language": "en", "gender": "male"},
    {"id": "en-Frank_man", "name": "Frank (EN)", "language": "en", "gender": "male"},
    {"id": "en-Mike_man", "name": "Mike (EN)", "language": "en", "gender": "male"},
    {"id": "in-Samuel_man", "name": "Samuel (IN-EN)", "language": "en", "gender": "male"},
    {"id": "de-Spk0_man", "name": "Speaker 0 (DE)", "language": "de", "gender": "male"},
    {"id": "de-Spk1_woman", "name": "Speaker 1 (DE)", "language": "de", "gender": "female"},
    {"id": "fr-Spk0_man", "name": "Speaker 0 (FR)", "language": "fr", "gender": "male"},
    {"id": "fr-Spk1_woman", "name": "Speaker 1 (FR)", "language": "fr", "gender": "female"},
    {"id": "it-Spk0_woman", "name": "Speaker 0 (IT)", "language": "it", "gender": "female"},
    {"id": "it-Spk1_man", "name": "Speaker 1 (IT)", "language": "it", "gender": "male"},
    {"id": "jp-Spk0_man", "name": "Speaker 0 (JA)", "language": "ja", "gender": "male"},
    {"id": "jp-Spk1_woman", "name": "Speaker 1 (JA)", "language": "ja", "gender": "female"},
    {"id": "kr-Spk0_woman", "name": "Speaker 0 (KO)", "language": "ko", "gender": "female"},
    {"id": "kr-Spk1_man", "name": "Speaker 1 (KO)", "language": "ko", "gender": "male"},
    {"id": "nl-Spk0_man", "name": "Speaker 0 (NL)", "language": "nl", "gender": "male"},
    {"id": "pl-Spk0_man", "name": "Speaker 0 (PL)", "language": "pl", "gender": "male"},
    {"id": "pt-Spk0_woman", "name": "Speaker 0 (PT)", "language": "pt", "gender": "female"},
    {"id": "sp-Spk0_woman", "name": "Speaker 0 (ES)", "language": "es", "gender": "female"},
]


def _clear_device_cache(torch: Any) -> None:
    gc.collect()
    with contextlib.suppress(RuntimeError, AttributeError):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()


def _resolve_voice_pt_path(model_dir: str, voice_id: str) -> Path:
    vid = (voice_id or DEFAULT_VOICE).strip()
    if vid.lower() in {"default", "__default__", ""}:
        vid = DEFAULT_VOICE
    if not _VOICE_ID_RE.match(vid):
        raise ValueError(f"Invalid VibeVoice preset voice id: {vid!r}")

    local_cand = Path(model_dir) / "voices" / f"{vid}.pt"
    if local_cand.is_file():
        return local_cand

    data_root = Path(os.environ.get("VOICE_STUDIO_DATA_DIR") or (Path.home() / ".voice-studio"))
    cache_dir = data_root / "cache" / "vibevoice_voices"
    cache_path = cache_dir / f"{vid}.pt"
    if cache_path.is_file() and cache_path.stat().st_size > 0:
        return cache_path

    cache_dir.mkdir(parents=True, exist_ok=True)
    url = f"{_VOICE_BASE_URL}/{vid}.pt"
    tmp_path = cache_path.with_suffix(".pt.tmp")
    req = urllib.request.Request(url, headers={"User-Agent": "voice-studio"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    tmp_path.write_bytes(data)
    tmp_path.replace(cache_path)
    return cache_path


class Adapter(BaseTTSAdapter):
    """Adapter for microsoft/VibeVoice-Realtime-0.5B streaming TTS."""

    def __init__(self) -> None:
        self._processor: Any = None
        self._model: Any = None
        self._model_dir: str = ""
        self._device: str = "cpu"
        self._voice_cache: dict[str, Any] = {}

    def list_voices(self) -> list[dict[str, Any]]:
        return list(_PRESET_VOICES)

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        del config
        import torch  # type: ignore[import-not-found]
        from vibevoice.modular.modeling_vibevoice_streaming_inference import (  # type: ignore[import-not-found]
            VibeVoiceStreamingForConditionalGenerationInference,
        )
        from vibevoice.processor.vibevoice_streaming_processor import (  # type: ignore[import-not-found]
            VibeVoiceStreamingProcessor,
        )

        if device == "cuda" and torch.cuda.is_available():
            target_dev, dtype = "cuda", torch.bfloat16
        elif device == "mps" and hasattr(torch, "mps") and torch.backends.mps.is_available():
            target_dev, dtype = "mps", torch.float32
        else:
            target_dev, dtype = "cpu", torch.float32

        self._model_dir = model_dir
        self._device = target_dev
        self._voice_cache.clear()
        self._processor = VibeVoiceStreamingProcessor.from_pretrained(model_dir)
        self._model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
            model_dir,
            torch_dtype=dtype,
            attn_implementation="sdpa",
        ).to(target_dev)
        self._model.eval()
        if hasattr(self._model, "set_ddpm_inference_steps"):
            self._model.set_ddpm_inference_steps(num_steps=5)

    def _load_voice_prompt(self, voice_id: str) -> Any:
        import torch  # type: ignore[import-not-found]
        from transformers.cache_utils import DynamicCache  # type: ignore[import-not-found]
        from transformers.modeling_outputs import BaseModelOutputWithPast  # type: ignore[import-not-found]

        if voice_id in self._voice_cache:
            return self._voice_cache[voice_id]

        voice_path = _resolve_voice_pt_path(self._model_dir, voice_id)
        with torch.serialization.safe_globals([BaseModelOutputWithPast, DynamicCache]):
            prefilled = torch.load(str(voice_path), map_location=self._device, weights_only=True)
        self._voice_cache[voice_id] = prefilled
        return prefilled

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        if self._model is None or self._processor is None:
            raise RuntimeError("VibeVoice Realtime model is not loaded")
        import numpy as np
        import soundfile as sf  # type: ignore[import-not-found]
        import torch  # type: ignore[import-not-found]

        extra = req.extra_params or {}
        voice_id = str(extra.get("preset_voice_id") or extra.get("voice") or DEFAULT_VOICE).strip()
        if voice_id.lower() in {"default", "__default__", ""}:
            voice_id = DEFAULT_VOICE
        cfg_scale = float(extra.get("cfg_scale") or 1.5)

        text = req.text.strip().replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
        if not text:
            raise RuntimeError("Input text is empty")

        prefilled = self._load_voice_prompt(voice_id)
        inputs = self._processor.process_input_with_cached_prompt(
            text=text,
            cached_prompt=prefilled,
            padding=True,
            return_tensors="pt",
            return_attention_mask=True,
        )
        for key, value in list(inputs.items()):
            if torch.is_tensor(value):
                inputs[key] = value.to(self._device)

        with torch.inference_mode():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=None,
                cfg_scale=cfg_scale,
                tokenizer=self._processor.tokenizer,
                generation_config={"do_sample": False},
                all_prefilled_outputs=copy.deepcopy(prefilled),
            )

        speech_outputs = getattr(outputs, "speech_outputs", None)
        if not speech_outputs or speech_outputs[0] is None:
            raise RuntimeError("VibeVoice Realtime generated empty audio output")

        waveform = speech_outputs[0]
        out_path = Path(req.output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if hasattr(self._processor, "save_audio"):
            self._processor.save_audio(waveform, output_path=str(out_path))
            data, sr = sf.read(str(out_path), dtype="float32", always_2d=False)
            dur = float(np.asarray(data).shape[0] / max(int(sr), 1))
            return SynthesisResult(audio_path=str(out_path), sample_rate=int(sr), duration_sec=dur)

        arr = waveform.detach().float().cpu().numpy() if hasattr(waveform, "detach") else np.asarray(waveform, dtype=np.float32)
        arr = np.clip(arr.squeeze(), -1.0, 1.0)
        sf.write(str(out_path), arr, DEFAULT_SAMPLE_RATE, subtype="PCM_16")
        return SynthesisResult(
            audio_path=str(out_path),
            sample_rate=DEFAULT_SAMPLE_RATE,
            duration_sec=float(arr.size / DEFAULT_SAMPLE_RATE),
        )

    def unload(self) -> None:
        self._voice_cache.clear()
        self._model = None
        self._processor = None
        with contextlib.suppress(ImportError):
            import torch  # type: ignore[import-not-found]

            _clear_device_cache(torch)
