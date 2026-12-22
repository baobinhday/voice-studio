"""OpenMOSS MOSS-TTS Local Transformer v1.5 multilingual TTS adapter (isolated uv venv)."""

from __future__ import annotations

import contextlib
import gc
import wave
from pathlib import Path
from typing import Any

from voice_studio_sdk import BaseTTSAdapter, SynthesisRequest, SynthesisResult

DEFAULT_SAMPLE_RATE = 48000

_MOSS_LANG_MAP: dict[str, str] = {
    "vi": "Vietnamese",
    "en": "English",
    "zh": "Chinese",
    "ja": "Japanese",
    "ko": "Korean",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "th": "Thai",
    "ms": "Malay",
    "hi": "Hindi",
    "nl": "Dutch",
    "fi": "Finnish",
    "ro": "Romanian",
    "tl": "Tagalog",
    "sw": "Swahili",
    "it": "Italian",
    "pt": "Portuguese",
    "ru": "Russian",
    "ar": "Arabic",
    "pl": "Polish",
    "tr": "Turkish",
}


def _resolve_moss_language(raw_lang: str | None) -> str | None:
    if not raw_lang:
        return None
    cleaned = raw_lang.strip()
    if not cleaned or cleaned.lower() == "auto":
        return None
    short = cleaned.lower().split("-")[0].split("_")[0]
    if short in _MOSS_LANG_MAP:
        return _MOSS_LANG_MAP[short]
    return cleaned


def _clear_device_cache(torch: Any) -> None:
    gc.collect()
    with contextlib.suppress(RuntimeError, AttributeError):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()


def _write_audio_wav(out_path: Path, audio_obj: Any, sample_rate: int) -> tuple[int, float]:
    import numpy as np

    if hasattr(audio_obj, "detach"):
        audio_obj = audio_obj.detach().float().cpu().numpy()
    arr = np.asarray(audio_obj, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim == 2:
        # [channels, samples] -> [samples, channels]
        if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            arr = arr.mean(axis=0)
        elif arr.shape[1] <= 8:
            arr = arr.mean(axis=1)
        else:
            arr = arr.reshape(-1)
    arr = np.clip(arr.squeeze(), -1.0, 1.0)
    if arr.size == 0:
        raise RuntimeError("MOSS-TTS generated empty audio output")
    pcm16 = (arr * 32767.0).astype(np.int16)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return sample_rate, float(len(pcm16) / max(sample_rate, 1))


class Adapter(BaseTTSAdapter):
    """Adapter for OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5 (48 kHz, 31 languages)."""

    def __init__(self) -> None:
        self._processor: Any = None
        self._model: Any = None
        self._device: str = "cpu"
        self._sample_rate: int = DEFAULT_SAMPLE_RATE

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        del config
        import torch  # type: ignore[import-not-found]
        from transformers import AutoModel, AutoProcessor  # type: ignore[import-not-found]

        if device == "cuda" and torch.cuda.is_available():
            target_dev, dtype, attn = "cuda", torch.bfloat16, "sdpa"
            with contextlib.suppress(AttributeError, RuntimeError):
                torch.backends.cuda.enable_cudnn_sdp(False)
                torch.backends.cuda.enable_flash_sdp(True)
                torch.backends.cuda.enable_mem_efficient_sdp(True)
                torch.backends.cuda.enable_math_sdp(True)
        elif device == "mps" and hasattr(torch, "mps") and torch.backends.mps.is_available():
            target_dev, dtype, attn = "mps", torch.float32, "eager"
        else:
            target_dev, dtype, attn = "cpu", torch.float32, "eager"

        self._device = target_dev
        self._processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
        if getattr(self._processor, "audio_tokenizer", None) is not None:
            self._processor.audio_tokenizer = self._processor.audio_tokenizer.to(target_dev)

        self._model = AutoModel.from_pretrained(
            model_dir,
            trust_remote_code=True,
            attn_implementation=attn,
            torch_dtype=dtype,
        ).to(target_dev)
        self._model.eval()

        model_cfg = getattr(self._processor, "model_config", None)
        sr = getattr(model_cfg, "sampling_rate", None)
        if sr:
            self._sample_rate = int(sr)

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        if self._model is None or self._processor is None:
            raise RuntimeError("MOSS-TTS model is not loaded")
        import torch  # type: ignore[import-not-found]

        msg_kwargs: dict[str, Any] = {"text": req.text.strip()}
        moss_lang = _resolve_moss_language(req.language)
        if moss_lang:
            msg_kwargs["language"] = moss_lang
        if req.voice_sample_path:
            msg_kwargs["reference"] = [req.voice_sample_path]

        user_msg = self._processor.build_user_message(**msg_kwargs)
        batch = self._processor([[user_msg]], mode="generation")
        input_ids = batch["input_ids"].to(self._device)
        attention_mask = batch["attention_mask"].to(self._device)

        with torch.inference_mode():
            outputs = self._model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=4096,
                do_sample=True,
                audio_temperature=1.7,
                audio_top_p=0.8,
                audio_top_k=25,
                audio_repetition_penalty=1.0,
            )

        decoded = self._processor.decode(outputs)
        audio_obj: Any = None
        for message in decoded:
            if message is None:
                continue
            codes_list = getattr(message, "audio_codes_list", None)
            if codes_list:
                audio_obj = codes_list[0]
                break
        if audio_obj is None:
            raise RuntimeError("MOSS-TTS decoder returned no audio waveform")

        sr, dur = _write_audio_wav(Path(req.output_path), audio_obj, self._sample_rate)
        return SynthesisResult(audio_path=req.output_path, sample_rate=sr, duration_sec=dur)

    def unload(self) -> None:
        self._model = None
        self._processor = None
        with contextlib.suppress(ImportError):
            import torch  # type: ignore[import-not-found]

            _clear_device_cache(torch)
