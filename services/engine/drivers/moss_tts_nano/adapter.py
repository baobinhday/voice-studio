"""OpenMOSS MOSS-TTS-Nano (100M) lightweight multilingual TTS adapter (isolated uv venv)."""

from __future__ import annotations

import contextlib
import gc
import inspect
import wave
from pathlib import Path
from typing import Any

from voice_studio_sdk import BaseTTSAdapter, SynthesisRequest, SynthesisResult

DEFAULT_AUDIO_TOKENIZER_REPO = "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano"
DEFAULT_SAMPLE_RATE = 48000


def _clear_device_cache(torch: Any) -> None:
    gc.collect()
    with contextlib.suppress(RuntimeError, AttributeError):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()


def _wav_stats(path: Path) -> tuple[int, float]:
    with wave.open(str(path), "rb") as wf:
        sr = int(wf.getframerate() or DEFAULT_SAMPLE_RATE)
        frames = int(wf.getnframes())
    return sr, float(frames / max(sr, 1))


def _write_pcm16_wav(out_path: Path, arr: Any, sample_rate: int) -> tuple[int, float]:
    import numpy as np

    audio = np.asarray(arr, dtype=np.float32)
    if audio.ndim == 3:
        audio = audio[0]
    if audio.ndim == 2:
        if audio.shape[0] <= 8 and audio.shape[1] > audio.shape[0]:
            audio = audio.mean(axis=0)
        elif audio.shape[1] <= 8:
            audio = audio.mean(axis=1)
        else:
            audio = audio.reshape(-1)
    audio = np.clip(audio.squeeze(), -1.0, 1.0)
    if audio.size == 0:
        raise RuntimeError("MOSS-TTS-Nano produced empty audio output")
    pcm16 = (audio * 32767.0).astype(np.int16)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return sample_rate, float(len(pcm16) / max(sample_rate, 1))


def _apply_speed_to_wav(path: Path, speed: float) -> tuple[int, float]:
    import numpy as np
    import soundfile as sf  # type: ignore[import-not-found]

    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    rate = max(0.5, min(float(speed), 2.0))
    if abs(rate - 1.0) <= 0.02 or arr.size < 16:
        return int(sr), float(arr.size / max(int(sr), 1))
    new_len = max(1, int(round(arr.size / rate)))
    old_idx = np.linspace(0.0, arr.size - 1, num=arr.size, dtype=np.float64)
    new_idx = np.linspace(0.0, arr.size - 1, num=new_len, dtype=np.float64)
    stretched = np.interp(new_idx, old_idx, arr).astype(np.float32)
    return _write_pcm16_wav(path, stretched, int(sr))


class Adapter(BaseTTSAdapter):
    """Adapter for OpenMOSS-Team/MOSS-TTS-Nano (100M, CPU/MPS/CUDA)."""

    def __init__(self) -> None:
        self._model: Any = None
        self._device: str = "cpu"

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        del config
        import torch  # type: ignore[import-not-found]
        from transformers import AutoModelForCausalLM  # type: ignore[import-not-found]

        if device == "cuda" and torch.cuda.is_available():
            target_dev, dtype = "cuda", torch.bfloat16
        elif device == "mps" and hasattr(torch, "mps") and torch.backends.mps.is_available():
            target_dev, dtype = "mps", torch.float32
        else:
            target_dev, dtype = "cpu", torch.float32

        self._device = target_dev
        self._model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            trust_remote_code=True,
            torch_dtype=dtype,
        ).to(target_dev)
        self._model.eval()

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        if self._model is None:
            raise RuntimeError("MOSS-TTS-Nano model is not loaded")
        import torch  # type: ignore[import-not-found]

        out_path = Path(req.output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        mode = "voice_clone" if req.voice_sample_path else "continuation"
        raw_kwargs: dict[str, Any] = {
            "text": req.text.strip(),
            "output_audio_path": str(out_path),
            "mode": mode,
            "prompt_text": req.reference_text or None,
            "prompt_audio_path": req.voice_sample_path or None,
            "audio_tokenizer_type": "moss-audio-tokenizer-nano",
            "audio_tokenizer_pretrained_name_or_path": DEFAULT_AUDIO_TOKENIZER_REPO,
            "device": self._device,
            "do_sample": True,
            "use_kv_cache": True,
        }

        if not hasattr(self._model, "inference"):
            raise RuntimeError("Loaded MOSS-TTS-Nano checkpoint lacks model.inference()")

        sig_params = inspect.signature(self._model.inference).parameters
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
        call_kwargs = {
            k: v
            for k, v in raw_kwargs.items()
            if v is not None and (accepts_var_kw or k in sig_params)
        }

        with torch.inference_mode():
            result = self._model.inference(**call_kwargs)

        if out_path.is_file() and out_path.stat().st_size > 44:
            if req.speed and abs(float(req.speed) - 1.0) > 0.02:
                sr, dur = _apply_speed_to_wav(out_path, float(req.speed))
            else:
                sr, dur = _wav_stats(out_path)
            return SynthesisResult(audio_path=str(out_path), sample_rate=sr, duration_sec=dur)

        if isinstance(result, dict):
            saved_path = result.get("audio_path")
            sr = int(result.get("sample_rate") or DEFAULT_SAMPLE_RATE)
            if saved_path and Path(str(saved_path)).is_file():
                src = Path(str(saved_path))
                if src.resolve() != out_path.resolve():
                    out_path.write_bytes(src.read_bytes())
                sr, dur = _wav_stats(out_path)
                return SynthesisResult(audio_path=str(out_path), sample_rate=sr, duration_sec=dur)
            wav_obj = result.get("waveform") or result.get("audio")
            if wav_obj is not None:
                sr, dur = _write_pcm16_wav(out_path, wav_obj, sr)
                return SynthesisResult(audio_path=str(out_path), sample_rate=sr, duration_sec=dur)

        raise RuntimeError("MOSS-TTS-Nano did not produce a valid WAV output")

    def unload(self) -> None:
        self._model = None
        with contextlib.suppress(ImportError):
            import torch  # type: ignore[import-not-found]

            _clear_device_cache(torch)
