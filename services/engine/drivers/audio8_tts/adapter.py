"""Edge0 Audio8-TTS-Realistic-Air adapter (isolated uv venv, requires trust_remote_code)."""

from __future__ import annotations

import contextlib
import gc
import inspect
import wave
from pathlib import Path
from typing import Any

from voice_studio_sdk import BaseTTSAdapter, SynthesisRequest, SynthesisResult

DEFAULT_SAMPLE_RATE = 44100


def _flush_device_cache(torch: Any) -> None:
    gc.collect()
    with contextlib.suppress(RuntimeError, AttributeError):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()


def _is_oom_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "out of memory" in msg
        or "mps backend out of memory" in msg
        or "cuda out of memory" in msg
        or "hip out of memory" in msg
    )


def _filter_kwargs(fn: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    try:
        params = inspect.signature(fn).parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return {k: v for k, v in kwargs.items() if v is not None}
        return {k: v for k, v in kwargs.items() if v is not None and k in params}
    except (ValueError, TypeError):
        return {k: v for k, v in kwargs.items() if v is not None}


def _extract_waveform(output: Any) -> Any:
    """Extract 1D float32 numpy waveform from Transformers custom generate output."""
    if hasattr(output, "audio_waveform") and output.audio_waveform is not None:
        wf = output.audio_waveform
        return wf[0] if getattr(wf, "ndim", 0) >= 2 else wf
    if isinstance(output, dict):
        for key in ("audio_waveform", "waveform", "audio", "wav"):
            if key in output and output[key] is not None:
                wf = output[key]
                return wf[0] if getattr(wf, "ndim", 0) >= 2 else wf
    if isinstance(output, (tuple, list)) and output:
        wf = output[0]
        return wf[0] if getattr(wf, "ndim", 0) >= 2 else wf
    return output


class Adapter(BaseTTSAdapter):
    """Adapter for Edge0/Audio8-TTS-Realistic-Air (23 languages incl. Vietnamese, 44.1kHz)."""

    def __init__(self) -> None:
        self._processor: Any = None
        self._model: Any = None
        self._device: str = "cpu"
        self._sample_rate: int = DEFAULT_SAMPLE_RATE

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        trust_remote = bool(config.get("trust_remote_code", False))
        if not trust_remote:
            raise RuntimeError(
                "Audio8-TTS requires custom Transformers code (trust_remote_code). "
                "Please approve remote code execution for this model before loading."
            )

        import torch  # type: ignore[import-not-found]
        from transformers import AutoModel, AutoProcessor  # type: ignore[import-not-found]

        if device == "cuda" and torch.cuda.is_available():
            target_dev = "cuda"
            dtype = torch.bfloat16 if getattr(torch.cuda, "is_bf16_supported", lambda: False)() else torch.float16
        elif device in {"mps", "mlx"} and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            target_dev = "mps"
            dtype = torch.float16
        else:
            target_dev = "cpu"
            dtype = torch.float32

        self._processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
        try:
            self._model = AutoModel.from_pretrained(
                model_dir,
                trust_remote_code=True,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
            ).to(target_dev).eval()
            self._device = target_dev
        except Exception as exc:
            if target_dev in {"cuda", "mps"} and _is_oom_error(exc):
                _flush_device_cache(torch)
                self._model = AutoModel.from_pretrained(
                    model_dir,
                    trust_remote_code=True,
                    torch_dtype=torch.float32,
                    low_cpu_mem_usage=True,
                ).to("cpu").eval()
                self._device = "cpu"
            else:
                raise

        cfg = getattr(self._model, "config", None)
        sr = getattr(cfg, "sample_rate", None) or getattr(cfg, "audio_sample_rate", None)
        if sr:
            self._sample_rate = int(sr)

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        if self._model is None or self._processor is None:
            raise RuntimeError("Audio8-TTS model is not loaded")

        import numpy as np
        import torch  # type: ignore[import-not-found]

        proc_kwargs: dict[str, Any] = {
            "text": [req.text],
            "return_tensors": "pt",
        }
        if req.voice_sample_path:
            proc_kwargs["reference_audio"] = [req.voice_sample_path]
            proc_kwargs["reference_text"] = [req.reference_text or ""]

        inputs = self._processor(**_filter_kwargs(self._processor, proc_kwargs))
        if hasattr(inputs, "items"):
            inputs = {
                name: value.to(self._device) if hasattr(value, "to") else value
                for name, value in inputs.items()
            }

        extra = req.extra_params or {}
        max_new_tokens = int(extra.get("max_new_tokens") or 1024)
        gen_kwargs = _filter_kwargs(
            self._model.generate,
            {
                **inputs,
                "max_new_tokens": max(128, min(max_new_tokens, 2048)),
                "temperature": float(extra.get("temperature") or 0.8),
                "top_p": float(extra.get("top_p") or 0.95),
                "top_k": int(extra.get("top_k") or 50),
                "do_sample": True,
                "return_dict_in_generate": True,
            },
        )
        try:
            with torch.inference_mode():
                output = self._model.generate(**gen_kwargs)
            wf = _extract_waveform(output)
            if hasattr(wf, "detach"):
                wf = wf.detach().float().cpu().numpy()
            arr = np.asarray(wf, dtype=np.float32).squeeze()
            if arr.size == 0:
                raise RuntimeError("Audio8-TTS produced empty audio output")

            if req.speed and abs(float(req.speed) - 1.0) > 0.02:
                with contextlib.suppress(ImportError):
                    import librosa  # type: ignore[import-not-found]

                    rate = max(0.5, min(float(req.speed), 2.0))
                    arr = librosa.effects.time_stretch(arr, rate=rate)

            arr = np.clip(arr, -1.0, 1.0)
            pcm16 = (arr * 32767.0).astype(np.int16)

            out = Path(req.output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(out), "wb") as wf_out:
                wf_out.setnchannels(1)
                wf_out.setsampwidth(2)
                wf_out.setframerate(self._sample_rate)
                wf_out.writeframes(pcm16.tobytes())

            return SynthesisResult(
                audio_path=req.output_path,
                sample_rate=self._sample_rate,
                duration_sec=float(len(pcm16) / max(self._sample_rate, 1)),
            )
        finally:
            _flush_device_cache(torch)

    def unload(self) -> None:
        self._processor = None
        self._model = None
        with contextlib.suppress(ImportError):
            import torch  # type: ignore[import-not-found]

            _flush_device_cache(torch)
        gc.collect()
