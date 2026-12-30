"""Universal Hugging Face Transformers driver adapter (runs inside isolated uv venv)."""

from __future__ import annotations

import contextlib
import gc
import os
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any

from voice_studio_sdk import (
    BaseMusicAdapter,
    BaseSTTAdapter,
    BaseTTSAdapter,
    MusicGenerationRequest,
    MusicGenerationResult,
    SynthesisRequest,
    SynthesisResult,
    TranscriptionRequest,
    TranscriptionResult,
)


def _write_wav(path: Path, audio: Any, sample_rate: int) -> float:
    import numpy as np

    arr = np.asarray(audio, dtype=np.float32).squeeze()
    arr = np.clip(arr, -1.0, 1.0)
    pcm16 = (arr * 32767.0).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return float(len(pcm16) / max(sample_rate, 1))


def _load_audio_16k_mono(audio_path: str) -> Any:
    import numpy as np

    ffmpeg_bin = os.environ.get("VOICE_STUDIO_FFMPEG_BIN", "").strip()
    if ffmpeg_bin and not Path(ffmpeg_bin).is_file():
        ffmpeg_bin = ""
    if not ffmpeg_bin:
        ffmpeg_bin = shutil.which("ffmpeg") or ""

    if ffmpeg_bin:
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-v",
                "error",
                "-nostdin",
                "-i",
                audio_path,
                "-ar",
                "16000",
                "-ac",
                "1",
                "-f",
                "f32le",
                "-",
            ],
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            audio = np.frombuffer(proc.stdout, dtype=np.float32).copy()
            return {"array": audio, "sampling_rate": 16000}

    if Path(audio_path).suffix.lower() == ".wav":
        with wave.open(audio_path, "rb") as wf:
            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        if sample_width == 2:
            arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            if channels > 1:
                arr = arr.reshape(-1, channels).mean(axis=1)
            return {"array": arr, "sampling_rate": sr}

    return audio_path


_NON_TTS_CAUSAL_MODEL_TYPES = {
    "qwen2",
    "qwen3",
    "llama",
    "mistral",
    "mixtral",
    "gemma",
    "gemma2",
    "gemma3",
    "phi",
    "phi3",
    "deepseek_v2",
    "deepseek_v3",
    "gpt2",
    "gpt_neox",
}


def _resolve_sampling_rate(out: Any, pipe: Any) -> int | None:
    """Resolve a positive integer sampling rate from pipeline output or loaded model metadata."""
    candidates: list[Any] = []
    if isinstance(out, dict):
        candidates.append(out.get("sampling_rate"))
    model_cfg = getattr(getattr(pipe, "model", None), "config", None)
    if model_cfg is not None:
        candidates.append(getattr(model_cfg, "sampling_rate", None))
        audio_enc = getattr(model_cfg, "audio_encoder", None)
        if audio_enc is not None:
            candidates.append(getattr(audio_enc, "sampling_rate", None))
    vocoder_cfg = getattr(getattr(pipe, "vocoder", None), "config", None)
    if vocoder_cfg is not None:
        candidates.append(getattr(vocoder_cfg, "sampling_rate", None))
    feat_ext = getattr(pipe, "feature_extractor", None)
    if feat_ext is not None:
        candidates.append(getattr(feat_ext, "sampling_rate", None))

    for val in candidates:
        if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
            return int(val)
    return None


class Adapter(BaseTTSAdapter, BaseSTTAdapter, BaseMusicAdapter):
    """Unified Transformers pipeline adapter for TTS, STT, and MusicGen BGM models."""

    def __init__(self) -> None:
        self._pipe: Any = None
        self._music_processor: Any = None
        self._music_model: Any = None
        self._music_device: str = "cpu"
        self._task: str = "tts"
        self._synth_calls: int = 0

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        import torch
        from transformers import AutoProcessor, MusicgenForConditionalGeneration, pipeline

        task_type = config.get("task_type", "tts")
        self._task = task_type
        trust_remote = bool(config.get("trust_remote_code", False))
        dtype = torch.float16 if device in {"cuda", "mps"} else torch.float32
        if task_type == "music":
            target_dev = (
                "cuda"
                if device == "cuda" and torch.cuda.is_available()
                else ("mps" if device in {"mps", "mlx"} and hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
            )
            if target_dev == "cuda":
                is_bf16 = getattr(torch.cuda, "is_bf16_supported", None)
                music_dtype = torch.bfloat16 if (callable(is_bf16) and is_bf16()) else torch.float16
            elif target_dev == "mps":
                music_dtype = torch.float16
            else:
                music_dtype = torch.float32

            self._music_processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=trust_remote)
            try:
                self._music_model = MusicgenForConditionalGeneration.from_pretrained(
                    model_dir,
                    torch_dtype=music_dtype,
                    low_cpu_mem_usage=True,
                    trust_remote_code=trust_remote,
                ).to(target_dev)
                self._music_device = target_dev
            except Exception as exc:
                msg = str(exc).lower()
                if target_dev in {"cuda", "mps"} and (
                    "out of memory" in msg or "mps backend out of memory" in msg or "cuda out of memory" in msg or "hip out of memory" in msg
                ):
                    gc.collect()
                    with contextlib.suppress(RuntimeError):
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        elif hasattr(torch, "mps") and torch.backends.mps.is_available():
                            torch.mps.empty_cache()
                    self._music_model = MusicgenForConditionalGeneration.from_pretrained(
                        model_dir,
                        torch_dtype=torch.float32,
                        low_cpu_mem_usage=True,
                        trust_remote_code=trust_remote,
                    ).to("cpu")
                    self._music_device = "cpu"
                else:
                    raise
            self._pipe = None
            return

        hf_task = "automatic-speech-recognition" if task_type == "stt" else "text-to-speech"
        self._pipe = pipeline(
            hf_task,
            model=model_dir,
            device=device if device != "cpu" else -1,
            torch_dtype=dtype,
            model_kwargs={"low_cpu_mem_usage": True},
            trust_remote_code=trust_remote,
        )
        if task_type == "tts":
            model_cfg = getattr(getattr(self._pipe, "model", None), "config", None)
            model_type = str(getattr(model_cfg, "model_type", "") or "").strip().lower()
            if model_type in _NON_TTS_CAUSAL_MODEL_TYPES and _resolve_sampling_rate({}, self._pipe) is None:
                self._pipe = None
                if (Path(model_dir) / "voices.json").is_file():
                    raise RuntimeError(
                        "This looks like a VieNeu-TTS checkpoint that requires the 'vieneu-tts' driver "
                        "(not the generic 'transformers' TTS pipeline). Please rescan/update the model "
                        "or use 'pnnbao-ump/VieNeu-TTS-v3-Turbo' / 'pnnbao-ump/VieNeu-TTS-0.3B-q4-gguf' on CPU."
                    )
                raise RuntimeError(
                    f"Generic 'transformers' TTS pipeline does not support plain causal-LM architecture '{model_type}'."
                )

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        if self._pipe is None:
            raise RuntimeError("Transformers TTS pipeline is not loaded")
        import torch

        with torch.inference_mode():
            out = self._pipe(req.text)
        audio = out.get("audio") if isinstance(out, dict) else None
        if audio is None:
            raise RuntimeError(
                "Transformers TTS pipeline did not return audio; this model architecture is not compatible with the generic transformers TTS driver."
            )
        sample_rate = _resolve_sampling_rate(out, self._pipe)
        if sample_rate is None:
            raise RuntimeError(
                "Transformers TTS pipeline did not return a valid sampling_rate; this model architecture is not compatible with the generic transformers TTS driver."
            )
        duration = _write_wav(Path(req.output_path), audio, sample_rate)
        self._synth_calls += 1
        if self._synth_calls % 50 == 0:
            gc.collect()
            with contextlib.suppress(RuntimeError):
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                elif hasattr(torch, "mps") and torch.backends.mps.is_available():
                    torch.mps.empty_cache()
        return SynthesisResult(
            audio_path=req.output_path,
            sample_rate=sample_rate,
            duration_sec=duration,
        )

    def transcribe(self, req: TranscriptionRequest) -> TranscriptionResult:
        if self._pipe is None:
            raise RuntimeError("Transformers STT pipeline is not loaded")
        import torch

        audio_input = _load_audio_16k_mono(req.audio_path)
        kwargs: dict[str, Any] = {"return_timestamps": True, "chunk_length_s": 30}
        if req.language:
            kwargs["generate_kwargs"] = {"language": req.language, "task": req.task}
        with torch.inference_mode():
            try:
                out = self._pipe(audio_input, **kwargs)
            except TypeError:
                kwargs.pop("chunk_length_s", None)
                out = self._pipe(audio_input, **kwargs)
        chunks = out.get("chunks") or []
        segments = [
            {
                "start": float((c.get("timestamp") or [0.0, 0.0])[0] or 0.0),
                "end": float((c.get("timestamp") or [0.0, 0.0])[1] or 0.0),
                "text": str(c.get("text", "")).strip(),
            }
            for c in chunks
        ]
        return TranscriptionResult(
            text=str(out.get("text", "")).strip(),
            language=req.language,
            segments=segments,
        )

    def generate_music(self, req: MusicGenerationRequest) -> MusicGenerationResult:
        if self._music_model is None or self._music_processor is None:
            raise RuntimeError("Transformers MusicGen model is not loaded")
        import torch

        prompt_text = req.style_tags.strip() or req.prompt.strip() or "warm ambient lo-fi instrumental"
        inputs = self._music_processor(text=[prompt_text], padding=True, return_tensors="pt")
        inputs = {k: v.to(self._music_device) for k, v in inputs.items()}
        max_new_tokens = max(256, min(int(float(req.duration_sec) * 50), 1500))
        try:
            with torch.inference_mode():
                audio_values = self._music_model.generate(**inputs, max_new_tokens=max_new_tokens)

            audio = audio_values[0, 0].detach().cpu().numpy()
            sr = int(getattr(self._music_model.config.audio_encoder, "sampling_rate", 32000))
            duration = _write_wav(Path(req.output_path), audio, sr)
            return MusicGenerationResult(
                audio_path=req.output_path,
                sample_rate=sr,
                duration_sec=duration,
                seed=req.seed,
                lyrics="",
                style_tags=prompt_text,
            )
        finally:
            gc.collect()
            with contextlib.suppress(RuntimeError):
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                elif hasattr(torch, "mps") and torch.backends.mps.is_available():
                    torch.mps.empty_cache()

    def unload(self) -> None:
        self._pipe = None
        self._music_processor = None
        self._music_model = None
        self._synth_calls = 0
        gc.collect()
        import contextlib

        with contextlib.suppress(ImportError, RuntimeError):
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif hasattr(torch, "mps") and torch.backends.mps.is_available():
                torch.mps.empty_cache()
