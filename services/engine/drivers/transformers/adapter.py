"""Universal Hugging Face Transformers driver adapter (runs inside isolated uv venv)."""

from __future__ import annotations

import contextlib
import gc
import inspect
import json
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

_COHERE_ASR_MODEL_TYPES = {"cohere_asr_v2", "cohere_asr"}
_COHERE_SUPPORTED_LANGUAGES = {
    "ar",
    "de",
    "el",
    "en",
    "es",
    "fr",
    "it",
    "ja",
    "ko",
    "nl",
    "pl",
    "pt",
    "vi",
    "zh",
}
_SENTENCE_END_CHARS = (".", "?", "!", "。", "？", "！")
_NO_LEADING_SPACE_PUNCT = set(".,!?;:)]}%。，、！？；：）］｝」』")


def _detect_local_model_type(model_dir: str) -> str:
    cfg_path = Path(model_dir) / "config.json"
    if not cfg_path.is_file():
        return ""
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    if not isinstance(data, dict):
        return ""
    return str(data.get("model_type") or "").strip().lower()


def _normalize_cohere_language(language: str | None) -> str | None:
    if not language:
        return None
    cleaned = language.strip().lower()
    if not cleaned or cleaned == "auto":
        return None
    short = cleaned.split("-", 1)[0].split("_", 1)[0]
    return short if short in _COHERE_SUPPORTED_LANGUAGES else None


def _resolve_transcript_mode(extra_params: dict[str, Any] | None) -> str:
    raw = str((extra_params or {}).get("transcript_mode") or "").strip().lower()
    return "clean" if raw == "clean" else "verbatim"


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x3040 <= code <= 0x30FF
        or 0x3400 <= code <= 0x4DBF
        or 0x4E00 <= code <= 0x9FFF
        or 0xF900 <= code <= 0xFAFF
    )


def _join_word_tokens(tokens: list[str]) -> str:
    parts: list[str] = []
    for raw in tokens:
        tok = raw.strip()
        if not tok:
            continue
        if not parts:
            parts.append(tok)
            continue
        prev = parts[-1]
        if tok[0] in _NO_LEADING_SPACE_PUNCT or _is_cjk_char(prev[-1]) and _is_cjk_char(tok[0]):
            parts.append(tok)
        else:
            parts.append(" " + tok)
    return "".join(parts).strip()


def _resample_linear_16k(arr: Any, orig_sr: int) -> Any:
    import numpy as np

    audio = np.asarray(arr, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=-1)
    if orig_sr == 16000 or orig_sr <= 0 or audio.size == 0:
        return np.ascontiguousarray(audio, dtype=np.float32)
    target_len = max(1, round(audio.size * 16000.0 / float(orig_sr)))
    old_idx = np.linspace(0.0, float(audio.size - 1), num=audio.size, dtype=np.float64)
    new_idx = np.linspace(0.0, float(audio.size - 1), num=target_len, dtype=np.float64)
    return np.ascontiguousarray(np.interp(new_idx, old_idx, audio).astype(np.float32))


def _load_audio_16k_array(audio_path: str) -> Any:
    loaded = _load_audio_16k_mono(audio_path)
    if isinstance(loaded, dict) and "array" in loaded:
        return _resample_linear_16k(loaded["array"], int(loaded.get("sampling_rate") or 16000))
    import soundfile as sf  # type: ignore[import-not-found]

    data, sr = sf.read(str(loaded), dtype="float32", always_2d=False)
    return _resample_linear_16k(data, int(sr))


def _extract_word_entry(item: Any) -> tuple[str, float, float] | None:
    if isinstance(item, dict):
        text = str(item.get("text") if item.get("text") is not None else item.get("word") or "").strip()
        ts = item.get("timestamp")
        if isinstance(ts, (list, tuple)) and len(ts) >= 2:
            raw_start, raw_end = ts[0], ts[1]
        else:
            raw_start = item.get("start", 0.0)
            raw_end = item.get("end", raw_start)
    else:
        text = str(getattr(item, "text", None) or getattr(item, "word", None) or "").strip()
        ts = getattr(item, "timestamp", None)
        if isinstance(ts, (list, tuple)) and len(ts) >= 2:
            raw_start, raw_end = ts[0], ts[1]
        else:
            raw_start = getattr(item, "start", 0.0)
            raw_end = getattr(item, "end", raw_start)
    if not text:
        return None
    start = float(raw_start if raw_start is not None else 0.0)
    end = float(raw_end if raw_end is not None else start)
    end = max(end, start)
    return text, start, end


def _group_word_timestamps_into_segments(raw_items: Any) -> list[dict[str, Any]]:
    """Group word-level timestamps into subtitle-friendly cues."""
    if not raw_items:
        return []
    items = list(raw_items)
    if items and isinstance(items[0], list):
        flattened: list[Any] = []
        for sub in items:
            if isinstance(sub, (list, tuple)):
                flattened.extend(sub)
        items = flattened

    words: list[tuple[str, float, float]] = []
    for item in items:
        entry = _extract_word_entry(item)
        if entry is not None:
            words.append(entry)
    if not words:
        return []

    segments: list[dict[str, Any]] = []
    buf_tokens: list[str] = []
    seg_start = 0.0
    seg_end = 0.0

    def _flush() -> None:
        if not buf_tokens:
            return
        text = _join_word_tokens(buf_tokens)
        if text:
            segments.append(
                {
                    "start": seg_start,
                    "end": max(seg_end, seg_start),
                    "text": text,
                }
            )
        buf_tokens.clear()

    for tok, start, end in words:
        if buf_tokens and (start - seg_end) >= 0.7:
            _flush()
        if not buf_tokens:
            seg_start = start
        buf_tokens.append(tok)
        seg_end = max(seg_end, end)
        duration = seg_end - seg_start
        if (
            tok.endswith(_SENTENCE_END_CHARS)
            or len(buf_tokens) >= 14
            or duration >= 7.0
        ):
            _flush()
    _flush()
    return segments


def _move_inputs_to_device(inputs: Any, device: str, dtype: Any) -> Any:
    if hasattr(inputs, "to"):
        try:
            return inputs.to(device, dtype=dtype)
        except TypeError:
            pass
    if isinstance(inputs, dict):
        moved: dict[str, Any] = {}
        for k, v in inputs.items():
            if hasattr(v, "to"):
                if hasattr(v, "is_floating_point") and v.is_floating_point():
                    moved[k] = v.to(device=device, dtype=dtype)
                else:
                    moved[k] = v.to(device=device)
            else:
                moved[k] = v
        return moved
    return inputs


def _clear_accelerator_cache(torch_mod: Any) -> None:
    gc.collect()
    with contextlib.suppress(RuntimeError):
        if torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()
        elif hasattr(torch_mod, "mps") and torch_mod.backends.mps.is_available():
            torch_mod.mps.empty_cache()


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
        self._cohere_processor: Any = None
        self._cohere_model: Any = None
        self._cohere_device: str = "cpu"
        self._cohere_dtype: Any = None
        self._task: str = "tts"
        self._synth_calls: int = 0

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        import torch
        from transformers import AutoProcessor, MusicgenForConditionalGeneration, pipeline

        self._cohere_processor = None
        self._cohere_model = None
        self._cohere_device = "cpu"
        self._cohere_dtype = None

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
                    _clear_accelerator_cache(torch)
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

        if task_type == "stt" and _detect_local_model_type(model_dir) in _COHERE_ASR_MODEL_TYPES:
            from transformers import AutoModelForSpeechSeq2Seq

            target_dev = (
                "cuda"
                if device == "cuda" and torch.cuda.is_available()
                else (
                    "mps"
                    if device in {"mps", "mlx"}
                    and hasattr(torch.backends, "mps")
                    and torch.backends.mps.is_available()
                    else "cpu"
                )
            )
            if target_dev == "cuda":
                is_bf16 = getattr(torch.cuda, "is_bf16_supported", None)
                cohere_dtype = torch.bfloat16 if (callable(is_bf16) and is_bf16()) else torch.float16
            elif target_dev == "mps":
                cohere_dtype = torch.float16
            else:
                cohere_dtype = torch.float32

            self._cohere_processor = AutoProcessor.from_pretrained(
                model_dir,
                trust_remote_code=trust_remote,
            )

            def _load_cohere(dev: str, dt: Any) -> Any:
                try:
                    return AutoModelForSpeechSeq2Seq.from_pretrained(
                        model_dir,
                        dtype=dt,
                        low_cpu_mem_usage=True,
                        trust_remote_code=trust_remote,
                    ).to(dev)
                except TypeError:
                    return AutoModelForSpeechSeq2Seq.from_pretrained(
                        model_dir,
                        torch_dtype=dt,
                        low_cpu_mem_usage=True,
                        trust_remote_code=trust_remote,
                    ).to(dev)

            try:
                self._cohere_model = _load_cohere(target_dev, cohere_dtype)
                self._cohere_device = target_dev
                self._cohere_dtype = cohere_dtype
            except Exception as exc:
                msg = str(exc).lower()
                if target_dev in {"cuda", "mps"} and (
                    "out of memory" in msg
                    or "mps backend out of memory" in msg
                    or "cuda out of memory" in msg
                    or "hip out of memory" in msg
                ):
                    _clear_accelerator_cache(torch)
                    self._cohere_model = _load_cohere("cpu", torch.float32)
                    self._cohere_device = "cpu"
                    self._cohere_dtype = torch.float32
                else:
                    raise
            if hasattr(self._cohere_model, "eval"):
                self._cohere_model.eval()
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
        if self._cohere_model is not None and self._cohere_processor is not None:
            return self._transcribe_cohere(req)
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

    def _transcribe_cohere(self, req: TranscriptionRequest) -> TranscriptionResult:
        if req.task == "translate":
            raise ValueError(
                "Cohere Transcribe 2.0 only supports speech transcription (not translation). "
                "Use a Whisper model for speech-to-English translation."
            )
        import torch

        cohere_lang = _normalize_cohere_language(req.language)
        transcript_mode = _resolve_transcript_mode(req.extra_params)
        audio_16k = _load_audio_16k_array(req.audio_path)
        req_kwargs: dict[str, Any] = {"transcript_mode": transcript_mode}
        if cohere_lang is not None:
            req_kwargs["language"] = cohere_lang

        try:
            inputs = self._cohere_processor.apply_transcription_request(audio_16k, **req_kwargs)
        except TypeError as exc:
            if "transcript_mode" not in str(exc):
                raise
            req_kwargs.pop("transcript_mode", None)
            inputs = self._cohere_processor.apply_transcription_request(audio_16k, **req_kwargs)

        inputs = _move_inputs_to_device(inputs, self._cohere_device, self._cohere_dtype)
        try:
            with torch.inference_mode():
                try:
                    outputs = self._cohere_model.generate(**inputs, return_alignment_logits=True)
                except TypeError:
                    outputs = self._cohere_model.generate(**inputs)

            sequences = getattr(outputs, "sequences", outputs)
            try:
                decoded = self._cohere_processor.decode(sequences, skip_special_tokens=True)
            except TypeError:
                decoded = self._cohere_processor.batch_decode(sequences, skip_special_tokens=True)

            if isinstance(decoded, (list, tuple)):
                transcripts_list = [str(item).strip() for item in decoded if str(item).strip()]
                full_text = " ".join(transcripts_list).strip()
            else:
                single = str(decoded).strip()
                transcripts_list = [single] if single else []
                full_text = single

            segments: list[dict[str, Any]] = []
            alignment_logits = getattr(outputs, "alignment_logits", None)
            align_fn = getattr(self._cohere_processor, "align_word_timestamps", None)
            if alignment_logits is not None and callable(align_fn) and transcripts_list:
                try:
                    align_kwargs: dict[str, Any] = {}
                    try:
                        align_params = inspect.signature(align_fn).parameters
                    except (ValueError, TypeError):
                        align_params = {}
                    has_var_kw = any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in align_params.values()
                    )
                    if cohere_lang is not None and ("language" in align_params or has_var_kw):
                        align_kwargs["language"] = cohere_lang
                    chunk_idx = inputs.get("audio_chunk_index") if isinstance(inputs, dict) else None
                    if chunk_idx is not None and ("audio_chunk_index" in align_params or has_var_kw):
                        align_kwargs["audio_chunk_index"] = chunk_idx
                    attn_mask = inputs["attention_mask"]
                    raw_aligned = align_fn(
                        transcripts_list,
                        alignment_logits,
                        attn_mask,
                        **align_kwargs,
                    )
                    segments = _group_word_timestamps_into_segments(raw_aligned)
                except Exception:  # noqa: BLE001
                    segments = []

            return TranscriptionResult(
                text=full_text,
                language=cohere_lang or req.language,
                segments=segments,
            )
        finally:
            _clear_accelerator_cache(torch)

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
        self._cohere_processor = None
        self._cohere_model = None
        self._cohere_device = "cpu"
        self._cohere_dtype = None
        self._synth_calls = 0
        gc.collect()
        import contextlib

        with contextlib.suppress(ImportError, RuntimeError):
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif hasattr(torch, "mps") and torch.backends.mps.is_available():
                torch.mps.empty_cache()
