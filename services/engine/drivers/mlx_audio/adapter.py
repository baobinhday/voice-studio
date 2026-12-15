"""Apple Silicon MLX Audio driver adapter (runs inside isolated uv venv)."""

from __future__ import annotations

import contextlib
import gc
import inspect
import json
import wave
from pathlib import Path
from typing import Any

from voice_studio_sdk import (
    BaseSTTAdapter,
    BaseTTSAdapter,
    SynthesisRequest,
    SynthesisResult,
    TranscriptionRequest,
    TranscriptionResult,
)


def _ensure_transformers_config_registered(model_dir: str) -> None:
    """Register unknown local config.json model_type so AutoTokenizer/AutoConfig won't fail."""
    cfg_path = Path(model_dir) / "config.json"
    if not cfg_path.is_file():
        return
    try:
        cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    model_type = cfg_data.get("model_type")
    if not isinstance(model_type, str) or not model_type:
        return
    with contextlib.suppress(Exception):
        from transformers import CONFIG_MAPPING, PretrainedConfig  # type: ignore[import-not-found]

        if model_type not in CONFIG_MAPPING:
            dynamic_cfg = type(
                f"{model_type.title().replace('_', '').replace('-', '')}Config",
                (PretrainedConfig,),
                {"model_type": model_type},
            )
            CONFIG_MAPPING.register(model_type, dynamic_cfg)


def _dequantize_group_weight_scales(raw_weights: dict[str, Any], mx: Any) -> dict[str, Any]:
    """Dequantize 3D per-group symmetric INT8 tensors (*.weight + *.weight.scales) into 2D bfloat16."""
    result: dict[str, Any] = {}
    consumed_scales: set[str] = set()
    for key, tensor in raw_weights.items():
        scale_key = f"{key}.scales"
        if scale_key in raw_weights and getattr(tensor, "ndim", 0) >= 2:
            scales = raw_weights[scale_key]
            if scales.shape == tensor.shape[:-1]:
                dequant = tensor.astype(mx.bfloat16) * scales.astype(mx.bfloat16)[..., None]
                result[key] = dequant.reshape(*tensor.shape[:-2], tensor.shape[-2] * tensor.shape[-1])
                consumed_scales.add(scale_key)
                continue
        if key not in consumed_scales and not key.endswith(".scales"):
            result[key] = tensor
    return result


def _load_tts_model_with_weight_scales(model_dir: str) -> Any:
    """Load an MLX TTS model whose safetensors carry group-INT8 .weight.scales tensors."""
    import mlx.core as mx  # type: ignore[import-not-found]
    from mlx_audio.tts.utils import MODEL_REMAPPING  # type: ignore[import-not-found]
    from mlx_audio.utils import (  # type: ignore[import-not-found]
        get_model_class,
        get_model_name_parts,
        get_model_path,
        load_config,
        load_weights,
        model_type_from_config,
    )

    raw_path = Path(model_dir)
    model_path = raw_path if raw_path.exists() else get_model_path(model_dir)
    model_name = get_model_name_parts(model_path)
    config = load_config(model_path)
    model_type = model_type_from_config(config) or config.get("architecture")
    if model_type is None and model_name:
        model_type = model_name[0].lower()

    model_class, _ = get_model_class(
        model_type=model_type,
        model_name=model_name,
        category="tts",
        model_remapping=MODEL_REMAPPING,
    )
    config["model_path"] = str(model_path)
    model_config = (
        model_class.ModelConfig.from_dict(config)
        if hasattr(model_class, "ModelConfig")
        else config
    )
    model = model_class.Model(model_config)

    runtime_weight_loader = getattr(model_class, "load_runtime_weights", load_weights)
    raw_weights = runtime_weight_loader(model_path)
    weights = _dequantize_group_weight_scales(raw_weights, mx)
    if hasattr(model, "sanitize"):
        weights = model.sanitize(weights)

    model.load_weights(list(weights.items()), strict=True)
    mx.eval(model.parameters())
    model.eval()
    if hasattr(model_class.Model, "post_load_hook"):
        model = model_class.Model.post_load_hook(model, model_path)
    return model


def _resolve_whisper_processor_repo(model: Any, model_dir: str) -> str:
    """Resolve matching OpenAI Whisper HF repo ID for tokenizer/preprocessor fallback."""
    dims = getattr(model, "dims", None)
    n_vocab = getattr(dims, "n_vocab", None)
    n_mels = getattr(dims, "n_mels", None)

    if n_vocab is None or n_mels is None:
        cfg_path = Path(model_dir) / "config.json"
        if cfg_path.is_file():
            with contextlib.suppress(OSError, ValueError):
                cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
                if n_vocab is None:
                    n_vocab = cfg_data.get("n_vocab")
                if n_mels is None:
                    n_mels = cfg_data.get("n_mels")

    if n_vocab == 51866 or n_mels == 128:
        return "openai/whisper-large-v3-turbo"
    if n_vocab == 51864:
        return "openai/whisper-base.en"
    return "openai/whisper-base"


def _ensure_whisper_processor(model: Any, model_dir: str) -> None:
    """Attach fallback WhisperProcessor when MLX Whisper checkpoint omits HF tokenizer files."""
    if not hasattr(model, "_processor") or getattr(model, "_processor", None) is not None:
        return

    from transformers import WhisperProcessor  # type: ignore[import-not-found]

    fallback_repo = _resolve_whisper_processor_repo(model, model_dir)
    try:
        processor = WhisperProcessor.from_pretrained(fallback_repo, local_files_only=True)
    except (OSError, ValueError):
        processor = WhisperProcessor.from_pretrained(fallback_repo)
    model._processor = processor


def _normalize_stt_segments(raw_segments: Any) -> list[dict[str, Any]]:
    """Normalize dict or attribute-based STT segments into standard dicts."""
    if not raw_segments:
        return []
    normalized: list[dict[str, Any]] = []
    for item in raw_segments:
        if isinstance(item, dict):
            seg_text = str(item.get("text", "")).strip()
            start = item.get("start", 0.0)
            end = item.get("end", 0.0)
        else:
            seg_text = str(getattr(item, "text", "")).strip()
            start = getattr(item, "start", 0.0)
            end = getattr(item, "end", 0.0)
        if not seg_text:
            continue
        normalized.append(
            {
                "start": float(start if start is not None else 0.0),
                "end": float(end if end is not None else 0.0),
                "text": seg_text,
            }
        )
    return normalized


class Adapter(BaseTTSAdapter, BaseSTTAdapter):
    """Adapter powered by mlx-audio for macOS Apple Silicon."""

    def __init__(self) -> None:
        self._model: Any = None
        self._model_dir: str = ""
        self._task: str = "tts"

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        self._model_dir = model_dir
        self._task = config.get("task_type", "tts")
        _ensure_transformers_config_registered(model_dir)
        if self._task == "tts":
            from mlx_audio.tts.utils import load_model

            try:
                self._model = load_model(model_dir)
            except ValueError as exc:
                if ".weight.scales" not in str(exc):
                    raise
                self._model = _load_tts_model_with_weight_scales(model_dir)
        else:
            from mlx_audio.stt.utils import load_model

            self._model = load_model(model_dir)
            _ensure_whisper_processor(self._model, model_dir)

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        if self._model is None:
            raise RuntimeError("MLX TTS model is not loaded")
        import numpy as np

        chunks: list[Any] = []
        sample_rate = 24000
        design_prompt = (req.extra_params or {}).get("voice_design_prompt")
        lang = req.language if req.language and req.language.lower() != "auto" else None
        gen_kwargs: dict[str, Any] = {
            "text": req.text,
            "ref_audio": req.voice_sample_path,
            "ref_text": req.reference_text,
            "language": lang,
            "speed": req.speed,
            "instruct": design_prompt,
        }
        try:
            sig = inspect.signature(self._model.generate)
            params = sig.parameters
            if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                gen_kwargs = {
                    k: v for k, v in gen_kwargs.items() if v is not None and k in params
                }
            else:
                gen_kwargs = {k: v for k, v in gen_kwargs.items() if v is not None}
        except (ValueError, TypeError):
            gen_kwargs = {k: v for k, v in gen_kwargs.items() if v is not None}

        for result in self._model.generate(**gen_kwargs):
            chunks.append(np.asarray(result.audio, dtype=np.float32))
            sample_rate = int(getattr(result, "sample_rate", sample_rate))

        if not chunks:
            raise RuntimeError("MLX model generated empty audio")
        merged = np.concatenate(chunks)
        merged = np.clip(merged, -1.0, 1.0)
        pcm16 = (merged * 32767.0).astype(np.int16)

        out_path = Path(req.output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm16.tobytes())

        return SynthesisResult(
            audio_path=req.output_path,
            sample_rate=sample_rate,
            duration_sec=float(len(pcm16) / max(sample_rate, 1)),
        )

    def transcribe(self, req: TranscriptionRequest) -> TranscriptionResult:
        if self._model is None:
            raise RuntimeError("MLX STT model is not loaded")

        lang = req.language.strip() if req.language else None
        if lang and lang.lower() == "auto":
            lang = None

        try:
            params = inspect.signature(self._model.generate).parameters
        except (ValueError, TypeError):
            params = {}

        gen_kwargs: dict[str, Any] = {}
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if lang is not None and ("language" in params or has_var_kw or not params):
            gen_kwargs["language"] = lang

        if req.task and "task" in params:
            task_param = params["task"]
            if task_param.default == "transcribe" or req.task == "translate":
                gen_kwargs["task"] = req.task

        res = self._model.generate(req.audio_path, **gen_kwargs)
        text = str(getattr(res, "text", res)).strip()
        raw_segments = getattr(res, "segments", None) or getattr(res, "sentences", None) or []
        segments = _normalize_stt_segments(raw_segments)
        detected_language = getattr(res, "language", None) or lang
        return TranscriptionResult(text=text, language=detected_language, segments=segments)

    def unload(self) -> None:
        self._model = None
        gc.collect()
