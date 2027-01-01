"""Apple Silicon MLX Audio driver adapter (runs inside isolated uv venv)."""

from __future__ import annotations

import contextlib
import gc
import inspect
import json
import re
import wave
from collections.abc import Mapping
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


def _normalize_audio_chunk_to_mono(arr: Any) -> Any:
    """Normalize 1D/2D/3D (mono, stereo, or batched) audio arrays to 1D float32."""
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
    return audio.reshape(-1)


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
    return _MOSS_LANG_MAP.get(short, cleaned)


_JSON_STT_ARRAY_RE = re.compile(r"\[.*\]", re.DOTALL)


def _parse_json_stt_segments(raw_text: str) -> tuple[str, list[dict[str, Any]]]:
    """Parse VibeVoice-ASR style JSON turn arrays into readable text and segments."""
    cleaned = raw_text.strip()
    match = _JSON_STT_ARRAY_RE.search(cleaned)
    if not match:
        return cleaned, []
    try:
        parsed = json.loads(match.group(0))
    except ValueError:
        return cleaned, []
    if not isinstance(parsed, list):
        return cleaned, []
    segments = _normalize_stt_segments(parsed)
    if not segments:
        return cleaned, []
    return "\n".join(seg["text"] for seg in segments), segments


_COHERE_ASR_MODEL_TYPES = {"cohere_asr_v2", "cohere_asr"}
_SENTENCE_END_CHARS = (".", "?", "!", "。", "？", "！")
_NO_LEADING_SPACE_PUNCT = set(".,!?;:)]}%。，、！？；：）］｝」』")


def _is_cohere_asr_model(model: Any, model_dir: str, gen_params: Mapping[str, Any]) -> bool:
    model_cfg = getattr(model, "config", None)
    model_type = str(
        getattr(model, "model_type", "") or getattr(model_cfg, "model_type", "") or ""
    ).strip().lower()
    if model_type in _COHERE_ASR_MODEL_TYPES:
        return True
    dir_low = model_dir.lower()
    if "cohere-transcribe" in dir_low or "cohere_asr" in dir_low:
        return True
    return "transcript_mode" in gen_params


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


def _group_word_timestamps_into_segments(raw_words: Any) -> list[dict[str, Any]]:
    """Group word-level timestamps into subtitle-friendly cues."""
    if not raw_words:
        return []
    words: list[tuple[str, float, float]] = []
    for item in raw_words:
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
        if (
            tok.endswith(_SENTENCE_END_CHARS)
            or len(buf_tokens) >= 14
            or (seg_end - seg_start) >= 7.0
        ):
            _flush()
    _flush()
    return segments


def _normalize_stt_segments(
    raw_segments: Any,
    *,
    expand_long_word_segments: bool = False,
) -> list[dict[str, Any]]:
    """Normalize dict or attribute-based STT segments into standard dicts."""
    if not raw_segments:
        return []
    normalized: list[dict[str, Any]] = []
    for item in raw_segments:
        if isinstance(item, dict):
            seg_text = str(
                item.get("text")
                or item.get("Content")
                or item.get("content")
                or ""
            ).strip()
            speaker = item.get("speaker")
            if speaker is None:
                speaker = item.get("Speaker")
            start = item.get("start")
            if start is None:
                start = item.get("Start", 0.0)
            end = item.get("end")
            if end is None:
                end = item.get("End", start)
            seg_words = item.get("words")
        else:
            seg_text = str(
                getattr(item, "text", None) or getattr(item, "content", None) or ""
            ).strip()
            speaker = getattr(item, "speaker", None)
            start = getattr(item, "start", 0.0)
            end = getattr(item, "end", start)
            seg_words = getattr(item, "words", None)
        if not seg_text:
            continue
        start_f = float(start if start is not None else 0.0)
        end_f = float(end if end is not None else 0.0)
        if (
            expand_long_word_segments
            and seg_words
            and ((end_f - start_f) > 8.0 or len(seg_words) > 15)
        ):
            expanded = _group_word_timestamps_into_segments(seg_words)
            if expanded:
                normalized.extend(expanded)
                continue
        if speaker is not None and not seg_text.startswith(f"[Speaker {speaker}]"):
            seg_text = f"[Speaker {speaker}] {seg_text}"
        normalized.append(
            {
                "start": start_f,
                "end": end_f,
                "text": seg_text,
            }
        )
    return normalized


_OMNI_CATEGORIES: tuple[dict[str, str], ...] = (
    {"male": "男", "female": "女"},
    {
        "child": "儿童",
        "teenager": "少年",
        "young adult": "青年",
        "middle-aged": "中年",
        "elderly": "老年",
    },
    {
        "very low pitch": "极低音调",
        "low pitch": "低音调",
        "moderate pitch": "中音调",
        "high pitch": "高音调",
        "very high pitch": "极高音调",
    },
    {"whisper": "耳语"},
)
_OMNI_EN_TO_ZH: dict[str, str] = {}
_OMNI_ZH_TO_EN: dict[str, str] = {}
_OMNI_TOKEN_CAT: dict[str, int] = {}
for _cat_idx, _cat_map in enumerate(_OMNI_CATEGORIES):
    for _en_tok, _zh_tok in _cat_map.items():
        _OMNI_EN_TO_ZH[_en_tok] = _zh_tok
        _OMNI_ZH_TO_EN[_zh_tok] = _en_tok
        _OMNI_TOKEN_CAT[_en_tok] = _cat_idx
        _OMNI_TOKEN_CAT[_zh_tok] = _cat_idx

_OMNI_ACCENTS: tuple[str, ...] = (
    "american accent",
    "british accent",
    "australian accent",
    "chinese accent",
    "canadian accent",
    "indian accent",
    "korean accent",
    "portuguese accent",
    "russian accent",
    "japanese accent",
)
_OMNI_ACCENT_NAMES: tuple[str, ...] = tuple(a.removesuffix(" accent") for a in _OMNI_ACCENTS)
_OMNI_DIALECTS: tuple[str, ...] = (
    "河南话",
    "陕西话",
    "四川话",
    "贵州话",
    "云南话",
    "桂林话",
    "济南话",
    "石家庄话",
    "甘肃话",
    "宁夏话",
    "青岛话",
    "东北话",
)
_ZH_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")

_OMNI_FREEFORM_RULES: tuple[tuple[int, str, re.Pattern[str]], ...] = (
    (0, "female", re.compile(r"\b(?:female|woman|girl|lady)\b|(?<!\w)nữ(?!\w)", re.IGNORECASE)),
    (0, "male", re.compile(r"\b(?:male|man|boy|gentleman)\b|(?<!\w)nam(?!\w)", re.IGNORECASE)),
    (1, "child", re.compile(r"\b(?:child|kid|boy|girl)\b|\b8\s*[–-]\s*10\b", re.IGNORECASE)),
    (1, "teenager", re.compile(r"\b(?:teen(?:ager|age)?)\b|\b15\s*[–-]\s*17\b", re.IGNORECASE)),
    (1, "young adult", re.compile(r"\byoung(?:\s+adult)?\b|\b20s\b", re.IGNORECASE)),
    (1, "middle-aged", re.compile(r"\b(?:middle[- ]?aged|mature|adult|30s|40s|50s)\b", re.IGNORECASE)),
    (1, "elderly", re.compile(r"\b(?:elderly|senior|older|60s|70s)\b", re.IGNORECASE)),
    (2, "very low pitch", re.compile(r"\b(?:very\s+low(?:\s+pitch)?|baritone|bass)\b", re.IGNORECASE)),
    (2, "low pitch", re.compile(r"\b(?:low\s+pitch|deep)\b|(?<!\w)trầm(?!\w)", re.IGNORECASE)),
    (2, "very high pitch", re.compile(r"\bvery\s+high(?:\s+pitch)?\b", re.IGNORECASE)),
    (2, "high pitch", re.compile(r"\b(?:high\s+pitch|bright)\b", re.IGNORECASE)),
    (2, "moderate pitch", re.compile(r"\bmoderate\s+pitch\b", re.IGNORECASE)),
    (3, "whisper", re.compile(r"\bwhisper(?:ing|ed|s)?\b|thì thầm", re.IGNORECASE)),
)


def _sanitize_omnivoice_instruct(raw_instruct: str | None) -> str | None:
    """Convert raw/free-form prompts into strictly valid OmniVoice instruct tokens."""
    if not raw_instruct:
        return None
    cleaned = raw_instruct.strip()
    if not cleaned:
        return None

    selected: dict[int, str] = {}
    selected_accent: str | None = None
    selected_dialect: str | None = None
    saw_zh = False
    unknown_parts: list[str] = []

    for part in re.split(r"\s*[,，]\s*", cleaned):
        token = part.strip().lower()
        if not token:
            continue
        if token in _OMNI_TOKEN_CAT:
            cat_idx = _OMNI_TOKEN_CAT[token]
            if _ZH_CHAR_RE.search(token):
                saw_zh = True
            if cat_idx not in selected:
                selected[cat_idx] = _OMNI_ZH_TO_EN.get(token, token)
        elif token in _OMNI_ACCENTS:
            if selected_accent is None:
                selected_accent = token
        elif token in _OMNI_DIALECTS:
            saw_zh = True
            if selected_dialect is None:
                selected_dialect = token
        else:
            unknown_parts.append(part.strip())

    if unknown_parts:
        freeform = " , ".join(unknown_parts)
        for cat_idx, en_token, pattern in _OMNI_FREEFORM_RULES:
            if cat_idx not in selected and pattern.search(freeform):
                selected[cat_idx] = en_token
        if selected_accent is None:
            low_free = freeform.lower()
            for acc in _OMNI_ACCENTS:
                if acc in low_free:
                    selected_accent = acc
                    break
            if selected_accent is None and re.search(r"\baccent\b", low_free):
                for name in _OMNI_ACCENT_NAMES:
                    if re.search(rf"\b{re.escape(name)}\b", low_free):
                        selected_accent = f"{name} accent"
                        break
        if selected_dialect is None:
            for dialect in _OMNI_DIALECTS:
                if dialect in freeform:
                    saw_zh = True
                    selected_dialect = dialect
                    break

    if not selected and selected_accent is None and selected_dialect is None:
        return None

    if selected_dialect is not None and selected_accent is not None:
        if saw_zh:
            selected_accent = None
        else:
            selected_dialect = None

    use_zh = bool(selected_dialect is not None or (saw_zh and selected_accent is None))
    ordered_cats = [selected[i] for i in sorted(selected)]
    if use_zh:
        out_tokens = [_OMNI_EN_TO_ZH.get(tok, tok) for tok in ordered_cats]
        if selected_dialect is not None:
            out_tokens.append(selected_dialect)
        return "，".join(out_tokens)

    out_tokens = list(ordered_cats)
    if selected_accent is not None:
        out_tokens.append(selected_accent)
    return ", ".join(out_tokens)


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
        extra = req.extra_params or {}
        design_prompt = str(extra.get("voice_design_prompt") or "").strip() or None
        model_cfg = getattr(self._model, "config", None)
        model_type = str(
            getattr(self._model, "model_type", "") or getattr(model_cfg, "model_type", "") or ""
        ).lower()
        model_dir_low = self._model_dir.lower()
        if model_type == "omnivoice" or "omnivoice" in model_dir_low:
            if design_prompt is None:
                raw_emo = str(extra.get("emotion") or "").strip().lower()
                if raw_emo in ("whisper", "whispering"):
                    design_prompt = "whisper"
            design_prompt = _sanitize_omnivoice_instruct(design_prompt)
        elif model_type == "qwen3_tts" or "qwen3" in model_dir_low:
            tts_model_type = str(getattr(model_cfg, "tts_model_type", "") or "").lower()
            is_06b_non_design = (
                "0.6b" in model_dir_low
                and "voicedesign" not in model_dir_low
                and "voice-design" not in model_dir_low
            )
            if req.voice_sample_path or tts_model_type == "base" or is_06b_non_design:
                design_prompt = None
        lang = req.language if req.language and req.language.lower() != "auto" else None
        if "moss_tts" in model_type or "moss-tts" in model_dir_low:
            lang = _resolve_moss_language(lang)
        raw_voice = str(extra.get("preset_voice_id") or extra.get("voice") or "").strip()
        voice = raw_voice if raw_voice and raw_voice.lower() not in {"default", "__default__"} else None
        if voice is None and (
            "vibevoice_streaming" in model_type or "vibevoice-realtime" in model_dir_low
        ):
            voice = "en-Emma_woman"
        synth_text = req.text
        if ("dia" in model_type or "/dia-" in model_dir_low or "models--mlx-community--dia-" in model_dir_low) and (
            "[S1]" not in synth_text and "[S2]" not in synth_text
        ):
            synth_text = f"[S1] {synth_text.strip()}"
        gen_kwargs: dict[str, Any] = {
            "text": synth_text,
            "voice": voice,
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
            chunk = _normalize_audio_chunk_to_mono(result.audio)
            if chunk.size > 0:
                chunks.append(chunk)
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

        is_cohere = _is_cohere_asr_model(self._model, self._model_dir, params)
        if is_cohere and req.task == "translate":
            raise ValueError(
                "Cohere Transcribe 2.0 only supports speech transcription (not translation). "
                "Use a Whisper model for speech-to-English translation."
            )

        gen_kwargs: dict[str, Any] = {}
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if is_cohere:
            if lang is not None:
                lang = lang.lower().split("-", 1)[0].split("_", 1)[0]
            if "language" in params or has_var_kw or not params:
                gen_kwargs["language"] = lang or "auto"
            if "transcript_mode" in params:
                raw_mode = str((req.extra_params or {}).get("transcript_mode") or "").strip().lower()
                gen_kwargs["transcript_mode"] = "clean" if raw_mode == "clean" else "verbatim"
            if "word_timestamps" in params:
                gen_kwargs["word_timestamps"] = True
        else:
            if lang is not None and ("language" in params or has_var_kw or not params):
                gen_kwargs["language"] = lang

            if req.task and "task" in params:
                task_param = params["task"]
                if task_param.default == "transcribe" or req.task == "translate":
                    gen_kwargs["task"] = req.task

        res = self._model.generate(req.audio_path, **gen_kwargs)
        text = str(getattr(res, "text", res)).strip()
        raw_segments = getattr(res, "segments", None) or getattr(res, "sentences", None) or []
        segments = _normalize_stt_segments(raw_segments, expand_long_word_segments=is_cohere)
        if not segments and is_cohere and getattr(res, "words", None):
            segments = _group_word_timestamps_into_segments(res.words)
        if not segments and text.startswith("["):
            parsed_text, parsed_segments = _parse_json_stt_segments(text)
            if parsed_segments:
                text = parsed_text
                segments = parsed_segments
        detected_language = getattr(res, "language", None) or lang
        return TranscriptionResult(text=text, language=detected_language, segments=segments)

    def unload(self) -> None:
        self._model = None
        gc.collect()
