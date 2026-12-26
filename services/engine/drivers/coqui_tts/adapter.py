"""Curated Coqui XTTS-v2 & viXTTS driver adapter (isolated uv venv)."""

from __future__ import annotations

import gc
import inspect
import json
import os
import re
import wave
from collections import OrderedDict
from pathlib import Path
from typing import Any

from voice_studio_sdk import BaseTTSAdapter, SynthesisRequest, SynthesisResult

DEFAULT_SAMPLE_RATE = 24000
DEFAULT_XTTS_LANGUAGES = [
    "en",
    "es",
    "fr",
    "de",
    "it",
    "pt",
    "pl",
    "tr",
    "ru",
    "nl",
    "cs",
    "ar",
    "zh-cn",
    "hu",
    "ko",
    "ja",
    "hi",
]

_VIETNAMESE_CHARS_RE = re.compile(
    r"[àáảãạăắằẳẵặâấầẩẫậđèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵ"
    r"ÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬĐÈÉẺẼẸÊẾỀỂỄỆÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴ]"
)
_HIRAGANA_KATAKANA_RE = re.compile(r"[\u3040-\u30ff]")
_HANGUL_RE = re.compile(r"[\uac00-\ud7af]")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")
_ARABIC_RE = re.compile(r"[\u0600-\u06ff]")
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097f]")

_MAX_LATENT_CACHE = 16


def _call_filtered(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Invoke callable with only the non-None keyword arguments accepted by its signature."""
    try:
        params = inspect.signature(fn).parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            filtered = {k: v for k, v in kwargs.items() if v is not None}
        else:
            filtered = {k: v for k, v in kwargs.items() if v is not None and k in params}
    except (ValueError, TypeError):
        filtered = {k: v for k, v in kwargs.items() if v is not None}
    return fn(*args, **filtered)


def _normalize_language(raw: str | None) -> str | None:
    """Normalize a BCP-47 or shorthand language code into an XTTS language tag."""
    if not raw:
        return None
    cleaned = raw.strip().lower().replace("_", "-")
    if not cleaned or cleaned == "auto":
        return None
    if cleaned in {"zh", "zh-cn", "zh-hans", "zh-sg"}:
        return "zh-cn"
    if cleaned in {"zh-tw", "zh-hant", "zh-hk"}:
        return "zh-cn"
    if "-" in cleaned:
        return cleaned.split("-", 1)[0]
    return cleaned


def _detect_language(text: str, supported: list[str], default_lang: str) -> str:
    """Infer an XTTS language code from script/diacritics when none is specified."""
    supported_set = set(supported)
    if "vi" in supported_set and _VIETNAMESE_CHARS_RE.search(text):
        return "vi"
    if "ja" in supported_set and _HIRAGANA_KATAKANA_RE.search(text):
        return "ja"
    if "ko" in supported_set and _HANGUL_RE.search(text):
        return "ko"
    if "zh-cn" in supported_set and _CJK_RE.search(text):
        return "zh-cn"
    if "ru" in supported_set and _CYRILLIC_RE.search(text):
        return "ru"
    if "ar" in supported_set and _ARABIC_RE.search(text):
        return "ar"
    if "hi" in supported_set and _DEVANAGARI_RE.search(text):
        return "hi"
    return default_lang if default_lang in supported_set else (supported[0] if supported else "en")


def _vocab_needs_lowercase(vocab_path: Path | None) -> bool:
    """Return True if vocab.json lacks uppercase Vietnamese characters."""
    if vocab_path is None or not vocab_path.is_file():
        return False
    try:
        raw = json.loads(vocab_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False

    vocab: dict[str, Any] | None = None
    if isinstance(raw, dict):
        model_section = raw.get("model")
        if isinstance(model_section, dict) and isinstance(model_section.get("vocab"), dict):
            vocab = model_section["vocab"]
        elif isinstance(raw.get("vocab"), dict):
            vocab = raw["vocab"]
        else:
            vocab = raw
    if not vocab:
        return False
    return "ả" in vocab and "Ả" not in vocab


def _clean_vietnamese_text(text: str, *, lowercase: bool = False) -> str:
    """Normalize punctuation and whitespace while preserving Vietnamese diacritics."""
    cleaned = (
        text.replace("“", '"')
        .replace("”", '"')
        .replace("‘", "'")
        .replace("’", "'")
        .replace("—", "-")
        .replace("–", "-")
        .replace("…", "...")
    )
    cleaned = re.sub(r"\.\.+", ".", cleaned)
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if lowercase:
        cleaned = cleaned.lower()
    return cleaned


def _patch_vietnamese_tokenizer(tokenizer: Any, vocab_path: Path | None) -> None:
    """Patch VoiceBpeTokenizer once so 'vi' does not raise NotImplementedError."""
    if tokenizer is None:
        return
    char_limits = getattr(tokenizer, "char_limits", None)
    if isinstance(char_limits, dict):
        char_limits.setdefault("vi", 250)

    if getattr(tokenizer, "_voice_studio_vi_patched", False):
        return

    orig_preprocess = getattr(tokenizer, "preprocess_text", None)
    if orig_preprocess is None:
        return

    needs_lower = _vocab_needs_lowercase(vocab_path)

    def _patched_preprocess_text(txt: str, lang: str) -> str:
        norm_lang = _normalize_language(lang) or lang
        if norm_lang == "vi":
            return _clean_vietnamese_text(txt, lowercase=needs_lower)
        return orig_preprocess(txt, lang)

    tokenizer.preprocess_text = _patched_preprocess_text
    tokenizer._voice_studio_vi_patched = True


_XTTS_CONJUNCTIONS = {
    "nhưng",
    "tuy",
    "nên",
    "vì",
    "bởi",
    "rồi",
    "hoặc",
    "còn",
    "khi",
    "nếu",
    "để",
    "mà",
    "và",
    "hay",
    "song",
    "nhằm",
    "trước",
    "sau",
    "trong",
    "theo",
    "but",
    "however",
    "although",
    "because",
    "while",
    "whereas",
    "which",
    "that",
    "and",
    "or",
    "so",
    "then",
    "when",
    "if",
    "since",
    "before",
    "after",
    "unless",
    "until",
}


def _split_long_sentence_balanced_xtts(sentence: str, limit: int) -> list[str]:
    min_orphan_words = 4
    min_orphan_chars = 24
    out: list[str] = []
    rem = sentence.strip()

    while len(rem) > limit:
        rem_len = len(rem)
        parts = max(2, (rem_len + limit - 1) // limit)
        ideal = rem_len // parts
        total_words = len(rem.split())
        min_tail_chars = min(min_orphan_chars, limit // 4)
        max_left = max(1, min(limit, rem_len - min_tail_chars))
        min_left = min(max_left, max(ideal // 2, min_tail_chars))

        def _is_orphan(left: str, right: str, total_words: int = total_words) -> bool:
            if total_words < min_orphan_words * 2:
                return False
            return (
                (len(left.split()) < min_orphan_words and len(left) < min_orphan_chars)
                or (len(right.split()) < min_orphan_words and len(right) < min_orphan_chars)
            )

        tier1: list[int] = []
        tier2: list[int] = []
        tier3: list[int] = []
        tier4: list[int] = []
        fallback_ws: list[int] = []

        for idx, ch in enumerate(rem):
            after = idx + 1
            next_ch = rem[after] if after < rem_len else ""
            if ch in "；：" or (ch in ";:—–" and next_ch.isspace()):
                left = rem[:after].strip()
                right = rem[after:].strip()
                if left and right and min_left <= len(left) <= max_left and not _is_orphan(left, right):
                    tier1.append(after)
            if ch in "，、" or (ch in ",)" and next_ch.isspace()):
                left = rem[:after].strip()
                right = rem[after:].strip()
                if left and right and min_left <= len(left) <= max_left and not _is_orphan(left, right):
                    tier2.append(after)
            if ch.isspace() and next_ch and not next_ch.isspace():
                left = rem[:idx].strip()
                right = rem[after:].strip()
                if left and right and len(left) <= limit:
                    fallback_ws.append(after)
                    if min_left <= len(left) <= max_left and not _is_orphan(left, right):
                        first_word = right.split(None, 1)[0].strip("\"'()[]“”‘’,;:").lower()
                        if first_word in _XTTS_CONJUNCTIONS:
                            tier3.append(after)
                        tier4.append(after)

        chosen = None
        for bucket in (tier1, tier2, tier3, tier4, fallback_ws):
            if bucket:
                chosen = min(bucket, key=lambda pos: abs(len(rem[:pos].strip()) - ideal))
                break

        if chosen is not None:
            left = rem[:chosen].strip()
            right = rem[chosen:].strip()
            if left and right:
                out.append(left)
                rem = right
                continue

        cut = max(1, min(ideal, limit))
        out.append(rem[:cut].strip())
        rem = rem[cut:].strip()

    if rem:
        out.append(rem)
    return out


def _split_for_xtts(text: str, max_chars: int) -> list[str]:
    """Split text into chunks strictly <= max_chars with balanced, orphan-safe sentence splitting."""
    limit = max(20, int(max_chars))
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []
    if len(normalized) <= limit:
        return [normalized]

    sentences = [
        part.strip()
        for part in re.split(r"(?<=[.!?…])\s+", normalized)
        if part.strip()
    ]
    pieces: list[str] = []
    for sentence in sentences:
        if len(sentence) <= limit:
            pieces.append(sentence)
        else:
            pieces.extend(_split_long_sentence_balanced_xtts(sentence, limit))

    merged: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current} {piece}".strip() if current else piece
        if len(candidate) <= limit:
            current = candidate
        else:
            if current:
                merged.append(current)
            current = piece
    if current:
        merged.append(current)
    return merged


_VI_SAMPLE_LABELS: dict[str, tuple[str, str]] = {
    "vi_sample": ("Vietnamese Default", "vi"),
    "nam-calm": ("Nam (Calm)", "vi"),
    "nam-cham": ("Nam (Chậm / Slow)", "vi"),
    "nam-nhanh": ("Nam (Nhanh / Fast)", "vi"),
    "nam-truyen-cam": ("Nam (Truyền cảm)", "vi"),
    "nu-calm": ("Nữ (Calm)", "vi"),
    "nu-cham": ("Nữ (Chậm / Slow)", "vi"),
    "nu-luu-loat": ("Nữ (Lưu loát)", "vi"),
    "nu-nhan-nha": ("Nữ (Nhấn nhá)", "vi"),
    "nu-nhe-nhang": ("Nữ (Nhẹ nhàng)", "vi"),
}


def _format_sample_voice_label(stem: str) -> tuple[str, str]:
    """Convert a sample WAV filename stem into a (display_name, language) tuple."""
    key = stem.strip().lower()
    if key in _VI_SAMPLE_LABELS:
        return _VI_SAMPLE_LABELS[key]

    match = re.match(r"^([a-z]{2})(?:[-_](?:cn|sample))?$", key)
    if match:
        lang = match.group(1)
        return f"Sample ({lang.upper()})", ("zh-cn" if key.startswith("zh") else lang)

    if key.startswith(("nam-", "nu-")):
        pretty = key.replace("-", " ").title()
        return pretty, "vi"

    pretty = re.sub(r"[-_]+", " ", stem).strip().title() or stem
    return pretty, "en"


def _coerce_float(value: Any, low: float | None = None, high: float | None = None) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if low is not None:
        parsed = max(low, parsed)
    if high is not None:
        parsed = min(high, parsed)
    return parsed


def _coerce_int(value: Any, low: int | None = None, high: int | None = None) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    if low is not None:
        parsed = max(low, parsed)
    if high is not None:
        parsed = min(high, parsed)
    return parsed


def _flatten_floats(data: Any) -> list[float]:
    if isinstance(data, (int, float)):
        return [float(data)]
    out: list[float] = []
    for item in data:
        out.extend(_flatten_floats(item))
    return out


def _save_wav(path: Path, audio: Any, sr: int) -> float:
    """Write float32 or numeric audio tensor/array to mono 16-bit PCM WAV."""
    try:
        import numpy as np

        if hasattr(audio, "detach"):
            arr = audio.detach().cpu().numpy()
        else:
            arr = np.asarray(audio)
        arr = np.asarray(arr, dtype=np.float32).squeeze()
        if arr.ndim > 1:
            arr = arr.reshape(-1)
        arr = np.clip(arr, -1.0, 1.0)
        pcm16_bytes = (arr * 32767.0).astype(np.int16).tobytes()
        sample_count = len(arr)
    except ImportError:
        from array import array

        raw = audio.tolist() if hasattr(audio, "tolist") else audio
        samples = array(
            "h",
            (int(max(-1.0, min(1.0, v)) * 32767.0) for v in _flatten_floats(raw)),
        )
        pcm16_bytes = samples.tobytes()
        sample_count = len(samples)

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16_bytes)
    return float(sample_count / max(sr, 1))


def _concat_audio_segments(segments: list[Any], sr: int, silence_sec: float = 0.08) -> Any:
    """Concatenate 1D float waveforms with short silence gaps using numpy or stdlib lists."""
    if len(segments) == 1:
        return segments[0]
    try:
        import numpy as np

        gap = np.zeros(int(sr * silence_sec), dtype=np.float32)
        parts: list[Any] = []
        for idx, seg in enumerate(segments):
            if hasattr(seg, "detach"):
                arr = seg.detach().cpu().numpy()
            else:
                arr = np.asarray(seg)
            arr = np.asarray(arr, dtype=np.float32).squeeze()
            if arr.ndim > 1:
                arr = arr.reshape(-1)
            parts.append(arr)
            if idx < len(segments) - 1 and len(gap) > 0:
                parts.append(gap)
        return np.concatenate(parts)
    except ImportError:
        gap_list = [0.0] * int(sr * silence_sec)
        merged: list[float] = []
        for idx, seg in enumerate(segments):
            raw = seg.tolist() if hasattr(seg, "tolist") else seg
            merged.extend(_flatten_floats(raw))
            if idx < len(segments) - 1 and gap_list:
                merged.extend(gap_list)
        return merged


def _unpack_speaker_latents(entry: Any) -> tuple[Any, Any] | None:
    """Extract (gpt_cond_latent, speaker_embedding) from speaker_manager.speakers entry."""
    if isinstance(entry, dict):
        if "gpt_cond_latent" in entry and "speaker_embedding" in entry:
            return entry["gpt_cond_latent"], entry["speaker_embedding"]
        values = list(entry.values())
        if len(values) >= 2:
            return values[0], values[1]
    elif isinstance(entry, (tuple, list)) and len(entry) >= 2:
        return entry[0], entry[1]
    return None


class Adapter(BaseTTSAdapter):
    """Curated adapter for Coqui XTTS-v2 and viXTTS checkpoints."""

    def __init__(self) -> None:
        self._model: Any = None
        self._device: str = "cpu"
        self._sample_rate: int = DEFAULT_SAMPLE_RATE
        self._supported_languages: list[str] = list(DEFAULT_XTTS_LANGUAGES)
        self._default_language: str = "en"
        self._preset_voices: list[dict[str, Any]] = []
        self._default_voice: str | None = None
        self._sample_voice_paths: dict[str, Path] = {}
        self._latent_cache: OrderedDict[tuple[str, int], tuple[Any, Any]] = OrderedDict()
        self._synth_calls: int = 0

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        os.environ["COQUI_TOS_AGREED"] = "1"
        import torch  # type: ignore[import-not-found]
        from TTS.tts.configs.xtts_config import XttsConfig  # type: ignore[import-not-found]
        from TTS.tts.models.xtts import Xtts  # type: ignore[import-not-found]

        local_dir = Path(model_dir)
        repo_id = str(config.get("hf_repo_id") or "").strip().lower()
        runtime_device = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self._device = runtime_device

        cfg_path = local_dir / "config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing XTTS config.json in {local_dir}")

        xtts_cfg = XttsConfig()
        xtts_cfg.load_json(str(cfg_path))
        model = Xtts.init_from_config(xtts_cfg)

        load_kwargs: dict[str, Any] = {
            "checkpoint_dir": str(local_dir),
            "eval": True,
            "use_deepspeed": False,
        }
        speakers_file = local_dir / "speakers_xtts.pth"
        if speakers_file.is_file():
            load_kwargs["speaker_file_path"] = str(speakers_file)
        else:
            # Some coqui-tts versions try loading checkpoint_dir/speakers_xtts.pth unless omitted/empty.
            with_sig = inspect.signature(model.load_checkpoint).parameters
            if "speaker_file_path" in with_sig:
                load_kwargs["speaker_file_path"] = ""

        _call_filtered(model.load_checkpoint, xtts_cfg, **load_kwargs)
        model.to(runtime_device)
        self._model = model

        cfg_langs = getattr(xtts_cfg, "languages", None) or list(DEFAULT_XTTS_LANGUAGES)
        langs = [
            norm
            for raw in cfg_langs
            if (norm := _normalize_language(str(raw))) is not None
        ]
        if "vixtts" in repo_id and "vi" not in langs:
            langs.append("vi")
        self._supported_languages = langs or list(DEFAULT_XTTS_LANGUAGES)
        self._default_language = "vi" if ("vixtts" in repo_id and "vi" in self._supported_languages) else "en"

        audio_cfg = getattr(xtts_cfg, "audio", None)
        out_sr = getattr(audio_cfg, "output_sample_rate", None) if audio_cfg is not None else None
        self._sample_rate = int(out_sr or DEFAULT_SAMPLE_RATE)

        if "vi" in self._supported_languages:
            _patch_vietnamese_tokenizer(getattr(model, "tokenizer", None), local_dir / "vocab.json")

        self._preset_voices = []
        self._sample_voice_paths = {}
        self._latent_cache.clear()

        speaker_mgr = getattr(model, "speaker_manager", None)
        speakers_dict = getattr(speaker_mgr, "speakers", None)
        if isinstance(speakers_dict, dict) and speakers_dict:
            speaker_ids = sorted(str(k) for k in speakers_dict)
            has_claribel = "Claribel Dervla" in speaker_ids
            for idx, sid in enumerate(speaker_ids):
                self._preset_voices.append(
                    {
                        "id": sid,
                        "name": sid,
                        "description": "XTTS-v2 built-in speaker",
                        "language": "en",
                        "is_default": (sid == "Claribel Dervla") if has_claribel else (idx == 0),
                    }
                )
        else:
            candidates: list[Path] = []
            vi_root = local_dir / "vi_sample.wav"
            if vi_root.is_file():
                candidates.append(vi_root)
            samples_dir = local_dir / "samples"
            if samples_dir.is_dir():
                candidates.extend(sorted(samples_dir.glob("*.wav")))

            seen_ids: set[str] = set()
            has_vi_default = any(p.stem == "vi_sample" for p in candidates)
            for idx, wav_path in enumerate(candidates):
                vid = wav_path.stem
                if vid in seen_ids:
                    continue
                seen_ids.add(vid)
                self._sample_voice_paths[vid] = wav_path
                label, voice_lang = _format_sample_voice_label(vid)
                is_default = (vid == "vi_sample") if has_vi_default else (idx == 0)
                self._preset_voices.append(
                    {
                        "id": vid,
                        "name": label,
                        "description": f"Built-in reference voice ({wav_path.name})",
                        "language": voice_lang,
                        "is_default": is_default,
                    }
                )

        self._default_voice = next(
            (v["id"] for v in self._preset_voices if v["is_default"]),
            self._preset_voices[0]["id"] if self._preset_voices else None,
        )

    def list_voices(self) -> list[dict[str, Any]]:
        return list(self._preset_voices)

    def _get_or_compute_latents(self, audio_path: str) -> tuple[Any, Any]:
        resolved = Path(audio_path)
        try:
            mtime_ns = resolved.stat().st_mtime_ns
        except OSError:
            mtime_ns = 0
        cache_key = (str(resolved), mtime_ns)
        cached = self._latent_cache.get(cache_key)
        if cached is not None:
            self._latent_cache.move_to_end(cache_key)
            return cached

        gpt_cond_latent, speaker_embedding = self._model.get_conditioning_latents(
            audio_path=[str(resolved)]
        )
        self._latent_cache[cache_key] = (gpt_cond_latent, speaker_embedding)
        while len(self._latent_cache) > _MAX_LATENT_CACHE:
            self._latent_cache.popitem(last=False)
        return gpt_cond_latent, speaker_embedding

    def _resolve_conditioning(self, req: SynthesisRequest) -> tuple[Any, Any]:
        if req.voice_sample_path:
            return self._get_or_compute_latents(req.voice_sample_path)

        extra = req.extra_params or {}
        preset_id = str(
            extra.get("preset_voice_id")
            or extra.get("speaker_id")
            or self._default_voice
            or ""
        ).strip()

        if preset_id:
            speaker_mgr = getattr(self._model, "speaker_manager", None)
            speakers_dict = getattr(speaker_mgr, "speakers", None)
            if isinstance(speakers_dict, dict) and preset_id in speakers_dict:
                unpacked = _unpack_speaker_latents(speakers_dict[preset_id])
                if unpacked is not None:
                    return unpacked

            sample_path = self._sample_voice_paths.get(preset_id)
            if sample_path is not None and sample_path.is_file():
                return self._get_or_compute_latents(str(sample_path))

        raise ValueError("Coqui XTTS requires a preset voice or a reference voice audio clip.")

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        if self._model is None:
            raise RuntimeError("Coqui XTTS model is not loaded")

        req_lang = _normalize_language(req.language)
        if req_lang and req_lang in self._supported_languages:
            lang = req_lang
        else:
            lang = _detect_language(req.text, self._supported_languages, self._default_language)

        gpt_cond_latent, speaker_embedding = self._resolve_conditioning(req)

        tokenizer = getattr(self._model, "tokenizer", None)
        char_limits = getattr(tokenizer, "char_limits", None)
        raw_limit = char_limits.get(lang, 250) if isinstance(char_limits, dict) else 250
        max_chars = min(int(raw_limit), 240)

        chunks = _split_for_xtts(req.text, max_chars=max_chars)
        if not chunks:
            raise ValueError("Input text produced no speakable chunks")

        extra = req.extra_params or {}
        speed = max(0.5, min(float(req.speed or 1.0), 2.0))
        temperature = _coerce_float(extra.get("temperature"), low=0.05, high=1.5)
        top_k = _coerce_int(extra.get("top_k"), low=1, high=100)
        top_p = _coerce_float(extra.get("top_p"), low=0.05, high=1.0)
        repetition_penalty = _coerce_float(extra.get("repetition_penalty"), low=1.0, high=10.0)
        length_penalty = _coerce_float(extra.get("length_penalty"), low=0.5, high=2.0)

        wav_segments: list[Any] = []
        for chunk in chunks:
            result = _call_filtered(
                self._model.inference,
                text=chunk,
                language=lang,
                gpt_cond_latent=gpt_cond_latent,
                speaker_embedding=speaker_embedding,
                speed=speed,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                length_penalty=length_penalty,
                enable_text_splitting=False,
            )
            wav = result["wav"] if isinstance(result, dict) else result
            wav_segments.append(wav)

        merged = _concat_audio_segments(wav_segments, sr=self._sample_rate, silence_sec=0.08)
        duration = _save_wav(Path(req.output_path), merged, self._sample_rate)
        self._synth_calls += 1
        if self._synth_calls % 50 == 0:
            gc.collect()
        return SynthesisResult(
            audio_path=req.output_path,
            sample_rate=self._sample_rate,
            duration_sec=duration,
        )

    def unload(self) -> None:
        self._model = None
        self._preset_voices = []
        self._default_voice = None
        self._sample_voice_paths.clear()
        self._latent_cache.clear()
        self._synth_calls = 0
        gc.collect()
        try:
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
