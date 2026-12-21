"""Curated OmniVoice driver adapter (isolated uv venv)."""

from __future__ import annotations

import contextlib
import gc
import inspect
import re
import wave
from pathlib import Path
from typing import Any

from voice_studio_sdk import BaseTTSAdapter, SynthesisRequest, SynthesisResult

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

    # Never mix English accent with Chinese dialect; dialect forces ZH, accent forces EN.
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


def _call_filtered(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Invoke callable with only the keyword arguments present in its signature."""
    try:
        sig = inspect.signature(fn)
        params = sig.parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            filtered = {k: v for k, v in kwargs.items() if v is not None}
        else:
            filtered = {k: v for k, v in kwargs.items() if v is not None and k in params}
    except (ValueError, TypeError):
        filtered = {k: v for k, v in kwargs.items() if v is not None}
    return fn(*args, **filtered)


def _clear_torch_cache() -> None:
    with contextlib.suppress(ImportError, RuntimeError):
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()


class Adapter(BaseTTSAdapter):
    """Adapter for k2-fsa/OmniVoice multilingual cloning and voice design."""

    def __init__(self) -> None:
        self._model: Any = None

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        import torch  # type: ignore[import-not-found]
        from omnivoice import OmniVoice  # type: ignore[import-not-found]

        dev = device.lower()
        dtype = torch.float16 if (dev.startswith("cuda") or dev == "mps") else torch.float32
        self._model = _call_filtered(
            OmniVoice.from_pretrained,
            model_dir,
            device_map=device,
            dtype=dtype,
            low_cpu_mem_usage=True,
            load_asr=False,
        )

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        if self._model is None:
            raise RuntimeError("OmniVoice model is not loaded")
        import numpy as np

        ctx: Any = contextlib.nullcontext()
        with contextlib.suppress(ImportError):
            import torch  # type: ignore[import-not-found]

            ctx = torch.inference_mode()

        extra = req.extra_params or {}
        design_prompt = str(extra.get("voice_design_prompt") or "").strip() or None
        if design_prompt is None:
            raw_emo = str(extra.get("emotion") or "").strip().lower()
            if raw_emo in ("whisper", "whispering"):
                design_prompt = "whisper"
        design_prompt = _sanitize_omnivoice_instruct(design_prompt)
        with ctx:
            wav_out = _call_filtered(
                self._model.generate,
                text=req.text,
                ref_audio=req.voice_sample_path,
                ref_text=req.reference_text,
                instruct=design_prompt,
                language=req.language,
                speed=req.speed,
            )
        first = wav_out[0] if isinstance(wav_out, (list, tuple)) else wav_out
        if hasattr(first, "detach"):
            arr = first.detach().cpu().numpy().squeeze().astype(np.float32)
        else:
            arr = np.asarray(first, dtype=np.float32).squeeze()

        arr = np.clip(arr, -1.0, 1.0)
        pcm16 = (arr * 32767.0).astype(np.int16)
        sr = int(getattr(self._model, "sample_rate", 24000))

        out = Path(req.output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm16.tobytes())

        return SynthesisResult(
            audio_path=req.output_path,
            sample_rate=sr,
            duration_sec=float(len(pcm16) / max(sr, 1)),
        )

    def unload(self) -> None:
        self._model = None
        gc.collect()
        _clear_torch_cache()
