"""Curated ResembleAI Chatterbox driver adapter (English, Multilingual & Turbo)."""

from __future__ import annotations

import contextlib
import gc
import inspect
import math
import tempfile
import wave
from pathlib import Path
from typing import Any

from voice_studio_sdk import BaseTTSAdapter, SynthesisRequest, SynthesisResult

_MTL_LANGUAGES: frozenset[str] = frozenset(
    {
        "ar",
        "da",
        "de",
        "el",
        "en",
        "es",
        "fi",
        "fr",
        "he",
        "hi",
        "it",
        "ja",
        "ko",
        "ms",
        "nl",
        "no",
        "pl",
        "pt",
        "ru",
        "sv",
        "sw",
        "tr",
        "zh",
    }
)


def _call_filtered(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Invoke callable with only the keyword arguments present in its signature."""
    try:
        params = inspect.signature(fn).parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            filtered = {k: v for k, v in kwargs.items() if v is not None}
        else:
            filtered = {k: v for k, v in kwargs.items() if v is not None and k in params}
    except (ValueError, TypeError):
        filtered = {k: v for k, v in kwargs.items() if v is not None}
    return fn(*args, **filtered)


def _ensure_perth_watermarker() -> None:
    """Install a pass-through watermarker fallback when resemble-perth fails silently to import."""
    with contextlib.suppress(ImportError):
        import perth  # type: ignore[import-not-found]

        if getattr(perth, "PerthImplicitWatermarker", None) is None:

            class _NoopWatermarker:
                def apply_watermark(self, wav: Any, sample_rate: Any = None) -> Any:
                    return wav

            perth.PerthImplicitWatermarker = _NoopWatermarker


def _prepare_turbo_prompt(
    sample_path: str,
    min_duration_sec: float = 5.05,
    target_duration_sec: float = 5.5,
) -> tuple[str, Path | None]:
    """Ensure a Chatterbox Turbo reference prompt exceeds the model's 5-second hard limit.

    Short clips are smoothly faded and looped as complete copies separated by brief silence
    so natural phrasing is preserved without mutating the original reference file.
    """
    import numpy as np
    import soundfile as sf  # type: ignore[import-not-found]

    try:
        arr, sr_raw = sf.read(sample_path, dtype="float32", always_2d=False)
        sr = int(sr_raw)
    except Exception:  # noqa: BLE001 - fall back to librosa decoding
        import librosa  # type: ignore[import-not-found]

        arr, sr_raw = librosa.load(sample_path, sr=24000, mono=True)
        sr = int(sr_raw)

    if getattr(arr, "ndim", 1) > 1:
        arr = arr.mean(axis=1)
    arr = np.asarray(arr, dtype=np.float32).squeeze()
    dur = float(len(arr) / max(sr, 1))
    if dur > min_duration_sec:
        return sample_path, None
    if arr.size == 0 or dur < 0.1:
        raise RuntimeError("Reference audio clip is empty or too short (minimum 0.1s).")

    fade_len = min(int(0.01 * sr), len(arr) // 4)
    if fade_len > 0:
        arr = arr.copy()
        ramp = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        arr[:fade_len] *= ramp
        arr[-fade_len:] *= ramp[::-1]

    gap = np.zeros(int(0.15 * sr), dtype=np.float32)
    target_samples = math.ceil(target_duration_sec * sr)
    pieces: list[Any] = [arr]
    total_len = len(arr)
    while total_len < target_samples:
        pieces.append(gap)
        pieces.append(arr)
        total_len += len(gap) + len(arr)

    padded = np.clip(np.concatenate(pieces), -1.0, 1.0)
    with tempfile.NamedTemporaryFile(
        prefix="chatterbox_turbo_ref_", suffix=".wav", delete=False
    ) as tmp_f:
        tmp_path = Path(tmp_f.name)
    sf.write(str(tmp_path), padded, sr, subtype="PCM_16")
    return str(tmp_path), tmp_path


# (exaggeration, cfg_weight, temperature) presets for original 500M Chatterbox models.
_EMOTION_PRESET_PARAMS: dict[str, tuple[float, float, float]] = {
    "neutral": (0.5, 0.5, 0.8),
    "happy": (0.85, 0.4, 0.85),
    "energetic": (0.9, 0.35, 0.85),
    "warm": (0.65, 0.45, 0.8),
    "story": (0.7, 0.45, 0.8),
    "serious": (0.25, 0.65, 0.7),
}


def _clear_torch_cache() -> None:
    with contextlib.suppress(ImportError, RuntimeError):
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()


class Adapter(BaseTTSAdapter):
    """Adapter for ResembleAI Chatterbox English, Multilingual (23 langs) & Turbo."""

    def __init__(self) -> None:
        self._model: Any = None
        self._mtl_model: Any = None
        self._default_conds: Any = None
        self._default_mtl_conds: Any = None
        self._model_dir: str = ""
        self._device: str = "cpu"
        self._variant: str = "english"
        self._has_mtl_ckpt: bool = False

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        self._model_dir = model_dir
        self._device = device
        self._model = None
        self._mtl_model = None
        self._default_conds = None
        self._default_mtl_conds = None

        repo_id = str((config or {}).get("hf_repo_id") or "")
        repo_hint = f"{repo_id} {model_dir}".lower()
        root = Path(model_dir)
        self._has_mtl_ckpt = (root / "t3_mtl23ls_v2.safetensors").is_file()
        has_en_ckpt = (root / "t3_cfg.safetensors").is_file()
        _ensure_perth_watermarker()

        if "turbo" in repo_hint:
            from chatterbox.tts_turbo import ChatterboxTurboTTS  # type: ignore[import-not-found]

            self._variant = "turbo"
            self._model = ChatterboxTurboTTS.from_local(model_dir, device=device)
        elif self._has_mtl_ckpt and not has_en_ckpt:
            from chatterbox.mtl_tts import (  # type: ignore[import-not-found]
                ChatterboxMultilingualTTS,
            )

            self._variant = "multilingual"
            self._mtl_model = ChatterboxMultilingualTTS.from_local(model_dir, device=device)
            self._model = self._mtl_model
        else:
            from chatterbox.tts import ChatterboxTTS  # type: ignore[import-not-found]

            self._variant = "english"
            self._model = ChatterboxTTS.from_local(model_dir, device=device)

        self._default_conds = getattr(self._model, "conds", None)
        self._default_mtl_conds = getattr(self._mtl_model, "conds", None)

    def _ensure_mtl_model(self) -> Any:
        if self._mtl_model is None:
            from chatterbox.mtl_tts import (  # type: ignore[import-not-found]
                ChatterboxMultilingualTTS,
            )

            self._mtl_model = ChatterboxMultilingualTTS.from_local(
                self._model_dir,
                device=self._device,
            )
            self._default_mtl_conds = getattr(self._mtl_model, "conds", None)
        return self._mtl_model

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        if self._model is None and self._mtl_model is None:
            raise RuntimeError("Chatterbox model is not loaded")
        import numpy as np

        ctx: Any = contextlib.nullcontext()
        with contextlib.suppress(ImportError):
            import torch  # type: ignore[import-not-found]

            ctx = torch.inference_mode()

        lang = (req.language or "").strip().lower().split("-", 1)[0].split("_", 1)[0]
        use_mtl = self._variant == "multilingual" or (
            self._variant == "english"
            and lang in _MTL_LANGUAGES
            and lang != "en"
            and self._has_mtl_ckpt
        )

        extra = req.extra_params or {}
        emotion_key = str(extra.get("emotion") or "neutral").strip().lower()
        rep_penalty = float(extra.get("repetition_penalty") or 1.2)
        effective_prompt: str | None = req.voice_sample_path or None
        tmp_prompt_path: Path | None = None
        if self._variant == "turbo" and effective_prompt:
            effective_prompt, tmp_prompt_path = _prepare_turbo_prompt(effective_prompt)

        try:
            with ctx:
                if self._variant == "turbo":
                    if not effective_prompt and self._default_conds is not None:
                        self._model.conds = self._default_conds
                    turbo_temp = float(
                        extra.get("temperature") if extra.get("temperature") is not None else 0.8
                    )
                    turbo_top_k = int(
                        extra.get("top_k") if extra.get("top_k") is not None else 1000
                    )
                    turbo_top_p = float(
                        extra.get("top_p") if extra.get("top_p") is not None else 0.95
                    )
                    turbo_norm = bool(
                        extra.get("norm_loudness")
                        if extra.get("norm_loudness") is not None
                        else True
                    )
                    wav_tensor = _call_filtered(
                        self._model.generate,
                        req.text,
                        audio_prompt_path=effective_prompt,
                        temperature=turbo_temp,
                        top_k=turbo_top_k,
                        top_p=turbo_top_p,
                        repetition_penalty=rep_penalty,
                        norm_loudness=turbo_norm,
                    )
                    sr = int(getattr(self._model, "sr", 24000))
                else:
                    base_exag, base_cfg, base_temp = _EMOTION_PRESET_PARAMS.get(
                        emotion_key, _EMOTION_PRESET_PARAMS["neutral"]
                    )
                    exaggeration = float(
                        extra.get("exaggeration")
                        if extra.get("exaggeration") is not None
                        else base_exag
                    )
                    cfg_weight = float(
                        extra.get("cfg_weight")
                        if extra.get("cfg_weight") is not None
                        else base_cfg
                    )
                    temperature = float(
                        extra.get("temperature")
                        if extra.get("temperature") is not None
                        else base_temp
                    )
                    if use_mtl:
                        target_model = self._ensure_mtl_model()
                        if not effective_prompt and self._default_mtl_conds is not None:
                            target_model.conds = self._default_mtl_conds
                        wav_tensor = _call_filtered(
                            target_model.generate,
                            req.text,
                            language_id=(lang if lang in _MTL_LANGUAGES else "en"),
                            audio_prompt_path=effective_prompt,
                            exaggeration=exaggeration,
                            cfg_weight=cfg_weight,
                            temperature=temperature,
                            repetition_penalty=rep_penalty,
                        )
                        sr = int(getattr(target_model, "sr", 24000))
                    else:
                        if not effective_prompt and self._default_conds is not None:
                            self._model.conds = self._default_conds
                        wav_tensor = _call_filtered(
                            self._model.generate,
                            req.text,
                            audio_prompt_path=effective_prompt,
                            exaggeration=exaggeration,
                            cfg_weight=cfg_weight,
                            temperature=temperature,
                            repetition_penalty=rep_penalty,
                        )
                        sr = int(getattr(self._model, "sr", 24000))
        finally:
            if tmp_prompt_path is not None:
                with contextlib.suppress(OSError):
                    tmp_prompt_path.unlink()

        arr = wav_tensor.detach().cpu().numpy().squeeze().astype(np.float32)
        speed = float(req.speed or 1.0)
        if abs(speed - 1.0) > 0.02 and arr.size > 0:
            with contextlib.suppress(Exception):
                import librosa  # type: ignore[import-not-found]

                arr = librosa.effects.time_stretch(arr, rate=max(0.5, min(2.0, speed)))
        arr = np.clip(arr, -1.0, 1.0)
        pcm16 = (arr * 32767.0).astype(np.int16)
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
        self._mtl_model = None
        self._default_conds = None
        self._default_mtl_conds = None
        gc.collect()
        _clear_torch_cache()
