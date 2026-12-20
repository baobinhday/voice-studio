"""Curated ResembleAI Chatterbox driver adapter (English, Multilingual & Turbo)."""

from __future__ import annotations

import contextlib
import gc
import inspect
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
        self._model_dir: str = ""
        self._device: str = "cpu"
        self._variant: str = "english"
        self._has_mtl_ckpt: bool = False

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        self._model_dir = model_dir
        self._device = device
        self._model = None
        self._mtl_model = None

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

    def _ensure_mtl_model(self) -> Any:
        if self._mtl_model is None:
            from chatterbox.mtl_tts import (  # type: ignore[import-not-found]
                ChatterboxMultilingualTTS,
            )

            self._mtl_model = ChatterboxMultilingualTTS.from_local(
                self._model_dir,
                device=self._device,
            )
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

        with ctx:
            if use_mtl:
                target_model = self._ensure_mtl_model()
                wav_tensor = _call_filtered(
                    target_model.generate,
                    req.text,
                    language_id=(lang if lang in _MTL_LANGUAGES else "en"),
                    audio_prompt_path=req.voice_sample_path,
                )
                sr = int(getattr(target_model, "sr", 24000))
            else:
                wav_tensor = _call_filtered(
                    self._model.generate,
                    req.text,
                    audio_prompt_path=req.voice_sample_path,
                )
                sr = int(getattr(self._model, "sr", 24000))

        arr = wav_tensor.detach().cpu().numpy().squeeze().astype(np.float32)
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
        gc.collect()
        _clear_torch_cache()
