"""Curated Kokoro-82M driver adapter (isolated uv venv)."""

from __future__ import annotations

import contextlib
import gc
import wave
from pathlib import Path
from typing import Any

from voice_studio_sdk import BaseTTSAdapter, SynthesisRequest, SynthesisResult

KOKORO_PRESETS: list[dict[str, Any]] = [
    {"id": "af_heart", "name": "Heart (Female US)", "description": "Warm expressive US English", "language": "en", "is_default": True},
    {"id": "af_bella", "name": "Bella (Female US)", "description": "Clear US English", "language": "en", "is_default": False},
    {"id": "af_nicole", "name": "Nicole (Female US)", "description": "Soft conversational US English", "language": "en", "is_default": False},
    {"id": "af_sarah", "name": "Sarah (Female US)", "description": "Calm narration US English", "language": "en", "is_default": False},
    {"id": "af_sky", "name": "Sky (Female US)", "description": "Bright US English", "language": "en", "is_default": False},
    {"id": "am_adam", "name": "Adam (Male US)", "description": "Deep US English", "language": "en", "is_default": False},
    {"id": "am_michael", "name": "Michael (Male US)", "description": "Steady US English", "language": "en", "is_default": False},
    {"id": "bf_emma", "name": "Emma (Female UK)", "description": "British English", "language": "en", "is_default": False},
    {"id": "bm_george", "name": "George (Male UK)", "description": "British English", "language": "en", "is_default": False},
]


DEFAULT_KOKORO_REPO_ID = "hexgrad/Kokoro-82M"


def _resolve_hf_repo_id(config: dict[str, Any]) -> str:
    """Return a valid Hugging Face repo_id (never a local filesystem path)."""
    candidate = str(config.get("hf_repo_id") or "").strip()
    if not candidate:
        return DEFAULT_KOKORO_REPO_ID
    if (
        candidate.startswith(("/", "\\"))
        or "\\" in candidate
        or ":" in candidate
        or candidate.endswith("/")
    ):
        return DEFAULT_KOKORO_REPO_ID
    parts = candidate.split("/")
    if len(parts) not in (1, 2) or any(not p or p in {".", ".."} for p in parts):
        return DEFAULT_KOKORO_REPO_ID
    if Path(candidate).exists():
        return DEFAULT_KOKORO_REPO_ID
    return candidate


def _inspect_local_weights(model_dir: Path) -> tuple[bool, Path | None, Path | None]:
    """Detect whether model_dir has ONNX weights, local config.json, and PyTorch .pth weights."""
    if not model_dir.is_dir():
        return False, None, None
    has_onnx = False
    pth_files: list[Path] = []
    for path in model_dir.rglob("*"):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix == ".onnx":
            has_onnx = True
        elif suffix == ".pth":
            pth_files.append(path)
    config_path = model_dir / "config.json"
    local_config = config_path if config_path.is_file() else None
    preferred_pth = model_dir / "kokoro-v1_0.pth"
    local_pth: Path | None
    if preferred_pth.is_file():
        local_pth = preferred_pth
    elif pth_files:
        pth_files.sort()
        local_pth = pth_files[0]
    else:
        local_pth = None
    return has_onnx, local_config, local_pth


class Adapter(BaseTTSAdapter):
    """Adapter for hexgrad/Kokoro-82M fast multilingual synthesis."""

    def __init__(self) -> None:
        self._pipeline: Any = None
        self._model_dir: Path | None = None

    def list_voices(self) -> list[dict[str, Any]]:
        return list(KOKORO_PRESETS)

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        root = Path(model_dir)
        has_onnx, local_config, local_pth = _inspect_local_weights(root)
        if has_onnx and local_pth is None:
            raise RuntimeError(
                "Model directory contains ONNX Kokoro weights which require the native Rust worker "
                "(vs-worker-onnx) and cannot be loaded by the Python PyTorch kokoro adapter."
            )

        from kokoro import KPipeline  # type: ignore[import-not-found]

        lang_code = str(config.get("lang_code", "a"))
        repo_id = _resolve_hf_repo_id(config)
        if local_config is not None and local_pth is not None:
            from kokoro import KModel  # type: ignore[import-not-found]

            kmodel = KModel(config=str(local_config), model=str(local_pth))
            self._pipeline = KPipeline(
                lang_code=lang_code,
                repo_id=repo_id,
                model=kmodel,
                device=device,
            )
        else:
            self._pipeline = KPipeline(lang_code=lang_code, repo_id=repo_id, device=device)
        self._model_dir = root

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        if self._pipeline is None:
            raise RuntimeError("Kokoro pipeline is not loaded")
        import numpy as np

        voice = str(
            (req.extra_params or {}).get("preset_voice_id")
            or (req.extra_params or {}).get("kokoro_voice")
            or "af_heart"
        )
        voice_arg = voice
        if self._model_dir is not None:
            local_voice = self._model_dir / "voices" / f"{voice}.pt"
            if local_voice.is_file():
                voice_arg = str(local_voice)
        ctx: Any = contextlib.nullcontext()
        with contextlib.suppress(ImportError):
            import torch  # type: ignore[import-not-found]

            ctx = torch.inference_mode()

        with ctx:
            chunks = [
                np.asarray(audio, dtype=np.float32)
                for _gs, _ps, audio in self._pipeline(req.text, voice=voice_arg, speed=req.speed)
            ]
        if not chunks:
            raise RuntimeError("Kokoro generated empty audio")
        merged = np.clip(np.concatenate(chunks), -1.0, 1.0)
        pcm16 = (merged * 32767.0).astype(np.int16)
        sr = 24000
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
            duration_sec=float(len(pcm16) / sr),
        )

    def unload(self) -> None:
        self._pipeline = None
        self._model_dir = None
        gc.collect()
        with contextlib.suppress(ImportError, RuntimeError):
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif hasattr(torch, "mps") and torch.backends.mps.is_available():
                torch.mps.empty_cache()
