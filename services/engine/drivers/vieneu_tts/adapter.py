"""Curated VieNeu-TTS driver adapter (official vieneu SDK, GGUF/ONNX low-RAM friendly)."""

from __future__ import annotations

import contextlib
import gc
import importlib.util
import inspect
import os
import re
import unicodedata
import wave
from pathlib import Path
from typing import Any

from voice_studio_sdk import BaseTTSAdapter, SynthesisRequest, SynthesisResult

DEFAULT_GGUF_REPO = "pnnbao-ump/VieNeu-TTS-0.3B-q4-gguf"


def _save_wav(path: Path, audio: Any, sr: int) -> float:
    import numpy as np

    arr = np.asarray(audio, dtype=np.float32).squeeze()
    arr = np.clip(arr, -1.0, 1.0)
    pcm16 = (arr * 32767.0).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return float(len(pcm16) / max(sr, 1))


def _read_wav_meta(path: Path) -> tuple[int, float]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        frames = wf.getnframes()
    return int(sr), float(frames / max(sr, 1))


def _clear_torch_cache() -> None:
    with contextlib.suppress(ImportError, RuntimeError):
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()


def _slugify_voice_key(text: str) -> str:
    """Fold Vietnamese accents and punctuation into lowercase underscore slugs."""
    normalized = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFKD", normalized)
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", "_", ascii_only.lower()).strip("_")


def _clean_preset_desc(raw_desc: str, vid: str) -> str:
    cleaned = raw_desc.strip()
    prefix = f"{vid} —"
    if cleaned.startswith(prefix):
        cleaned = cleaned[len(prefix) :].strip()
    return cleaned or vid


class Adapter(BaseTTSAdapter):
    """Curated adapter for VieNeu-TTS using the lightweight vieneu SDK (GGUF + ONNX NeuCodec)."""

    def __init__(self) -> None:
        self._engine: Any = None
        self._default_voice: Any = None
        self._preset_voices: list[dict[str, Any]] = []
        self._slug_to_key: dict[str, str] = {}
        self._synth_calls: int = 0
        self._ref_voice_cache: dict[tuple[str, int, int], Any] = {}

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        try:
            from vieneu import Vieneu  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Missing 'vieneu' SDK in isolated driver venv; recreate the vieneu-tts env."
            ) from exc

        repo_id = str(config.get("hf_repo_id") or "").strip()
        model_path = Path(model_dir)
        has_v3_onnx = model_path.exists() and any(model_path.rglob("vieneu_prefill.onnx"))
        repo_low = repo_id.lower()
        if has_v3_onnx or "v3-turbo" in repo_low or "v3turbo" in repo_low:
            vieneu_mode = "v3turbo"
        elif "v3-nano" in repo_low or "v3nano" in repo_low:
            vieneu_mode = "v3nano"
        else:
            vieneu_mode = "standard"

        # Vieneu validates backbone_repo as a Hugging Face 'namespace/repo_name', never a local path.
        backbone_repo = repo_id if "/" in repo_id else DEFAULT_GGUF_REPO

        if vieneu_mode in ("v3turbo", "v3nano"):
            # Run torch-free ONNX Runtime (fp32 default) on macOS/CPU; only CUDA uses PyTorch.
            has_gguf = False
            backbone_device = "cuda" if device == "cuda" else "cpu"
        else:
            has_gguf = (model_path.exists() and any(model_path.rglob("*.gguf"))) or (
                "gguf" in repo_low
            )
            if not has_gguf and importlib.util.find_spec("torch") is None:
                raise RuntimeError(
                    "Legacy PyTorch VieNeu-TTS (v1/v2) requires PyTorch/CUDA. "
                    "Use 'pnnbao-ump/VieNeu-TTS-v3-Turbo' (48 kHz, ungated, torch-free ONNX) "
                    "or 'pnnbao-ump/VieNeu-TTS-0.3B-q4-gguf' (Native Rust)."
                )
            # Keep codec on CPU/ONNX so Apple Silicon unified memory is never inflated by codec weights.
            backbone_device = (
                "cpu"
                if has_gguf
                else ("cuda" if device == "cuda" else ("mps" if device == "mps" else "cpu"))
            )

        candidate_kwargs: dict[str, Any] = {
            "mode": vieneu_mode,
            "backbone_repo": backbone_repo,
            "backbone_device": backbone_device,
            "codec_device": "cpu",
        }
        if vieneu_mode == "standard":
            hf_token = (
                str(
                    config.get("hf_token")
                    or os.environ.get("HF_TOKEN")
                    or os.environ.get("HUGGING_FACE_HUB_TOKEN")
                    or ""
                ).strip()
                or None
            )
            if hf_token is not None:
                candidate_kwargs["hf_token"] = hf_token

            # Upstream vieneu does not forward hf_token into NeuCodecOnnx.from_pretrained,
            # and catches all exceptions with a misleading "onnxruntime required" error.
            # Pre-download the codec here to populate cache when authorized or fail fast if gated.
            try:
                from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

                hf_hub_download(
                    repo_id="neuphonic/neucodec-onnx-decoder-int8",
                    filename="model.onnx",
                    token=hf_token,
                )
            except Exception as exc:
                err_text = f"{type(exc).__name__}: {exc}".lower()
                if any(
                    marker in err_text
                    for marker in ("gated", "401", "403", "unauthorized")
                ):
                    raise RuntimeError(
                        "VieNeu-TTS legacy/standard models require the gated Hugging Face codec "
                        "'neuphonic/neucodec-onnx-decoder-int8'. Accept access at "
                        "https://huggingface.co/neuphonic/neucodec-onnx-decoder-int8 and set your "
                        "Hugging Face Token in Settings, or use 'pnnbao-ump/VieNeu-TTS-v3-Turbo' "
                        "(ungated, 48 kHz)."
                    ) from exc

            if has_gguf:
                gguf_files = sorted(model_path.rglob("*.gguf")) if model_path.exists() else []
                candidate_kwargs["gguf_filename"] = gguf_files[0].name if gguf_files else None
            else:
                # VieNeuTTS.__init__ defaults gguf_filename="VieNeu-TTS-v2-Q4-K-M.gguf",
                # which makes is_gguf=True and forces llama_cpp even for PyTorch repos!
                candidate_kwargs["gguf_filename"] = None
        sig_params = inspect.signature(Vieneu.__init__).parameters
        accepts_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
        )
        filtered = (
            candidate_kwargs
            if accepts_var_kw
            else {k: v for k, v in candidate_kwargs.items() if k in sig_params}
        )
        self._engine = Vieneu(**filtered)

        # Cache preset voice metadata, slug/alias index, and default voice
        self._preset_voices = []
        self._slug_to_key = {}
        if hasattr(self._engine, "list_preset_voices"):
            with contextlib.suppress(Exception):
                raw_presets = self._engine.list_preset_voices() or []
                default_name = getattr(self._engine, "_default_voice", None)
                sdk_presets = getattr(self._engine, "_preset_voices", {}) or {}
                sdk_aliases = getattr(self._engine, "_voice_aliases", {}) or {}

                for idx, item in enumerate(raw_presets):
                    if isinstance(item, (tuple, list)) and len(item) >= 2:
                        raw_desc, vid = str(item[0]), str(item[1])
                    else:
                        vid = str(item)
                        raw_desc = vid
                    is_default = (vid == default_name) if default_name else (idx == 0)
                    self._preset_voices.append(
                        {
                            "id": vid,
                            "name": vid,
                            "description": _clean_preset_desc(raw_desc, vid),
                            "language": "vi",
                            "is_default": is_default,
                        }
                    )
                    self._slug_to_key[_slugify_voice_key(vid)] = vid
                    meta = sdk_presets.get(vid) if isinstance(sdk_presets, dict) else None
                    if isinstance(meta, dict):
                        for alias in meta.get("aliases") or []:
                            self._slug_to_key[_slugify_voice_key(str(alias))] = vid

                if isinstance(sdk_aliases, dict):
                    for alias_key, canonical in sdk_aliases.items():
                        self._slug_to_key.setdefault(
                            _slugify_voice_key(str(alias_key)),
                            str(canonical),
                        )

                if self._preset_voices and hasattr(self._engine, "get_preset_voice"):
                    default_key = next(
                        (v["id"] for v in self._preset_voices if v["is_default"]),
                        self._preset_voices[0]["id"],
                    )
                    self._default_voice = self._engine.get_preset_voice(default_key)

    def _resolve_preset_key(self, requested: str) -> str:
        raw_presets = getattr(self._engine, "_preset_voices", None)
        if isinstance(raw_presets, dict) and requested in raw_presets:
            return requested
        if any(v["id"] == requested for v in self._preset_voices):
            return requested

        resolve_fn = getattr(self._engine, "resolve_voice_name", None)
        if callable(resolve_fn):
            with contextlib.suppress(Exception):
                resolved = resolve_fn(requested)
                if resolved:
                    return str(resolved)

        slug = _slugify_voice_key(requested)
        if slug in self._slug_to_key:
            return self._slug_to_key[slug]
        return requested

    def list_voices(self) -> list[dict[str, Any]]:
        return list(self._preset_voices)

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        if self._engine is None:
            raise RuntimeError("VieNeu-TTS model is not loaded")

        infer_kwargs: dict[str, Any] = {"text": req.text}
        preset_voice_id = (req.extra_params or {}).get("preset_voice_id")
        if req.voice_sample_path:
            cached_ref = None
            encode_fn = getattr(self._engine, "encode_reference", None)
            if callable(encode_fn):
                with contextlib.suppress(Exception):
                    stat = Path(req.voice_sample_path).stat()
                    cache_key = (req.voice_sample_path, stat.st_mtime_ns, stat.st_size)
                    cached_ref = self._ref_voice_cache.get(cache_key)
                    if cached_ref is None:
                        cached_ref = encode_fn(req.voice_sample_path)
                        if len(self._ref_voice_cache) >= 16:
                            self._ref_voice_cache.pop(next(iter(self._ref_voice_cache)))
                        self._ref_voice_cache[cache_key] = cached_ref
            if cached_ref is not None:
                infer_kwargs["voice"] = cached_ref
            else:
                infer_kwargs["ref_audio"] = req.voice_sample_path
                if req.reference_text:
                    infer_kwargs["ref_text"] = req.reference_text
        elif preset_voice_id:
            preset_key = self._resolve_preset_key(str(preset_voice_id))
            if hasattr(self._engine, "get_preset_voice"):
                infer_kwargs["voice"] = self._engine.get_preset_voice(preset_key)
            else:
                infer_kwargs["voice"] = preset_key
        elif self._default_voice is not None:
            infer_kwargs["voice"] = self._default_voice

        sig_params = inspect.signature(self._engine.infer).parameters
        accepts_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
        )
        filtered_kwargs = (
            infer_kwargs
            if accepts_var_kw
            else {k: v for k, v in infer_kwargs.items() if k in sig_params}
        )

        torch_mod = None
        with contextlib.suppress(ImportError):
            import torch

            torch_mod = torch

        if torch_mod is not None:
            with torch_mod.inference_mode():
                audio = self._engine.infer(**filtered_kwargs)
        else:
            audio = self._engine.infer(**filtered_kwargs)

        out_path = Path(req.output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if hasattr(self._engine, "save"):
            self._engine.save(audio, str(out_path))
            sr, duration = _read_wav_meta(out_path)
        else:
            sr = int(getattr(self._engine, "sample_rate", 24000))
            duration = _save_wav(out_path, audio, sr)

        self._synth_calls += 1
        if self._synth_calls % 50 == 0:
            gc.collect()
            _clear_torch_cache()
        return SynthesisResult(audio_path=req.output_path, sample_rate=sr, duration_sec=duration)

    def unload(self) -> None:
        self._engine = None
        self._default_voice = None
        self._preset_voices = []
        self._slug_to_key = {}
        self._ref_voice_cache.clear()
        self._synth_calls = 0
        gc.collect()
        _clear_torch_cache()
