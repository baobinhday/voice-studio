"""Curated Fish Speech / OpenAudio (S1 & S2 Pro) multilingual cloning adapter (isolated uv venv)."""

from __future__ import annotations

import contextlib
import gc
import inspect
import json
import wave
from pathlib import Path
from typing import Any

from voice_studio_sdk import BaseTTSAdapter, SynthesisRequest, SynthesisResult


def _call_filtered(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Invoke callable with only keyword arguments accepted by its signature."""
    try:
        params = inspect.signature(fn).parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            filtered = {k: v for k, v in kwargs.items() if v is not None}
        else:
            filtered = {k: v for k, v in kwargs.items() if v is not None and k in params}
    except (ValueError, TypeError):
        filtered = {k: v for k, v in kwargs.items() if v is not None}
    return fn(*args, **filtered)


def _is_s2_pro(root: Path) -> bool:
    """Return True when checkpoint directory belongs to Fish Audio S2 Pro (`fish_qwen3_omni`)."""
    name_low = str(root).lower()
    if "s2-pro" in name_low or "s2_pro" in name_low:
        return True
    cfg_path = root / "config.json"
    if cfg_path.is_file():
        with contextlib.suppress(OSError, ValueError):
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if str(cfg.get("model_type") or "").lower() == "fish_qwen3_omni":
                return True
    return (root / "codec.pth").is_file() and not any(root.rglob("*firefly*"))


def _find_decoder_checkpoint(root: Path) -> Path | None:
    direct = root / "codec.pth"
    if direct.is_file():
        return direct
    for path in sorted(root.rglob("*.pth")):
        low = path.name.lower()
        if "codec" in low or "vqgan" in low or "firefly" in low:
            return path
    return None


def _load_decoder(checkpoint: Path, device: str, is_s2: bool) -> Any:
    """Load Fish Speech DAC/VQGAN decoder supporting both S1 and S2 Pro module layouts."""
    if is_s2:
        with contextlib.suppress(ImportError):
            from fish_speech.models.dac.inference import (  # type: ignore[import-not-found]
                load_model as load_dac_model,
            )

            return _call_filtered(
                load_dac_model,
                config_name="modded_dac_vq",
                checkpoint_path=str(checkpoint),
                device=device,
            )
    from fish_speech.models.vqgan.inference import (  # type: ignore[import-not-found]
        load_model as load_decoder_model,
    )

    return _call_filtered(
        load_decoder_model,
        config_name="modded_dac_vq",
        checkpoint_path=str(checkpoint),
        device=device,
    )


def _flush_cache(torch: Any) -> None:
    gc.collect()
    with contextlib.suppress(RuntimeError, AttributeError):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()


class Adapter(BaseTTSAdapter):
    """Adapter for fishaudio/s2-pro, fishaudio/openaudio & fish-speech models."""

    def __init__(self) -> None:
        self._engine: Any = None
        self._sample_rate: int = 44100
        self._is_s2: bool = False

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        import torch  # type: ignore[import-not-found]
        from fish_speech.inference_engine import TTSInferenceEngine  # type: ignore[import-not-found]
        from fish_speech.models.text2semantic.inference import (  # type: ignore[import-not-found]
            launch_thread_safe_queue,
        )

        root = Path(model_dir)
        self._is_s2 = _is_s2_pro(root)
        target_dev = (
            "cuda"
            if device == "cuda" and torch.cuda.is_available()
            else ("mps" if device in {"mps", "mlx"} and hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
        )
        if target_dev == "cuda":
            precision = torch.bfloat16 if getattr(torch.cuda, "is_bf16_supported", lambda: False)() else torch.float16
        elif target_dev == "mps":
            precision = torch.float16
        else:
            precision = torch.float32

        try:
            llama_queue = _call_filtered(
                launch_thread_safe_queue,
                checkpoint_path=root,
                device=target_dev,
                precision=precision,
                compile=False,
            )
            decoder_ckpt = _find_decoder_checkpoint(root)
            decoder_model = _load_decoder(decoder_ckpt if decoder_ckpt else root, target_dev, self._is_s2)
            self._sample_rate = int(getattr(decoder_model, "sample_rate", 44100))
            self._engine = _call_filtered(
                TTSInferenceEngine,
                llama_queue=llama_queue,
                decoder_model=decoder_model,
                precision=precision,
                compile=False,
            )
        except Exception as exc:
            msg = str(exc).lower()
            if "out of memory" in msg or "mps backend out of memory" in msg or "cuda out of memory" in msg:
                _flush_cache(torch)
                hint = "16 GB+" if self._is_s2 else "8 GB+"
                raise RuntimeError(
                    f"Fish Speech ({'S2 Pro' if self._is_s2 else 'S1'}) ran out of memory on {target_dev}. "
                    f"Recommended RAM/VRAM: {hint}. Error: {exc}"
                ) from exc
            raise

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        if self._engine is None:
            raise RuntimeError("Fish Speech engine is not loaded")
        import numpy as np
        from fish_speech.utils.schema import (  # type: ignore[import-not-found]
            ServeReferenceAudio,
            ServeTTSRequest,
        )

        references: list[Any] = []
        if req.voice_sample_path:
            audio_bytes = Path(req.voice_sample_path).read_bytes()
            references.append(
                ServeReferenceAudio(
                    audio=audio_bytes,
                    text=req.reference_text or "",
                )
            )

        tts_req = _call_filtered(
            ServeTTSRequest,
            text=req.text,
            references=references,
            format="wav",
            streaming=False,
        )

        segments: list[np.ndarray] = []
        sr = self._sample_rate
        for item in self._engine.inference(tts_req):
            code = getattr(item, "code", None)
            if code == "error":
                raise RuntimeError(str(getattr(item, "error", "Fish Speech inference failed")))
            audio = getattr(item, "audio", None)
            if isinstance(audio, tuple) and len(audio) == 2 and audio[1] is not None:
                sr = int(audio[0]) or sr
                chunk = np.asarray(audio[1], dtype=np.float32).squeeze()
                if chunk.size > 0:
                    segments.append(chunk)

        if not segments:
            raise RuntimeError("Fish Speech produced no audio output")

        arr = np.concatenate(segments) if len(segments) > 1 else segments[0]
        if req.speed and abs(float(req.speed) - 1.0) > 0.02:
            with contextlib.suppress(ImportError):
                import librosa  # type: ignore[import-not-found]

                rate = max(0.5, min(float(req.speed), 2.0))
                arr = librosa.effects.time_stretch(arr, rate=rate)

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
        self._engine = None
        with contextlib.suppress(ImportError):
            import torch  # type: ignore[import-not-found]

            _flush_cache(torch)
        gc.collect()
