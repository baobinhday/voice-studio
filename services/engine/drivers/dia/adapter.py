"""Nari Labs Dia 1.6B dialogue TTS adapter (isolated uv venv, torch==2.6.0)."""

from __future__ import annotations

import contextlib
import gc
import wave
from pathlib import Path
from typing import Any

from voice_studio_sdk import BaseTTSAdapter, SynthesisRequest, SynthesisResult

DIA_SAMPLE_RATE = 44100


def _ensure_dia_speaker_tags(text: str) -> str:
    """Ensure Dia text includes explicit [S1]/[S2] speaker markers."""
    cleaned = text.strip()
    if not cleaned:
        return cleaned
    if "[S1]" in cleaned or "[S2]" in cleaned:
        return cleaned
    return f"[S1] {cleaned}"


def _find_checkpoint(root: Path) -> Path | None:
    for pattern in ("model.safetensors", "dia-v1.pth", "pytorch_model.bin", "dia-v0_1.pth"):
        cand = root / pattern
        if cand.is_file():
            return cand
    sharded = sorted(root.glob("model-*.safetensors"))
    if sharded:
        return None  # Let Dia.from_pretrained load sharded safetensors dir directly.
    for p in sorted(root.glob("*.pth")):
        return p
    return None


def _flush_cache(torch: Any) -> None:
    gc.collect()
    with contextlib.suppress(RuntimeError, AttributeError):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()


class Adapter(BaseTTSAdapter):
    """Adapter for nari-labs/Dia-1.6B / Dia-1.6B-0626 dialogue synthesis."""

    def __init__(self) -> None:
        self._model: Any = None
        self._device: str = "cpu"

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        import torch  # type: ignore[import-not-found]
        from dia.model import Dia  # type: ignore[import-not-found]

        if device == "cuda" and torch.cuda.is_available():
            target_dev = "cuda"
            compute_dtype = "bfloat16" if getattr(torch.cuda, "is_bf16_supported", lambda: False)() else "float16"
        elif device in {"mps", "mlx"} and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            target_dev = "mps"
            compute_dtype = "float16"
        else:
            target_dev = "cpu"
            compute_dtype = "float32"

        root = Path(model_dir)
        cfg_path = root / "config.json"
        ckpt_path = _find_checkpoint(root)
        torch_dev = torch.device(target_dev)
        if cfg_path.is_file() and ckpt_path is not None and hasattr(Dia, "from_local"):
            self._model = Dia.from_local(
                str(cfg_path),
                str(ckpt_path),
                compute_dtype=compute_dtype,
                device=torch_dev,
            )
        else:
            self._model = Dia.from_pretrained(
                model_dir,
                compute_dtype=compute_dtype,
                device=torch_dev,
            )
        self._device = target_dev

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        if self._model is None:
            raise RuntimeError("Dia 1.6B model is not loaded")

        import numpy as np
        import torch  # type: ignore[import-not-found]

        script = _ensure_dia_speaker_tags(req.text)
        extra = req.extra_params or {}
        gen_kwargs: dict[str, Any] = {
            "use_torch_compile": False,
            "cfg_scale": float(extra.get("cfg_scale") or 3.0),
            "temperature": float(extra.get("temperature") or 1.3),
            "top_p": float(extra.get("top_p") or 0.95),
        }
        if req.voice_sample_path:
            gen_kwargs["audio_prompt"] = req.voice_sample_path
            if req.reference_text and req.reference_text.strip():
                ref_line = _ensure_dia_speaker_tags(req.reference_text)
                script = f"{ref_line} {script}"

        with torch.inference_mode():
            output = self._model.generate(script, **gen_kwargs)

        arr = np.asarray(output, dtype=np.float32).squeeze()
        if arr.size == 0:
            raise RuntimeError("Dia 1.6B produced empty audio output")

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
            wf.setframerate(DIA_SAMPLE_RATE)
            wf.writeframes(pcm16.tobytes())

        _flush_cache(torch)
        return SynthesisResult(
            audio_path=req.output_path,
            sample_rate=DIA_SAMPLE_RATE,
            duration_sec=float(len(pcm16) / max(DIA_SAMPLE_RATE, 1)),
        )

    def unload(self) -> None:
        self._model = None
        with contextlib.suppress(ImportError):
            import torch  # type: ignore[import-not-found]

            _flush_cache(torch)
        gc.collect()
