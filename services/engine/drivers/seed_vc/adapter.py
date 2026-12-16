"""Seed-VC isolated zero-shot Singing Voice Conversion driver (f0 pitch-conditioned)."""

from __future__ import annotations

import gc
import inspect
from pathlib import Path
from typing import Any

from voice_studio_sdk import BaseSVCAdapter, VoiceConversionRequest, VoiceConversionResult


def _resolve_torch_device(device: str) -> Any:
    import torch  # type: ignore[import-not-found]

    req = device.lower()
    if req == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if req in {"mps", "mlx"} and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _find_local_singing_weights(model_dir: Path) -> tuple[Path | None, Path | None]:
    if not model_dir.is_dir():
        return None, None
    ckpt = next(
        (
            p
            for p in sorted(model_dir.rglob("*.pth"))
            if "f0" in p.name.lower() or "44k" in p.name.lower()
        ),
        None,
    )
    cfg = next(
        (
            p
            for p in sorted(model_dir.rglob("*.yml"))
            if "f0" in p.name.lower() or "44k" in p.name.lower()
        ),
        None,
    )
    return ckpt, cfg


class Adapter(BaseSVCAdapter):
    """Adapter wrapping Plachta/Seed-VC (`SeedVCWrapper`) for singing voice swap."""

    def __init__(self) -> None:
        self._wrapper: Any = None
        self._device: Any = None

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        try:
            from seed_vc_wrapper import SeedVCWrapper  # type: ignore[import-not-found]
        except ImportError:
            from seed_vc.seed_vc_wrapper import SeedVCWrapper  # type: ignore[import-not-found]

        torch_dev = _resolve_torch_device(device)
        ckpt_path, cfg_path = _find_local_singing_weights(Path(model_dir))
        sig_params = inspect.signature(SeedVCWrapper).parameters
        init_kwargs: dict[str, Any] = {}
        if "device" in sig_params:
            init_kwargs["device"] = torch_dev
        if ckpt_path and "f0_checkpoint_path" in sig_params:
            init_kwargs["f0_checkpoint_path"] = str(ckpt_path)
        if cfg_path and "f0_config_path" in sig_params:
            init_kwargs["f0_config_path"] = str(cfg_path)

        self._wrapper = SeedVCWrapper(**init_kwargs)
        self._device = torch_dev

    def convert_voice(self, req: VoiceConversionRequest) -> VoiceConversionResult:
        if self._wrapper is None:
            raise RuntimeError("Seed-VC model is not loaded")

        import numpy as np  # type: ignore[import-not-found]
        import soundfile as sf  # type: ignore[import-not-found]

        raw = self._wrapper.convert_voice(
            source=req.source_audio_path,
            target=req.target_voice_path,
            diffusion_steps=int(req.diffusion_steps),
            length_adjust=1.0,
            inference_cfg_rate=float(req.cfg_rate),
            f0_condition=bool(req.f0_condition),
            auto_f0_adjust=bool(req.auto_f0_adjust),
            pitch_shift=int(req.pitch_shift),
            stream_output=False,
        )

        final_audio: tuple[int, Any] | None = None
        if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[0], int):
            final_audio = raw
        elif hasattr(raw, "__iter__"):
            for item in raw:
                if isinstance(item, tuple) and len(item) == 2:
                    candidate = item[1] if item[1] is not None and not isinstance(item[0], int) else item
                    if isinstance(candidate, tuple) and len(candidate) == 2:
                        final_audio = (int(candidate[0]), candidate[1])

        if final_audio is None:
            raise RuntimeError("Seed-VC produced no converted audio output")

        sr, wave_data = final_audio
        arr = np.clip(np.asarray(wave_data, dtype=np.float32), -1.0, 1.0)
        out_path = Path(req.output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), arr, int(sr), subtype="PCM_16")
        samples_count = arr.shape[0] if arr.ndim >= 1 else len(arr)
        duration_sec = round(float(samples_count / max(int(sr), 1)), 3)
        return VoiceConversionResult(
            audio_path=str(out_path),
            sample_rate=int(sr),
            duration_sec=duration_sec,
        )

    def unload(self) -> None:
        self._wrapper = None
        gc.collect()
