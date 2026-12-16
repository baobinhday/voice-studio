"""HTDemucs v4 isolated stem separation driver (2-stem Vocal/Beat or 4-stem)."""

from __future__ import annotations

import gc
import os
from pathlib import Path
from typing import Any

from voice_studio_sdk import BaseStemAdapter, StemSeparationRequest, StemSeparationResult


def _resolve_torch_device(device: str) -> str:
    import torch  # type: ignore[import-not-found]

    req = device.lower()
    if req == "cuda" and torch.cuda.is_available():
        return "cuda"
    if req in {"mps", "mlx"} and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Adapter(BaseStemAdapter):
    """Adapter wrapping Demucs Hybrid Transformer (`htdemucs`)."""

    def __init__(self) -> None:
        self._model: Any = None
        self._device: str = "cpu"

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        from demucs.pretrained import get_model  # type: ignore[import-not-found]

        root = Path(model_dir)
        os.environ["TORCH_HOME"] = str(root)
        repo_arg: Path | None = root if (root / "htdemucs.yaml").is_file() else None
        model = get_model(name="htdemucs", repo=repo_arg)
        target_dev = _resolve_torch_device(device)
        model.to(target_dev)
        model.eval()
        self._model = model
        self._device = target_dev

    def separate_stems(self, req: StemSeparationRequest) -> StemSeparationResult:
        if self._model is None:
            raise RuntimeError("Demucs model is not loaded")

        import numpy as np  # type: ignore[import-not-found]
        import soundfile as sf  # type: ignore[import-not-found]
        import torch  # type: ignore[import-not-found]
        import torchaudio  # type: ignore[import-not-found]
        from demucs.apply import apply_model  # type: ignore[import-not-found]

        data, sr = sf.read(req.audio_path, dtype="float32", always_2d=True)
        # data: [samples, channels] -> [channels, samples]
        wav = torch.from_numpy(data.T.copy())
        if wav.shape[0] == 1:
            wav = wav.repeat(2, 1)
        elif wav.shape[0] > 2:
            wav = wav[:2, :]

        model_sr = int(getattr(self._model, "samplerate", 44100))
        if int(sr) != model_sr:
            wav = torchaudio.functional.resample(wav, int(sr), model_sr)

        batch = wav.unsqueeze(0)
        with torch.no_grad():
            sources = apply_model(
                self._model,
                batch,
                device=self._device,
                split=True,
                overlap=0.25,
                progress=False,
            )[0]

        source_names = list(getattr(self._model, "sources", ["drums", "bass", "other", "vocals"]))
        by_name: dict[str, torch.Tensor] = {
            name: sources[idx].detach().cpu()
            for idx, name in enumerate(source_names)
            if idx < sources.shape[0]
        }

        out_dir = Path(req.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        written: dict[str, str] = {}

        def _write_tensor(name: str, tensor: torch.Tensor) -> None:
            arr = np.clip(tensor.numpy().T, -1.0, 1.0)
            target = out_dir / f"{name}.wav"
            sf.write(str(target), arr, model_sr, subtype="PCM_16")
            written[name] = str(target)

        if req.stems == 2:
            vocals = by_name.get("vocals")
            if vocals is None:
                raise RuntimeError("Loaded stem model does not contain a 'vocals' source")
            other_parts = [t for k, t in by_name.items() if k != "vocals"]
            if not other_parts:
                raise RuntimeError("Loaded stem model has no accompaniment sources")
            instrumental = torch.stack(other_parts, dim=0).sum(dim=0)
            _write_tensor("vocals", vocals)
            _write_tensor("instrumental", instrumental)
        else:
            for name, tensor in by_name.items():
                _write_tensor(name, tensor)

        duration_sec = round(float(wav.shape[1] / max(model_sr, 1)), 3)
        return StemSeparationResult(
            stems=written,
            sample_rate=model_sr,
            duration_sec=duration_sec,
        )

    def unload(self) -> None:
        self._model = None
        gc.collect()
