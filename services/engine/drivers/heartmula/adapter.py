"""HeartMuLa isolated 48kHz multilingual song generation driver (via heartlib)."""

from __future__ import annotations

import gc
import inspect
import os
import shutil
from pathlib import Path
from typing import Any

from voice_studio_sdk import BaseMusicAdapter, MusicGenerationRequest, MusicGenerationResult


def _resolve_torch_device(device: str) -> Any:
    import torch  # type: ignore[import-not-found]

    req = device.lower()
    if req == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if req in {"mps", "mlx"} and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        return
    try:
        dst.symlink_to(src, target_is_directory=src.is_dir())
    except OSError:
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)


def _prepare_heartmula_ckpt_root(model_dir: Path) -> Path:
    """Ensure HeartMuLaGen tokenizer/config + HeartCodec-oss + HeartMuLa-oss-3B layout exists."""
    if (model_dir / "HeartCodec-oss").is_dir() and (model_dir / "HeartMuLa-oss-3B").is_dir():
        return model_dir

    from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

    data_dir = Path(os.environ.get("VOICE_STUDIO_DATA_DIR") or Path.home() / ".voice-studio")
    ckpt_root = data_dir / "heartmula_ckpt"
    ckpt_root.mkdir(parents=True, exist_ok=True)

    # 1. Core HeartMuLa-oss-3B weights from user's downloaded HF repo
    _link_or_copy(model_dir, ckpt_root / "HeartMuLa-oss-3B")

    # 2. Gen config & tokenizer from HeartMuLa/HeartMuLaGen
    if not (ckpt_root / "tokenizer.json").is_file():
        gen_dir = Path(snapshot_download(repo_id="HeartMuLa/HeartMuLaGen", cache_dir=os.environ.get("HF_HOME")))
        for fname in ("gen_config.json", "tokenizer.json"):
            candidate = gen_dir / fname
            if candidate.is_file():
                _link_or_copy(candidate, ckpt_root / fname)

    # 3. Codec weights from HeartMuLa/HeartCodec-oss
    if not (ckpt_root / "HeartCodec-oss").exists():
        codec_dir = Path(
            snapshot_download(repo_id="HeartMuLa/HeartCodec-oss", cache_dir=os.environ.get("HF_HOME"))
        )
        _link_or_copy(codec_dir, ckpt_root / "HeartCodec-oss")

    return ckpt_root


class Adapter(BaseMusicAdapter):
    """Adapter wrapping `heartlib.HeartMuLaGenPipeline` for 48kHz vocal/BGM songs."""

    def __init__(self) -> None:
        self._pipeline: Any = None
        self._device: Any = None

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        import torch  # type: ignore[import-not-found]
        from heartlib import HeartMuLaGenPipeline  # type: ignore[import-not-found]

        torch_dev = _resolve_torch_device(device)
        dtype = torch.bfloat16 if torch_dev.type == "cuda" else torch.float32
        ckpt_root = _prepare_heartmula_ckpt_root(Path(model_dir))

        self._pipeline = HeartMuLaGenPipeline.from_pretrained(
            pretrained_path=str(ckpt_root),
            device=torch_dev,
            dtype=dtype,
            version="3B",
        )
        self._device = torch_dev

    def generate_music(self, req: MusicGenerationRequest) -> MusicGenerationResult:
        if self._pipeline is None:
            raise RuntimeError("HeartMuLa model is not loaded")

        import numpy as np  # type: ignore[import-not-found]
        import soundfile as sf  # type: ignore[import-not-found]

        tags = req.style_tags.strip() or req.prompt.strip() or "pop, melodic"
        lyrics = "[Instrumental]" if req.instrumental else (req.lyrics.strip() or f"[Verse]\n{req.prompt.strip()}")

        call_sig = inspect.signature(self._pipeline).parameters
        raw_kwargs: dict[str, Any] = {
            "tags": tags,
            "lyrics": lyrics,
            "cfg_scale": 1.5,
            "max_duration": float(req.duration_sec),
        }
        filtered = {k: v for k, v in raw_kwargs.items() if k in call_sig}
        audio_out = self._pipeline(**filtered)

        if hasattr(audio_out, "detach"):
            arr = audio_out.detach().cpu().numpy()
        else:
            arr = np.asarray(audio_out, dtype=np.float32)
        arr = np.squeeze(arr).astype(np.float32)
        if arr.ndim == 2 and arr.shape[0] <= 2 and arr.shape[1] > arr.shape[0]:
            arr = arr.T
        arr = np.clip(arr, -1.0, 1.0)

        sr = 48000
        out_path = Path(req.output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), arr, sr, subtype="PCM_16")
        n_frames = arr.shape[0] if arr.ndim >= 1 else len(arr)
        dur = round(float(n_frames / max(sr, 1)), 3)
        return MusicGenerationResult(
            audio_path=str(out_path),
            sample_rate=sr,
            duration_sec=dur,
            seed=req.seed,
            lyrics=lyrics,
            style_tags=tags,
        )

    def unload(self) -> None:
        self._pipeline = None
        gc.collect()
