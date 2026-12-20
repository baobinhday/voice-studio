"""Amphion Vevo 1.5 / VevoSing isolated zero-shot Singing Voice Conversion driver."""

from __future__ import annotations

import contextlib
import gc
import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from voice_studio_sdk import BaseSVCAdapter, VoiceConversionRequest, VoiceConversionResult

AMPHION_REPO_URL = "https://github.com/open-mmlab/Amphion.git"

logger = logging.getLogger(__name__)


def _clear_torch_memory() -> None:
    """Collect Python garbage and release cached PyTorch CUDA/MPS buffers."""
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    with contextlib.suppress(Exception):
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None and cuda.is_available():
            cuda.empty_cache()
    with contextlib.suppress(Exception):
        backends = getattr(torch_mod, "backends", None)
        mps_backend = getattr(backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available() and hasattr(torch_mod, "mps"):
            torch_mod.mps.empty_cache()


def _is_oom_error(exc_or_msg: Any) -> bool:
    """Return True when an error indicates CUDA/MPS/ROCm or host memory exhaustion."""
    msg = str(exc_or_msg).lower()
    return (
        "out of memory" in msg
        or "mps backend out of memory" in msg
        or "cuda out of memory" in msg
        or "hip out of memory" in msg
    )


def _is_mps_unsupported_error(exc_or_msg: Any) -> bool:
    """Return True when an error indicates an unsupported MPS operation or dtype."""
    msg = str(exc_or_msg).lower()
    return (
        "mps" in msg
        or "not implemented" in msg
        or "float64" in msg
        or "sparse" in msg
    )


@contextlib.contextmanager
def _pushd(target: Path):
    """Temporarily change working directory (Python 3.10 compatible)."""
    prev_cwd = os.getcwd()
    os.chdir(target)
    try:
        yield
    finally:
        os.chdir(prev_cwd)


def _resolve_torch_device(device: str) -> Any:
    import torch  # type: ignore[import-not-found]

    req = device.lower()
    if req == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if req in {"mps", "mlx"} and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _ensure_amphion_repo() -> Path:
    data_dir = Path(os.environ.get("VOICE_STUDIO_DATA_DIR") or Path.home() / ".voice-studio")
    repo_dir = data_dir / "runtime_repos" / "Amphion"
    vevo_utils = repo_dir / "models" / "svc" / "vevosing" / "vevosing_utils.py"
    if not vevo_utils.is_file():
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", AMPHION_REPO_URL, str(repo_dir)],
            check=True,
            capture_output=True,
            text=True,
        )
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    return repo_dir


def _ensure_vevo_checkpoints(model_dir: Path, repo_id: str) -> tuple[Path, Path, Path]:
    """Locate Vevo1.5 content-style tokenizer, flow-matching DiT, and vocoder checkpoints."""
    from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

    tok_rel = "tokenizer/contentstyle_fvq16384_12.5hz"
    fmt_rel = "acoustic_modeling/fm_emilia101k_singnet7k"
    voc_rel = "acoustic_modeling/Vocoder"

    if not (model_dir / tok_rel).exists():
        downloaded = Path(
            snapshot_download(
                repo_id=repo_id,
                cache_dir=os.environ.get("HF_HOME"),
                allow_patterns=[f"{tok_rel}/*", f"{fmt_rel}/*", f"{voc_rel}/*"],
            )
        )
        return downloaded / tok_rel, downloaded / fmt_rel, downloaded / voc_rel
    return model_dir / tok_rel, model_dir / fmt_rel, model_dir / voc_rel


class Adapter(BaseSVCAdapter):
    """Adapter wrapping OpenMMLab Amphion Vevo1.5 (`VevosingInferencePipeline`)."""

    def __init__(self) -> None:
        self._pipeline: Any = None
        self._save_audio: Any = None
        self._device: Any = None

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        repo_dir = _ensure_amphion_repo()
        import torch  # type: ignore[import-not-found]
        from models.svc.vevosing.vevosing_utils import (  # type: ignore[import-not-found]
            VevosingInferencePipeline,
            save_audio,
        )

        torch_dev = _resolve_torch_device(device)
        repo_id = str(config.get("hf_repo_id") or "amphion/Vevo1.5")
        tok_dir, fmt_dir, voc_dir = _ensure_vevo_checkpoints(Path(model_dir), repo_id)

        cfg_root = repo_dir / "models" / "svc" / "vevosing" / "config"
        init_kwargs = {
            "content_style_tokenizer_ckpt_path": str(tok_dir),
            "fmt_cfg_path": str(cfg_root / "fm_emilia101k_singnet7k.json"),
            "fmt_ckpt_path": str(fmt_dir),
            "vocoder_cfg_path": str(cfg_root / "vocoder.json"),
            "vocoder_ckpt_path": str(voc_dir),
        }
        try:
            with _pushd(repo_dir):
                self._pipeline = VevosingInferencePipeline(**init_kwargs, device=torch_dev)
            self._device = torch_dev
        except Exception as exc:
            should_fallback_cpu = (
                torch_dev.type in {"cuda", "mps"} and _is_oom_error(exc)
            ) or (torch_dev.type == "mps" and _is_mps_unsupported_error(exc))
            if should_fallback_cpu:
                reason = "out of memory" if _is_oom_error(exc) else "unsupported MPS op"
                logger.warning(
                    "Amphion Vevo %s %s during load; retrying on CPU: %s",
                    torch_dev.type.upper(),
                    reason,
                    exc,
                )
                _clear_torch_memory()
                cpu_dev = torch.device("cpu")
                with _pushd(repo_dir):
                    self._pipeline = VevosingInferencePipeline(**init_kwargs, device=cpu_dev)
                self._device = cpu_dev
            else:
                raise
        self._save_audio = save_audio
        _clear_torch_memory()

    def convert_voice(self, req: VoiceConversionRequest) -> VoiceConversionResult:
        if self._pipeline is None:
            raise RuntimeError("Amphion Vevo 1.5 model is not loaded")

        import numpy as np  # type: ignore[import-not-found]
        import soundfile as sf  # type: ignore[import-not-found]
        import torch  # type: ignore[import-not-found]

        out_path = Path(req.output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        src_path = req.source_audio_path

        try:
            with tempfile.TemporaryDirectory(prefix="vevo_svc_") as tmp_dir:
                if int(req.pitch_shift) != 0:
                    import librosa  # type: ignore[import-not-found]

                    y, sr_in = librosa.load(src_path, sr=None, mono=True)
                    shifted = librosa.effects.pitch_shift(y, sr=sr_in, n_steps=float(req.pitch_shift))
                    shifted_path = Path(tmp_dir) / "shifted_src.wav"
                    sf.write(
                        str(shifted_path),
                        np.clip(shifted, -1.0, 1.0),
                        int(sr_in),
                        subtype="PCM_16",
                    )
                    src_path = str(shifted_path)

                with torch.inference_mode():
                    gen_audio = self._pipeline.inference_fm(
                        src_wav_path=src_path,
                        timbre_ref_wav_path=req.target_voice_path,
                        flow_matching_steps=int(req.diffusion_steps),
                    )
                # Write directly via soundfile (with Amphion's -25 dB RMS normalization)
                # to avoid torchaudio>=2.9 requiring TorchCodec for torchaudio.save.
                if hasattr(gen_audio, "detach"):
                    arr = gen_audio.detach().cpu().float().numpy().squeeze()
                else:
                    arr = np.asarray(gen_audio, dtype=np.float32).squeeze()
                rms = float(np.sqrt(np.mean(arr**2))) if arr.size else 0.0
                if rms > 1e-8:
                    current_db = 20.0 * float(np.log10(rms + 1e-9))
                    arr = arr * (10.0 ** ((-25.0 - current_db) / 20.0))
                sf.write(str(out_path), np.clip(arr, -1.0, 1.0), 24000, subtype="PCM_16")

            info = sf.info(str(out_path))
            return VoiceConversionResult(
                audio_path=str(out_path),
                sample_rate=int(info.samplerate),
                duration_sec=round(float(info.duration), 3),
            )
        finally:
            _clear_torch_memory()

    def unload(self) -> None:
        self._pipeline = None
        self._save_audio = None
        self._device = None
        _clear_torch_memory()
