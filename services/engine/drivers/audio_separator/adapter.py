"""Audio Separator isolated stem separation driver (BS-RoFormer SOTA + HTDemucs 4-stem)."""

from __future__ import annotations

import contextlib
import gc
import shutil
import sys
import wave
from pathlib import Path
from typing import Any

from voice_studio_sdk import BaseStemAdapter, StemSeparationRequest, StemSeparationResult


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

DEFAULT_2STEM_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
DEFAULT_4STEM_MODEL = "htdemucs_ft.yaml"

_STEM_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("vocals", ("(vocals)", "_vocals.", "(vocal)")),
    ("instrumental", ("(instrumental)", "_instrumental.", "(no_vocals)")),
    ("drums", ("(drums)", "_drums.")),
    ("bass", ("(bass)", "_bass.")),
    ("other", ("(other)", "_other.")),
)


def _find_local_model_filename(model_dir: Path, stems: int) -> str | None:
    if not model_dir.is_dir():
        return None
    if stems == 4:
        match = next(
            (p.name for p in sorted(model_dir.rglob("*.yaml")) if "demucs" in p.name.lower()),
            None,
        )
        return match
    match = next(
        (
            p.name
            for p in sorted(model_dir.rglob("*"))
            if p.is_file()
            and p.suffix.lower() in {".ckpt", ".onnx"}
            and "roformer" in p.name.lower()
        ),
        None,
    )
    return match


def _probe_wav_meta(path: Path) -> tuple[int, float]:
    with wave.open(str(path), "rb") as wf:
        sr = int(wf.getframerate() or 44100)
        dur = float(wf.getnframes() / max(sr, 1))
    return sr, round(dur, 3)


def _classify_stem_key(filename: str) -> str | None:
    lowered = filename.lower()
    for stem_key, tokens in _STEM_PATTERNS:
        if any(tok in lowered for tok in tokens):
            return stem_key
    return None


class Adapter(BaseStemAdapter):
    """Adapter wrapping `audio-separator` for BS-RoFormer 2-stem and HTDemucs 4-stem splitting."""

    def __init__(self) -> None:
        self._model_dir: str = ""
        self._loaded_filenames: set[str] = set()

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        import audio_separator.separator  # noqa: F401 - verify package availability

        self._model_dir = model_dir
        self._loaded_filenames.clear()

    def separate_stems(self, req: StemSeparationRequest) -> StemSeparationResult:
        if not self._model_dir:
            raise RuntimeError("Audio Separator driver is not loaded")

        from audio_separator.separator import Separator  # type: ignore[import-not-found]

        out_dir = Path(req.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        model_root = Path(self._model_dir)
        model_filename = _find_local_model_filename(model_root, req.stems) or (
            DEFAULT_4STEM_MODEL if req.stems == 4 else DEFAULT_2STEM_MODEL
        )

        separator: Any = None
        try:
            separator = Separator(
                model_file_dir=self._model_dir,
                output_dir=str(out_dir),
                output_format="WAV",
            )
            separator.load_model(model_filename=model_filename)
            self._loaded_filenames.add(model_filename)
            raw_outputs = separator.separate(req.audio_path)

            canonical_stems: dict[str, str] = {}
            sr = 44100
            dur = 0.0
            for raw_item in raw_outputs:
                raw_path = Path(raw_item)
                if not raw_path.is_absolute():
                    raw_path = out_dir / raw_path.name
                if not raw_path.is_file():
                    continue

                stem_key = _classify_stem_key(raw_path.name) or raw_path.stem.lower()
                target_path = out_dir / f"{stem_key}.wav"
                if raw_path.resolve() != target_path.resolve():
                    shutil.move(str(raw_path), str(target_path))
                canonical_stems[stem_key] = str(target_path)
                if dur <= 0.0:
                    sr, dur = _probe_wav_meta(target_path)

            if not canonical_stems:
                raise RuntimeError("Audio Separator produced no stem files")

            return StemSeparationResult(
                stems=canonical_stems,
                sample_rate=sr,
                duration_sec=dur,
            )
        finally:
            separator = None
            _clear_torch_memory()

    def unload(self) -> None:
        self._model_dir = ""
        self._loaded_filenames.clear()
        _clear_torch_memory()
