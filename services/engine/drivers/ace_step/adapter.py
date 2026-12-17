"""ACE-Step 1.5 isolated music generation driver (Create / Cover / Repaint)."""

from __future__ import annotations

import contextlib
import dataclasses
import gc
import inspect
import os
import shutil
import subprocess
import tempfile
import wave
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from voice_studio_sdk import BaseMusicAdapter, MusicGenerationRequest, MusicGenerationResult


def _cleanup_workspace(
    ckpt_link: Path | None,
    tmp_dir: tempfile.TemporaryDirectory[str] | None,
) -> None:
    """Remove only the workspace link/junction and temp dir without touching `model_dir`."""
    if ckpt_link is not None:
        with contextlib.suppress(OSError):
            if ckpt_link.is_symlink():
                ckpt_link.unlink()
            elif ckpt_link.exists():
                # On Windows an NTFS junction must be unlinked via rmdir before tmp cleanup.
                ckpt_link.rmdir()
    if tmp_dir is not None:
        with contextlib.suppress(OSError):
            tmp_dir.cleanup()


def _prepare_project_root(
    model_dir: Path,
) -> tuple[Path, Path, Path | None, tempfile.TemporaryDirectory[str] | None]:
    """Ensure `<project_root>/checkpoints` exists so `acestep` uses local weights without re-downloading."""
    checkpoints_subdir = model_dir / "checkpoints"
    if checkpoints_subdir.is_dir():
        return model_dir, checkpoints_subdir, None, None

    tmp_dir: tempfile.TemporaryDirectory[str] = tempfile.TemporaryDirectory(prefix="acestep_root_")
    project_root = Path(tmp_dir.name)
    ckpt_link = project_root / "checkpoints"
    try:
        try:
            os.symlink(str(model_dir), str(ckpt_link), target_is_directory=True)
        except OSError:
            if os.name == "nt":
                subprocess.run(
                    ["cmd", "/c", "mklink", "/J", str(ckpt_link), str(model_dir)],
                    check=True,
                    capture_output=True,
                )
            else:
                raise
    except Exception:
        _cleanup_workspace(ckpt_link, tmp_dir)
        raise
    return project_root, ckpt_link, ckpt_link, tmp_dir


def _resolve_checkpoint_layout(model_dir: Path) -> tuple[Path, str, str | None]:
    """Locate checkpoints directory, DiT config subdir, and optional 5Hz-LM model dir."""
    ckpt_root = model_dir / "checkpoints" if (model_dir / "checkpoints").is_dir() else model_dir
    dirs = [d.name for d in ckpt_root.iterdir() if d.is_dir()] if ckpt_root.is_dir() else []

    dit_priority = (
        "acestep-v15-turbo",
        "acestep-v15-sft",
        "acestep-v15-base",
        "acestep-v15-xl-turbo",
        "acestep-v15-xl-sft",
    )
    dit_name = next((c for c in dit_priority if c in dirs), None)
    if dit_name is None:
        dit_name = next((d for d in dirs if "v15" in d.lower() or "dit" in d.lower()), "acestep-v15-turbo")

    lm_priority = ("acestep-5Hz-lm-1.7B", "acestep-5Hz-lm-0.6B", "acestep-5Hz-lm-4B")
    lm_name = next((c for c in lm_priority if c in dirs), None)
    if lm_name is None:
        lm_name = next((d for d in dirs if "5hz-lm" in d.lower() or "lm-" in d.lower()), None)

    return ckpt_root, dit_name, lm_name


def _filter_supported_kwargs(target: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Filter kwargs against dataclass fields or __init__ signature for forward compatibility."""
    if dataclasses.is_dataclass(target):
        valid = {f.name for f in dataclasses.fields(target)}
    else:
        valid = set(inspect.signature(target).parameters.keys())
    return {k: v for k, v in kwargs.items() if k in valid and v is not None}


@contextlib.contextmanager
def _temp_env(overrides: dict[str, str]) -> Iterator[None]:
    """Temporarily set environment variables and restore prior state on exit."""
    previous = {key: os.environ.get(key) for key in overrides}
    os.environ.update(overrides)
    try:
        yield
    finally:
        for key, prev_val in previous.items():
            if prev_val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev_val


def _check_init_result(res: Any, label: str) -> None:
    """Raise RuntimeError if an ACE-Step initializer returns `(msg, False)`."""
    if isinstance(res, tuple) and len(res) >= 2 and res[1] is False:
        raise RuntimeError(f"ACE-Step {label} initialization failed: {res[0]}")


def _probe_wav_meta(path: Path) -> tuple[int, float]:
    with wave.open(str(path), "rb") as wf:
        sr = int(wf.getframerate() or 44100)
        dur = float(wf.getnframes() / max(sr, 1))
    return sr, round(dur, 3)


def _save_as_pcm16_wav(src_audio: Path, dst_wav: Path) -> tuple[int, float]:
    import numpy as np  # type: ignore[import-not-found]
    import soundfile as sf  # type: ignore[import-not-found]

    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    if src_audio.suffix.lower() == ".wav":
        info = sf.info(str(src_audio))
        if "PCM_16" in str(info.subtype):
            if src_audio.resolve() != dst_wav.resolve():
                shutil.copy2(src_audio, dst_wav)
            return int(info.samplerate), round(float(info.duration), 3)

    data, sr = sf.read(str(src_audio), dtype="float32", always_2d=False)
    arr = np.clip(np.asarray(data, dtype=np.float32), -1.0, 1.0)
    sf.write(str(dst_wav), arr, int(sr), subtype="PCM_16")
    return _probe_wav_meta(dst_wav)


class Adapter(BaseMusicAdapter):
    """Adapter wrapping ACE-Step 1.5 DiT + 5Hz-LM planner."""

    def __init__(self) -> None:
        self._dit: Any = None
        self._lm: Any = None
        self._device: str = "cpu"
        self._model_dir: str = ""
        self._ckpt_link: Path | None = None
        self._workspace_dir: tempfile.TemporaryDirectory[str] | None = None

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        _cleanup_workspace(self._ckpt_link, self._workspace_dir)
        self._ckpt_link = None
        self._workspace_dir = None

        root = Path(model_dir)
        project_root, ckpt_root, ckpt_link, tmp_dir = _prepare_project_root(root)
        self._ckpt_link = ckpt_link
        self._workspace_dir = tmp_dir
        torch_device = "mps" if device == "mlx" else device

        try:
            _, dit_config, lm_model_name = _resolve_checkpoint_layout(project_root)
            os.environ["ACESTEP_PROJECT_ROOT"] = str(project_root)
            os.environ["ACESTEP_CHECKPOINT_DIR"] = str(ckpt_root)

            has_local_core = (ckpt_root / dit_config).is_dir() and (ckpt_root / "vae").is_dir()
            offline_ctx = (
                _temp_env({"HF_HUB_OFFLINE": "1"}) if has_local_core else contextlib.nullcontext()
            )
            with offline_ctx:
                from acestep.handler import AceStepHandler  # type: ignore[import-not-found]
                from acestep.llm_inference import LLMHandler  # type: ignore[import-not-found]

                dit = AceStepHandler()
                init_kwargs = _filter_supported_kwargs(
                    dit.initialize_service,
                    {
                        "project_root": str(project_root),
                        "checkpoint_dir": str(ckpt_root),
                        "config_path": dit_config,
                        "device": torch_device,
                        "use_flash_attention": False,
                        "offload_to_cpu": torch_device == "cpu",
                    },
                )
                dit_res = dit.initialize_service(**init_kwargs)
                _check_init_result(dit_res, "DiT")
                self._dit = dit

                if lm_model_name:
                    lm = LLMHandler()
                    lm_backend = "mlx" if device == "mlx" else "pt"
                    lm_kwargs = _filter_supported_kwargs(
                        lm.initialize,
                        {
                            "checkpoint_dir": str(ckpt_root),
                            "lm_model_path": lm_model_name,
                            "backend": lm_backend,
                            "device": torch_device,
                            "offload_to_cpu": torch_device == "cpu",
                        },
                    )
                    lm_res = lm.initialize(**lm_kwargs)
                    _check_init_result(lm_res, "5Hz-LM")
                    self._lm = lm
                else:
                    self._lm = None

            self._device = device
            self._model_dir = model_dir
        except Exception:
            _cleanup_workspace(self._ckpt_link, self._workspace_dir)
            self._ckpt_link = None
            self._workspace_dir = None
            raise

    def generate_music(self, req: MusicGenerationRequest) -> MusicGenerationResult:
        if self._dit is None:
            raise RuntimeError("ACE-Step model is not loaded")

        from acestep.inference import (  # type: ignore[import-not-found]
            GenerationConfig,
            GenerationParams,
        )
        from acestep.inference import (  # type: ignore[import-not-found]
            generate_music as run_acestep_generate,
        )

        task_map = {
            "create": "text2music",
            "cover": "cover",
            "repaint": "repaint",
        }
        task_type = task_map[req.mode]
        caption = req.style_tags.strip() or req.prompt.strip()
        lyrics = "[Instrumental]" if req.instrumental else req.lyrics.strip()
        use_lm = self._lm is not None and (
            not req.lyrics.strip() and not req.instrumental and bool(req.prompt.strip())
        )

        raw_params: dict[str, Any] = {
            "task_type": task_type,
            "caption": caption,
            "lyrics": lyrics,
            "instrumental": req.instrumental,
            "vocal_language": req.language or "unknown",
            "bpm": req.bpm,
            "keyscale": req.musical_key or "",
            "duration": float(req.duration_sec),
            "seed": req.seed if req.seed is not None else -1,
            "thinking": use_lm,
            "use_cot_caption": use_lm,
            "use_cot_metas": use_lm,
            "src_audio": req.source_audio_path,
            "audio_cover_strength": float(req.cover_strength),
            "repainting_start": req.repaint_start_sec,
            "repainting_end": req.repaint_end_sec,
        }
        params = GenerationParams(**_filter_supported_kwargs(GenerationParams, raw_params))

        raw_cfg: dict[str, Any] = {
            "batch_size": 1,
            "audio_format": "wav",
            "use_random_seed": req.seed is None,
            "seeds": [req.seed] if req.seed is not None else None,
        }
        gen_cfg = GenerationConfig(**_filter_supported_kwargs(GenerationConfig, raw_cfg))

        out_path = Path(req.output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="acestep_out_") as tmp_dir:
            result = run_acestep_generate(
                self._dit,
                self._lm,
                params,
                gen_cfg,
                save_dir=tmp_dir,
            )
            if not getattr(result, "success", True):
                raise RuntimeError(str(getattr(result, "error", "ACE-Step generation failed")))

            audios = getattr(result, "audios", None) or []
            if not audios:
                raise RuntimeError("ACE-Step produced no output audio")
            first_audio = audios[0]
            generated_path = Path(
                first_audio["path"] if isinstance(first_audio, dict) else str(first_audio)
            )
            if not generated_path.is_file():
                raise RuntimeError(f"ACE-Step output file missing: {generated_path}")

            sr, dur = _save_as_pcm16_wav(generated_path, out_path)
            meta = first_audio if isinstance(first_audio, dict) else {}
            extra_meta = meta.get("params") if isinstance(meta.get("params"), dict) else {}

            resolved_seed = meta.get("seed", req.seed)
            if isinstance(resolved_seed, float):
                resolved_seed = int(resolved_seed)

            return MusicGenerationResult(
                audio_path=str(out_path),
                sample_rate=sr,
                duration_sec=dur,
                seed=resolved_seed if isinstance(resolved_seed, int) else None,
                lyrics=str(extra_meta.get("lyrics") or meta.get("lyrics") or lyrics),
                style_tags=str(extra_meta.get("caption") or meta.get("caption") or caption),
                bpm=extra_meta.get("bpm") or req.bpm,
                musical_key=str(extra_meta.get("keyscale") or req.musical_key or "") or None,
            )

    def unload(self) -> None:
        self._dit = None
        self._lm = None
        _cleanup_workspace(self._ckpt_link, self._workspace_dir)
        self._ckpt_link = None
        self._workspace_dir = None
        gc.collect()
