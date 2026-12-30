"""ACE-Step 1.5 isolated music generation driver (Create / Cover / Repaint)."""

from __future__ import annotations

import contextlib
import dataclasses
import gc
import inspect
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import wave
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from voice_studio_sdk import BaseMusicAdapter, MusicGenerationRequest, MusicGenerationResult

logger = logging.getLogger(__name__)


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


def _resolve_checkpoint_layout(
    model_dir: Path,
    *,
    low_memory: bool = False,
) -> tuple[Path, str, str | None]:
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

    lm_priority = (
        ("acestep-5Hz-lm-0.6B", "acestep-5Hz-lm-1.7B", "acestep-5Hz-lm-4B")
        if low_memory
        else ("acestep-5Hz-lm-1.7B", "acestep-5Hz-lm-0.6B", "acestep-5Hz-lm-4B")
    )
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


def _detect_total_ram_bytes() -> int:
    """Return physical system RAM in bytes without requiring third-party deps."""
    if hasattr(os, "sysconf"):
        with contextlib.suppress(OSError, ValueError):
            return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    with contextlib.suppress(ImportError, OSError):
        import psutil  # type: ignore[import-not-found]

        return int(psutil.virtual_memory().total)
    return 0


def _detect_cuda_vram_bytes() -> int:
    """Return primary NVIDIA/ROCm GPU VRAM in bytes, or 0 when unavailable."""
    with contextlib.suppress(ImportError, RuntimeError, OSError, AttributeError):
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            return int(torch.cuda.get_device_properties(0).total_memory)
    return 0


def _select_torch_dtype(torch_device: str) -> str:
    """Pick optimal dtype per accelerator (bf16 on MPS/Ampere+, fp16 on older CUDA, fp32 on CPU)."""
    if torch_device == "mps":
        return "bfloat16"
    if torch_device == "cuda":
        with contextlib.suppress(ImportError, RuntimeError, AttributeError):
            import torch  # type: ignore[import-not-found]

            is_bf16 = getattr(torch.cuda, "is_bf16_supported", None)
            if callable(is_bf16) and not is_bf16():
                return "float16"
        return "bfloat16"
    return "float32"


def _clear_torch_memory() -> None:
    """Collect Python garbage and release cached PyTorch MPS/CUDA and MLX buffers."""
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        with contextlib.suppress(Exception):
            backends = getattr(torch_mod, "backends", None)
            mps_backend = getattr(backends, "mps", None)
            if mps_backend is not None and mps_backend.is_available() and hasattr(torch_mod, "mps"):
                torch_mod.mps.empty_cache()
        with contextlib.suppress(Exception):
            cuda = getattr(torch_mod, "cuda", None)
            if cuda is not None and cuda.is_available():
                cuda.empty_cache()
    mlx_core = sys.modules.get("mlx.core")
    if mlx_core is not None:
        with contextlib.suppress(Exception):
            if hasattr(mlx_core, "clear_cache"):
                mlx_core.clear_cache()
            elif hasattr(mlx_core, "metal") and hasattr(mlx_core.metal, "clear_cache"):
                mlx_core.metal.clear_cache()


def _is_oom_error(exc_or_msg: Any) -> bool:
    """Return True when an error indicates MPS/CUDA/ROCm or host memory exhaustion."""
    msg = str(exc_or_msg).lower()
    return (
        "out of memory" in msg
        or "mps backend out of memory" in msg
        or "cuda out of memory" in msg
        or "hip out of memory" in msg
    )


def _is_cuda_arch_error(exc_or_msg: Any) -> bool:
    """Return True when the installed PyTorch wheel lacks kernels for the active CUDA GPU."""
    msg = str(exc_or_msg).lower()
    return (
        "no kernel image is available" in msg
        or "not compatible with the current pytorch installation" in msg
        or ("cuda capability" in msg and "not supported" in msg)
    )


def _is_mps_bf16_error(exc_or_msg: Any) -> bool:
    """Return True when an error indicates MPS bfloat16 incompatibility or numeric overflow."""
    msg = str(exc_or_msg).lower()
    return (
        "nan or inf latents" in msg
        or "not implemented for 'bfloat16'" in msg
        or "bfloat16" in msg
        or "zero latents" in msg
    )


_TAG_ONLY_LINE_RE = re.compile(r"^\s*\[([^\]]+)\]\s*$")
_AUDIO_CODE_TOKEN_RE = re.compile(r"<\|audio_code_\d+\|>")


def _normalize_lyrics_tags(lyrics: str) -> str:
    """Collapse consecutive standalone `[Tag]` lines into ACE-Step `[Main - Sub1, Sub2]` headers."""
    out_lines: list[str] = []
    pending_tags: list[str] = []

    def _flush_tags() -> None:
        if not pending_tags:
            return
        if len(pending_tags) == 1:
            out_lines.append(f"[{pending_tags[0]}]")
        else:
            out_lines.append(f"[{pending_tags[0]} - {', '.join(pending_tags[1:])}]")
        pending_tags.clear()

    for line in lyrics.splitlines():
        match = _TAG_ONLY_LINE_RE.match(line)
        if match:
            inner = match.group(1).strip()
            if inner:
                pending_tags.append(inner)
            continue
        _flush_tags()
        out_lines.append(line)

    _flush_tags()
    return "\n".join(out_lines)


def _trim_audio_codes(audio_codes: str, max_codes: int) -> tuple[str, int]:
    """Trim 5Hz audio code string to at most `max_codes` tokens."""
    if not audio_codes or not audio_codes.strip():
        return "", 0
    tokens = _AUDIO_CODE_TOKEN_RE.findall(audio_codes)
    if tokens:
        if max_codes > 0 and len(tokens) > max_codes:
            tokens = tokens[:max_codes]
        return "".join(tokens), len(tokens)
    parts = audio_codes.split()
    if max_codes > 0 and len(parts) > max_codes:
        parts = parts[:max_codes]
    return " ".join(parts), len(parts)


def _cap_mlx_cache(limit_bytes: int = 256 * 1024 * 1024) -> None:
    """Limit MLX buffer cache growth to avoid excessive Metal memory retention."""
    with contextlib.suppress(ImportError, AttributeError, RuntimeError):
        import mlx.core as mx  # type: ignore[import-not-found]

        if hasattr(mx, "set_cache_limit"):
            mx.set_cache_limit(limit_bytes)


def _make_handler_instance(handler_cls: Any, target_device: str, dtype: str) -> Any:
    """Instantiate AceStepHandler, forcing MPS bfloat16 before DiT/text/silence loading."""
    if (
        target_device == "mps"
        and dtype == "bfloat16"
        and isinstance(handler_cls, type)
        and hasattr(handler_cls, "_load_main_model_from_checkpoint")
    ):

        class _MpsBf16AceStepHandler(handler_cls):  # type: ignore[valid-type, misc]
            def _load_main_model_from_checkpoint(self, *args: Any, **kwargs: Any) -> Any:
                import torch  # type: ignore[import-not-found]

                # Override initialize_service()'s hardcoded float32 on MPS before loading weights.
                self.dtype = torch.bfloat16
                return super()._load_main_model_from_checkpoint(*args, **kwargs)

        return _MpsBf16AceStepHandler()
    return handler_cls()


def _probe_wav_meta(path: Path) -> tuple[int, float]:
    with wave.open(str(path), "rb") as wf:
        sr = int(wf.getframerate() or 44100)
        dur = float(wf.getnframes() / max(sr, 1))
    return sr, round(dur, 3)


def _save_as_pcm16_wav(src_audio: Path, dst_wav: Path) -> tuple[int, float]:
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    if src_audio.suffix.lower() == ".wav":
        with contextlib.suppress(wave.Error, OSError, EOFError), wave.open(str(src_audio), "rb") as wf:
            if wf.getsampwidth() == 2 and wf.getcomptype() == "NONE":
                sr = int(wf.getframerate() or 44100)
                dur = round(float(wf.getnframes() / max(sr, 1)), 3)
                if src_audio.resolve() != dst_wav.resolve():
                    shutil.copy2(src_audio, dst_wav)
                return sr, dur

    import numpy as np  # type: ignore[import-not-found]
    import soundfile as sf  # type: ignore[import-not-found]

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
    """Adapter wrapping ACE-Step 1.5 DiT + on-demand 5Hz-LM planner."""

    def __init__(self) -> None:
        self._dit: Any = None
        self._lm: Any = None
        self._device: str = "cpu"
        self._model_dir: str = ""
        self._ckpt_link: Path | None = None
        self._workspace_dir: tempfile.TemporaryDirectory[str] | None = None
        self._project_root: Path | None = None
        self._ckpt_root: Path | None = None
        self._dit_config: str = "acestep-v15-turbo"
        self._lm_model_name: str | None = None
        self._low_memory: bool = False
        self._effective_torch_device: str = "cpu"
        self._effective_dtype: str = "float32"
        self._offload_to_cpu: bool = False
        self._offload_dit_to_cpu: bool = False

    def _init_dit(
        self,
        target_device: str,
        offload_to_cpu: bool,
        offload_dit_to_cpu: bool,
        dtype: str,
    ) -> Any:
        """Instantiate and initialize AceStepHandler with offline cache enforcement."""
        if self._project_root is None or self._ckpt_root is None:
            raise RuntimeError("ACE-Step project workspace is not initialized")

        has_local_core = (
            (self._ckpt_root / self._dit_config).is_dir() and (self._ckpt_root / "vae").is_dir()
        )
        offline_ctx = (
            _temp_env({"HF_HUB_OFFLINE": "1"}) if has_local_core else contextlib.nullcontext()
        )
        os.environ["ACESTEP_DTYPE"] = dtype
        with offline_ctx:
            from acestep.handler import AceStepHandler  # type: ignore[import-not-found]

            handler = _make_handler_instance(AceStepHandler, target_device, dtype)
            init_kwargs = _filter_supported_kwargs(
                handler.initialize_service,
                {
                    "project_root": str(self._project_root),
                    "checkpoint_dir": str(self._ckpt_root),
                    "config_path": self._dit_config,
                    "device": target_device,
                    "dtype": dtype,
                    "use_flash_attention": False,
                    "compile_model": False,
                    "offload_to_cpu": offload_to_cpu,
                    "offload_dit_to_cpu": offload_dit_to_cpu,
                    "use_mlx_dit": False,
                },
            )
            res = handler.initialize_service(**init_kwargs)
            _check_init_result(res, "DiT")
            return handler

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        _cleanup_workspace(self._ckpt_link, self._workspace_dir)
        self._ckpt_link = None
        self._workspace_dir = None

        root = Path(model_dir)
        project_root, ckpt_root, ckpt_link, tmp_dir = _prepare_project_root(root)
        self._ckpt_link = ckpt_link
        self._workspace_dir = tmp_dir
        torch_device = "mps" if device == "mlx" else device
        target_dtype = _select_torch_dtype(torch_device)
        total_ram_bytes = _detect_total_ram_bytes()
        total_ram_gib = total_ram_bytes / (1024**3) if total_ram_bytes > 0 else 0.0
        total_vram_bytes = _detect_cuda_vram_bytes() if torch_device == "cuda" else 0
        total_vram_gib = total_vram_bytes / (1024**3) if total_vram_bytes > 0 else 0.0
        low_memory = (
            (total_ram_gib > 0.0 and total_ram_gib <= 32.0)
            or (total_vram_gib > 0.0 and total_vram_gib <= 16.0)
            or device == "cpu"
        )
        offload_to_cpu = low_memory
        offload_dit_to_cpu = (
            (total_ram_gib > 0.0 and total_ram_gib <= 18.0)
            or (total_vram_gib > 0.0 and total_vram_gib <= 12.0)
            or device == "cpu"
        )

        try:
            _, dit_config, lm_model_name = _resolve_checkpoint_layout(
                project_root, low_memory=low_memory
            )
            self._project_root = project_root
            self._ckpt_root = ckpt_root
            self._dit_config = dit_config
            self._lm_model_name = lm_model_name

            os.environ["ACESTEP_PROJECT_ROOT"] = str(project_root)
            os.environ["ACESTEP_CHECKPOINT_DIR"] = str(ckpt_root)
            os.environ["ACESTEP_DTYPE"] = target_dtype
            os.environ["ACESTEP_SAVE_MEMORY"] = "1"
            if torch_device == "mps" or device == "mlx":
                os.environ["ACESTEP_MLX_VAE_FP16"] = "1"
                if low_memory:
                    os.environ["ACESTEP_MLX_VAE_CHUNK"] = "256"
                if device == "mlx":
                    _cap_mlx_cache()

            effective_torch_device = torch_device
            effective_dtype = target_dtype
            effective_offload = offload_to_cpu
            effective_offload_dit = offload_dit_to_cpu
            try:
                self._dit = self._init_dit(
                    torch_device, offload_to_cpu, offload_dit_to_cpu, target_dtype
                )
            except Exception as dit_exc:
                if torch_device == "cuda" and _is_cuda_arch_error(dit_exc):
                    logger.warning(
                        "ACE-Step CUDA kernel incompatible with GPU; falling back to CPU float32: %s",
                        dit_exc,
                    )
                    self._dit = None
                    _clear_torch_memory()
                    effective_torch_device = "cpu"
                    effective_dtype = "float32"
                    effective_offload = True
                    effective_offload_dit = True
                    self._dit = self._init_dit("cpu", True, True, "float32")
                elif torch_device in {"mps", "cuda"} and _is_oom_error(dit_exc):
                    logger.warning(
                        "ACE-Step %s out of memory during DiT init; retrying fallback: %s",
                        torch_device.upper(),
                        dit_exc,
                    )
                    self._dit = None
                    _clear_torch_memory()
                    if not (offload_to_cpu and offload_dit_to_cpu):
                        try:
                            effective_offload = True
                            effective_offload_dit = True
                            self._dit = self._init_dit(torch_device, True, True, target_dtype)
                        except Exception as offload_exc:
                            if _is_oom_error(offload_exc):
                                self._dit = None
                                _clear_torch_memory()
                                effective_torch_device = "cpu"
                                effective_dtype = "float32"
                                effective_offload = True
                                effective_offload_dit = True
                                self._dit = self._init_dit("cpu", True, True, "float32")
                            else:
                                raise
                    else:
                        effective_torch_device = "cpu"
                        effective_dtype = "float32"
                        effective_offload = True
                        effective_offload_dit = True
                        self._dit = self._init_dit("cpu", True, True, "float32")
                else:
                    raise

            self._low_memory = low_memory
            self._effective_torch_device = effective_torch_device
            self._effective_dtype = effective_dtype
            self._offload_to_cpu = effective_offload
            self._offload_dit_to_cpu = effective_offload_dit
            self._device = device
            self._model_dir = model_dir

            has_local_core = (ckpt_root / dit_config).is_dir() and (ckpt_root / "vae").is_dir()
            offline_ctx = (
                _temp_env({"HF_HUB_OFFLINE": "1"}) if has_local_core else contextlib.nullcontext()
            )
            self._lm = None
            if lm_model_name and not low_memory:
                with offline_ctx:
                    from acestep.llm_inference import LLMHandler  # type: ignore[import-not-found]

                    try:
                        lm = LLMHandler()
                        lm_backend = "mlx" if device == "mlx" else "pt"
                        lm_kwargs = _filter_supported_kwargs(
                            lm.initialize,
                            {
                                "checkpoint_dir": str(ckpt_root),
                                "lm_model_path": lm_model_name,
                                "backend": lm_backend,
                                "device": effective_torch_device,
                                "offload_to_cpu": effective_offload,
                            },
                        )
                        lm_res = lm.initialize(**lm_kwargs)
                        _check_init_result(lm_res, "5Hz-LM")
                        self._lm = lm
                    except Exception as lm_exc:
                        if _is_oom_error(lm_exc) or (
                            effective_torch_device == "cuda" and _is_cuda_arch_error(lm_exc)
                        ):
                            logger.warning(
                                "ACE-Step 5Hz-LM skipped due to memory/CUDA compatibility constraints; continuing in DiT-only mode: %s",
                                lm_exc,
                            )
                            _clear_torch_memory()
                            self._lm = None
                        else:
                            raise

            _clear_torch_memory()
        except Exception:
            _cleanup_workspace(self._ckpt_link, self._workspace_dir)
            self._ckpt_link = None
            self._workspace_dir = None
            self._project_root = None
            self._ckpt_root = None
            raise

    def _create_ephemeral_lm(self) -> Any:
        """Load 5Hz-LM on demand when explicitly requested on <= 32 GB hosts."""
        if not self._lm_model_name or self._ckpt_root is None:
            return None
        has_local_lm = (self._ckpt_root / self._lm_model_name).is_dir()
        offline_ctx = _temp_env({"HF_HUB_OFFLINE": "1"}) if has_local_lm else contextlib.nullcontext()
        with offline_ctx:
            from acestep.llm_inference import LLMHandler  # type: ignore[import-not-found]

            if self._device == "mlx":
                _cap_mlx_cache()

            lm = LLMHandler()
            lm_backend = "mlx" if self._device == "mlx" else "pt"
            lm_kwargs = _filter_supported_kwargs(
                lm.initialize,
                {
                    "checkpoint_dir": str(self._ckpt_root),
                    "lm_model_path": self._lm_model_name,
                    "backend": lm_backend,
                    "device": self._effective_torch_device,
                    "offload_to_cpu": True,
                },
            )
            lm_res = lm.initialize(**lm_kwargs)
            _check_init_result(lm_res, "5Hz-LM")
            return lm

    def _park_dit_on_cpu(self) -> bool:
        """Temporarily move persistent DiT weights to CPU during sequential Phase 1 LM planning."""
        if (
            self._dit is None
            or self._effective_torch_device not in {"mps", "cuda"}
            or self._offload_dit_to_cpu
        ):
            return False
        moved = False
        model = getattr(self._dit, "model", None)
        if model is not None:
            if hasattr(self._dit, "_recursive_to_device"):
                self._dit._recursive_to_device(model, "cpu")
            elif hasattr(model, "to"):
                model.to("cpu")
            moved = True
        silence = getattr(self._dit, "silence_latent", None)
        if silence is not None and hasattr(silence, "to"):
            self._dit.silence_latent = silence.to("cpu")
        if moved:
            _clear_torch_memory()
        return moved

    def _restore_dit_to_device(self) -> None:
        """Restore persistent DiT weights back to the active accelerator after Phase 1 LM."""
        if (
            self._dit is None
            or self._effective_torch_device == "cpu"
            or self._offload_dit_to_cpu
        ):
            return
        model = getattr(self._dit, "model", None)
        target_dtype = getattr(self._dit, "dtype", None)
        if model is not None:
            if hasattr(self._dit, "_recursive_to_device"):
                self._dit._recursive_to_device(model, self._effective_torch_device, target_dtype)
            elif hasattr(model, "to"):
                if target_dtype is not None:
                    model.to(device=self._effective_torch_device, dtype=target_dtype)
                else:
                    model.to(self._effective_torch_device)
        silence = getattr(self._dit, "silence_latent", None)
        if silence is not None and hasattr(silence, "to"):
            if target_dtype is not None:
                self._dit.silence_latent = silence.to(
                    device=self._effective_torch_device, dtype=target_dtype
                )
            else:
                self._dit.silence_latent = silence.to(self._effective_torch_device)
        _clear_torch_memory()

    def _run_sequential_lm_plan(
        self,
        *,
        caption: str,
        lyrics: str,
        language: str,
        bpm: int | None,
        musical_key: str,
        duration_sec: float,
        auto_duration: bool,
        max_duration_sec: float,
        seed: int | None,
        is_custom_lyrics: bool,
    ) -> tuple[str, dict[str, Any], Any]:
        """Run Phase 1 5Hz-LM sequentially (offload DiT -> plan -> unload LM -> restore DiT)."""
        dit_parked = False
        ephemeral_lm: Any = None
        active_lm = self._lm
        try:
            if active_lm is None:
                dit_parked = self._park_dit_on_cpu()
                ephemeral_lm = self._create_ephemeral_lm()
                active_lm = ephemeral_lm

            if active_lm is None:
                return "", {}, None

            if not callable(getattr(active_lm, "generate_with_stop_condition", None)):
                # Compatibility fallback for stub/legacy LM handlers lacking sequential API:
                # hand the already-initialized instance back without initializing a second time.
                legacy_handover = ephemeral_lm
                ephemeral_lm = None
                return "", {}, legacy_handover

            user_meta: dict[str, Any] = {}
            if bpm is not None and bpm > 0:
                user_meta["bpm"] = round(bpm)
            if musical_key.strip():
                user_meta["keyscale"] = musical_key.strip()
            if language and language != "unknown":
                user_meta["language"] = language
            if not auto_duration and duration_sec > 0:
                user_meta["duration"] = round(duration_sec)

            lm_res = active_lm.generate_with_stop_condition(
                caption=caption,
                lyrics=lyrics,
                infer_type="llm_dit",
                target_duration=None if auto_duration else float(duration_sec),
                user_metadata=user_meta or None,
                use_cot_caption=not is_custom_lyrics,
                use_cot_language=not is_custom_lyrics,
                use_cot_metas=bool(
                    not is_custom_lyrics or auto_duration or not (bpm and musical_key)
                ),
                use_constrained_decoding=True,
                batch_size=1,
                seeds=[seed] if seed is not None else None,
            )
            if not isinstance(lm_res, dict) or not lm_res.get("success", False):
                err = lm_res.get("error", "LM planning failed") if isinstance(lm_res, dict) else "LM planning failed"
                raise RuntimeError(str(err))

            raw_codes = lm_res.get("audio_codes", "")
            if isinstance(raw_codes, list):
                raw_codes = raw_codes[0] if raw_codes else ""
            raw_meta = lm_res.get("metadata", {})
            if isinstance(raw_meta, list):
                raw_meta = raw_meta[0] if raw_meta else {}
            meta_dict = dict(raw_meta) if isinstance(raw_meta, dict) else {}

            max_codes = int(max_duration_sec * 5) if max_duration_sec > 0 else 0
            trimmed_codes, _ = _trim_audio_codes(str(raw_codes or ""), max_codes)
            return trimmed_codes, meta_dict, None
        finally:
            active_lm = None
            if ephemeral_lm is not None:
                if hasattr(ephemeral_lm, "unload"):
                    with contextlib.suppress(Exception):
                        ephemeral_lm.unload()
                ephemeral_lm = None
            _clear_torch_memory()
            if dit_parked:
                self._restore_dit_to_device()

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
        user_lyrics = "[Instrumental]" if req.instrumental else req.lyrics.strip()
        model_lyrics = "[Instrumental]" if req.instrumental else _normalize_lyrics_tags(user_lyrics)

        extra = req.extra_params or {}
        want_lm_planner = bool(extra.get("use_lm_planner", False))
        auto_duration = bool(extra.get("auto_duration", False))
        max_duration_sec = float(extra.get("max_duration_sec") or 0.0)
        if max_duration_sec <= 0.0:
            max_duration_sec = max(float(req.duration_sec), 240.0)

        is_custom_lyrics = bool(user_lyrics) and not req.instrumental
        prompt_only_vocal = not req.lyrics.strip() and not req.instrumental and bool(req.prompt.strip())
        should_plan_with_lm = (
            task_type == "text2music"
            and not req.instrumental
            and (is_custom_lyrics or prompt_only_vocal)
            and bool(self._lm_model_name)
            and (want_lm_planner or (self._lm is not None and not self._low_memory))
        )

        planned_codes = ""
        effective_duration = float(req.duration_sec)
        effective_bpm = req.bpm
        effective_key = req.musical_key or ""
        effective_caption = caption
        legacy_lm: Any = None
        legacy_ephemeral_lm: Any = None

        if should_plan_with_lm:
            if self._lm is not None and not callable(
                getattr(self._lm, "generate_with_stop_condition", None)
            ):
                legacy_lm = self._lm
            else:
                try:
                    planned_codes, lm_meta, legacy_fallback = self._run_sequential_lm_plan(
                        caption=caption,
                        lyrics=model_lyrics,
                        language=req.language or "unknown",
                        bpm=req.bpm,
                        musical_key=req.musical_key or "",
                        duration_sec=float(req.duration_sec),
                        auto_duration=auto_duration,
                        max_duration_sec=max_duration_sec,
                        seed=req.seed,
                        is_custom_lyrics=is_custom_lyrics,
                    )
                    if legacy_fallback is not None:
                        if prompt_only_vocal:
                            legacy_ephemeral_lm = legacy_fallback
                            legacy_lm = legacy_fallback
                        elif hasattr(legacy_fallback, "unload"):
                            with contextlib.suppress(Exception):
                                legacy_fallback.unload()
                    elif planned_codes:
                        _, code_count = _trim_audio_codes(planned_codes, 0)
                        if code_count > 0:
                            effective_duration = max(
                                10.0, min(max_duration_sec, round(code_count / 5.0, 2))
                            )
                        elif lm_meta.get("duration"):
                            with contextlib.suppress(TypeError, ValueError):
                                cot_dur = float(lm_meta["duration"])
                                if cot_dur > 0:
                                    effective_duration = max(
                                        10.0, min(max_duration_sec, cot_dur)
                                    )
                        if effective_bpm is None and lm_meta.get("bpm"):
                            with contextlib.suppress(TypeError, ValueError):
                                parsed_bpm = int(float(lm_meta["bpm"]))
                                if parsed_bpm > 0:
                                    effective_bpm = parsed_bpm
                        if not effective_key and lm_meta.get("keyscale"):
                            effective_key = str(lm_meta["keyscale"]).strip()
                        if prompt_only_vocal and lm_meta.get("caption"):
                            effective_caption = str(lm_meta["caption"]).strip() or caption
                except Exception as lm_exc:  # noqa: BLE001
                    logger.warning(
                        "ACE-Step sequential 5Hz-LM planner failed; falling back to DiT-only generation: %s",
                        lm_exc,
                    )
                    planned_codes = ""
                    _clear_torch_memory()

        use_legacy_lm = legacy_lm is not None and prompt_only_vocal
        is_turbo = "turbo" in self._dit_config.lower()

        raw_cfg: dict[str, Any] = {
            "batch_size": 1,
            "audio_format": "wav",
            "use_random_seed": req.seed is None,
            "seeds": [req.seed] if req.seed is not None else None,
        }
        gen_cfg = GenerationConfig(**_filter_supported_kwargs(GenerationConfig, raw_cfg))

        out_path = Path(req.output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            for _attempt in range(3):
                raw_params: dict[str, Any] = {
                    "task_type": task_type,
                    "caption": effective_caption,
                    "lyrics": model_lyrics,
                    "instrumental": req.instrumental,
                    "vocal_language": req.language or "unknown",
                    "bpm": effective_bpm,
                    "keyscale": effective_key,
                    "duration": float(effective_duration),
                    "seed": req.seed if req.seed is not None else -1,
                    "inference_steps": 8 if is_turbo else 32,
                    "shift": 3.0 if is_turbo else 1.0,
                    "infer_method": "ode",
                    "use_tiled_decode": True,
                    "audio_codes": planned_codes,
                    "thinking": use_legacy_lm,
                    "use_cot_caption": use_legacy_lm,
                    "use_cot_metas": use_legacy_lm,
                    "use_cot_language": use_legacy_lm,
                    "src_audio": req.source_audio_path,
                    "audio_cover_strength": 1.0
                    if (planned_codes and req.mode == "create")
                    else float(req.cover_strength),
                    "repainting_start": req.repaint_start_sec,
                    "repainting_end": req.repaint_end_sec,
                }
                params = GenerationParams(**_filter_supported_kwargs(GenerationParams, raw_params))

                try:
                    with tempfile.TemporaryDirectory(prefix="acestep_out_") as tmp_dir:
                        result = run_acestep_generate(
                            self._dit,
                            legacy_lm if use_legacy_lm else None,
                            params,
                            gen_cfg,
                            save_dir=tmp_dir,
                        )
                        if not getattr(result, "success", True):
                            raise RuntimeError(
                                str(getattr(result, "error", "ACE-Step generation failed"))
                            )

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
                        extra_meta = (
                            meta.get("params") if isinstance(meta.get("params"), dict) else {}
                        )

                        resolved_seed = meta.get("seed", req.seed)
                        if isinstance(resolved_seed, float):
                            resolved_seed = int(resolved_seed)

                        return MusicGenerationResult(
                            audio_path=str(out_path),
                            sample_rate=sr,
                            duration_sec=dur,
                            seed=resolved_seed if isinstance(resolved_seed, int) else None,
                            lyrics=user_lyrics,
                            style_tags=str(
                                extra_meta.get("caption") or meta.get("caption") or effective_caption
                            ),
                            bpm=extra_meta.get("bpm") or effective_bpm,
                            musical_key=str(extra_meta.get("keyscale") or effective_key or "")
                            or None,
                        )
                except Exception as exc:
                    if self._effective_torch_device == "cuda" and _is_cuda_arch_error(exc):
                        logger.warning(
                            "ACE-Step CUDA kernel incompatible during generation; falling back to CPU float32: %s",
                            exc,
                        )
                        legacy_lm = None
                        legacy_ephemeral_lm = None
                        use_legacy_lm = False
                        planned_codes = ""
                        self._dit = None
                        _clear_torch_memory()
                        self._dit = self._init_dit("cpu", True, True, "float32")
                        self._effective_torch_device = "cpu"
                        self._effective_dtype = "float32"
                        self._offload_to_cpu = True
                        self._offload_dit_to_cpu = True
                        continue
                    if _is_oom_error(exc):
                        legacy_lm = None
                        legacy_ephemeral_lm = None
                        use_legacy_lm = False
                        planned_codes = ""
                        self._dit = None
                        _clear_torch_memory()
                        if self._effective_torch_device in {"mps", "cuda"} and not (
                            self._offload_to_cpu and self._offload_dit_to_cpu
                        ):
                            logger.warning(
                                "ACE-Step %s OOM during generation; reloading with full CPU offload: %s",
                                self._effective_torch_device.upper(),
                                exc,
                            )
                            self._dit = self._init_dit(
                                self._effective_torch_device, True, True, self._effective_dtype
                            )
                            self._offload_to_cpu = True
                            self._offload_dit_to_cpu = True
                            continue
                        if self._effective_torch_device != "cpu":
                            logger.warning(
                                "ACE-Step %s OOM during generation; falling back to CPU float32: %s",
                                self._effective_torch_device.upper(),
                                exc,
                            )
                            self._dit = self._init_dit("cpu", True, True, "float32")
                            self._effective_torch_device = "cpu"
                            self._effective_dtype = "float32"
                            self._offload_to_cpu = True
                            self._offload_dit_to_cpu = True
                            continue
                        raise
                    if (
                        self._effective_torch_device == "mps"
                        and self._effective_dtype == "bfloat16"
                        and _is_mps_bf16_error(exc)
                    ):
                        logger.warning(
                            "ACE-Step MPS bfloat16 runtime issue; reloading on MPS float32 with full offload: %s",
                            exc,
                        )
                        self._dit = None
                        _clear_torch_memory()
                        self._dit = self._init_dit("mps", True, True, "float32")
                        self._effective_dtype = "float32"
                        self._offload_to_cpu = True
                        self._offload_dit_to_cpu = True
                        continue
                    raise
            raise RuntimeError("ACE-Step generation exhausted fallback attempts")
        finally:
            legacy_lm = None
            if legacy_ephemeral_lm is not None and hasattr(legacy_ephemeral_lm, "unload"):
                with contextlib.suppress(Exception):
                    legacy_ephemeral_lm.unload()
            legacy_ephemeral_lm = None
            _clear_torch_memory()

    def unload(self) -> None:
        self._dit = None
        self._lm = None
        self._project_root = None
        self._ckpt_root = None
        _cleanup_workspace(self._ckpt_link, self._workspace_dir)
        self._ckpt_link = None
        self._workspace_dir = None
        _clear_torch_memory()
