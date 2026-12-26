"""Curated ZeroTTS driver adapter (Vietnamese 48kHz fast CPU ONNX, isolated uv venv)."""

from __future__ import annotations

import gc
import inspect
import json
import os
import shutil
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

from voice_studio_sdk import BaseTTSAdapter, SynthesisRequest, SynthesisResult

DEFAULT_ZEROTTS_REPO = "zeroweight-ai/ZeroTTS"
DEFAULT_SAMPLE_RATE = 48000


def _call_filtered(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Invoke callable with only the non-None keyword arguments present in its signature."""
    try:
        sig = inspect.signature(fn)
        params = sig.parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            filtered = {k: v for k, v in kwargs.items() if v is not None}
        else:
            filtered = {k: v for k, v in kwargs.items() if v is not None and k in params}
    except (ValueError, TypeError):
        filtered = {k: v for k, v in kwargs.items() if v is not None}
    return fn(*args, **filtered)


def _has_param(fn: Any, name: str) -> bool:
    """Return True if callable explicitly declares parameter `name`."""
    try:
        return name in inspect.signature(fn).parameters
    except (ValueError, TypeError):
        return False


def _resolve_ffmpeg() -> str | None:
    """Locate ffmpeg executable from env override, PATH, Homebrew, or Windows standard paths."""
    explicit = os.environ.get("VOICE_STUDIO_FFMPEG_BIN", "").strip()
    if explicit and Path(explicit).is_file():
        return explicit

    found = shutil.which("ffmpeg")
    if found:
        return found

    candidates = [
        Path("/opt/homebrew/bin/ffmpeg"),
        Path("/usr/local/bin/ffmpeg"),
    ]
    if sys.platform == "win32":
        candidates.append(Path("C:/ffmpeg/bin/ffmpeg.exe"))
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app_data:
            candidates.append(
                Path(local_app_data) / "Microsoft" / "WinGet" / "Links" / "ffmpeg.exe"
            )

    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def _build_atempo_filter(speed: float) -> str:
    """Build pitch-preserving FFmpeg atempo chain keeping each stage in [0.5, 2.0]."""
    clamped = max(0.25, min(float(speed), 4.0))
    stages: list[float] = []
    remaining = clamped
    while remaining < 0.5:
        stages.append(0.5)
        remaining /= 0.5
    while remaining > 2.0:
        stages.append(2.0)
        remaining /= 2.0
    stages.append(remaining)
    return ",".join(f"atempo={factor:.6g}" for factor in stages)


def _apply_speed_atempo(wav_path: Path, speed: float) -> bool:
    """Time-stretch a mono PCM16 WAV in-place using FFmpeg atempo without pitch shift."""
    ffmpeg = _resolve_ffmpeg()
    if not ffmpeg:
        return False

    tmp_path = wav_path.with_suffix(".tempo.tmp.wav")
    atempo_filter = _build_atempo_filter(speed)
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(wav_path),
        "-filter:a",
        atempo_filter,
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        str(tmp_path),
    ]
    popen_kwargs: dict[str, Any] = {}
    if sys.platform == "win32" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            **popen_kwargs,
        )
        if proc.returncode == 0 and tmp_path.is_file():
            tmp_path.replace(wav_path)
            return True
    except OSError:
        pass
    finally:
        tmp_path.unlink(missing_ok=True)
    return False


def _user_voices_dir() -> Path:
    """Return user ZeroTTS custom voice pack directory (~/.zerotts/voices or ZEROTTS_VOICES_HOME)."""
    override = os.environ.get("ZEROTTS_VOICES_HOME", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".zerotts" / "voices"


def _load_voice_meta(voice_id: str, search_roots: list[Path]) -> dict[str, Any]:
    """Read optional meta.json across repo voices/ and user voices directories."""
    meta: dict[str, Any] = {}
    for root in search_roots:
        meta_path = root / voice_id / "meta.json"
        if not meta_path.is_file():
            continue
        try:
            raw = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(raw, dict):
            meta = raw

    name = str(meta.get("name") or voice_id).strip() or voice_id
    language = str(meta.get("language") or "vi").strip() or "vi"
    raw_desc = str(meta.get("description") or meta.get("label") or "").strip()
    if not raw_desc:
        parts = [
            str(meta.get(key) or "").strip()
            for key in ("gender", "accent", "style", "register")
            if str(meta.get(key) or "").strip()
        ]
        raw_desc = ", ".join(parts) if parts else f"ZeroTTS voice ({voice_id})"

    return {
        "name": name,
        "description": raw_desc,
        "language": language,
    }


def _flatten_floats(data: Any) -> list[float]:
    if isinstance(data, (int, float)):
        return [float(data)]
    out: list[float] = []
    for item in data:
        out.extend(_flatten_floats(item))
    return out


def _save_wav(path: Path, audio: Any, sr: int) -> float:
    """Write float32 or numeric audio tensor/array to mono 16-bit PCM WAV."""
    try:
        import numpy as np

        if hasattr(audio, "detach"):
            arr = audio.detach().cpu().numpy()
        else:
            arr = np.asarray(audio)
        arr = np.asarray(arr, dtype=np.float32).squeeze()
        if arr.ndim > 1:
            arr = arr.reshape(-1)
        arr = np.clip(arr, -1.0, 1.0)
        pcm16_bytes = (arr * 32767.0).astype(np.int16).tobytes()
        sample_count = len(arr)
    except ImportError:
        from array import array

        raw = audio.tolist() if hasattr(audio, "tolist") else audio
        samples = array(
            "h",
            (int(max(-1.0, min(1.0, v)) * 32767.0) for v in _flatten_floats(raw)),
        )
        pcm16_bytes = samples.tobytes()
        sample_count = len(samples)

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16_bytes)
    return float(sample_count / max(sr, 1))


def _read_wav_meta(path: Path) -> tuple[int, float]:
    """Read sample rate and duration from a WAV file."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        frames = wf.getnframes()
    return int(sr), float(frames / max(sr, 1))


def _coerce_float(value: Any, low: float | None = None, high: float | None = None) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if low is not None:
        parsed = max(low, parsed)
    if high is not None:
        parsed = min(high, parsed)
    return parsed


def _coerce_int(value: Any, low: int | None = None, high: int | None = None) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    if low is not None:
        parsed = max(low, parsed)
    if high is not None:
        parsed = min(high, parsed)
    return parsed


class Adapter(BaseTTSAdapter):
    """Curated adapter for zeroweight-ai/ZeroTTS (48kHz Vietnamese ONNX TTS)."""

    def __init__(self) -> None:
        self._engine: Any = None
        self._preset_voices: list[dict[str, Any]] = []
        self._default_voice: str | None = None
        self._synth_calls: int = 0

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        del device  # ZeroTTS runs ONNX Runtime internally on CPU/CUDA via package defaults.
        try:
            from zerotts import ZeroTTS  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Missing 'zerotts' package in isolated driver venv; recreate the zerotts env."
            ) from exc

        local_path = Path(model_dir)
        repo_id = str(config.get("hf_repo_id") or DEFAULT_ZEROTTS_REPO).strip() or DEFAULT_ZEROTTS_REPO
        has_local_onnx = local_path.is_dir() and any(local_path.rglob("*.onnx"))

        engine: Any = None
        if has_local_onnx:
            try:
                engine = ZeroTTS.from_pretrained(model_dir)
            except (ValueError, OSError):
                if callable(ZeroTTS):
                    try:
                        engine = ZeroTTS(model_dir)
                    except (TypeError, ValueError, OSError):
                        engine = None
        if engine is None:
            engine = ZeroTTS.from_pretrained(repo_id)
        self._engine = engine

        search_roots = []
        if local_path.is_dir():
            search_roots.append(local_path / "voices")
        search_roots.append(_user_voices_dir())

        raw_voices: list[str] = []
        if hasattr(self._engine, "list_voices"):
            listed = self._engine.list_voices() or []
            raw_voices = [str(v).strip() for v in listed if str(v).strip()]

        has_maichi = "maichi" in raw_voices
        self._preset_voices = []
        for idx, vid in enumerate(raw_voices):
            meta = _load_voice_meta(vid, search_roots)
            is_default = (vid == "maichi") if has_maichi else (idx == 0)
            self._preset_voices.append(
                {
                    "id": vid,
                    "name": meta["name"],
                    "description": meta["description"],
                    "language": meta["language"],
                    "is_default": is_default,
                }
            )

        self._default_voice = next(
            (v["id"] for v in self._preset_voices if v["is_default"]),
            self._preset_voices[0]["id"] if self._preset_voices else None,
        )

    def list_voices(self) -> list[dict[str, Any]]:
        return list(self._preset_voices)

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        if self._engine is None:
            raise RuntimeError("ZeroTTS model is not loaded")

        extra = req.extra_params or {}
        voice = str(
            extra.get("preset_voice_id")
            or extra.get("zerotts_voice")
            or self._default_voice
            or ""
        ).strip() or None

        cfg_scale = _coerce_float(extra.get("cfg_scale"), low=0.5, high=5.0)
        if cfg_scale is None:
            cfg_scale = 1.0

        audio_temperature = _coerce_float(extra.get("audio_temperature"), low=0.0, high=2.0)
        audio_topk = _coerce_int(extra.get("audio_topk"), low=1, high=200)
        audio_topp = _coerce_float(extra.get("audio_topp"), low=0.05, high=1.0)
        audio_repetition_penalty = _coerce_float(
            extra.get("audio_repetition_penalty"), low=1.0, high=3.0
        )
        eoa_extra_frames = _coerce_int(extra.get("eoa_extra_frames"), low=0, high=50)

        native_speed = _has_param(self._engine.synthesize, "speed")
        raw_out = _call_filtered(
            self._engine.synthesize,
            req.text,
            voice=voice,
            cfg_scale=cfg_scale,
            speed=(req.speed if native_speed else None),
            audio_temperature=audio_temperature,
            audio_topk=audio_topk,
            audio_topp=audio_topp,
            audio_repetition_penalty=audio_repetition_penalty,
            eoa_extra_frames=eoa_extra_frames,
        )

        sr = int(getattr(self._engine, "sample_rate", DEFAULT_SAMPLE_RATE) or DEFAULT_SAMPLE_RATE)
        audio = raw_out
        if isinstance(raw_out, (tuple, list)) and len(raw_out) == 2 and isinstance(raw_out[1], (int, float)):
            audio = raw_out[0]
            sr = int(raw_out[1])

        out_path = Path(req.output_path)
        duration = _save_wav(out_path, audio, sr)

        if not native_speed and abs(float(req.speed) - 1.0) > 1e-3 and _apply_speed_atempo(
            out_path, float(req.speed)
        ):
            sr, duration = _read_wav_meta(out_path)

        self._synth_calls += 1
        if self._synth_calls % 50 == 0:
            gc.collect()
        return SynthesisResult(
            audio_path=req.output_path,
            sample_rate=sr,
            duration_sec=duration,
        )

    def unload(self) -> None:
        self._engine = None
        self._preset_voices = []
        self._default_voice = None
        self._synth_calls = 0
        gc.collect()
