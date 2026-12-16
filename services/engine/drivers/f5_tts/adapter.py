"""Curated F5-TTS zero-shot voice cloning adapter (isolated uv venv)."""

from __future__ import annotations

import gc
import inspect
import wave
from pathlib import Path
from typing import Any

from voice_studio_sdk import BaseTTSAdapter, SynthesisRequest, SynthesisResult

WEIGHT_SUFFIX_GROUPS: tuple[tuple[str, ...], ...] = ((".safetensors",), (".pt", ".ckpt"))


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


def _is_plain_text_vocab(path: Path) -> bool:
    """Return True if file looks like a line-delimited token vocabulary (not JSON)."""
    if not path.is_file():
        return False
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    stripped = text.lstrip()
    if not stripped or stripped[0] in {"{", "["}:
        return False
    non_empty_lines = sum(1 for line in text.splitlines() if line.strip())
    return non_empty_lines >= 20


def _vocab_needs_lowercase(vocab_path: Path | None, repo_id: str) -> bool:
    """Return True for models whose vocab omits uppercase Vietnamese characters."""
    if "vivoice" in repo_id.lower():
        return True
    if vocab_path is not None and vocab_path.is_file():
        try:
            tokens = set(vocab_path.read_text(encoding="utf-8", errors="replace").splitlines())
            if "ả" in tokens and "Ả" not in tokens:
                return True
        except OSError:
            return False
    return False


def _find_weight_in_dir(folder: Path) -> Path | None:
    """Locate a weight checkpoint preferring .safetensors over .pt/.ckpt."""
    if not folder.is_dir():
        return None
    for suffixes in WEIGHT_SUFFIX_GROUPS:
        direct = sorted(
            p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in suffixes
        )
        if direct:
            return direct[0]
        nested = sorted(
            p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in suffixes
        )
        if nested:
            return nested[0]
    return None


def _first_valid_vocab(*candidates: Path) -> Path | None:
    """Return first existing plain-text vocab file from candidate paths."""
    for candidate in candidates:
        if candidate.name == "vocab.txt" and candidate.is_file():
            return candidate
        if _is_plain_text_vocab(candidate):
            return candidate
    return None


def _resolve_checkpoint_and_vocab(
    root: Path,
    repo_id: str,
) -> tuple[str, Path | None, Path | None]:
    """Resolve (model_arch, ckpt_path, vocab_path) across F5-TTS layouts and ViVoice."""
    if not root.is_dir():
        return "F5TTS_v1_Base", None, None

    # 1. Multi-variant repo layout (e.g. SWivid/F5-TTS)
    for arch in ("F5TTS_v1_Base", "F5TTS_Base"):
        arch_dir = root / arch
        if arch_dir.is_dir():
            ckpt = _find_weight_in_dir(arch_dir)
            if ckpt is not None:
                vocab = _first_valid_vocab(arch_dir / "vocab.txt", root / "vocab.txt")
                return arch, ckpt, vocab

    # 2. ViVoice / multi-checkpoint flat repo (prefer 6,000h over 1,000h)
    ckpt_6000h = root / "model_last_6000h.pt"
    if ckpt_6000h.is_file():
        vocab = _first_valid_vocab(
            root / "config_6000h.json",
            root / "vocab.txt",
            root / "config.json",
        )
        return "F5TTS_Base", ckpt_6000h, vocab

    ckpt_1000h = root / "model_last.pt"
    if ckpt_1000h.is_file():
        vocab = _first_valid_vocab(root / "vocab.txt", root / "config.json")
        return "F5TTS_Base", ckpt_1000h, vocab

    # 3. General community F5-TTS fine-tunes
    ckpt = _find_weight_in_dir(root)
    ckpt_parent = ckpt.parent if ckpt is not None else root
    root_vocabs = sorted(p for p in root.rglob("vocab.txt") if p.is_file())
    parent_configs = sorted(p for p in ckpt_parent.glob("config*.json") if p.is_file())
    vocab = _first_valid_vocab(
        ckpt_parent / "vocab.txt",
        *root_vocabs,
        *parent_configs,
    )

    lowered_repo = repo_id.lower()
    lowered_ckpt = str(ckpt).lower() if ckpt is not None else ""
    if "v1" in lowered_repo or "v1" in lowered_ckpt:
        arch = "F5TTS_v1_Base"
    elif (
        "vivoice" in lowered_repo
        or "vietnamese" in lowered_repo
        or "base" in lowered_ckpt
    ):
        arch = "F5TTS_Base"
    else:
        arch = "F5TTS_v1_Base"

    return arch, ckpt, vocab


def _flatten_floats(data: Any) -> list[float]:
    if isinstance(data, (int, float)):
        return [float(data)]
    out: list[float] = []
    for item in data:
        out.extend(_flatten_floats(item))
    return out


def _save_wav(path: Path, wav: Any, sr: int) -> float:
    """Write float32/tensor waveform to mono 16-bit PCM WAV."""
    try:
        import numpy as np

        if hasattr(wav, "detach"):
            arr = wav.detach().cpu().numpy()
        else:
            arr = np.asarray(wav)
        arr = np.asarray(arr, dtype=np.float32).squeeze()
        if arr.ndim > 1:
            arr = arr.reshape(-1)
        arr = np.clip(arr, -1.0, 1.0)
        pcm16_bytes = (arr * 32767.0).astype(np.int16).tobytes()
        sample_count = len(arr)
    except ImportError:
        from array import array

        raw = wav.tolist() if hasattr(wav, "tolist") else wav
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


class Adapter(BaseTTSAdapter):
    """Adapter for SWivid/F5-TTS and community fine-tunes (e.g. ViVoice Vietnamese)."""

    def __init__(self) -> None:
        self._model: Any = None
        self._device: str = "cpu"
        self._lowercase_text: bool = False

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        from f5_tts.api import F5TTS  # type: ignore[import-not-found]

        self._device = device
        repo_id = str(config.get("hf_repo_id") or "").strip()
        model_arch, ckpt_file, vocab_file = _resolve_checkpoint_and_vocab(
            Path(model_dir), repo_id
        )
        self._lowercase_text = _vocab_needs_lowercase(vocab_file, repo_id)

        ckpt_arg = str(ckpt_file) if ckpt_file else None
        vocab_arg = str(vocab_file) if vocab_file else None
        try:
            self._model = _call_filtered(
                F5TTS,
                model=model_arch,
                ckpt_file=ckpt_arg,
                vocab_file=vocab_arg,
                device=device,
            )
        except RuntimeError:
            alt_arch = "F5TTS_Base" if model_arch == "F5TTS_v1_Base" else "F5TTS_v1_Base"
            self._model = _call_filtered(
                F5TTS,
                model=alt_arch,
                ckpt_file=ckpt_arg,
                vocab_file=vocab_arg,
                device=device,
            )

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        if self._model is None:
            raise RuntimeError("F5-TTS model is not loaded")
        if not req.voice_sample_path:
            raise ValueError("F5-TTS requires a reference voice audio clip to synthesize.")

        gen_text = req.text.lower() if self._lowercase_text else req.text
        ref_text = req.reference_text or ""
        if self._lowercase_text:
            ref_text = ref_text.lower()

        result = _call_filtered(
            self._model.infer,
            ref_file=req.voice_sample_path,
            ref_text=ref_text,
            gen_text=gen_text,
            speed=req.speed,
        )
        wav = result[0] if isinstance(result, tuple) else result
        sr = (
            int(result[1])
            if isinstance(result, tuple) and len(result) > 1 and result[1]
            else 24000
        )

        duration = _save_wav(Path(req.output_path), wav, sr)
        return SynthesisResult(
            audio_path=req.output_path,
            sample_rate=sr,
            duration_sec=duration,
        )

    def unload(self) -> None:
        self._model = None
        self._lowercase_text = False
        gc.collect()
