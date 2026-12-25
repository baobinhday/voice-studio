"""Unit tests for the Chatterbox driver adapter (Turbo prompt padding & default conds)."""

from __future__ import annotations

import array
import importlib.util
import sys
import types
import wave
from pathlib import Path
from typing import Any, Self

import pytest
from voice_studio_sdk import SynthesisRequest


def _load_chatterbox_module() -> Any:
    adapter_path = (
        Path(__file__).resolve().parents[1] / "drivers" / "chatterbox" / "adapter.py"
    )
    spec = importlib.util.spec_from_file_location("chatterbox_adapter_test", adapter_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_wav(path: Path, samples: list[float], sr: int = 24000) -> None:
    pcm = array.array("h", (max(-32768, min(32767, int(x * 32767.0))) for x in samples))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as wf:
        return float(wf.getnframes() / max(wf.getframerate(), 1))


class _FakeArray:
    """Minimal numpy.ndarray stand-in backed by a Python list (keeps engine venv numpy-free)."""

    def __init__(self, data: list[float]) -> None:
        self._data = list(data)
        self.ndim = 1
        self.size = len(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, item: Any) -> Any:
        if isinstance(item, slice):
            return _FakeArray(self._data[item])
        return self._data[item]

    def __setitem__(self, item: Any, value: Any) -> None:
        if isinstance(item, slice):
            vals = value._data if isinstance(value, _FakeArray) else list(value)
            self._data[item] = vals
        else:
            self._data[item] = float(value)

    def __mul__(self, other: Any) -> _FakeArray:
        if isinstance(other, _FakeArray):
            return _FakeArray([a * b for a, b in zip(self._data, other._data)])
        return _FakeArray([a * float(other) for a in self._data])

    def __imul__(self, other: Any) -> Self:
        res = self.__mul__(other)
        self._data = res._data
        return self

    def copy(self) -> _FakeArray:
        return _FakeArray(self._data)

    def squeeze(self) -> _FakeArray:
        return self

    def astype(self, _dtype: Any) -> _FakeArray:
        return self

    def tobytes(self) -> bytes:
        return array.array("h", (int(x) for x in self._data)).tobytes()


def _install_fake_audio_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_np = types.ModuleType("numpy")
    fake_np.float32 = float  # type: ignore[attr-defined]
    fake_np.int16 = int  # type: ignore[attr-defined]
    fake_np.asarray = lambda x, dtype=None: x if isinstance(x, _FakeArray) else _FakeArray(list(x))  # type: ignore[attr-defined]
    fake_np.zeros = lambda n, dtype=None: _FakeArray([0.0] * int(n))  # type: ignore[attr-defined]
    fake_np.linspace = lambda start, stop, num, dtype=None: _FakeArray(  # type: ignore[attr-defined]
        [
            start + (stop - start) * i / max(int(num) - 1, 1)
            for i in range(int(num))
        ]
    )
    fake_np.concatenate = lambda items: _FakeArray(  # type: ignore[attr-defined]
        [v for arr in items for v in arr._data]
    )
    fake_np.clip = lambda arr, lo, hi: _FakeArray(  # type: ignore[attr-defined]
        [max(lo, min(hi, v)) for v in arr._data]
    )

    fake_sf = types.ModuleType("soundfile")

    def _read(path: str, dtype: str = "float32", always_2d: bool = False) -> tuple[_FakeArray, int]:
        with wave.open(path, "rb") as wf:
            sr = wf.getframerate()
            pcm = array.array("h")
            pcm.frombytes(wf.readframes(wf.getnframes()))
        return _FakeArray([s / 32767.0 for s in pcm]), sr

    def _write(path: str, data: _FakeArray, sr: int, subtype: str = "PCM_16") -> None:
        _write_wav(Path(path), data._data, sr=sr)

    fake_sf.read = _read  # type: ignore[attr-defined]
    fake_sf.write = _write  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "numpy", fake_np)
    monkeypatch.setitem(sys.modules, "soundfile", fake_sf)


class _FakeTensor:
    def __init__(self, samples: list[float]) -> None:
        self._arr = _FakeArray(samples)

    def detach(self) -> _FakeTensor:
        return self

    def cpu(self) -> _FakeTensor:
        return self

    def numpy(self) -> _FakeArray:
        return self._arr


class _FakeTurboModel:
    def __init__(self, default_conds: object) -> None:
        self.sr = 24000
        self.conds = default_conds
        self.calls: list[dict[str, Any]] = []

    def generate(self, text: str, audio_prompt_path: str | None = None) -> _FakeTensor:
        duration_seen: float | None = None
        prompt_exists = False
        if audio_prompt_path is not None:
            p = Path(audio_prompt_path)
            prompt_exists = p.is_file()
            duration_seen = _wav_duration(p)
            # Simulate ChatterboxTurboTTS.prepare_conditionals overwriting self.conds.
            self.conds = {"cloned_from": audio_prompt_path}
        self.calls.append(
            {
                "text": text,
                "audio_prompt_path": audio_prompt_path,
                "prompt_exists": prompt_exists,
                "prompt_duration": duration_seen,
                "conds_at_call": self.conds,
            }
        )
        return _FakeTensor([0.0] * 2400)


def test_prepare_turbo_prompt_keeps_long_clip_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_audio_modules(monkeypatch)
    mod = _load_chatterbox_module()
    wav_path = tmp_path / "long_ref.wav"
    _write_wav(wav_path, [0.0] * int(24000 * 5.5))

    effective, tmp_prompt = mod._prepare_turbo_prompt(str(wav_path))
    assert effective == str(wav_path)
    assert tmp_prompt is None


def test_prepare_turbo_prompt_pads_short_clip_above_five_seconds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_audio_modules(monkeypatch)
    mod = _load_chatterbox_module()
    wav_path = tmp_path / "short_ref.wav"
    _write_wav(wav_path, [0.1] * int(24000 * 2.0))

    effective, tmp_prompt = mod._prepare_turbo_prompt(str(wav_path))
    try:
        assert tmp_prompt is not None
        assert Path(effective).is_file()
        assert effective != str(wav_path)
        dur = _wav_duration(Path(effective))
        assert dur > 5.0
        assert dur >= 5.5
    finally:
        if tmp_prompt is not None:
            tmp_prompt.unlink(missing_ok=True)


def test_synthesize_restores_default_conds_after_voice_clone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_audio_modules(monkeypatch)
    mod = _load_chatterbox_module()
    default_conds = {"default": True}
    fake_model = _FakeTurboModel(default_conds=default_conds)

    adapter = mod.Adapter()
    adapter._variant = "turbo"
    adapter._model = fake_model
    adapter._default_conds = default_conds

    short_ref = tmp_path / "short_clone.wav"
    _write_wav(short_ref, [0.1] * int(24000 * 2.0))

    out1 = tmp_path / "out1.wav"
    adapter.synthesize(
        SynthesisRequest(
            text="Clone call",
            output_path=str(out1),
            voice_sample_path=str(short_ref),
        )
    )
    assert len(fake_model.calls) == 1
    first = fake_model.calls[0]
    assert first["prompt_exists"] is True
    assert first["prompt_duration"] is not None and first["prompt_duration"] > 5.0
    assert first["audio_prompt_path"] != str(short_ref)
    assert not Path(first["audio_prompt_path"]).exists()
    assert fake_model.conds != default_conds

    out2 = tmp_path / "out2.wav"
    adapter.synthesize(
        SynthesisRequest(
            text="Back to default",
            output_path=str(out2),
            voice_sample_path=None,
        )
    )
    assert len(fake_model.calls) == 2
    second = fake_model.calls[1]
    assert second["audio_prompt_path"] is None
    assert second["conds_at_call"] is default_conds
    assert out1.is_file() and out2.is_file()
