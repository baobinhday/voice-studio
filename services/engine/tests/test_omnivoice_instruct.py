"""Tests for OmniVoice instruct sanitization and Qwen3/OmniVoice tag capability matrix."""

from __future__ import annotations

import array
import importlib.util
import sys
import types
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from app.media.text_processor import (
    is_omnivoice_model,
    resolve_model_native_inline_tags,
    resolve_model_supported_tags,
    supports_delivery_instruct,
)

DRIVERS_ROOT = Path(__file__).resolve().parents[1] / "drivers"


def _load_driver_module(name: str) -> Any:
    path = DRIVERS_ROOT / name / "adapter.py"
    spec = importlib.util.spec_from_file_location(f"test_drv_{name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _install_fake_numpy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Minimal stdlib-only numpy shim for adapter unit tests."""

    class _FakeArray:
        ndim = 1

        def __init__(self, data: Any) -> None:
            self._data = list(data) if isinstance(data, (list, tuple)) else [0.0] * 8

        @property
        def size(self) -> int:
            return len(self._data)

        def squeeze(self) -> _FakeArray:
            return self

        def reshape(self, _shape: int) -> _FakeArray:
            return self

        def __mul__(self, _other: Any) -> _FakeArray:
            return self

        def astype(self, _dtype: Any) -> _FakeArray:
            return self

        def tobytes(self) -> bytes:
            return array.array("h", [0] * len(self._data)).tobytes()

        def __len__(self) -> int:
            return len(self._data)

    fake_np = types.ModuleType("numpy")
    fake_np.float32 = float  # type: ignore[attr-defined]
    fake_np.int16 = int  # type: ignore[attr-defined]
    fake_np.asarray = lambda x, dtype=None: x if isinstance(x, _FakeArray) else _FakeArray(x)  # type: ignore[attr-defined]
    fake_np.clip = lambda x, _lo, _hi: x  # type: ignore[attr-defined]
    fake_np.concatenate = lambda chunks: _FakeArray([x for c in chunks for x in c._data])  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "numpy", fake_np)


@pytest.mark.parametrize("driver_name", ["omnivoice", "mlx_audio"])
def test_sanitize_omnivoice_instruct_cases(driver_name: str) -> None:
    mod = _load_driver_module(driver_name)
    sanitize = mod._sanitize_omnivoice_instruct

    # Free-form emotion sentences with no valid OmniVoice attributes return None
    assert sanitize("Speak in a warm, gentle, friendly, reassuring tone.") is None
    assert sanitize("Speak in a smooth, clear, engaging audiobook narration style.") is None
    assert sanitize("   ") is None
    assert sanitize(None) is None

    # Whisper sentence collapses cleanly to "whisper"
    assert sanitize("Speak softly in a quiet, intimate whisper.") == "whisper"
    assert sanitize("thì thầm") == "whisper"

    # Valid structured EN and ZH tokens preserved cleanly
    assert sanitize("female, young adult, high pitch, british accent") == (
        "female, young adult, high pitch, british accent"
    )
    assert sanitize("女，青年，低音调，四川话") == "女，青年，低音调，四川话"

    # Voice Design Panel prose maps safely to structured tokens
    assert (
        sanitize("Warm, rich male voice in his 30s, calm storytelling cadence, clear articulation")
        == "male, middle-aged"
    )
    assert (
        sanitize("Deep, authoritative mature female voice in her 40s, whispering")
        == "female, middle-aged, low pitch, whisper"
    )
    assert sanitize("Young boy voice (around 8–10 years old), bright tone") == (
        "male, child, high pitch"
    )
    # "female" must never accidentally match "male"
    assert sanitize("Crisp female voice") == "female"

    # Mutually exclusive conflict keeps the first valid token per category
    assert sanitize("male, female, elderly, child") == "male, elderly"

    # Accent vs dialect conflict resolves cleanly without mixing (dialect takes ZH priority, matching OmniVoice)
    assert sanitize("male, british accent, 四川话") == "男，四川话"
    assert sanitize("男，四川话，british accent") == "男，四川话"


def test_supported_tags_and_delivery_instruct_matrix() -> None:
    assert is_omnivoice_model("k2-fsa/OmniVoice", "omnivoice") is True
    assert is_omnivoice_model("mlx-community/OmniVoice-8bit", "mlx-audio") is True
    assert is_omnivoice_model("mlx-community/Kokoro-82M-bf16", "mlx-audio") is False

    # OmniVoice uses structured instruct (whisper only), NOT free-form delivery sentences
    assert supports_delivery_instruct("k2-fsa/OmniVoice", "omnivoice") is False
    assert supports_delivery_instruct("mlx-community/OmniVoice-8bit", "mlx-audio") is False

    for repo_id, driver_id in (
        ("k2-fsa/OmniVoice", "omnivoice"),
        ("mlx-community/OmniVoice-8bit", "mlx-audio"),
    ):
        tags = resolve_model_supported_tags(repo_id, driver_id, "tts", [])
        assert tags["sounds"] == ["[laugh]", "[sigh]"]
        assert tags["delivery"] == ["[whispering]"]
        assert tags["syntax"] == "brackets_and_structured_instruct"
        native = resolve_model_native_inline_tags(repo_id, driver_id, [])
        assert native == ["[laughter]", "[sigh]"]

    # Qwen3-TTS 1.7B CustomVoice & VoiceDesign support free-form instruct
    assert supports_delivery_instruct("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", "qwen3-tts") is True
    assert supports_delivery_instruct("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", "qwen3-tts") is True

    # Qwen3-TTS 0.6B CustomVoice and Base do NOT support free-form instruct
    assert supports_delivery_instruct("Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice", "qwen3-tts") is False
    assert supports_delivery_instruct("Qwen/Qwen3-TTS-12Hz-0.6B-Base", "qwen3-tts") is False
    qwen_06b_tags = resolve_model_supported_tags("Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice", "qwen3-tts", "tts", [])
    assert qwen_06b_tags["delivery"] == []
    assert qwen_06b_tags["syntax"] == "pause_only"

    # CosyVoice still supports free-form delivery instruct
    assert supports_delivery_instruct("FunAudioLLM/CosyVoice2-0.5B", "cosyvoice") is True


def test_mlx_audio_adapter_sanitizes_omnivoice_and_guards_qwen3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_numpy(monkeypatch)
    mod = _load_driver_module("mlx_audio")
    from voice_studio_sdk import SynthesisRequest

    captured: list[dict[str, Any]] = []

    class _FakeModel:
        def __init__(self, model_type: str, tts_model_type: str = "") -> None:
            self.model_type = model_type
            self.config = SimpleNamespace(model_type=model_type, tts_model_type=tts_model_type)

        def generate(self, **kwargs: Any):
            captured.append(dict(kwargs))
            yield SimpleNamespace(audio=[0.0] * 16, sample_rate=24000)

    adapter = mod.Adapter()
    out_wav = tmp_path / "out.wav"

    # 1. OmniVoice with invalid free-form emotion drops `instruct` completely
    adapter._model = _FakeModel("omnivoice")
    adapter._model_dir = "/models/OmniVoice-8bit"
    adapter.synthesize(
        SynthesisRequest(
            text="Hello",
            output_path=str(out_wav),
            extra_params={"voice_design_prompt": "Speak in a warm, gentle tone."},
        )
    )
    assert "instruct" not in captured[-1]

    # 2. OmniVoice with whisper emotion passes instruct="whisper"
    adapter.synthesize(
        SynthesisRequest(
            text="Secret",
            output_path=str(out_wav),
            extra_params={"emotion": "whispering"},
        )
    )
    assert captured[-1]["instruct"] == "whisper"

    # 3. Qwen3-TTS cloning drops `instruct`
    adapter._model = _FakeModel("qwen3_tts", tts_model_type="custom_voice")
    adapter._model_dir = "/models/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    adapter.synthesize(
        SynthesisRequest(
            text="Cloned",
            output_path=str(out_wav),
            voice_sample_path=str(out_wav),
            extra_params={"voice_design_prompt": "Happy tone"},
        )
    )
    assert "instruct" not in captured[-1]

    # 4. Qwen3-TTS 0.6B CustomVoice drops `instruct`
    adapter._model = _FakeModel("qwen3_tts", tts_model_type="custom_voice")
    adapter._model_dir = "/models/Qwen3-TTS-12Hz-0.6B-CustomVoice"
    adapter.synthesize(
        SynthesisRequest(
            text="Small",
            output_path=str(out_wav),
            extra_params={"voice_design_prompt": "Happy tone"},
        )
    )
    assert "instruct" not in captured[-1]

    # 5. Qwen3-TTS 1.7B CustomVoice without ref_audio preserves `instruct`
    adapter._model = _FakeModel("qwen3_tts", tts_model_type="custom_voice")
    adapter._model_dir = "/models/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    adapter.synthesize(
        SynthesisRequest(
            text="Expressive",
            output_path=str(out_wav),
            extra_params={"voice_design_prompt": "Speak happily"},
        )
    )
    assert captured[-1]["instruct"] == "Speak happily"

    with wave.open(str(out_wav), "rb") as wf:
        assert wf.getframerate() == 24000
