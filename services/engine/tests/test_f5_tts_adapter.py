"""Unit tests for shared F5-TTS driver adapter across SWivid/F5-TTS and ViVoice."""

from __future__ import annotations

import importlib.util
import sys
import wave
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from voice_studio_sdk import SynthesisRequest

ADAPTER_PATH = Path(__file__).resolve().parents[1] / "drivers" / "f5_tts" / "adapter.py"


def _load_f5_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("f5_tts_driver_adapter", ADAPTER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_plain_vocab(path: Path, extra_tokens: list[str] | None = None) -> None:
    tokens = [f"tok_{i}" for i in range(25)] + (extra_tokens or [])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(tokens) + "\n", encoding="utf-8")


def _install_fake_f5(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fail_first_v1: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    init_calls: list[dict[str, Any]] = []
    infer_calls: list[dict[str, Any]] = []

    class FakeF5TTS:
        def __init__(
            self,
            *,
            model: str = "F5TTS_v1_Base",
            ckpt_file: str | None = None,
            vocab_file: str | None = None,
            device: str = "cpu",
        ) -> None:
            init_calls.append(
                {
                    "model": model,
                    "ckpt_file": ckpt_file,
                    "vocab_file": vocab_file,
                    "device": device,
                }
            )
            if fail_first_v1 and model == "F5TTS_v1_Base":
                raise RuntimeError("shape mismatch for F5TTS_v1_Base")

        def infer(
            self,
            *,
            ref_file: str,
            ref_text: str,
            gen_text: str,
            speed: float = 1.0,
        ) -> tuple[list[float], int]:
            infer_calls.append(
                {
                    "ref_file": ref_file,
                    "ref_text": ref_text,
                    "gen_text": gen_text,
                    "speed": speed,
                }
            )
            return [0.2] * 2400, 24000

    api_mod = ModuleType("f5_tts.api")
    api_mod.F5TTS = FakeF5TTS  # type: ignore[attr-defined]
    pkg_mod = ModuleType("f5_tts")
    pkg_mod.api = api_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "f5_tts", pkg_mod)
    monkeypatch.setitem(sys.modules, "f5_tts.api", api_mod)
    return init_calls, infer_calls


def test_f5_adapter_prefers_vivoice_6000h_and_lowercases_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_dir = tmp_path / "vivoice"
    model_dir.mkdir(parents=True)
    (model_dir / "model_last.pt").write_bytes(b"1000h")
    _write_plain_vocab(model_dir / "config.json", extra_tokens=["ả", "đ"])
    (model_dir / "model_last_6000h.pt").write_bytes(b"6000h")
    _write_plain_vocab(model_dir / "config_6000h.json", extra_tokens=["ả", "đ"])

    init_calls, infer_calls = _install_fake_f5(monkeypatch)
    mod = _load_f5_module()
    adapter = mod.Adapter()
    adapter.load(
        str(model_dir),
        "cpu",
        {"hf_repo_id": "hynt/F5-TTS-Vietnamese-ViVoice"},
    )

    assert len(init_calls) == 1
    assert init_calls[0]["model"] == "F5TTS_Base"
    assert init_calls[0]["ckpt_file"] == str(model_dir / "model_last_6000h.pt")
    assert init_calls[0]["vocab_file"] == str(model_dir / "config_6000h.json")

    ref_wav = tmp_path / "ref.wav"
    ref_wav.write_bytes(b"wav")
    out_wav = tmp_path / "out.wav"

    with pytest.raises(ValueError, match="reference voice audio"):
        adapter.synthesize(SynthesisRequest(text="Test", output_path=str(out_wav)))

    res = adapter.synthesize(
        SynthesisRequest(
            text="Ảnh hưởng lớn!",
            output_path=str(out_wav),
            voice_sample_path=str(ref_wav),
            reference_text="Đoạn Mẫu Gốc",
            speed=1.1,
        )
    )
    assert res.sample_rate == 24000
    assert res.duration_sec == pytest.approx(0.1, rel=1e-3)
    with wave.open(str(out_wav), "rb") as wf:
        assert wf.getframerate() == 24000
        assert wf.getnframes() == 2400

    assert infer_calls[-1]["gen_text"] == "ảnh hưởng lớn!"
    assert infer_calls[-1]["ref_text"] == "đoạn mẫu gốc"
    assert infer_calls[-1]["speed"] == pytest.approx(1.1)

    adapter.unload()
    assert adapter._model is None
    assert adapter._lowercase_text is False


def test_f5_adapter_falls_back_to_1000h_vivoice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_dir = tmp_path / "vivoice_1000h"
    model_dir.mkdir(parents=True)
    (model_dir / "model_last.pt").write_bytes(b"1000h")
    _write_plain_vocab(model_dir / "config.json", extra_tokens=["ả"])

    init_calls, _ = _install_fake_f5(monkeypatch)
    mod = _load_f5_module()
    adapter = mod.Adapter()
    adapter.load(
        str(model_dir),
        "cpu",
        {"hf_repo_id": "hynt/F5-TTS-Vietnamese-ViVoice"},
    )

    assert init_calls[0]["model"] == "F5TTS_Base"
    assert init_calls[0]["ckpt_file"] == str(model_dir / "model_last.pt")
    assert init_calls[0]["vocab_file"] == str(model_dir / "config.json")


def test_f5_adapter_multivariant_swivid_preserves_case(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_dir = tmp_path / "swivid"
    (model_dir / "F5TTS_Base").mkdir(parents=True)
    (model_dir / "F5TTS_Base" / "model_1200000.pt").write_bytes(b"base")
    _write_plain_vocab(model_dir / "F5TTS_Base" / "vocab.txt")

    (model_dir / "F5TTS_v1_Base").mkdir(parents=True)
    (model_dir / "F5TTS_v1_Base" / "model_1250000.safetensors").write_bytes(b"v1")
    _write_plain_vocab(model_dir / "F5TTS_v1_Base" / "vocab.txt", extra_tokens=["Ả", "ả"])

    init_calls, infer_calls = _install_fake_f5(monkeypatch)
    mod = _load_f5_module()
    adapter = mod.Adapter()
    adapter.load(str(model_dir), "mps", {"hf_repo_id": "SWivid/F5-TTS"})

    assert init_calls[0]["model"] == "F5TTS_v1_Base"
    assert init_calls[0]["ckpt_file"] == str(
        model_dir / "F5TTS_v1_Base" / "model_1250000.safetensors"
    )
    assert init_calls[0]["vocab_file"] == str(model_dir / "F5TTS_v1_Base" / "vocab.txt")
    assert init_calls[0]["device"] == "mps"

    ref_wav = tmp_path / "ref.wav"
    ref_wav.write_bytes(b"wav")
    out_wav = tmp_path / "out_en.wav"
    adapter.synthesize(
        SynthesisRequest(
            text="Hello WORLD!",
            output_path=str(out_wav),
            voice_sample_path=str(ref_wav),
            reference_text="Sample REF",
        )
    )
    assert infer_calls[-1]["gen_text"] == "Hello WORLD!"
    assert infer_calls[-1]["ref_text"] == "Sample REF"


def test_f5_adapter_retries_alternate_arch_on_runtime_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_dir = tmp_path / "custom_f5"
    model_dir.mkdir(parents=True)
    (model_dir / "checkpoint.safetensors").write_bytes(b"weights")
    (model_dir / "config.json").write_text('{"hidden_size": 1024}', encoding="utf-8")
    _write_plain_vocab(model_dir / "vocab.txt")

    init_calls, _ = _install_fake_f5(monkeypatch, fail_first_v1=True)
    mod = _load_f5_module()
    adapter = mod.Adapter()
    adapter.load(str(model_dir), "cpu", {"hf_repo_id": "someone/custom-f5"})

    assert [c["model"] for c in init_calls] == ["F5TTS_v1_Base", "F5TTS_Base"]
    assert init_calls[1]["ckpt_file"] == str(model_dir / "checkpoint.safetensors")
    assert init_calls[1]["vocab_file"] == str(model_dir / "vocab.txt")
