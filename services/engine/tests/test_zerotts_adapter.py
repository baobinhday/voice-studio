"""Unit tests for the ZeroTTS driver manifest, adapter, speed atempo, and voice discovery."""

from __future__ import annotations

import importlib.util
import json
import struct
import sys
import wave
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from voice_studio_sdk import SynthesisRequest

from app.config import Settings
from app.core.events import EventBus
from app.core.model_voices import discover_model_voices
from app.core.pool import ModelPool
from app.db.models import ModelRecord
from app.workers.manager import load_driver_registry

ADAPTER_PATH = Path(__file__).resolve().parents[1] / "drivers" / "zerotts" / "adapter.py"


def _load_zerotts_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("zerotts_driver_adapter", ADAPTER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_wav(path: Path, frames_count: int = 4800, sr: int = 48000) -> None:
    frames = struct.pack("<" + "h" * frames_count, *([500] * frames_count))
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(frames)


def test_zerotts_manifest_registered(tmp_path: Path) -> None:
    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    cfg.ensure_dirs()
    registry = load_driver_registry(cfg)
    assert "zerotts" in registry
    manifest = registry["zerotts"].manifest
    assert manifest.version == "1.0.2"
    assert manifest.task == "tts"
    assert manifest.capabilities.voice_cloning is False
    assert manifest.capabilities.voice_design is False
    assert manifest.capabilities.streaming is True
    assert "zerotts" in manifest.dependencies["common"]
    assert "tokenizers>=0.20.0,<1" in manifest.dependencies["common"]
    assert "onnxruntime" in manifest.dependencies["common"]


def test_zerotts_adapter_load_fallback_voices_and_synthesize(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_dir = tmp_path / "zerotts-model"
    (model_dir / "onnx").mkdir(parents=True)
    (model_dir / "onnx" / "decoder.onnx").write_bytes(b"onnx")
    (model_dir / "voices" / "baotrang").mkdir(parents=True)
    (model_dir / "voices" / "baotrang" / "meta.json").write_text(
        json.dumps({"name": "Bảo Trang", "description": "Nữ miền Nam nhẹ nhàng", "language": "vi"}),
        encoding="utf-8",
    )
    (model_dir / "voices" / "maichi").mkdir(parents=True)
    (model_dir / "voices" / "maichi" / "meta.json").write_text(
        json.dumps({"name": "Mai Chi", "gender": "female", "accent": "north"}),
        encoding="utf-8",
    )

    user_voices = tmp_path / "user-voices"
    (user_voices / "custom_speaker").mkdir(parents=True)
    (user_voices / "custom_speaker" / "meta.json").write_text(
        json.dumps({"name": "Custom Speaker", "description": "User pack"}),
        encoding="utf-8",
    )
    monkeypatch.setenv("ZEROTTS_VOICES_HOME", str(user_voices))

    load_calls: list[str] = []
    synth_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    class FakeZeroTTS:
        sample_rate = 48000

        def __init__(self, source: str, *, _internal: bool = False) -> None:
            if not _internal:
                raise TypeError("direct local init unsupported in this mock")
            self._source = source

        @classmethod
        def from_pretrained(cls, source: str) -> FakeZeroTTS:
            load_calls.append(source)
            if source == str(model_dir):
                raise ValueError("local path requires repo id in this mock")
            return cls(source, _internal=True)

        def list_voices(self) -> list[str]:
            return ["baotrang", "maichi", "custom_speaker"]

        def synthesize(
            self,
            text: str,
            *,
            voice: str | None = None,
            cfg_scale: float = 1.0,
            audio_temperature: float = 0.8,
            audio_topk: int = 25,
            audio_topp: float = 0.95,
            audio_repetition_penalty: float = 1.2,
            eoa_extra_frames: int = 1,
        ) -> list[list[float]]:
            synth_calls.append(
                (
                    (text,),
                    {
                        "voice": voice,
                        "cfg_scale": cfg_scale,
                        "audio_temperature": audio_temperature,
                        "audio_topk": audio_topk,
                        "audio_topp": audio_topp,
                        "audio_repetition_penalty": audio_repetition_penalty,
                        "eoa_extra_frames": eoa_extra_frames,
                    },
                )
            )
            # Shape (1, 4800) float32-like chunk -> 0.1s at 48kHz
            return [[0.25] * 4800]

    fake_pkg = ModuleType("zerotts")
    fake_pkg.ZeroTTS = FakeZeroTTS  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "zerotts", fake_pkg)

    mod = _load_zerotts_module()
    adapter = mod.Adapter()
    adapter.load(str(model_dir), "cpu", {"hf_repo_id": "zeroweight-ai/ZeroTTS"})

    # Tried local ONNX dir first, then fell back cleanly to repo_id
    assert load_calls == [str(model_dir), "zeroweight-ai/ZeroTTS"]

    voices = adapter.list_voices()
    assert [v["id"] for v in voices] == ["baotrang", "maichi", "custom_speaker"]
    assert voices[0]["name"] == "Bảo Trang"
    assert voices[0]["description"] == "Nữ miền Nam nhẹ nhàng"
    assert voices[1]["is_default"] is True
    assert voices[1]["description"] == "female, north"
    assert voices[2]["name"] == "Custom Speaker"

    # Prevent FFmpeg invocation for speed=1.0
    atempo_called: list[float] = []
    monkeypatch.setattr(
        mod,
        "_apply_speed_atempo",
        lambda path, spd: atempo_called.append(spd) or True,
    )

    out1 = tmp_path / "out_default.wav"
    res1 = adapter.synthesize(
        SynthesisRequest(text="Xin chào ZeroTTS.", output_path=str(out1), speed=1.0)
    )
    assert res1.sample_rate == 48000
    assert res1.duration_sec == pytest.approx(0.1, rel=1e-3)
    assert out1.is_file()
    assert synth_calls[-1][1]["voice"] == "maichi"
    assert synth_calls[-1][1]["cfg_scale"] == 1.0
    assert atempo_called == []

    # Explicit preset voice + custom sampling overrides + speed != 1.0
    out2 = tmp_path / "out_custom.wav"
    adapter.synthesize(
        SynthesisRequest(
            text="Xin chào 2026!",
            output_path=str(out2),
            speed=1.35,
            extra_params={
                "preset_voice_id": "baotrang",
                "cfg_scale": 1.8,
                "audio_temperature": 0.65,
                "audio_topk": 15,
                "audio_topp": 0.9,
                "audio_repetition_penalty": 1.15,
                "eoa_extra_frames": 2,
            },
        )
    )
    assert synth_calls[-1][1]["voice"] == "baotrang"
    assert synth_calls[-1][1]["cfg_scale"] == pytest.approx(1.8)
    assert synth_calls[-1][1]["audio_temperature"] == pytest.approx(0.65)
    assert synth_calls[-1][1]["audio_topk"] == 15
    assert synth_calls[-1][1]["audio_topp"] == pytest.approx(0.9)
    assert synth_calls[-1][1]["audio_repetition_penalty"] == pytest.approx(1.15)
    assert synth_calls[-1][1]["eoa_extra_frames"] == 2
    assert atempo_called == [1.35]

    adapter.unload()
    assert adapter._engine is None
    assert adapter.list_voices() == []


def test_zerotts_build_atempo_filter_and_apply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_zerotts_module()
    assert mod._build_atempo_filter(0.25) == "atempo=0.5,atempo=0.5"
    assert mod._build_atempo_filter(0.5) == "atempo=0.5"
    assert mod._build_atempo_filter(1.5) == "atempo=1.5"
    assert mod._build_atempo_filter(2.5) == "atempo=2,atempo=1.25"

    wav_path = tmp_path / "sample.wav"
    _write_wav(wav_path, frames_count=9600, sr=48000)

    recorded_cmds: list[list[str]] = []

    class _Proc:
        returncode = 0

    def _fake_run(cmd: list[str], **_kwargs: Any) -> _Proc:
        recorded_cmds.append(cmd)
        out_file = Path(cmd[-1])
        _write_wav(out_file, frames_count=4800, sr=48000)
        return _Proc()

    monkeypatch.setattr(mod, "_resolve_ffmpeg", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(mod.subprocess, "run", _fake_run)

    applied = mod._apply_speed_atempo(wav_path, 2.0)
    assert applied is True
    assert len(recorded_cmds) == 1
    assert "atempo=2" in recorded_cmds[0]
    sr, dur = mod._read_wav_meta(wav_path)
    assert sr == 48000
    assert dur == pytest.approx(0.1, rel=1e-3)


@pytest.mark.asyncio
async def test_discover_zerotts_model_voices_repo_and_user_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_dir = tmp_path / "repo"
    (model_dir / "voices" / "kimoanh").mkdir(parents=True)
    (model_dir / "voices" / "kimoanh" / "voice.npz").write_bytes(b"npz")
    (model_dir / "voices" / "kimoanh" / "meta.json").write_text(
        json.dumps({"name": "Kim Oanh", "description": "Nữ Hà Nội", "language": "vi"}),
        encoding="utf-8",
    )
    (model_dir / "voices" / "maichi").mkdir(parents=True)
    (model_dir / "voices" / "maichi" / "voice.npz").write_bytes(b"npz")

    user_dir = tmp_path / "user_zerotts_voices"
    (user_dir / "custom_vi").mkdir(parents=True)
    (user_dir / "custom_vi" / "voice.npz").write_bytes(b"npz")
    (user_dir / "custom_vi" / "meta.json").write_text(
        json.dumps({"name": "Giọng Riêng", "description": "Custom ZeroTTS zip"}),
        encoding="utf-8",
    )
    monkeypatch.setenv("ZEROTTS_VOICES_HOME", str(user_dir))

    settings = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    record = ModelRecord(
        id="m_zerotts",
        hf_repo_id="zeroweight-ai/ZeroTTS",
        task_type="tts",
        driver_id="zerotts",
        local_path=str(model_dir),
        size_bytes=900_000_000,
        trust_remote_code_approved=False,
        status="ready",
    )
    pool = ModelPool(settings, EventBus(), "dual")
    source, voices = await discover_model_voices(record, settings, pool)
    assert source == "manifest"
    ids = {v["id"]: v for v in voices}
    assert set(ids.keys()) == {"kimoanh", "maichi", "custom_vi"}
    assert ids["kimoanh"]["name"] == "Kim Oanh"
    assert ids["kimoanh"]["description"] == "Nữ Hà Nội"
    assert ids["maichi"]["is_default"] is True
    assert ids["kimoanh"]["is_default"] is False
    assert ids["custom_vi"]["name"] == "Giọng Riêng"
