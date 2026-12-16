"""Unit tests for Coqui XTTS-v2 & viXTTS driver adapter and 0-RAM voice discovery."""

from __future__ import annotations

import importlib.util
import json
import sys
import wave
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from voice_studio_sdk import SynthesisRequest

from app.config import Settings
from app.core.events import EventBus
from app.core.model_voices import discover_model_voices
from app.core.pool import ModelPool
from app.db.models import ModelRecord
from app.workers.manager import load_driver_registry

ADAPTER_PATH = Path(__file__).resolve().parents[1] / "drivers" / "coqui_tts" / "adapter.py"


def _load_coqui_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("coqui_tts_driver_adapter", ADAPTER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _install_fake_tts_stack(
    monkeypatch: pytest.MonkeyPatch,
    *,
    has_speakers: bool = True,
) -> dict[str, Any]:
    state: dict[str, Any] = {
        "load_calls": [],
        "to_devices": [],
        "latent_calls": [],
        "inference_calls": [],
        "cuda_available": False,
        "cuda_empty_calls": 0,
    }

    class FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return bool(state["cuda_available"])

        @staticmethod
        def empty_cache() -> None:
            state["cuda_empty_calls"] += 1

    fake_torch = ModuleType("torch")
    fake_torch.cuda = FakeCuda()  # type: ignore[attr-defined]

    class FakeXttsConfig:
        def __init__(self) -> None:
            self.languages = ["en", "es", "fr", "vi"]
            self.audio = SimpleNamespace(output_sample_rate=24000)

        def load_json(self, path: str) -> None:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            if "languages" in data:
                self.languages = list(data["languages"])
            sr = (data.get("audio") or {}).get("output_sample_rate")
            if sr:
                self.audio = SimpleNamespace(output_sample_rate=int(sr))

    class FakeTokenizer:
        def __init__(self) -> None:
            self.char_limits: dict[str, int] = {"en": 250, "zh-cn": 82}

        def preprocess_text(self, txt: str, lang: str) -> str:
            if lang == "vi":
                raise NotImplementedError("Language 'vi' is not supported.")
            return f"cleaned:{lang}:{txt.strip()}"

    class FakeSpeakerManager:
        def __init__(self) -> None:
            self.speakers = (
                {
                    "Claribel Dervla": {
                        "gpt_cond_latent": ("preset", "Claribel Dervla"),
                        "speaker_embedding": ("emb", "Claribel Dervla"),
                    },
                    "Andrew Chipper": {
                        "gpt_cond_latent": ("preset", "Andrew Chipper"),
                        "speaker_embedding": ("emb", "Andrew Chipper"),
                    },
                }
                if has_speakers
                else {}
            )

    class FakeXtts:
        def __init__(self, cfg: FakeXttsConfig) -> None:
            self.config = cfg
            self.tokenizer = FakeTokenizer()
            self.speaker_manager = FakeSpeakerManager()
            self.device = "cpu"

        @classmethod
        def init_from_config(cls, cfg: FakeXttsConfig) -> FakeXtts:
            return cls(cfg)

        def load_checkpoint(
            self,
            cfg: FakeXttsConfig,
            checkpoint_dir: str,
            speaker_file_path: str = "",
            eval: bool = True,
            use_deepspeed: bool = False,
        ) -> None:
            del cfg
            state["load_calls"].append(
                {
                    "checkpoint_dir": checkpoint_dir,
                    "speaker_file_path": speaker_file_path,
                    "eval": eval,
                    "use_deepspeed": use_deepspeed,
                }
            )

        def to(self, device: str) -> FakeXtts:
            self.device = device
            state["to_devices"].append(device)
            return self

        def get_conditioning_latents(self, audio_path: list[str]) -> tuple[Any, Any]:
            state["latent_calls"].append(list(audio_path))
            return ("latent", audio_path[0]), ("emb", audio_path[0])

        def inference(
            self,
            *,
            text: str,
            language: str,
            gpt_cond_latent: Any,
            speaker_embedding: Any,
            speed: float = 1.0,
            temperature: float = 0.75,
            top_k: int = 50,
            top_p: float = 0.85,
            repetition_penalty: float = 5.0,
            length_penalty: float = 1.0,
            enable_text_splitting: bool = False,
        ) -> dict[str, Any]:
            preprocessed = self.tokenizer.preprocess_text(text, language)
            state["inference_calls"].append(
                {
                    "text": text,
                    "preprocessed": preprocessed,
                    "language": language,
                    "gpt_cond_latent": gpt_cond_latent,
                    "speaker_embedding": speaker_embedding,
                    "speed": speed,
                    "temperature": temperature,
                    "top_k": top_k,
                    "top_p": top_p,
                    "repetition_penalty": repetition_penalty,
                    "length_penalty": length_penalty,
                    "enable_text_splitting": enable_text_splitting,
                }
            )
            return {"wav": [0.15] * 1200}

    tts_pkg = ModuleType("TTS")
    tts_sub = ModuleType("TTS.tts")
    configs_sub = ModuleType("TTS.tts.configs")
    xtts_cfg_mod = ModuleType("TTS.tts.configs.xtts_config")
    xtts_cfg_mod.XttsConfig = FakeXttsConfig  # type: ignore[attr-defined]
    models_sub = ModuleType("TTS.tts.models")
    xtts_mod = ModuleType("TTS.tts.models.xtts")
    xtts_mod.Xtts = FakeXtts  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "TTS", tts_pkg)
    monkeypatch.setitem(sys.modules, "TTS.tts", tts_sub)
    monkeypatch.setitem(sys.modules, "TTS.tts.configs", configs_sub)
    monkeypatch.setitem(sys.modules, "TTS.tts.configs.xtts_config", xtts_cfg_mod)
    monkeypatch.setitem(sys.modules, "TTS.tts.models", models_sub)
    monkeypatch.setitem(sys.modules, "TTS.tts.models.xtts", xtts_mod)
    return state


def test_coqui_manifest_and_text_helpers(tmp_path: Path) -> None:
    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    cfg.ensure_dirs()
    registry = load_driver_registry(cfg)
    assert "coqui-tts" in registry
    manifest = registry["coqui-tts"].manifest
    assert manifest.version == "1.0.2"
    assert manifest.python == "3.12"
    assert manifest.hardware["darwin_arm64"] == ["cpu"]
    assert manifest.capabilities.voice_cloning is True
    assert "coqui-tts[codec]" in manifest.dependencies["common"]
    assert "six" in manifest.dependencies["common"]

    mod = _load_coqui_module()
    assert mod._normalize_language("zh") == "zh-cn"
    assert mod._normalize_language("en-US") == "en"
    assert mod._normalize_language("auto") is None
    assert mod._detect_language("Xin chào Việt Nam", ["en", "vi"], "en") == "vi"
    assert mod._detect_language("Hello world", ["en", "vi"], "en") == "en"
    assert mod._clean_vietnamese_text("“Xin   chào…” — bạn!", lowercase=False) == '"Xin chào." - bạn!'
    chunks = mod._split_for_xtts("First sentence here. Second sentence is also concise!", max_chars=25)
    assert len(chunks) >= 2
    assert all(len(c) <= 25 for c in chunks)


def test_coqui_adapter_xtts_v2_mps_runs_cpu_and_presets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_dir = tmp_path / "xtts_v2"
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model": "xtts",
                "languages": ["en", "es", "fr", "zh-cn"],
                "audio": {"output_sample_rate": 24000},
            }
        ),
        encoding="utf-8",
    )
    (model_dir / "speakers_xtts.pth").write_bytes(b"speakers")

    state = _install_fake_tts_stack(monkeypatch, has_speakers=True)
    mod = _load_coqui_module()
    adapter = mod.Adapter()
    adapter.load(str(model_dir), "mps", {"hf_repo_id": "coqui/XTTS-v2"})

    assert state["to_devices"] == ["cpu"]
    assert state["load_calls"][0]["speaker_file_path"] == str(model_dir / "speakers_xtts.pth")

    voices = adapter.list_voices()
    assert [v["id"] for v in voices] == ["Andrew Chipper", "Claribel Dervla"]
    default_voice = next(v for v in voices if v["is_default"])
    assert default_voice["id"] == "Claribel Dervla"

    out_wav = tmp_path / "out_xtts.wav"
    res = adapter.synthesize(
        SynthesisRequest(
            text="Hello from Coqui XTTS-v2.",
            output_path=str(out_wav),
            language="en-US",
            speed=1.15,
            extra_params={"preset_voice_id": "Andrew Chipper", "temperature": 0.65},
        )
    )
    assert res.sample_rate == 24000
    assert res.duration_sec == pytest.approx(0.05, rel=1e-3)
    with wave.open(str(out_wav), "rb") as wf:
        assert wf.getframerate() == 24000
        assert wf.getnframes() == 1200

    assert state["inference_calls"][0]["language"] == "en"
    assert state["inference_calls"][0]["gpt_cond_latent"] == ("preset", "Andrew Chipper")
    assert state["inference_calls"][0]["preprocessed"] == "cleaned:en:Hello from Coqui XTTS-v2."

    adapter.unload()
    assert adapter._model is None


def test_coqui_adapter_vixtts_patches_vi_tokenizer_and_caches_latents(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_dir = tmp_path / "vixtts"
    (model_dir / "samples").mkdir(parents=True)
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model": "xtts",
                "languages": ["en", "vi"],
                "audio": {"output_sample_rate": 24000},
            }
        ),
        encoding="utf-8",
    )
    (model_dir / "vocab.json").write_text(
        json.dumps({"model": {"vocab": {"ả": 10, "Ả": 11}}}),
        encoding="utf-8",
    )
    (model_dir / "vi_sample.wav").write_bytes(b"vi-default")
    (model_dir / "samples" / "nu-nhe-nhang.wav").write_bytes(b"nu")

    state = _install_fake_tts_stack(monkeypatch, has_speakers=False)
    mod = _load_coqui_module()
    adapter = mod.Adapter()
    adapter.load(str(model_dir), "cpu", {"hf_repo_id": "capleaf/viXTTS"})

    assert state["load_calls"][0]["speaker_file_path"] == ""
    voices = adapter.list_voices()
    assert [v["id"] for v in voices] == ["vi_sample", "nu-nhe-nhang"]
    assert voices[0]["is_default"] is True
    assert voices[1]["name"] == "Nữ (Nhẹ nhàng)"
    assert adapter._model.tokenizer.char_limits["vi"] == 250

    out1 = tmp_path / "vi_1.wav"
    adapter.synthesize(
        SynthesisRequest(
            text="Xin chào Việt Nam thân yêu.",
            output_path=str(out1),
            language="vi",
            extra_params={"preset_voice_id": "nu-nhe-nhang"},
        )
    )
    assert state["inference_calls"][-1]["language"] == "vi"
    assert state["inference_calls"][-1]["preprocessed"] == "Xin chào Việt Nam thân yêu."
    assert len(state["latent_calls"]) == 1

    # Second call with same sample hits cache rather than recomputing latents
    out2 = tmp_path / "vi_2.wav"
    adapter.synthesize(
        SynthesisRequest(
            text="Đoạn thứ hai không cần tính lại.",
            output_path=str(out2),
            language="auto",
            extra_params={"preset_voice_id": "nu-nhe-nhang"},
        )
    )
    assert len(state["latent_calls"]) == 1

    # Explicit voice_sample_path clones external clip
    clone_wav = tmp_path / "clone.wav"
    clone_wav.write_bytes(b"clone-ref")
    out3 = tmp_path / "vi_3.wav"
    adapter.synthesize(
        SynthesisRequest(
            text="Nhân bản giọng nói.",
            output_path=str(out3),
            voice_sample_path=str(clone_wav),
        )
    )
    assert len(state["latent_calls"]) == 2
    assert state["latent_calls"][-1] == [str(clone_wav)]


@pytest.mark.asyncio
async def test_discover_model_voices_zero_ram_for_xtts_and_vixtts(tmp_path: Path) -> None:
    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    cfg.ensure_dirs()
    pool = ModelPool(cfg, EventBus(), "dual")

    xtts_dir = tmp_path / "xtts_local"
    xtts_dir.mkdir(parents=True)
    (xtts_dir / "speakers_xtts.pth").write_bytes(b"speakers")
    xtts_rec = ModelRecord(
        hf_repo_id="coqui/XTTS-v2",
        revision_sha="main",
        task_type="tts",
        driver_id="coqui-tts",
        local_path=str(xtts_dir),
        size_bytes=100,
        status="ready",
    )
    src, xtts_voices = await discover_model_voices(xtts_rec, cfg, pool)
    assert src == "builtin"
    assert len(xtts_voices) >= 50
    assert any(v["id"] == "Claribel Dervla" and v["is_default"] for v in xtts_voices)

    vi_dir = tmp_path / "vixtts_local"
    (vi_dir / "samples").mkdir(parents=True)
    (vi_dir / "vi_sample.wav").write_bytes(b"vi")
    (vi_dir / "samples" / "nam-truyen-cam.wav").write_bytes(b"nam")
    vi_rec = ModelRecord(
        hf_repo_id="capleaf/viXTTS",
        revision_sha="main",
        task_type="tts",
        driver_id="coqui-tts",
        local_path=str(vi_dir),
        size_bytes=100,
        status="ready",
    )
    src_vi, vi_voices = await discover_model_voices(vi_rec, cfg, pool)
    assert src_vi == "builtin"
    assert [v["id"] for v in vi_voices] == ["vi_sample", "nam-truyen-cam"]
    assert vi_voices[0]["is_default"] is True
    assert vi_voices[0]["preview_cached"] is True
    assert vi_voices[0]["preview_audio_url"] == f"/api/v1/models/{vi_rec.id}/voices/bundled?voice_id=vi_sample"
    assert vi_voices[1]["name"] == "Nam Truyền Cảm"
    assert vi_voices[1]["gender"] == "male"
    assert vi_voices[1]["style"] == "story"
    assert vi_voices[1]["preview_cached"] is True
    assert vi_voices[1]["preview_audio_url"] == f"/api/v1/models/{vi_rec.id}/voices/bundled?voice_id=nam-truyen-cam"
