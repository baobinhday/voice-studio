"""Unit tests for the universal Transformers driver adapter (Cohere Transcribe 2.0 & Whisper)."""

from __future__ import annotations

import importlib.util
import json
import sys
from collections import UserDict
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from voice_studio_sdk import TranscriptionRequest

ADAPTER_PATH = Path(__file__).resolve().parents[1] / "drivers" / "transformers" / "adapter.py"


def _load_transformers_adapter_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("transformers_driver_adapter", ADAPTER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _install_fake_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    class _NullCtx:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_args: object) -> None:
            return None

    fake_torch = ModuleType("torch")
    fake_torch.float16 = "float16"  # type: ignore[attr-defined]
    fake_torch.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
    fake_torch.float32 = "float32"  # type: ignore[attr-defined]
    fake_torch.cuda = SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: False,
        is_bf16_supported=lambda: False,
        empty_cache=lambda: None,
    )
    fake_torch.backends = SimpleNamespace(  # type: ignore[attr-defined]
        mps=SimpleNamespace(is_available=lambda: False)
    )
    fake_torch.inference_mode = _NullCtx  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)


class _FakeBatchFeature(UserDict[str, Any]):  # like transformers.BatchFeature, not a dict
    def __init__(self, data: dict[str, Any]) -> None:
        super().__init__(data)
        self.moved_to: tuple[str, Any] | None = None

    def to(self, device: str, dtype: Any = None) -> _FakeBatchFeature:
        self.moved_to = (device, dtype)
        return self


def test_cohere_helpers_normalization_and_grouping(tmp_path: Path) -> None:
    module = _load_transformers_adapter_module()

    cfg_dir = tmp_path / "cohere"
    cfg_dir.mkdir()
    (cfg_dir / "config.json").write_text(json.dumps({"model_type": "Cohere_ASR_V2"}), encoding="utf-8")
    assert module._detect_local_model_type(str(cfg_dir)) == "cohere_asr_v2"
    assert module._detect_local_model_type(str(tmp_path / "missing")) == ""

    assert module._normalize_cohere_language("vi-VN") == "vi"
    assert module._normalize_cohere_language("en_US") == "en"
    assert module._normalize_cohere_language("auto") is None
    assert module._normalize_cohere_language("xx-ZZ") is None

    assert module._resolve_transcript_mode(None) == "verbatim"
    assert module._resolve_transcript_mode({}) == "verbatim"
    assert module._resolve_transcript_mode({"transcript_mode": "clean"}) == "clean"
    assert module._resolve_transcript_mode({"transcript_mode": "CLEAN"}) == "clean"
    assert module._resolve_transcript_mode({"transcript_mode": "invalid"}) == "verbatim"

    # Punctuation split, pause gap split (>= 0.7s), and no leading space before punctuation
    items = [[
        {"text": "Xin", "timestamp": (0.0, 0.2)},
        {"text": "chào", "timestamp": (0.25, 0.5)},
        {"text": ".", "timestamp": (0.5, 0.55)},
        {"text": "Tôi", "timestamp": (1.4, 1.6)},
        {"text": "là", "timestamp": (1.65, 1.8)},
        {"text": "Voice", "timestamp": (2.6, 2.9)},
        {"text": "Studio", "timestamp": (2.95, 3.3)},
    ]]
    assert module._group_word_timestamps_into_segments(items) == [
        {"start": 0.0, "end": 0.55, "text": "Xin chào."},
        {"start": 1.4, "end": 1.8, "text": "Tôi là"},
        {"start": 2.6, "end": 3.3, "text": "Voice Studio"},
    ]

    # CJK spacing without inserting ASCII spaces between CJK tokens
    cjk_items = [
        {"word": "你好", "start": 0.0, "end": 0.4},
        {"word": "世界", "start": 0.45, "end": 0.9},
        {"word": "。", "start": 0.9, "end": 1.0},
    ]
    assert module._group_word_timestamps_into_segments(cjk_items) == [
        {"start": 0.0, "end": 1.0, "text": "你好世界。"}
    ]

    # Word count cap (14 words per cue)
    long_words = [
        {"word": f"w{i}", "start": i * 0.2, "end": i * 0.2 + 0.15}
        for i in range(16)
    ]
    grouped_long = module._group_word_timestamps_into_segments(long_words)
    assert len(grouped_long) == 2
    assert len(grouped_long[0]["text"].split()) == 14
    assert len(grouped_long[1]["text"].split()) == 2


def test_cohere_load_transcribe_verbatim_clean_and_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_torch(monkeypatch)
    module = _load_transformers_adapter_module()

    model_dir = tmp_path / "cohere-nano"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"model_type": "cohere_asr_v2"}), encoding="utf-8")

    proc_calls: list[dict[str, Any]] = []
    gen_calls: list[dict[str, Any]] = []
    align_should_raise = {"value": False}

    class FakeProcessor:
        @staticmethod
        def from_pretrained(_path: str, **_kwargs: Any) -> FakeProcessor:
            return FakeProcessor()

        def apply_transcription_request(
            self,
            audio: Any,
            *,
            language: str | None = None,
            transcript_mode: str = "verbatim",
        ) -> _FakeBatchFeature:
            proc_calls.append(
                {
                    "audio_len": len(audio),
                    "language": language,
                    "transcript_mode": transcript_mode,
                }
            )
            return _FakeBatchFeature(
                {
                    "input_features": [0.0] * 10,
                    "attention_mask": [1] * 10,
                    "audio_chunk_index": [0],
                }
            )

        def decode(self, _sequences: Any, skip_special_tokens: bool = True) -> list[str]:
            assert skip_special_tokens is True
            return ["Xin chào các bạn."]

        def align_word_timestamps(
            self,
            transcripts: list[str],
            _alignment_logits: Any,
            _attention_mask: Any,
            *,
            language: str | None = None,
            audio_chunk_index: Any = None,
        ) -> list[list[dict[str, Any]]]:
            if align_should_raise["value"]:
                raise RuntimeError("alignment edge case")
            assert transcripts == ["Xin chào các bạn."]
            assert language == "vi"
            assert audio_chunk_index == [0]
            return [
                [
                    {"text": "Xin", "timestamp": (0.0, 0.25)},
                    {"text": "chào", "timestamp": (0.25, 0.55)},
                    {"text": "các", "timestamp": (0.55, 0.75)},
                    {"text": "bạn.", "timestamp": (0.75, 1.1)},
                ]
            ]

    class FakeModel:
        def __init__(self) -> None:
            self.eval_called = False
            self.device = "cpu"

        @staticmethod
        def from_pretrained(_path: str, **_kwargs: Any) -> FakeModel:
            return FakeModel()

        def to(self, device: str) -> FakeModel:
            self.device = device
            return self

        def eval(self) -> FakeModel:
            self.eval_called = True
            return self

        def generate(self, **kwargs: Any) -> SimpleNamespace:
            gen_calls.append(kwargs)
            return SimpleNamespace(sequences=[[1, 2, 3]], alignment_logits=[0.1, 0.2])

    fake_transformers = ModuleType("transformers")
    fake_transformers.AutoProcessor = FakeProcessor  # type: ignore[attr-defined]
    fake_transformers.AutoModelForSpeechSeq2Seq = FakeModel  # type: ignore[attr-defined]
    fake_transformers.MusicgenForConditionalGeneration = object  # type: ignore[attr-defined]
    fake_transformers.pipeline = lambda *_a, **_kw: (_ for _ in ()).throw(
        AssertionError("pipeline() must not be used for cohere_asr_v2")
    )  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setattr(module, "_load_audio_16k_array", lambda _p: [0.0] * 1600)

    adapter = module.Adapter()
    adapter.load(str(model_dir), "cpu", {"task_type": "stt"})
    assert adapter._cohere_model is not None
    assert adapter._cohere_model.eval_called is True
    assert adapter._pipe is None

    res = adapter.transcribe(
        TranscriptionRequest(audio_path="vi.wav", language="vi-VN", task="transcribe")
    )
    assert proc_calls[-1] == {"audio_len": 1600, "language": "vi", "transcript_mode": "verbatim"}
    assert gen_calls[-1]["return_alignment_logits"] is True
    assert res.text == "Xin chào các bạn."
    assert res.language == "vi"
    assert res.segments == [{"start": 0.0, "end": 1.1, "text": "Xin chào các bạn."}]

    # Explicit clean override
    adapter.transcribe(
        TranscriptionRequest(
            audio_path="vi.wav",
            language="vi",
            task="transcribe",
            extra_params={"transcript_mode": "clean"},
        )
    )
    assert proc_calls[-1]["transcript_mode"] == "clean"

    # Nothing detects the language, so "auto" is not reported as one
    res_auto = adapter.transcribe(
        TranscriptionRequest(audio_path="vi.wav", language="auto", task="transcribe")
    )
    assert res_auto.language is None

    # Graceful fallback when alignment raises
    align_should_raise["value"] = True
    res_fallback = adapter.transcribe(
        TranscriptionRequest(audio_path="vi.wav", language="vi", task="transcribe")
    )
    assert res_fallback.text == "Xin chào các bạn."
    assert res_fallback.segments == []

    # Reject translation task
    with pytest.raises(ValueError, match="Whisper"):
        adapter.transcribe(
            TranscriptionRequest(audio_path="vi.wav", language="vi", task="translate")
        )

    adapter.unload()
    assert adapter._cohere_model is None
    assert adapter._cohere_processor is None


def test_whisper_stt_still_uses_transformers_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_torch(monkeypatch)
    module = _load_transformers_adapter_module()

    whisper_dir = tmp_path / "whisper"
    whisper_dir.mkdir()
    (whisper_dir / "config.json").write_text(json.dumps({"model_type": "whisper"}), encoding="utf-8")

    pipeline_calls: list[tuple[str, str]] = []

    def fake_pipeline(task: str, model: str, **_kwargs: Any) -> Any:
        pipeline_calls.append((task, model))
        return lambda _audio, **_kw: {
            "text": "Hello whisper.",
            "chunks": [{"timestamp": (0.0, 1.2), "text": "Hello whisper."}],
        }

    fake_transformers = ModuleType("transformers")
    fake_transformers.AutoProcessor = object  # type: ignore[attr-defined]
    fake_transformers.MusicgenForConditionalGeneration = object  # type: ignore[attr-defined]
    fake_transformers.pipeline = fake_pipeline  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setattr(module, "_load_audio_16k_mono", lambda p: p)

    adapter = module.Adapter()
    adapter.load(str(whisper_dir), "cpu", {"task_type": "stt"})
    assert pipeline_calls == [("automatic-speech-recognition", str(whisper_dir))]
    assert adapter._cohere_model is None
    res = adapter.transcribe(
        TranscriptionRequest(audio_path="en.wav", language="en", task="translate")
    )
    assert res.text == "Hello whisper."
    assert res.segments == [{"start": 0.0, "end": 1.2, "text": "Hello whisper."}]
