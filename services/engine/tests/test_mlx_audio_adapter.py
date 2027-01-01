"""Unit tests for the MLX Audio driver adapter's STT transcribe behavior."""

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from voice_studio_sdk import TranscriptionRequest

ADAPTER_PATH = Path(__file__).resolve().parents[1] / "drivers" / "mlx_audio" / "adapter.py"


def _load_mlx_adapter_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("mlx_audio_driver_adapter", ADAPTER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_mlx_adapter_class() -> type[Any]:
    return _load_mlx_adapter_module().Adapter


def test_transcribe_whisper_auto_language_and_translate_no_stray_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    calls: list[tuple[Any, dict[str, Any]]] = []

    class FakeWhisperModel:
        def generate(
            self,
            audio: Any,
            *,
            verbose: bool | None = None,
            language: str | None = None,
            task: str = "transcribe",
            **decode_options: Any,
        ) -> SimpleNamespace:
            calls.append(
                (
                    audio,
                    {
                        "verbose": verbose,
                        "language": language,
                        "task": task,
                        "decode_options": decode_options,
                    },
                )
            )
            return SimpleNamespace(
                text="  Hello world  ",
                language="vi",
                segments=[
                    {"start": 0.0, "end": 1.25, "text": " Hello world "},
                    {"start": 1.25, "end": 2.0, "text": "   "},
                ],
            )

    adapter_cls = _load_mlx_adapter_class()
    adapter = adapter_cls()
    adapter._model = FakeWhisperModel()

    res = adapter.transcribe(
        TranscriptionRequest(audio_path="sample.wav", language="auto", task="translate")
    )

    assert len(calls) == 1
    assert calls[0][0] == "sample.wav"
    assert calls[0][1]["language"] is None
    assert calls[0][1]["task"] == "translate"
    assert calls[0][1]["verbose"] is None
    assert res.text == "Hello world"
    assert res.language == "vi"
    assert res.segments == [{"start": 0.0, "end": 1.25, "text": "Hello world"}]
    assert not (tmp_path / "transcript.txt").exists()


def test_transcribe_forwards_explicit_language() -> None:
    received: dict[str, Any] = {}

    class FakeModel:
        def generate(self, audio: Any, *, language: str | None = None, **kwargs: Any) -> Any:
            received["audio"] = audio
            received["language"] = language
            return SimpleNamespace(text="Xin chào", segments=[], language=None)

    adapter_cls = _load_mlx_adapter_class()
    adapter = adapter_cls()
    adapter._model = FakeModel()

    res = adapter.transcribe(
        TranscriptionRequest(audio_path="vi.wav", language="vi", task="transcribe")
    )

    assert received == {"audio": "vi.wav", "language": "vi"}
    assert res.text == "Xin chào"
    assert res.language == "vi"


def test_transcribe_parakeet_aligned_sentences_and_strict_signature() -> None:
    @dataclass
    class FakeAlignedSentence:
        text: str
        start: float
        end: float

    calls: list[tuple[Any, bool]] = []

    class FakeParakeetModel:
        def generate(self, audio: Any, *, stream: bool = False) -> SimpleNamespace:
            calls.append((audio, stream))
            return SimpleNamespace(
                text="  First sentence. Second sentence.  ",
                sentences=[
                    FakeAlignedSentence(text=" First sentence. ", start=0.1, end=1.4),
                    FakeAlignedSentence(text="Second sentence.", start=1.5, end=2.8),
                ],
            )

    adapter_cls = _load_mlx_adapter_class()
    adapter = adapter_cls()
    adapter._model = FakeParakeetModel()

    res = adapter.transcribe(
        TranscriptionRequest(audio_path="parakeet.wav", language="en", task="translate")
    )

    assert calls == [("parakeet.wav", False)]
    assert res.text == "First sentence. Second sentence."
    assert res.language == "en"
    assert res.segments == [
        {"start": 0.1, "end": 1.4, "text": "First sentence."},
        {"start": 1.5, "end": 2.8, "text": "Second sentence."},
    ]


def test_transcribe_granite_preserves_default_asr_task() -> None:
    received_tasks: list[str] = []

    class FakeGraniteModel:
        def generate(
            self,
            audio: Any,
            *,
            task: str = "asr",
            language: str | None = None,
        ) -> SimpleNamespace:
            received_tasks.append(task)
            return SimpleNamespace(text="ok", segments=[], language=language)

    adapter_cls = _load_mlx_adapter_class()
    adapter = adapter_cls()
    adapter._model = FakeGraniteModel()

    adapter.transcribe(
        TranscriptionRequest(audio_path="granite.wav", language="en", task="transcribe")
    )

    assert received_tasks == ["asr"]


def test_resolve_whisper_processor_repo_dims_and_config_fallback(tmp_path: Path) -> None:
    module = _load_mlx_adapter_module()

    m_turbo = SimpleNamespace(dims=SimpleNamespace(n_vocab=51866, n_mels=128))
    m_en = SimpleNamespace(dims=SimpleNamespace(n_vocab=51864, n_mels=80))
    m_base = SimpleNamespace(dims=SimpleNamespace(n_vocab=51865, n_mels=80))

    assert module._resolve_whisper_processor_repo(m_turbo, str(tmp_path)) == (
        "openai/whisper-large-v3-turbo"
    )
    assert module._resolve_whisper_processor_repo(m_en, str(tmp_path)) == "openai/whisper-base.en"
    assert module._resolve_whisper_processor_repo(m_base, str(tmp_path)) == "openai/whisper-base"

    cfg_dir = tmp_path / "whisper_cfg"
    cfg_dir.mkdir()
    (cfg_dir / "config.json").write_text(
        json.dumps({"n_vocab": 51866, "n_mels": 128}),
        encoding="utf-8",
    )
    assert module._resolve_whisper_processor_repo(SimpleNamespace(), str(cfg_dir)) == (
        "openai/whisper-large-v3-turbo"
    )


def test_ensure_whisper_processor_fallback_and_noops(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_mlx_adapter_module()
    calls: list[tuple[str, bool]] = []
    sentinel_processor = object()

    class FakeWhisperProcessor:
        @staticmethod
        def from_pretrained(repo_id: str, **kwargs: Any) -> object:
            local_only = bool(kwargs.get("local_files_only", False))
            calls.append((repo_id, local_only))
            if local_only:
                raise OSError("not cached locally")
            return sentinel_processor

    fake_transformers = ModuleType("transformers")
    fake_transformers.WhisperProcessor = FakeWhisperProcessor  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    # Attaches fallback processor when _processor is None
    whisper_model = SimpleNamespace(
        _processor=None,
        dims=SimpleNamespace(n_vocab=51866, n_mels=128),
    )
    module._ensure_whisper_processor(whisper_model, str(tmp_path))
    assert whisper_model._processor is sentinel_processor
    assert calls == [
        ("openai/whisper-large-v3-turbo", True),
        ("openai/whisper-large-v3-turbo", False),
    ]

    # No-op when _processor is already populated or missing
    calls.clear()
    existing_proc = object()
    already_loaded = SimpleNamespace(_processor=existing_proc)
    module._ensure_whisper_processor(already_loaded, str(tmp_path))
    assert already_loaded._processor is existing_proc

    non_whisper = SimpleNamespace()
    module._ensure_whisper_processor(non_whisper, str(tmp_path))
    assert calls == []


def test_transcribe_cohere_mlx_defaults_verbatim_and_clean_override() -> None:
    calls: list[tuple[Any, dict[str, Any]]] = []

    class FakeCohereModel:
        model_type = "cohere_asr_v2"

        def generate(
            self,
            audio: Any,
            *,
            language: str = "auto",
            transcript_mode: str = "clean",
            word_timestamps: bool = False,
        ) -> SimpleNamespace:
            calls.append(
                (
                    audio,
                    {
                        "language": language,
                        "transcript_mode": transcript_mode,
                        "word_timestamps": word_timestamps,
                    },
                )
            )
            return SimpleNamespace(
                text="Um hello world. Second sentence here.",
                language="en",
                segments=[
                    {
                        "start": 0.0,
                        "end": 12.0,
                        "text": "Um hello world. Second sentence here.",
                        "words": [
                            {"word": "Um", "start": 0.0, "end": 0.3},
                            {"word": "hello", "start": 0.35, "end": 0.7},
                            {"word": "world.", "start": 0.75, "end": 1.1},
                            {"word": "Second", "start": 2.0, "end": 2.4},
                            {"word": "sentence", "start": 2.45, "end": 2.9},
                            {"word": "here.", "start": 2.95, "end": 3.4},
                        ],
                    }
                ],
            )

    adapter_cls = _load_mlx_adapter_class()
    adapter = adapter_cls()
    adapter._model = FakeCohereModel()
    adapter._model_dir = "/models/mlx-community--cohere-transcribe-2.0-nano-8bit"

    res_default = adapter.transcribe(
        TranscriptionRequest(audio_path="clip.wav", language="auto", task="transcribe")
    )
    assert calls[-1] == (
        "clip.wav",
        {"language": "auto", "transcript_mode": "verbatim", "word_timestamps": True},
    )
    assert res_default.segments == [
        {"start": 0.0, "end": 1.1, "text": "Um hello world."},
        {"start": 2.0, "end": 3.4, "text": "Second sentence here."},
    ]

    adapter.transcribe(
        TranscriptionRequest(
            audio_path="clip.wav",
            language="vi-VN",
            task="transcribe",
            extra_params={"transcript_mode": "clean"},
        )
    )
    assert calls[-1] == (
        "clip.wav",
        {"language": "vi", "transcript_mode": "clean", "word_timestamps": True},
    )


def test_transcribe_cohere_mlx_rejects_translate() -> None:
    class FakeCohereModel:
        model_type = "cohere_asr_v2"

        def generate(
            self,
            audio: Any,
            *,
            language: str = "auto",
            transcript_mode: str = "verbatim",
            word_timestamps: bool = False,
        ) -> SimpleNamespace:
            raise AssertionError("generate should not be called for translate")

    adapter_cls = _load_mlx_adapter_class()
    adapter = adapter_cls()
    adapter._model = FakeCohereModel()

    with pytest.raises(ValueError, match="Whisper"):
        adapter.transcribe(
            TranscriptionRequest(audio_path="clip.wav", language="vi", task="translate")
        )

