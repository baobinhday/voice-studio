# Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
"""Pydantic schemas shared between Voice Studio Orchestrator and isolated worker adapters."""

from typing import Any, Literal

from pydantic import BaseModel, Field

TaskType = Literal["tts", "stt", "music", "stem", "svc"]
RuntimeKind = Literal["python", "native", "hybrid"]


class AdapterCapabilities(BaseModel):
    """Capabilities declared by an adapter manifest."""

    voice_cloning: bool = False
    voice_design: bool = False
    streaming: bool = False
    requires_reference_audio: bool = False
    emotions: list[str] = Field(default_factory=list)
    vocals: bool = False
    instrumental: bool = False
    music_cover: bool = False
    music_repaint: bool = False
    stem_2: bool = False
    stem_4: bool = False
    pitch_shift: bool = False
    requires_tasks: list[str] = Field(default_factory=list)


class AdapterManifest(BaseModel):
    """Declarative manifest (manifest.yaml) for built-in drivers and user adapter plugins."""

    id: str
    name: str
    version: str = "1.0.0"
    task: TaskType | Literal["both"] = "tts"
    runtime: RuntimeKind = "python"
    native_binary: str | None = None
    python: str = "3.12"
    capabilities: AdapterCapabilities = Field(default_factory=AdapterCapabilities)
    hardware: dict[str, list[str]] = Field(default_factory=dict)
    dependencies: dict[str, list[str]] = Field(default_factory=dict)
    hf_match: dict[str, list[str]] = Field(default_factory=dict)
    extra_params_schema: dict[str, Any] = Field(default_factory=dict)


class SynthesisRequest(BaseModel):
    """Input payload for TTS synthesis inside a worker."""

    text: str
    output_path: str
    voice_sample_path: str | None = None
    reference_text: str | None = None
    language: str | None = None
    speed: float = 1.0
    seed: int | None = None
    stream: bool = False
    extra_params: dict[str, Any] = Field(default_factory=dict)


class SynthesisResult(BaseModel):
    """Output metadata returned by a TTS adapter."""

    audio_path: str
    sample_rate: int
    duration_sec: float


class TranscriptionRequest(BaseModel):
    """Input payload for STT transcription inside a worker."""

    audio_path: str
    language: str | None = None
    task: Literal["transcribe", "translate"] = "transcribe"
    extra_params: dict[str, Any] = Field(default_factory=dict)


class TranscriptionResult(BaseModel):
    """Output transcription returned by an STT adapter."""

    text: str
    language: str | None = None
    segments: list[dict[str, Any]] = Field(default_factory=list)


class MusicGenerationRequest(BaseModel):
    """Input payload for music generation, cover, or repaint inside a worker."""

    mode: Literal["create", "cover", "repaint"] = "create"
    prompt: str = ""
    lyrics: str = ""
    style_tags: str = ""
    instrumental: bool = False
    language: str | None = None
    bpm: int | None = None
    musical_key: str | None = None
    duration_sec: float = 60.0
    seed: int | None = None
    source_audio_path: str | None = None
    cover_strength: float = 0.65
    repaint_start_sec: float | None = None
    repaint_end_sec: float | None = None
    output_path: str
    extra_params: dict[str, Any] = Field(default_factory=dict)


class MusicGenerationResult(BaseModel):
    """Output metadata returned by a music generation adapter."""

    audio_path: str
    sample_rate: int
    duration_sec: float
    seed: int | None = None
    lyrics: str = ""
    style_tags: str = ""
    bpm: int | None = None
    musical_key: str | None = None
    title: str = ""


class StemSeparationRequest(BaseModel):
    """Input payload for audio stem separation inside a worker."""

    audio_path: str
    output_dir: str
    stems: Literal[2, 4] = 2
    extra_params: dict[str, Any] = Field(default_factory=dict)


class StemSeparationResult(BaseModel):
    """Output stem file map returned by a stem separation adapter."""

    stems: dict[str, str] = Field(default_factory=dict)
    sample_rate: int
    duration_sec: float


class VoiceConversionRequest(BaseModel):
    """Input payload for speech or singing voice conversion inside a worker."""

    source_audio_path: str
    target_voice_path: str
    output_path: str
    f0_condition: bool = True
    auto_f0_adjust: bool = False
    pitch_shift: int = 0
    diffusion_steps: int = 35
    cfg_rate: float = 0.7
    extra_params: dict[str, Any] = Field(default_factory=dict)


class VoiceConversionResult(BaseModel):
    """Output metadata returned by a voice conversion adapter."""

    audio_path: str
    sample_rate: int
    duration_sec: float
