"""Pydantic schemas shared between Voice Studio Orchestrator and isolated worker adapters."""

from typing import Any, Literal
from pydantic import BaseModel, Field

TaskType = Literal["tts", "stt"]


class AdapterCapabilities(BaseModel):
    """Capabilities declared by an adapter manifest."""

    voice_cloning: bool = False
    voice_design: bool = False
    streaming: bool = False
    emotions: list[str] = Field(default_factory=list)


class AdapterManifest(BaseModel):
    """Declarative manifest (manifest.yaml) for built-in drivers and user adapter plugins."""

    id: str
    name: str
    version: str = "1.0.0"
    task: TaskType | Literal["both"] = "tts"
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
