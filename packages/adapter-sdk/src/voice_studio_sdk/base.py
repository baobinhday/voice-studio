"""Abstract base classes for isolated TTS, STT, Music, Stem, and SVC adapters."""

from abc import ABC, abstractmethod
from typing import Any

from .schemas import (
    MusicGenerationRequest,
    MusicGenerationResult,
    StemSeparationRequest,
    StemSeparationResult,
    SynthesisRequest,
    SynthesisResult,
    TranscriptionRequest,
    TranscriptionResult,
    VoiceConversionRequest,
    VoiceConversionResult,
)


class BaseTTSAdapter(ABC):
    """Base contract for Text-to-Speech model adapters."""

    @abstractmethod
    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        """Load model weights into memory/VRAM from local cache directory."""

    @abstractmethod
    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        """Synthesize speech to req.output_path and return audio metadata."""

    @abstractmethod
    def unload(self) -> None:
        """Release model weights and clear accelerator caches."""

    def list_voices(self) -> list[dict[str, Any]]:
        """Return optional built-in preset voices supported by this loaded model."""
        return []


class BaseSTTAdapter(ABC):
    """Base contract for Speech-to-Text model adapters."""

    @abstractmethod
    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        """Load ASR model weights into memory/VRAM."""

    @abstractmethod
    def transcribe(self, req: TranscriptionRequest) -> TranscriptionResult:
        """Transcribe audio file into text and timestamped segments."""

    @abstractmethod
    def unload(self) -> None:
        """Release model weights and clear accelerator caches."""

    def list_voices(self) -> list[dict[str, Any]]:
        """Return optional built-in preset voices supported by this loaded model."""
        return []


class BaseMusicAdapter(ABC):
    """Base contract for Music generation, cover, and repaint adapters."""

    @abstractmethod
    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        """Load music generation weights into memory/VRAM."""

    @abstractmethod
    def generate_music(self, req: MusicGenerationRequest) -> MusicGenerationResult:
        """Generate, cover, or repaint a track to req.output_path."""

    @abstractmethod
    def unload(self) -> None:
        """Release model weights and clear accelerator caches."""


class BaseStemAdapter(ABC):
    """Base contract for audio stem separation adapters."""

    @abstractmethod
    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        """Load source separation weights into memory/VRAM."""

    @abstractmethod
    def separate_stems(self, req: StemSeparationRequest) -> StemSeparationResult:
        """Separate audio into stems inside req.output_dir."""

    @abstractmethod
    def unload(self) -> None:
        """Release model weights and clear accelerator caches."""


class BaseSVCAdapter(ABC):
    """Base contract for zero-shot Singing/Speech Voice Conversion adapters."""

    @abstractmethod
    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        """Load voice conversion weights into memory/VRAM."""

    @abstractmethod
    def convert_voice(self, req: VoiceConversionRequest) -> VoiceConversionResult:
        """Convert source vocals to target voice at req.output_path."""

    @abstractmethod
    def unload(self) -> None:
        """Release model weights and clear accelerator caches."""
