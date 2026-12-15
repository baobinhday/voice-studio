"""Abstract base classes for isolated TTS and STT adapters."""

from abc import ABC, abstractmethod
from typing import Any

from .schemas import (
    SynthesisRequest,
    SynthesisResult,
    TranscriptionRequest,
    TranscriptionResult,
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
