"""ONNX / GGUF runtime driver adapter (runs inside isolated uv venv)."""

from __future__ import annotations

import gc
import wave
from pathlib import Path
from typing import Any

from voice_studio_sdk import (
    BaseSTTAdapter,
    BaseTTSAdapter,
    SynthesisRequest,
    SynthesisResult,
    TranscriptionRequest,
    TranscriptionResult,
)


class Adapter(BaseTTSAdapter, BaseSTTAdapter):
    """Lightweight ONNX/GGUF runtime inspecting model directory layout."""

    def __init__(self) -> None:
        self._model_dir: Path | None = None
        self._session: Any = None
        self._mode: str = "onnx"

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        root = Path(model_dir)
        self._model_dir = root
        onnx_files = sorted(root.rglob("*.onnx"))
        gguf_files = sorted(root.rglob("*.gguf"))
        if onnx_files:
            import onnxruntime as ort

            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if device == "cuda"
                else ["CPUExecutionProvider"]
            )
            self._mode = "onnx"
            self._session = ort.InferenceSession(str(onnx_files[0]), providers=providers)
        elif gguf_files:
            from llama_cpp import Llama

            self._mode = "gguf"
            self._session = Llama(
                model_path=str(gguf_files[0]),
                n_gpu_layers=-1 if device != "cpu" else 0,
                verbose=False,
            )
        else:
            raise FileNotFoundError(f"No .onnx or .gguf weights found in {model_dir}")

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        if self._session is None:
            raise RuntimeError("ONNX/GGUF session is not loaded")
        raise NotImplementedError(
            "Model-specific ONNX/GGUF graph adapter required; create a User Adapter Plugin "
            "or select a curated recipe in Phase 2."
        )

    def transcribe(self, req: TranscriptionRequest) -> TranscriptionResult:
        if self._session is None:
            raise RuntimeError("ONNX/GGUF session is not loaded")
        raise NotImplementedError(
            "Model-specific ONNX/GGUF ASR pipeline required; use transformers or mlx-audio."
        )

    def unload(self) -> None:
        self._session = None
        self._model_dir = None
        gc.collect()
        _ = wave
