"""Orpheus 3B Expressive TTS adapter (GGUF llama.cpp or PyTorch Safetensors + SNAC 24kHz)."""

from __future__ import annotations

import contextlib
import gc
import wave
from pathlib import Path
from typing import Any

from voice_studio_sdk import BaseTTSAdapter, SynthesisRequest, SynthesisResult

ORPHEUS_SAMPLE_RATE = 24000
SOS_SPEECH_ID = 128257
EOS_SPEECH_ID = 128258
AUDIO_BASE_ID = 128266
PROMPT_PREFIX_IDS = [128259, 128000]
PROMPT_SUFFIX_IDS = [128009, 128260, 128261, 128257]

ORPHEUS_PRESETS: list[dict[str, Any]] = [
    {"id": "tara", "name": "Tara (Female)", "description": "Warm, conversational English voice (default)", "language": "en", "gender": "female", "is_default": True},
    {"id": "leah", "name": "Leah (Female)", "description": "Expressive English female voice", "language": "en", "gender": "female", "is_default": False},
    {"id": "jess", "name": "Jess (Female)", "description": "Natural English female voice", "language": "en", "gender": "female", "is_default": False},
    {"id": "leo", "name": "Leo (Male)", "description": "Balanced English male voice", "language": "en", "gender": "male", "is_default": False},
    {"id": "dan", "name": "Dan (Male)", "description": "Friendly English male voice", "language": "en", "gender": "male", "is_default": False},
    {"id": "mia", "name": "Mia (Female)", "description": "Bright English female voice", "language": "en", "gender": "female", "is_default": False},
    {"id": "zac", "name": "Zac (Male)", "description": "Energetic English male voice", "language": "en", "gender": "male", "is_default": False},
    {"id": "zoe", "name": "Zoe (Female)", "description": "Calm, smooth English female voice", "language": "en", "gender": "female", "is_default": False},
]


def _decode_snac_frames(raw_audio_tokens: list[int]) -> tuple[list[int], list[int], list[int]]:
    """Extract and unpack Orpheus 7-token SNAC frames into 3 hierarchical codebook layers."""
    tokens = list(raw_audio_tokens)
    if SOS_SPEECH_ID in tokens:
        start = len(tokens) - tokens[::-1].index(SOS_SPEECH_ID)
        tokens = tokens[start:]
    if EOS_SPEECH_ID in tokens:
        tokens = tokens[: tokens.index(EOS_SPEECH_ID)]

    audio_ids = [t for t in tokens if t >= AUDIO_BASE_ID]
    frame_count = len(audio_ids) // 7
    if frame_count <= 0:
        return [], [], []
    audio_ids = audio_ids[: frame_count * 7]

    layer_1: list[int] = []
    layer_2: list[int] = []
    layer_3: list[int] = []
    for i in range(0, len(audio_ids), 7):
        codes = [max(0, min(4095, audio_ids[i + j] - AUDIO_BASE_ID - j * 4096)) for j in range(7)]
        layer_1.append(codes[0])
        layer_2.extend([codes[1], codes[4]])
        layer_3.extend([codes[2], codes[3], codes[5], codes[6]])
    return layer_1, layer_2, layer_3


def _find_preferred_gguf(root: Path) -> Path | None:
    files = sorted(root.rglob("*.gguf"))
    if not files:
        return None
    for preferred in ("q4_k_m", "q5_k_m", "q8_0", "q4_0"):
        for f in files:
            if preferred in f.name.lower():
                return f
    return files[0]


def _resolve_voice(extra: dict[str, Any]) -> str:
    raw = str(extra.get("preset_voice_id") or extra.get("voice") or "tara").strip().lower()
    valid = {p["id"] for p in ORPHEUS_PRESETS}
    return raw if raw in valid else "tara"


def _flush_cache(torch: Any) -> None:
    gc.collect()
    with contextlib.suppress(RuntimeError, AttributeError):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()


class Adapter(BaseTTSAdapter):
    """Cross-platform Orpheus 3B adapter (GGUF llama.cpp + PyTorch safetensors fallback)."""

    def __init__(self) -> None:
        self._mode: str = ""
        self._llm: Any = None
        self._model: Any = None
        self._tokenizer: Any = None
        self._snac: Any = None
        self._device: str = "cpu"
        self._snac_device: str = "cpu"

    def list_voices(self) -> list[dict[str, Any]]:
        return list(ORPHEUS_PRESETS)

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        import torch  # type: ignore[import-not-found]
        from snac import SNAC  # type: ignore[import-not-found]

        root = Path(model_dir)
        gguf_path = _find_preferred_gguf(root)
        # Keep SNAC on CPU for macOS MPS to avoid conv1d backend issues.
        self._snac_device = "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"
        self._snac = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to(self._snac_device)

        if gguf_path is not None:
            from llama_cpp import Llama  # type: ignore[import-not-found]

            n_gpu_layers = -1 if device in {"cuda", "mps", "mlx"} else 0
            self._llm = Llama(
                model_path=str(gguf_path),
                n_ctx=4096,
                n_gpu_layers=n_gpu_layers,
                verbose=False,
            )
            self._mode = "gguf"
            self._device = device
            return

        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

        if device == "cuda" and torch.cuda.is_available():
            target_dev = "cuda"
            dtype = torch.bfloat16 if getattr(torch.cuda, "is_bf16_supported", lambda: False)() else torch.float16
        elif device in {"mps", "mlx"} and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            target_dev = "mps"
            dtype = torch.float16
        else:
            target_dev = "cpu"
            dtype = torch.float32

        self._tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self._model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        ).to(target_dev).eval()
        self._mode = "pytorch"
        self._device = target_dev

    def _generate_tokens_gguf(self, prompt_text: str, extra: dict[str, Any]) -> list[int]:
        text_tokens = self._llm.tokenize(prompt_text.encode("utf-8"), add_bos=False)
        prompt_tokens = PROMPT_PREFIX_IDS + list(text_tokens) + PROMPT_SUFFIX_IDS
        max_tokens = int(extra.get("max_new_tokens") or 2048)
        temperature = float(extra.get("temperature") or 0.6)
        top_p = float(extra.get("top_p") or 0.95)
        repeat_penalty = float(extra.get("repetition_penalty") or 1.1)

        generated: list[int] = []
        for token_id in self._llm.generate(
            prompt_tokens,
            temp=temperature,
            top_p=top_p,
            repeat_penalty=repeat_penalty,
        ):
            tid = int(token_id)
            if tid == EOS_SPEECH_ID:
                break
            generated.append(tid)
            if len(generated) >= max_tokens:
                break
        return generated

    def _generate_tokens_pytorch(self, prompt_text: str, extra: dict[str, Any]) -> list[int]:
        import torch  # type: ignore[import-not-found]

        text_ids = self._tokenizer(prompt_text, add_special_tokens=False).input_ids
        prompt_ids = PROMPT_PREFIX_IDS + list(text_ids) + PROMPT_SUFFIX_IDS
        input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=self._device)
        max_tokens = int(extra.get("max_new_tokens") or 2048)
        with torch.inference_mode():
            out_ids = self._model.generate(
                input_ids=input_tensor,
                max_new_tokens=max_tokens,
                do_sample=True,
                temperature=float(extra.get("temperature") or 0.6),
                top_p=float(extra.get("top_p") or 0.95),
                repetition_penalty=float(extra.get("repetition_penalty") or 1.1),
                eos_token_id=EOS_SPEECH_ID,
            )
        return [int(t) for t in out_ids[0, input_tensor.shape[1] :].detach().cpu().tolist()]

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        if self._snac is None or not self._mode:
            raise RuntimeError("Orpheus TTS model is not loaded")

        import numpy as np
        import torch  # type: ignore[import-not-found]

        extra = req.extra_params or {}
        voice = _resolve_voice(extra)
        prompt_text = f"{voice}: {req.text.strip()}"

        if self._mode == "gguf":
            token_ids = self._generate_tokens_gguf(prompt_text, extra)
        else:
            token_ids = self._generate_tokens_pytorch(prompt_text, extra)

        l1, l2, l3 = _decode_snac_frames(token_ids)
        if not l1:
            raise RuntimeError("Orpheus TTS did not produce valid SNAC audio tokens")

        z1 = torch.tensor(l1, dtype=torch.long, device=self._snac_device).unsqueeze(0)
        z2 = torch.tensor(l2, dtype=torch.long, device=self._snac_device).unsqueeze(0)
        z3 = torch.tensor(l3, dtype=torch.long, device=self._snac_device).unsqueeze(0)
        with torch.inference_mode():
            waveform = self._snac.decode([z1, z2, z3])

        arr = np.asarray(waveform.detach().float().cpu().numpy(), dtype=np.float32).squeeze()
        if arr.size == 0:
            raise RuntimeError("Orpheus SNAC decoder produced empty audio")

        if req.speed and abs(float(req.speed) - 1.0) > 0.02:
            with contextlib.suppress(ImportError):
                import librosa  # type: ignore[import-not-found]

                rate = max(0.5, min(float(req.speed), 2.0))
                arr = librosa.effects.time_stretch(arr, rate=rate)

        arr = np.clip(arr, -1.0, 1.0)
        pcm16 = (arr * 32767.0).astype(np.int16)

        out = Path(req.output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(ORPHEUS_SAMPLE_RATE)
            wf.writeframes(pcm16.tobytes())

        _flush_cache(torch)
        return SynthesisResult(
            audio_path=req.output_path,
            sample_rate=ORPHEUS_SAMPLE_RATE,
            duration_sec=float(len(pcm16) / max(ORPHEUS_SAMPLE_RATE, 1)),
        )

    def unload(self) -> None:
        self._llm = None
        self._model = None
        self._tokenizer = None
        self._snac = None
        self._mode = ""
        with contextlib.suppress(ImportError):
            import torch  # type: ignore[import-not-found]

            _flush_cache(torch)
        gc.collect()
