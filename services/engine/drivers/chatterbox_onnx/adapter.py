"""Curated ResembleAI Chatterbox Turbo ONNX driver adapter (pure onnxruntime, no PyTorch)."""

from __future__ import annotations

import gc
import math
import wave
from pathlib import Path
from typing import Any

from voice_studio_sdk import BaseTTSAdapter, SynthesisRequest, SynthesisResult

SAMPLE_RATE = 24000
START_SPEECH_TOKEN = 6561
STOP_SPEECH_TOKEN = 6562
SILENCE_TOKEN = 4299
NUM_KV_HEADS = 16
HEAD_DIM = 64
PRECISION_SUFFIXES: tuple[str, ...] = ("_quantized", "_fp16", "", "_q4", "_q4f16")


def _punc_norm(text: str) -> str:
    """Normalize punctuation to match ResembleAI ChatterboxTurboTTS while preserving inline tags."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return "You need to add some text for me to talk."
    if cleaned[0].islower():
        cleaned = cleaned[0].upper() + cleaned[1:]
    for old_seq, new_seq in (
        ("…", ", "),
        (":", ","),
        ("—", "-"),
        ("–", "-"),
        (" ,", ","),
        ("“", '"'),
        ("”", '"'),
        ("‘", "'"),
        ("’", "'"),
    ):
        cleaned = cleaned.replace(old_seq, new_seq)
    cleaned = " ".join(cleaned.split()).replace(" ,", ",").rstrip(" ")
    if not any(cleaned.endswith(p) for p in (".", "!", "?", "-", ",")):
        cleaned += "."
    return cleaned


def _sample_next_token(
    logits: Any,
    temperature: float,
    top_k: int,
    top_p: float,
    rng: Any,
) -> int:
    """Sample next speech token with temperature, top-k, and top-p (mirrors PyTorch Turbo)."""
    import numpy as np

    scores = np.asarray(logits[0], dtype=np.float64).copy()
    if START_SPEECH_TOKEN < scores.size:
        scores[START_SPEECH_TOKEN] = -np.inf
    if temperature <= 1e-4:
        return int(np.argmax(scores))

    scores = scores / float(temperature)
    if 0 < top_k < scores.size:
        kth = scores.size - top_k
        partition = np.argpartition(scores, kth)
        scores[partition[:kth]] = -np.inf

    max_score = float(np.max(scores))
    if not math.isfinite(max_score):
        return STOP_SPEECH_TOKEN

    probs = np.exp(scores - max_score)
    probs[~np.isfinite(scores)] = 0.0
    total = float(np.sum(probs))
    if total <= 0.0 or not math.isfinite(total):
        return int(np.argmax(scores))
    probs /= total

    if 0.0 < top_p < 1.0:
        order = np.argsort(probs)[::-1]
        sorted_probs = probs[order]
        cum_probs = np.cumsum(sorted_probs)
        remove = cum_probs > top_p
        # Keep the first token that pushes cumulative mass past top_p (always >= 1 token).
        remove[1:] = remove[:-1].copy()
        remove[0] = False
        filtered = np.zeros_like(probs)
        keep_idx = order[~remove]
        filtered[keep_idx] = probs[keep_idx]
        fsum = float(np.sum(filtered))
        if fsum > 0.0 and math.isfinite(fsum):
            probs = filtered / fsum

    return int(rng.choice(scores.size, p=probs))


def _locate_onnx_graph(model_dir: Path, name: str) -> Path:
    """Locate an ONNX graph for `name` preferring Q4 quantized variants when present."""
    search_dirs = [model_dir / "onnx", model_dir]
    for folder in search_dirs:
        if not folder.is_dir():
            continue
        for suffix in PRECISION_SUFFIXES:
            candidate = folder / f"{name}{suffix}.onnx"
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(
        f"Missing ONNX graph for '{name}' inside {model_dir} (checked suffixes: {PRECISION_SUFFIXES})"
    )


def _prepare_reference_audio(
    sample_path: str,
    min_duration_sec: float = 5.05,
    target_duration_sec: float = 5.5,
) -> Any:
    """Load mono 24kHz float32 reference audio and pad short clips cleanly past 5s."""
    import librosa  # type: ignore[import-not-found]
    import numpy as np
    import soundfile as sf  # type: ignore[import-not-found]

    try:
        arr, sr_raw = sf.read(sample_path, dtype="float32", always_2d=False)
        sr = int(sr_raw)
        if getattr(arr, "ndim", 1) > 1:
            arr = arr.mean(axis=1)
        arr = np.asarray(arr, dtype=np.float32).squeeze()
        if sr != SAMPLE_RATE and arr.size > 0:
            arr = librosa.resample(arr, orig_sr=sr, target_sr=SAMPLE_RATE).astype(np.float32)
    except Exception:  # noqa: BLE001 - fall back to librosa decoding
        arr, _ = librosa.load(sample_path, sr=SAMPLE_RATE, mono=True)
        arr = np.asarray(arr, dtype=np.float32).squeeze()

    dur = float(len(arr) / SAMPLE_RATE)
    if arr.size == 0 or dur < 0.1:
        raise RuntimeError("Reference audio clip is empty or too short (minimum 0.1s).")
    if dur >= min_duration_sec:
        return arr

    fade_len = min(int(0.01 * SAMPLE_RATE), len(arr) // 4)
    if fade_len > 0:
        arr = arr.copy()
        ramp = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        arr[:fade_len] *= ramp
        arr[-fade_len:] *= ramp[::-1]

    gap = np.zeros(int(0.15 * SAMPLE_RATE), dtype=np.float32)
    target_samples = math.ceil(target_duration_sec * SAMPLE_RATE)
    pieces: list[Any] = [arr]
    total_len = len(arr)
    while total_len < target_samples:
        pieces.append(gap)
        pieces.append(arr)
        total_len += len(gap) + len(arr)

    return np.clip(np.concatenate(pieces), -1.0, 1.0).astype(np.float32)


def _apply_repetition_penalty(scores: Any, token_ids: Any, penalty: float) -> Any:
    """Apply Hugging Face style repetition penalty to next-token logits."""
    import numpy as np

    if penalty <= 0.0 or token_ids.size == 0:
        return scores
    out = scores.copy()
    selected = np.take_along_axis(out, token_ids, axis=1)
    selected = np.where(selected < 0, selected * penalty, selected / penalty)
    np.put_along_axis(out, token_ids, selected, axis=1)
    return out


class Adapter(BaseTTSAdapter):
    """Pure ONNX Runtime adapter for ResembleAI/chatterbox-turbo-ONNX."""

    def __init__(self) -> None:
        self._speech_encoder: Any = None
        self._embed_tokens: Any = None
        self._language_model: Any = None
        self._cond_decoder: Any = None
        self._tokenizer: Any = None

    def load(self, model_dir: str, device: str, config: dict[str, Any]) -> None:
        import onnxruntime  # type: ignore[import-not-found]
        from transformers import AutoTokenizer  # type: ignore[import-not-found]

        root = Path(model_dir)
        embed_path = _locate_onnx_graph(root, "embed_tokens")
        speech_enc_path = _locate_onnx_graph(root, "speech_encoder")
        lm_path = _locate_onnx_graph(root, "language_model")
        dec_path = _locate_onnx_graph(root, "conditional_decoder")

        available = set(onnxruntime.get_available_providers())
        if device == "cuda" and "CUDAExecutionProvider" in available:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        # Force CPU for quantized embed_tokens to avoid CUDA GatherBlockQuantized crashes.
        embed_providers = (
            ["CPUExecutionProvider"]
            if ("_q4" in embed_path.name or "_quantized" in embed_path.name)
            else providers
        )
        self._embed_tokens = onnxruntime.InferenceSession(str(embed_path), providers=embed_providers)
        self._speech_encoder = onnxruntime.InferenceSession(str(speech_enc_path), providers=providers)
        self._language_model = onnxruntime.InferenceSession(str(lm_path), providers=providers)
        self._cond_decoder = onnxruntime.InferenceSession(str(dec_path), providers=providers)

        try:
            self._tokenizer = AutoTokenizer.from_pretrained(str(root), local_files_only=True)
        except Exception:  # noqa: BLE001 - not cached locally, fetch from the Hub
            self._tokenizer = AutoTokenizer.from_pretrained(str(root))

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        if (
            self._embed_tokens is None
            or self._speech_encoder is None
            or self._language_model is None
            or self._cond_decoder is None
            or self._tokenizer is None
        ):
            raise RuntimeError("Chatterbox Turbo ONNX model is not loaded.")

        sample_path = (req.voice_sample_path or "").strip()
        if not sample_path or not Path(sample_path).is_file():
            raise RuntimeError(
                "Chatterbox Turbo ONNX requires a reference voice audio clip to synthesize."
            )

        import numpy as np
        import soundfile as sf  # type: ignore[import-not-found]

        extra = req.extra_params or {}
        max_new_tokens = int(extra.get("max_new_tokens") or 1024)
        max_new_tokens = max(32, min(max_new_tokens, 2048))
        repetition_penalty = float(extra.get("repetition_penalty") or 1.2)
        temperature = float(extra.get("temperature") if extra.get("temperature") is not None else 0.8)
        top_k = int(extra.get("top_k") if extra.get("top_k") is not None else 1000)
        top_p = float(extra.get("top_p") if extra.get("top_p") is not None else 0.95)
        seed_val = extra.get("seed")
        rng = np.random.default_rng(int(seed_val) if seed_val is not None else None)

        audio_values = _prepare_reference_audio(sample_path)[np.newaxis, :].astype(np.float32)
        normalized_text = _punc_norm(req.text)
        input_ids = self._tokenizer(normalized_text, return_tensors="np")["input_ids"].astype(
            np.int64
        )

        cond_emb, prompt_token, speaker_embeddings, speaker_features = self._speech_encoder.run(
            None,
            {"audio_values": audio_values},
        )

        batch_size = int(input_ids.shape[0])
        lm_inputs_meta = self._language_model.get_inputs()
        past_key_values = {
            inp.name: np.zeros(
                [batch_size, NUM_KV_HEADS, 0, HEAD_DIM],
                dtype=np.float16 if "float16" in str(inp.type) else np.float32,
            )
            for inp in lm_inputs_meta
            if "past_key_values" in inp.name
        }
        lm_input_names = {inp.name for inp in lm_inputs_meta}
        lm_output_names = [out.name for out in self._language_model.get_outputs()]

        generate_tokens = np.array([[START_SPEECH_TOKEN]], dtype=np.int64)
        attention_mask: Any = None
        position_ids: Any = None

        for step in range(max_new_tokens):
            inputs_embeds = self._embed_tokens.run(None, {"input_ids": input_ids})[0]
            if step == 0:
                inputs_embeds = np.concatenate((cond_emb, inputs_embeds), axis=1)
                seq_len = int(inputs_embeds.shape[1])
                attention_mask = np.ones((batch_size, seq_len), dtype=np.int64)
                position_ids = np.arange(seq_len, dtype=np.int64).reshape(1, -1).repeat(batch_size, axis=0)

            lm_feed: dict[str, Any] = {"inputs_embeds": inputs_embeds, **past_key_values}
            if "attention_mask" in lm_input_names:
                lm_feed["attention_mask"] = attention_mask
            if "position_ids" in lm_input_names:
                lm_feed["position_ids"] = position_ids

            outputs = self._language_model.run(None, lm_feed)
            logits = outputs[0][:, -1, :]
            present_idx = 0
            for out_idx, out_name in enumerate(lm_output_names):
                if "present" in out_name:
                    target_key = out_name.replace("present", "past_key_values")
                    if target_key in past_key_values:
                        past_key_values[target_key] = outputs[out_idx]
                        present_idx += 1
            if present_idx == 0 and len(outputs) > 1:
                for key, val in zip(past_key_values.keys(), outputs[1:], strict=False):
                    past_key_values[key] = val

            processed = _apply_repetition_penalty(logits, generate_tokens, repetition_penalty)
            next_token = _sample_next_token(processed, temperature, top_k, top_p, rng)
            next_ids = np.array([[next_token]], dtype=np.int64)
            generate_tokens = np.concatenate((generate_tokens, next_ids), axis=-1)
            if next_token == STOP_SPEECH_TOKEN:
                break

            input_ids = next_ids
            attention_mask = np.concatenate(
                [attention_mask, np.ones((batch_size, 1), dtype=np.int64)], axis=1
            )
            position_ids = position_ids[:, -1:] + 1

        if generate_tokens.shape[1] <= 2:
            raise RuntimeError("Chatterbox Turbo ONNX produced no speech tokens.")

        speech_tokens = generate_tokens[:, 1:-1]
        if int(generate_tokens[0, -1]) != STOP_SPEECH_TOKEN:
            speech_tokens = generate_tokens[:, 1:]
        speech_tokens = speech_tokens[:, speech_tokens[0] < START_SPEECH_TOKEN]
        if speech_tokens.shape[1] == 0:
            raise RuntimeError("Chatterbox Turbo ONNX produced only out-of-range speech tokens.")
        silence_tokens = np.full((speech_tokens.shape[0], 3), SILENCE_TOKEN, dtype=np.int64)
        merged_tokens = np.concatenate([prompt_token, speech_tokens, silence_tokens], axis=1).astype(
            np.int64
        )

        wav = self._cond_decoder.run(
            None,
            {
                "speech_tokens": merged_tokens,
                "speaker_embeddings": speaker_embeddings,
                "speaker_features": speaker_features,
            },
        )[0]
        wav = np.asarray(wav, dtype=np.float32).squeeze()
        if wav.ndim > 1:
            wav = wav.mean(axis=0)

        speed = float(req.speed or 1.0)
        if abs(speed - 1.0) > 0.02 and wav.size > 0:
            try:
                import librosa  # type: ignore[import-not-found]

                wav = librosa.effects.time_stretch(wav, rate=max(0.5, min(2.0, speed)))
            except Exception:  # noqa: BLE001, S110 - keep the original speed if stretching fails
                pass

        wav = np.clip(wav, -1.0, 1.0)
        out_path = Path(req.output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), wav, SAMPLE_RATE, subtype="PCM_16")

        with wave.open(str(out_path), "rb") as wf:
            duration = wf.getnframes() / float(wf.getframerate() or SAMPLE_RATE)

        return SynthesisResult(
            audio_path=str(out_path),
            sample_rate=SAMPLE_RATE,
            duration_sec=duration,
        )

    def unload(self) -> None:
        self._speech_encoder = None
        self._embed_tokens = None
        self._language_model = None
        self._cond_decoder = None
        self._tokenizer = None
        gc.collect()
