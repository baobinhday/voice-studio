# Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
"""Shared TTS and STT execution pipelines reused by Native API, OpenAI API, Voices, Production, and MCP."""

from __future__ import annotations

import asyncio
import inspect
import json
import shutil
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from sqlalchemy import select

from ..core.queue import JobPriority
from ..db.models import GenerationRecord, ModelRecord, VoiceProfile, VoiceSample
from ..hf.inspector import resolve_preferred_driver_for_local_model
from ..media.audio_ops import (
    StreamingWavWriter,
    detect_silence_midpoints,
    extract_stt_wav_async,
    get_wav_duration_sec,
    plan_stt_chunks,
    slice_pcm16_wav_chunk,
    stitch_wav_segments,
)
from ..media.text_processor import (
    delivery_tag_to_instruction,
    is_omnivoice_model,
    prepare_speech_segments,
    resolve_model_native_inline_tags,
    supports_delivery_instruct,
)
from ..workers.manager import DriverSpec, acquire_driver_worker, load_driver_registry
from .model_voices import collect_installed_preset_voices


class ResourceNotFoundError(LookupError):
    """Raised when a requested model or voice profile cannot be resolved."""


async def resolve_model(state: Any, model_id_or_repo: str | None, task_type: str) -> ModelRecord:
    """Resolve an installed model by UUID or Hugging Face repo ID."""
    async with state.db.session_factory() as session:
        if model_id_or_repo:
            by_id = await session.get(ModelRecord, model_id_or_repo)
            if by_id is not None:
                return by_id
            stmt = select(ModelRecord).where(ModelRecord.hf_repo_id == model_id_or_repo)
            by_repo = (await session.execute(stmt)).scalar_one_or_none()
            if by_repo is not None:
                return by_repo
            raise ResourceNotFoundError(f"Model '{model_id_or_repo}' not found")

        stmt = (
            select(ModelRecord)
            .where(ModelRecord.task_type == task_type)
            .order_by(ModelRecord.created_at.desc())
        )
        first = (await session.execute(stmt)).scalars().first()
        if first is None:
            raise ResourceNotFoundError(f"No installed {task_type.upper()} model found")
        return first


async def resolve_voice_reference(
    state: Any,
    voice_id_or_name: str | None,
) -> tuple[VoiceProfile | None, VoiceSample | None]:
    """Resolve optional cloned voice profile + primary reference sample by ID or name."""
    if not voice_id_or_name:
        return None, None
    async with state.db.session_factory() as session:
        profile = await session.get(VoiceProfile, voice_id_or_name)
        if profile is not None and profile.voice_type != "cloned":
            return None, None
        if profile is None:
            stmt = select(VoiceProfile).where(
                VoiceProfile.name == voice_id_or_name,
                VoiceProfile.voice_type == "cloned",
            )
            profile = (await session.execute(stmt)).scalar_one_or_none()
        if profile is None:
            return None, None

        sample_stmt = select(VoiceSample).where(VoiceSample.voice_id == profile.id)
        sample = (await session.execute(sample_stmt)).scalars().first()
        return profile, sample


async def resolve_preset_voice(
    state: Any,
    voice_id_or_name: str,
    *,
    model_id_or_repo: str | None = None,
) -> tuple[ModelRecord | None, str | None]:
    """Resolve a built-in preset voice (DB profile UUID, `preset:<id>`, `preset:<model>:<id>`, or ID/name)."""
    raw = voice_id_or_name.strip()
    if not raw:
        return None, None

    # 1. Direct UUID match against persisted preset rows in `voice_profiles`
    async with state.db.session_factory() as session:
        direct_profile = await session.get(VoiceProfile, raw)
        if direct_profile is not None and direct_profile.voice_type == "preset":
            owner = (
                await session.get(ModelRecord, direct_profile.source_model_id)
                if direct_profile.source_model_id
                else None
            )
            return owner, (direct_profile.preset_voice_id or raw)

    if raw.startswith("preset:"):
        body = raw.removeprefix("preset:").strip()
        if not body:
            return None, None
        if ":" in body:
            maybe_model, maybe_vid = body.split(":", 1)
            maybe_model_clean = maybe_model.strip().lower()
            maybe_vid_clean = maybe_vid.strip()
            if maybe_model_clean and maybe_vid_clean:
                async with state.db.session_factory() as session:
                    tts_rows = (
                        await session.execute(select(ModelRecord).where(ModelRecord.task_type == "tts"))
                    ).scalars().all()
                matched_model = next(
                    (
                        r
                        for r in tts_rows
                        if r.id.lower() == maybe_model_clean
                        or r.hf_repo_id.strip().lower() == maybe_model_clean
                    ),
                    None,
                )
                if matched_model is not None:
                    return matched_model, maybe_vid_clean

        if model_id_or_repo:
            presets = await collect_installed_preset_voices(state, model_id_or_repo=model_id_or_repo)
            matched = next(
                (
                    p
                    for p in presets
                    if str(p.get("preset_voice_id") or "").lower() == body.lower()
                ),
                None,
            ) or next((p for p in presets if str(p["name"]).lower() == body.lower()), None)
            if matched is not None:
                return None, str(matched["preset_voice_id"])
            return None, body

        presets = await collect_installed_preset_voices(state)
        matched = next(
            (
                p
                for p in presets
                if str(p.get("preset_voice_id") or "").lower() == body.lower()
            ),
            None,
        ) or next((p for p in presets if str(p["name"]).lower() == body.lower()), None)
        if matched is not None:
            async with state.db.session_factory() as session:
                owner = await session.get(ModelRecord, str(matched["model_id"]))
            return owner, str(matched["preset_voice_id"])
        return None, body

    if raw.lower() in {"default", "__default__"}:
        return None, None

    presets = await collect_installed_preset_voices(state, model_id_or_repo=model_id_or_repo)
    matched = next(
        (
            p
            for p in presets
            if str(p.get("preset_voice_id") or "").lower() == raw.lower()
        ),
        None,
    ) or next((p for p in presets if str(p["name"]).lower() == raw.lower()), None)
    if matched is None:
        return None, None

    async with state.db.session_factory() as session:
        owner = await session.get(ModelRecord, str(matched["model_id"]))
    return owner, str(matched["preset_voice_id"])


async def resolve_model_default_voice(
    state: Any,
    record: ModelRecord,
    *,
    has_design_prompt: bool,
) -> tuple[VoiceProfile | None, VoiceSample | None, str | None]:
    """Resolve the default voice the user set for `record` as (profile, sample, preset ID).

    A saved voice is skipped when it has no audio sample left, or when the request describes a new
    voice, since its reference audio would override the description.
    """
    voice = record.default_voice
    if not voice:
        return None, None, None
    if voice.startswith("preset:"):
        return None, None, voice.removeprefix("preset:")
    if has_design_prompt:
        return None, None, None
    profile, sample = await resolve_voice_reference(state, voice)
    return (profile, sample, None) if sample is not None else (None, None, None)


async def resolve_effective_driver(state: Any, record: ModelRecord) -> DriverSpec:
    """Resolve driver for an installed model, auto-healing stale 'transformers' assignments."""
    registry = load_driver_registry(state.settings)
    effective_id = resolve_preferred_driver_for_local_model(
        hf_repo_id=record.hf_repo_id,
        local_path=record.local_path,
        current_driver_id=record.driver_id,
        hardware=state.hardware,
        available_drivers=set(registry.keys()),
    )
    if effective_id != record.driver_id and effective_id in registry:
        async with state.db.session_factory() as session:
            db_row = await session.get(ModelRecord, record.id)
            if db_row is not None:
                db_row.driver_id = effective_id
                await session.commit()
        record.driver_id = effective_id

    driver = registry.get(record.driver_id)
    if driver is None:
        raise ResourceNotFoundError(f"Driver '{record.driver_id}' not found")
    return driver


_AUTO_ANCHOR_EXCLUDED_DRIVERS = {"vieneu-tts", "kokoro", "transformers", "onnx-gguf", "zerotts", "coqui-tts", "chatterbox"}
_ANCHOR_MIN_STRONG_SEC = 2.5
_ANCHOR_MAX_SEC = 12.0


@dataclass
class VoiceAnchor:
    """Ephemeral reference voice snapshot captured from initial chunk(s) to lock default timbre."""

    audio_path: Path
    ref_text: str = ""
    duration_sec: float = 0.0

    @property
    def is_ready(self) -> bool:
        return self.duration_sec > 0.0 and self.audio_path.is_file()

    def record_chunk(self, chunk_wav: Path, chunk_text: str) -> None:
        """Capture or extend the reference WAV anchor if below optimal reference duration."""
        cleaned_text = chunk_text.strip()
        if not cleaned_text or not chunk_wav.is_file():
            return
        with wave.open(str(chunk_wav), "rb") as wf:
            dur = float(wf.getnframes() / max(wf.getframerate(), 1))
        if dur <= 0.15:
            return

        if not self.is_ready:
            self.audio_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(chunk_wav, self.audio_path)
            self.ref_text = cleaned_text
            self.duration_sec = dur
            return

        if self.duration_sec < _ANCHOR_MIN_STRONG_SEC and (self.duration_sec + dur) <= _ANCHOR_MAX_SEC:
            tmp_stitched = self.audio_path.with_suffix(".tmp.wav")
            try:
                _, stitched_dur = stitch_wav_segments(
                    [(self.audio_path, 0.12), (chunk_wav, 0.0)],
                    tmp_stitched,
                )
                tmp_stitched.replace(self.audio_path)
                self.ref_text = f"{self.ref_text} {cleaned_text}".strip()
                self.duration_sec = stitched_dur
            finally:
                tmp_stitched.unlink(missing_ok=True)

    def cleanup(self) -> None:
        self.audio_path.unlink(missing_ok=True)


def _coerce_pause_sec(value: Any) -> float:
    """Safely parse and clamp an optional pause duration in seconds."""
    if value is None or isinstance(value, bool):
        return 0.0
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(parsed, 5.0))


def _coerce_bool(value: Any, default: bool = True) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() not in {"0", "false", "no", "off"}
    return bool(value)


def _worker_accepts_notifications(worker: Any) -> bool:
    call_fn = getattr(worker, "call", None)
    if not callable(call_fn):
        return False
    try:
        params = inspect.signature(call_fn).parameters
    except (ValueError, TypeError):
        return False
    return "on_notification" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


async def _call_worker(
    worker: Any,
    method: str,
    params: dict[str, Any],
    *,
    timeout: float = 300.0,
    on_notification: Callable[[str, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Invoke worker.call, forwarding on_notification when supported by the worker."""
    if on_notification is not None and _worker_accepts_notifications(worker):
        return await worker.call(method, params, timeout=timeout, on_notification=on_notification)
    return await worker.call(method, params, timeout=timeout)


def _make_notification_handler(
    state: Any,
    *,
    job_id: str | None,
    chunk_idx: int,
    total_chunks: int,
    report_progress: bool = True,
    base_meta: dict[str, Any] | None = None,
) -> Callable[[str, dict[str, Any]], None]:
    """Forward JSON-RPC worker notifications to PriorityJobQueue and EventBus SSE."""

    def _handle(method: str, params: dict[str, Any]) -> None:
        if method == "notifications/progress":
            if not (job_id and report_progress):
                return
            try:
                sub = float(params.get("progress", 0.0))
            except (TypeError, ValueError):
                sub = 0.0
            sub = max(0.0, min(0.99, sub))
            overall = min(0.99, max(0.0, (chunk_idx + sub) / max(total_chunks, 1)))
            meta: dict[str, Any] = dict(base_meta or {})
            meta.update(
                {
                    "chunk": chunk_idx + 1,
                    "total_chunks": total_chunks,
                    "sub_progress": round(sub, 3),
                }
            )
            if params.get("stage"):
                meta["stage"] = str(params["stage"])
            if params.get("message"):
                meta["message"] = str(params["message"])
            state.queue.update_progress(job_id, overall, meta)
        elif method == "notifications/audio_chunk":
            event_bus = getattr(state, "event_bus", None)
            if event_bus is not None:
                event_bus.publish(
                    "worker.audio_chunk",
                    {
                        "job_id": job_id,
                        "chunk": chunk_idx + 1,
                        "total_chunks": total_chunks,
                        **params,
                    },
                )

    return _handle


def _can_auto_anchor(driver: DriverSpec) -> bool:
    """Return True if the driver relies on zero-shot reference cloning when no preset is active."""
    return bool(driver.manifest.capabilities.voice_cloning) and (
        driver.manifest.id not in _AUTO_ANCHOR_EXCLUDED_DRIVERS
    )


async def synthesize_to_wav_unlocked(
    state: Any,
    *,
    model_id_or_repo: str | None,
    text: str,
    voice_id_or_name: str | None = None,
    speed: float = 1.0,
    language: str | None = None,
    extra_params: dict[str, Any] | None = None,
    output_path: Path | None = None,
    record_history: bool = True,
    job_id: str | None = None,
    report_progress: bool = True,
    voice_anchor: VoiceAnchor | None = None,
    on_chunk_progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Synthesize speech directly inside an already-queued worker context (avoids nested queue deadlock)."""
    params_payload = dict(extra_params or {})
    sentence_pause_sec = _coerce_pause_sec(params_payload.get("sentence_pause_sec"))
    newline_pause_sec = _coerce_pause_sec(params_payload.get("newline_pause_sec"))
    lock_default_voice = _coerce_bool(params_payload.get("lock_default_voice"), default=True)
    worker_extra_params = {
        k: v
        for k, v in params_payload.items()
        if k not in {"sentence_pause_sec", "newline_pause_sec", "lock_default_voice"}
    }

    preset_model: ModelRecord | None = None
    preset_id: str | None = None
    if voice_id_or_name and voice_id_or_name.startswith("preset:"):
        preset_model, preset_id = await resolve_preset_voice(
            state, voice_id_or_name, model_id_or_repo=model_id_or_repo
        )
        voice_profile, voice_sample = None, None
    else:
        voice_profile, voice_sample = await resolve_voice_reference(state, voice_id_or_name)
        if voice_profile is None and voice_id_or_name:
            preset_model, preset_id = await resolve_preset_voice(
                state, voice_id_or_name, model_id_or_repo=model_id_or_repo
            )

    record = (
        preset_model
        if preset_model is not None
        else await resolve_model(state, model_id_or_repo, task_type="tts")
    )
    # Clients may send this field empty, which is not a choice of voice.
    for values in (params_payload, worker_extra_params):
        if not str(values.get("preset_voice_id") or "").strip():
            values.pop("preset_voice_id", None)
    if voice_profile is None and not preset_id and "preset_voice_id" not in params_payload:
        voice_profile, voice_sample, preset_id = await resolve_model_default_voice(
            state,
            record,
            has_design_prompt=bool(str(params_payload.get("voice_design_prompt") or "").strip()),
        )

    if preset_id:
        params_payload.setdefault("preset_voice_id", preset_id)
        worker_extra_params.setdefault("preset_voice_id", preset_id)

    driver = await resolve_effective_driver(state, record)

    native_inline_tags = resolve_model_native_inline_tags(
        record.hf_repo_id,
        record.driver_id,
        driver.manifest.capabilities.emotions,
    )
    is_omnivoice = is_omnivoice_model(record.hf_repo_id, record.driver_id)
    is_qwen3 = record.driver_id.lower() == "qwen3-tts" or "qwen3-tts" in record.hf_repo_id.lower()
    can_instruct = supports_delivery_instruct(record.hf_repo_id, record.driver_id)
    base_emotion = str(worker_extra_params.get("emotion") or "").strip() or None
    base_design_prompt = str(worker_extra_params.get("voice_design_prompt") or "").strip() or None

    segments = prepare_speech_segments(
        text,
        supported_emotions=native_inline_tags,
        sentence_pause_sec=sentence_pause_sec,
        newline_pause_sec=newline_pause_sec,
    )
    if not segments:
        raise ValueError("Input text produced no speakable segments after tag cleanup")

    target_path = output_path or (state.settings.outputs_dir / f"tts_{uuid4().hex[:12]}.wav")
    if voice_sample is None and voice_profile and voice_profile.design_prompt:
        params_payload.setdefault("voice_design_prompt", voice_profile.design_prompt)
        worker_extra_params.setdefault("voice_design_prompt", voice_profile.design_prompt)

    has_explicit_voice = voice_sample is not None or bool(params_payload.get("preset_voice_id"))
    should_anchor = (
        lock_default_voice
        and not has_explicit_voice
        and _can_auto_anchor(driver)
        and (voice_anchor is not None or len(segments) > 1)
    )
    owns_anchor = should_anchor and voice_anchor is None
    active_anchor: VoiceAnchor | None = (
        voice_anchor
        if (should_anchor and voice_anchor is not None)
        else (
            VoiceAnchor(state.settings.outputs_dir / f".anchor_{uuid4().hex[:10]}.wav")
            if owns_anchor
            else None
        )
    )

    async def _acquire_tts_worker() -> Any:
        return await acquire_driver_worker(state, record, driver, task_type="tts")

    worker = await _acquire_tts_worker()
    total = len(segments)
    try:
        with StreamingWavWriter(target_path) as writer:
            for idx, seg in enumerate(segments):
                if job_id and state.queue.is_cancelled(job_id):
                    raise asyncio.CancelledError("TTS generation cancelled")

                if voice_sample is not None:
                    ref_audio_path: str | None = voice_sample.audio_path
                    ref_text_val: str | None = voice_sample.transcript
                    chunk_extra_params = worker_extra_params
                elif active_anchor is not None and active_anchor.is_ready:
                    ref_audio_path = str(active_anchor.audio_path)
                    ref_text_val = active_anchor.ref_text
                    chunk_extra_params = {
                        k: v for k, v in worker_extra_params.items() if k != "voice_design_prompt"
                    }
                else:
                    ref_audio_path = None
                    ref_text_val = None
                    chunk_extra_params = worker_extra_params

                if is_qwen3 and ref_audio_path is not None:
                    chunk_extra_params = {
                        k: v for k, v in chunk_extra_params.items() if k != "voice_design_prompt"
                    }
                elif can_instruct:
                    seg_inst = delivery_tag_to_instruction(
                        getattr(seg, "delivery_tag", None)
                    ) or delivery_tag_to_instruction(base_emotion)
                    if seg_inst:
                        merged_prompt = (
                            f"{base_design_prompt} {seg_inst}"
                            if base_design_prompt
                            else seg_inst
                        )
                        chunk_extra_params = {
                            **chunk_extra_params,
                            "voice_design_prompt": merged_prompt,
                        }
                elif is_omnivoice:
                    chunk_extra_params = {
                        k: v for k, v in chunk_extra_params.items() if k != "emotion"
                    }
                    wants_whisper = getattr(seg, "delivery_tag", None) == "[whispering]" or (
                        base_emotion is not None
                        and base_emotion.lower() in {"whisper", "whispering"}
                    )
                    if wants_whisper:
                        if ref_audio_path is None and base_design_prompt:
                            next_prompt = (
                                base_design_prompt
                                if "whisper" in base_design_prompt.lower()
                                else f"{base_design_prompt}, whisper"
                            )
                        else:
                            next_prompt = "whisper"
                        chunk_extra_params = {
                            **chunk_extra_params,
                            "voice_design_prompt": next_prompt,
                        }

                chunk_path = state.settings.outputs_dir / f".chunk_{uuid4().hex[:10]}_{idx}.wav"
                try:
                    notif_handler = _make_notification_handler(
                        state,
                        job_id=job_id,
                        chunk_idx=idx,
                        total_chunks=total,
                        report_progress=report_progress,
                        base_meta={"recycling": False},
                    )
                    await _call_worker(
                        worker,
                        "synthesize",
                        {
                            "text": seg.text,
                            "output_path": str(chunk_path),
                            "voice_sample_path": ref_audio_path,
                            "reference_text": ref_text_val,
                            "language": (
                                language if (language and language.lower() != "auto") else None
                            ),
                            "speed": speed,
                            "extra_params": chunk_extra_params,
                        },
                        timeout=300.0,
                        on_notification=notif_handler,
                    )
                    if active_anchor is not None:
                        active_anchor.record_chunk(chunk_path, seg.text)
                    writer.append_wav(chunk_path, seg.pause_after_sec)
                finally:
                    chunk_path.unlink(missing_ok=True)

                if on_chunk_progress is not None:
                    on_chunk_progress(idx + 1, total)

                if job_id and report_progress:
                    state.queue.update_progress(
                        job_id,
                        (idx + 1) / total,
                        {"chunk": idx + 1, "total_chunks": total, "recycling": False},
                    )

                if idx < total - 1 and state.pool.record_chunk_and_should_recycle(record.id):
                    if job_id and report_progress:
                        state.queue.update_progress(
                            job_id,
                            (idx + 1) / total,
                            {"chunk": idx + 1, "total_chunks": total, "recycling": True},
                        )
                    await state.pool.recycle_model(record.id)
                    worker = await _acquire_tts_worker()

        sample_rate = writer.sample_rate
        duration_sec = writer.duration_sec
    except BaseException:
        target_path.unlink(missing_ok=True)
        raise
    finally:
        if owns_anchor and active_anchor is not None:
            active_anchor.cleanup()

    generation_id: str | None = None
    if record_history:
        async with state.db.session_factory() as session:
            gen = GenerationRecord(
                model_id=record.id,
                voice_id=voice_profile.id if voice_profile else None,
                text_input=text,
                audio_path=str(target_path),
                sample_rate=sample_rate,
                duration_sec=duration_sec,
                params_json=json.dumps({"speed": speed, **params_payload}),
            )
            session.add(gen)
            await session.commit()
            await session.refresh(gen)
            generation_id = gen.id

    return {
        "generation_id": generation_id,
        "filename": target_path.name,
        "audio_path": str(target_path),
        "audio_url": f"/api/v1/outputs/{target_path.name}",
        "sample_rate": sample_rate,
        "duration_sec": duration_sec,
        "chunks_count": len(segments),
    }


async def run_tts_pipeline(
    state: Any,
    *,
    model_id_or_repo: str | None,
    text: str,
    voice_id_or_name: str | None = None,
    speed: float = 1.0,
    language: str | None = None,
    extra_params: dict[str, Any] | None = None,
    priority: JobPriority = 1,
    output_path: Path | None = None,
    record_history: bool = True,
) -> dict[str, Any]:
    """Queue and execute a single TTS synthesis job on PriorityJobQueue."""
    job_holder: dict[str, str] = {}

    async def _run() -> dict[str, Any]:
        return await synthesize_to_wav_unlocked(
            state,
            model_id_or_repo=model_id_or_repo,
            text=text,
            voice_id_or_name=voice_id_or_name,
            speed=speed,
            language=language,
            extra_params=extra_params,
            output_path=output_path,
            record_history=record_history,
            job_id=job_holder.get("id"),
        )

    job_state, future = state.queue.submit("tts_generate", priority, _run)
    job_holder["id"] = job_state.id
    result = await future
    return {"job_id": job_state.id, **result}


async def run_stt_pipeline(
    state: Any,
    *,
    model_id_or_repo: str | None,
    audio_path: Path,
    language: str | None = None,
    task: str = "transcribe",
    priority: JobPriority = 0,
    chunk_target_sec: float = 180.0,
) -> dict[str, Any]:
    """Run chunked, OOM-safe STT transcription through the STT pool slot."""
    record = await resolve_model(state, model_id_or_repo, task_type="stt")
    driver = await resolve_effective_driver(state, record)
    job_holder: dict[str, str] = {}

    def _is_cancelled() -> bool:
        job_id = job_holder.get("id")
        return bool(job_id and state.queue.is_cancelled(job_id))

    def _emit(progress: float, meta: dict[str, Any]) -> None:
        job_id = job_holder.get("id")
        if job_id:
            state.queue.update_progress(job_id, progress, meta)

    async def _run() -> dict[str, Any]:
        temp_extracted = state.settings.outputs_dir / f".stt_16k_{uuid4().hex[:12]}.wav"
        _emit(0.02, {"stage": "extracting", "chunk": 0, "total_chunks": 0})
        prepared_wav = await extract_stt_wav_async(
            audio_path,
            temp_extracted,
            is_cancelled=_is_cancelled,
        )
        owns_prepared_wav = prepared_wav != audio_path

        try:
            if _is_cancelled():
                raise asyncio.CancelledError("STT transcription cancelled")

            total_duration = get_wav_duration_sec(prepared_wav)
            if total_duration > chunk_target_sec:
                _emit(
                    0.05,
                    {
                        "stage": "analyzing",
                        "chunk": 0,
                        "total_chunks": 0,
                        "total_sec": round(total_duration, 1),
                    },
                )
                silences = await asyncio.to_thread(detect_silence_midpoints, prepared_wav)
                chunks = plan_stt_chunks(
                    total_duration,
                    silences,
                    target_chunk_sec=chunk_target_sec,
                    min_chunk_sec=min(60.0, chunk_target_sec * 0.4),
                    search_window_sec=min(35.0, chunk_target_sec * 0.25),
                    max_chunk_sec=chunk_target_sec * 1.25,
                )
            else:
                chunks = [(0.0, total_duration)]

            async def _acquire_stt_worker() -> Any:
                return await acquire_driver_worker(state, record, driver, task_type="stt")

            worker = await _acquire_stt_worker()
            total_chunks = len(chunks)
            _emit(
                0.05,
                {
                    "stage": "transcribing",
                    "chunk": 0,
                    "total_chunks": total_chunks,
                    "processed_sec": 0.0,
                    "total_sec": round(total_duration, 1),
                    "recycling": False,
                },
            )

            merged_texts: list[str] = []
            merged_segments: list[dict[str, Any]] = []
            detected_language: str | None = None

            for idx, (start_sec, end_sec) in enumerate(chunks):
                if _is_cancelled():
                    raise asyncio.CancelledError("STT transcription cancelled")

                chunk_wav: Path | None = None
                if total_chunks > 1:
                    chunk_wav = (
                        state.settings.outputs_dir / f".stt_chunk_{uuid4().hex[:10]}_{idx}.wav"
                    )
                    chunk_input = await asyncio.to_thread(
                        slice_pcm16_wav_chunk,
                        prepared_wav,
                        chunk_wav,
                        start_sec,
                        end_sec,
                    )
                else:
                    chunk_input = prepared_wav

                try:
                    notif_handler = _make_notification_handler(
                        state,
                        job_id=job_holder.get("id"),
                        chunk_idx=idx,
                        total_chunks=total_chunks,
                        base_meta={
                            "stage": "transcribing",
                            "processed_sec": round(start_sec, 1),
                            "total_sec": round(total_duration, 1),
                            "recycling": False,
                        },
                    )
                    res = await _call_worker(
                        worker,
                        "transcribe",
                        {"audio_path": str(chunk_input), "language": language, "task": task},
                        timeout=300.0,
                        on_notification=notif_handler,
                    )
                finally:
                    if chunk_wav is not None:
                        chunk_wav.unlink(missing_ok=True)

                if detected_language is None and res.get("language"):
                    detected_language = str(res["language"])

                chunk_text = str(res.get("text", "")).strip()
                raw_segs = res.get("segments") or []
                added_segs: list[str] = []
                for seg in raw_segs:
                    if not isinstance(seg, dict):
                        continue
                    seg_text = str(seg.get("text", "")).strip()
                    if not seg_text:
                        continue
                    seg_start = round(float(seg.get("start", 0.0)) + start_sec, 3)
                    seg_end = round(float(seg.get("end", 0.0)) + start_sec, 3)
                    merged_segments.append(
                        {"start": seg_start, "end": seg_end, "text": seg_text}
                    )
                    added_segs.append(seg_text)

                if not added_segs and chunk_text:
                    seg_end = end_sec if end_sec > start_sec else start_sec + 5.0
                    merged_segments.append(
                        {
                            "start": round(start_sec, 3),
                            "end": round(seg_end, 3),
                            "text": chunk_text,
                        }
                    )

                piece_text = chunk_text or " ".join(added_segs).strip()
                if piece_text:
                    merged_texts.append(piece_text)

                _emit(
                    (idx + 1) / total_chunks,
                    {
                        "stage": "transcribing",
                        "chunk": idx + 1,
                        "total_chunks": total_chunks,
                        "processed_sec": round(end_sec, 1),
                        "total_sec": round(total_duration, 1),
                        "recycling": False,
                    },
                )

                if idx < total_chunks - 1 and state.pool.record_chunk_and_should_recycle(
                    record.id, max_chunks=20, ram_percent_limit=85.0
                ):
                    _emit(
                        (idx + 1) / total_chunks,
                        {
                            "stage": "transcribing",
                            "chunk": idx + 1,
                            "total_chunks": total_chunks,
                            "processed_sec": round(end_sec, 1),
                            "total_sec": round(total_duration, 1),
                            "recycling": True,
                        },
                    )
                    await state.pool.recycle_model(record.id)
                    worker = await _acquire_stt_worker()

            return {
                "text": " ".join(merged_texts).strip(),
                "language": detected_language or language,
                "segments": merged_segments,
                "duration_sec": round(total_duration, 2),
                "chunks_count": total_chunks,
            }
        finally:
            if owns_prepared_wav:
                prepared_wav.unlink(missing_ok=True)

    job_state, future = state.queue.submit("stt_transcribe", priority, _run)
    job_holder["id"] = job_state.id
    result = await future
    return {"job_id": job_state.id, **result}
