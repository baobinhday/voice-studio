"""Inference routes (TTS generation, STT transcription, generation history, WAV output)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated, Any
from uuid import uuid4

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import select

from ..core.inference import ResourceNotFoundError, run_stt_pipeline, run_tts_pipeline
from ..db.models import GenerationRecord, ModelRecord
from ..media.audio_ops import (
    STT_MEDIA_EXTENSIONS,
    format_segments_as_srt,
    format_segments_as_vtt,
    stream_upload_to_path,
)
from ..media.text_processor import (
    CANONICAL_DELIVERY_TAGS,
    CANONICAL_SOUND_TAGS,
    delivery_instructions_map,
    resolve_model_supported_tags,
)
from ..security import _is_loopback_client
from ..workers.manager import load_driver_registry

router = APIRouter(prefix="/api/v1")


class TTSGenerateRequest(BaseModel):
    model_id: str
    text: str = Field(min_length=1)
    voice_id: str | None = None
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    language: str | None = None
    extra_params: dict[str, Any] = Field(default_factory=dict)


@router.get("/tts/tags")
async def list_tts_tags(
    request: Request,
    model_id: str | None = None,
) -> dict[str, object]:
    """Return canonical Sound/Delivery expression tags and per-model support metadata."""
    state = request.app.state
    registry = load_driver_registry(state.settings)
    pool_slots = state.pool.status()["slots"]
    loaded_ids = {slot["model_id"] for slot in pool_slots.values()}
    filter_ref = (model_id or "").strip().lower()
    async with state.db.session_factory() as session:
        rows = list(
            (
                await session.execute(
                    select(ModelRecord)
                    .where(ModelRecord.task_type == "tts")
                    .order_by(ModelRecord.created_at.desc())
                )
            )
            .scalars()
            .all()
        )
    models = [
        {
            "id": m.id,
            "hf_repo_id": m.hf_repo_id,
            "driver_id": m.driver_id,
            "loaded": m.id in loaded_ids,
            "supported_tags": resolve_model_supported_tags(
                repo_id=m.hf_repo_id,
                driver_id=m.driver_id,
                task_type=m.task_type,
                driver_emotions=(
                    registry[m.driver_id].manifest.capabilities.emotions
                    if m.driver_id in registry
                    else []
                ),
            ),
        }
        for m in rows
        if not filter_ref
        or m.id.lower() == filter_ref
        or m.hf_repo_id.lower() == filter_ref
    ]
    return {
        "canonical": {
            "sounds": list(CANONICAL_SOUND_TAGS),
            "delivery": list(CANONICAL_DELIVERY_TAGS),
            "pause": {
                "example": "[pause 0.5s]",
                "min_sec": 0.0,
                "max_sec": 10.0,
            },
        },
        "delivery_instructions": delivery_instructions_map(),
        "models": models,
    }


@router.post("/tts/generate")
async def generate_tts(payload: TTSGenerateRequest, request: Request) -> dict[str, object]:
    """Queue and execute a TTS synthesis job in the model's isolated worker."""
    try:
        return await run_tts_pipeline(
            request.app.state,
            model_id_or_repo=payload.model_id,
            text=payload.text,
            voice_id_or_name=payload.voice_id,
            speed=payload.speed,
            language=payload.language,
            extra_params=payload.extra_params,
            priority=1,
        )
    except asyncio.CancelledError as exc:
        raise HTTPException(status_code=499, detail="TTS generation cancelled") from exc
    except ResourceNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"TTS generation failed: {exc}") from exc


def _normalize_stt_params(language: str | None, task: str) -> tuple[str | None, str]:
    normalized_task = task.strip().lower()
    if normalized_task not in {"transcribe", "translate"}:
        raise HTTPException(
            status_code=400,
            detail="task must be 'transcribe' or 'translate'",
        )
    cleaned_lang = (language or "").strip()
    normalized_lang = None if not cleaned_lang or cleaned_lang.lower() == "auto" else cleaned_lang
    return normalized_lang, normalized_task


def _format_stt_response(raw_result: dict[str, Any]) -> dict[str, object]:
    text = str(raw_result.get("text", "")).strip()
    raw_segments = raw_result.get("segments") or []
    segments: list[dict[str, object]] = []
    for seg in raw_segments:
        if not isinstance(seg, dict):
            continue
        seg_text = str(seg.get("text", "")).strip()
        if not seg_text:
            continue
        segments.append(
            {
                "start": float(seg.get("start", 0.0)),
                "end": float(seg.get("end", 0.0)),
                "text": seg_text,
            }
        )
    if not segments and text:
        segments = [{"start": 0.0, "end": 5.0, "text": text}]

    return {
        **raw_result,
        "text": text,
        "segments": segments,
        "srt": format_segments_as_srt(segments),
        "vtt": format_segments_as_vtt(segments),
    }


class STTTranscribePathRequest(BaseModel):
    file_path: str = Field(min_length=1)
    model_id: str | None = None
    language: str | None = None
    task: str = "transcribe"


@router.post("/stt/transcribe")
async def transcribe_stt(
    request: Request,
    file: Annotated[UploadFile, File(...)],
    model_id: Annotated[str | None, Form()] = None,
    language: Annotated[str | None, Form()] = None,
    task: Annotated[str, Form()] = "transcribe",
) -> dict[str, object]:
    """Queue and execute an STT transcription job (chunked streaming upload) with SRT/VTT outputs."""
    normalized_lang, normalized_task = _normalize_stt_params(language, task)

    state = request.app.state
    token = uuid4().hex[:12]
    safe_name = Path(file.filename or "audio.wav").name
    temp_audio = state.settings.outputs_dir / f"stt_{token}_{safe_name}"
    try:
        await stream_upload_to_path(file, temp_audio)
        raw_result = await run_stt_pipeline(
            state,
            model_id_or_repo=model_id,
            audio_path=temp_audio,
            language=normalized_lang,
            task=normalized_task,
            priority=1,
        )
        return _format_stt_response(raw_result)
    except asyncio.CancelledError as exc:
        raise HTTPException(status_code=499, detail="STT transcription cancelled") from exc
    except ResourceNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"STT transcription failed: {exc}") from exc
    finally:
        temp_audio.unlink(missing_ok=True)


@router.post("/stt/transcribe-path")
async def transcribe_stt_local_path(
    payload: STTTranscribePathRequest,
    request: Request,
) -> dict[str, object]:
    """Transcribe a local audio/video file directly from disk (localhost-only, zero HTTP upload copy)."""
    if not _is_loopback_client(request):
        raise HTTPException(
            status_code=403,
            detail="Local file path transcription is only permitted from localhost",
        )

    normalized_lang, normalized_task = _normalize_stt_params(payload.language, payload.task)
    target = Path(payload.file_path).expanduser().resolve()
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Media file not found")
    if target.suffix.lower() not in STT_MEDIA_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported audio/video file extension")

    try:
        raw_result = await run_stt_pipeline(
            request.app.state,
            model_id_or_repo=payload.model_id,
            audio_path=target,
            language=normalized_lang,
            task=normalized_task,
            priority=1,
        )
        return _format_stt_response(raw_result)
    except asyncio.CancelledError as exc:
        raise HTTPException(status_code=499, detail="STT transcription cancelled") from exc
    except ResourceNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"STT transcription failed: {exc}") from exc


@router.get("/generations")
async def list_generations(request: Request) -> dict[str, object]:
    """Return recent TTS synthesis history."""
    async with request.app.state.db.session_factory() as session:
        rows = (
            await session.execute(
                select(GenerationRecord).order_by(GenerationRecord.created_at.desc()).limit(50)
            )
        ).scalars().all()
    return {
        "generations": [
            {
                "id": g.id,
                "model_id": g.model_id,
                "voice_id": g.voice_id,
                "text_input": g.text_input,
                "filename": Path(g.audio_path).name,
                "audio_url": f"/api/v1/outputs/{Path(g.audio_path).name}",
                "sample_rate": g.sample_rate,
                "duration_sec": g.duration_sec,
                "created_at": g.created_at.isoformat(),
            }
            for g in rows
        ]
    }


@router.delete("/generations/{gen_id}")
async def delete_generation(gen_id: str, request: Request) -> dict[str, object]:
    """Delete a generation history item and its output audio file."""
    async with request.app.state.db.session_factory() as session:
        record = await session.get(GenerationRecord, gen_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Generation not found")
        audio_path = Path(record.audio_path)
        await session.delete(record)
        await session.commit()
    audio_path.unlink(missing_ok=True)
    return {"deleted": True, "id": gen_id}


OUTPUT_MEDIA_TYPES = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".flac": "audio/flac",
    ".m4b": "audio/mp4",
    ".mp4": "video/mp4",
    ".zip": "application/zip",
}


@router.get("/outputs/{filename}")
async def serve_output(filename: str, request: Request) -> FileResponse:
    """Serve a generated audio or archive file safely from outputs_dir."""
    outputs_root = request.app.state.settings.outputs_dir.resolve()
    target = (outputs_root / Path(filename).name).resolve()
    if target.parent != outputs_root or not target.is_file():
        raise HTTPException(status_code=404, detail="Output file not found")
    media_type = OUTPUT_MEDIA_TYPES.get(target.suffix.lower(), "application/octet-stream")
    return FileResponse(target, media_type=media_type)
