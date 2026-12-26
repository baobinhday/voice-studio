# Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
"""OpenAI-compatible audio endpoints (/v1/models, /v1/audio/speech, /v1/audio/transcriptions)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field
from sqlalchemy import select

from ..core.inference import ResourceNotFoundError, run_stt_pipeline, run_tts_pipeline
from ..core.model_voices import list_voice_profiles_from_db
from ..db.models import ModelRecord
from ..media.audio_ops import (
    convert_wav_to_format,
    format_segments_as_srt,
    format_segments_as_vtt,
    stream_upload_to_path,
)

router = APIRouter(prefix="/v1")

AUDIO_MIME_TYPES: dict[str, str] = {
    "mp3": "audio/mpeg",
    "opus": "audio/opus",
    "aac": "audio/aac",
    "flac": "audio/flac",
    "wav": "audio/wav",
    "pcm": "application/octet-stream",
}


class OpenAISpeechRequest(BaseModel):
    model: str | None = None
    input: str = Field(min_length=1)
    voice: str | None = None
    response_format: Literal["mp3", "opus", "aac", "flac", "wav", "pcm"] = "mp3"
    speed: float = Field(default=1.0, ge=0.25, le=4.0)
    save_history: bool = True


@router.get("/models")
async def openai_list_models(request: Request) -> dict[str, object]:
    """List locally installed models in OpenAI /v1/models schema."""
    async with request.app.state.db.session_factory() as session:
        rows = (
            await session.execute(select(ModelRecord).order_by(ModelRecord.created_at.desc()))
        ).scalars().all()
    return {
        "object": "list",
        "data": [
            {
                "id": m.hf_repo_id,
                "object": "model",
                "created": int(m.created_at.timestamp()),
                "owned_by": "voice-studio",
                "task_type": m.task_type,
                "driver_id": m.driver_id,
            }
            for m in rows
        ],
    }


@router.get("/audio/voices")
async def openai_list_voices(
    request: Request,
    model: str | None = Query(default=None),
    type: Annotated[Literal["all", "cloned", "preset"], Query()] = "all",
) -> dict[str, object]:
    """List all usable voices (cloned profiles + installed model presets) from `voice_profiles`."""
    items = list(
        await list_voice_profiles_from_db(
            request.app.state,
            voice_type=type,
            model_id_or_repo=model,
            current_presets_only=True,
        )
    )
    return {
        "object": "list",
        "voices": items,
        "data": items,
    }


@router.post("/audio/speech")
async def openai_audio_speech(payload: OpenAISpeechRequest, request: Request) -> Response:
    """OpenAI-compatible TTS endpoint returning raw audio bytes."""
    state = request.app.state
    try:
        tts_res = await run_tts_pipeline(
            state,
            model_id_or_repo=payload.model,
            text=payload.input,
            voice_id_or_name=payload.voice,
            speed=max(0.5, min(payload.speed, 2.0)),
            priority=1,
            record_history=payload.save_history,
        )
    except ResourceNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Speech synthesis failed: {exc}") from exc

    wav_path = Path(str(tts_res["audio_path"]))
    fmt = payload.response_format.lower()
    converted_path = state.settings.outputs_dir / f".openai_{uuid4().hex[:10]}.{fmt}"
    try:
        if fmt == "wav":
            return Response(content=wav_path.read_bytes(), media_type=AUDIO_MIME_TYPES["wav"])
        convert_wav_to_format(wav_path, fmt, converted_path)
        data = converted_path.read_bytes()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Audio encoding failed: {exc}") from exc
    finally:
        converted_path.unlink(missing_ok=True)
        if not payload.save_history:
            wav_path.unlink(missing_ok=True)

    return Response(content=data, media_type=AUDIO_MIME_TYPES[fmt])


@router.post("/audio/transcriptions")
async def openai_audio_transcriptions(
    request: Request,
    file: Annotated[UploadFile, File(...)],
    model: Annotated[str | None, Form()] = None,
    language: Annotated[str | None, Form()] = None,
    response_format: Annotated[str, Form()] = "json",
) -> Response:
    """OpenAI-compatible STT endpoint supporting json, text, srt, and vtt outputs."""
    state = request.app.state
    temp_audio = (
        state.settings.outputs_dir
        / f"oa_stt_{uuid4().hex[:12]}_{Path(file.filename or 'audio.wav').name}"
    )
    try:
        await stream_upload_to_path(file, temp_audio)
        res = await run_stt_pipeline(
            state,
            model_id_or_repo=model,
            audio_path=temp_audio,
            language=language,
            priority=0,
        )
    except asyncio.CancelledError as exc:
        raise HTTPException(status_code=499, detail="Transcription cancelled") from exc
    except ResourceNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Transcription failed: {exc}") from exc
    finally:
        temp_audio.unlink(missing_ok=True)

    fmt = response_format.lower().strip()
    text = str(res.get("text", ""))
    segments = list(res.get("segments") or [])
    if fmt == "text":
        return PlainTextResponse(text)
    if fmt == "srt":
        return PlainTextResponse(format_segments_as_srt(segments))
    if fmt == "vtt":
        return PlainTextResponse(format_segments_as_vtt(segments))
    if fmt == "verbose_json":
        return Response(
            content=OpenAIVerboseTranscript(
                text=text,
                language=res.get("language"),
                segments=segments,
            ).model_dump_json(),
            media_type="application/json",
        )
    return Response(
        content=OpenAITranscript(text=text).model_dump_json(),
        media_type="application/json",
    )


class OpenAITranscript(BaseModel):
    text: str


class OpenAIVerboseTranscript(BaseModel):
    text: str
    language: str | None = None
    segments: list[dict[str, object]] = Field(default_factory=list)
