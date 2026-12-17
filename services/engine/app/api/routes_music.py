"""Music Studio REST routes: Create, Cover, Repaint, Stems, Singing Voice Swap & Library."""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import select

from ..core.inference import ResourceNotFoundError
from ..core.music import (
    MissingCapabilityError,
    run_music_cover_pipeline,
    run_music_generate_pipeline,
    run_music_repaint_pipeline,
    run_music_stems_pipeline,
    run_music_voice_swap_pipeline,
    serialize_music_track,
)
from ..db.models import MusicTrackRecord
from ..media.music_audio import export_music_audio, pack_stems_zip

router = APIRouter(prefix="/api/v1")


class MusicGenerateRequest(BaseModel):
    model_id: str | None = None
    title: str | None = Field(default=None, max_length=200)
    prompt: str = Field(default="", max_length=4000)
    lyrics: str = Field(default="", max_length=12000)
    style_tags: str = Field(default="", max_length=2000)
    instrumental: bool = False
    language: str | None = Field(default=None, max_length=32)
    bpm: int | None = Field(default=None, ge=30, le=300)
    musical_key: str | None = Field(default=None, max_length=32)
    duration_sec: float | None = Field(default=None, ge=10.0, le=360.0)
    seed: int | None = None
    use_lm_planner: bool = False
    vocal_style: Literal["auto", "male", "female", "duet", "choir"] | None = None


class MusicRepaintRequest(BaseModel):
    track_id: str = Field(min_length=1)
    model_id: str | None = None
    repaint_start_sec: float = Field(ge=0.0)
    repaint_end_sec: float = Field(gt=0.0)
    style_tags: str = Field(default="", max_length=2000)
    lyrics: str = Field(default="", max_length=12000)
    title: str | None = Field(default=None, max_length=200)
    seed: int | None = None


class MusicExportRequest(BaseModel):
    output_format: Literal["wav", "mp3", "flac"] = "mp3"


_HANDLED_MUSIC_ERRORS = (
    MissingCapabilityError,
    ResourceNotFoundError,
    FileNotFoundError,
    ValueError,
    RuntimeError,
    OSError,
    TimeoutError,
)


def _raise_music_http_error(exc: Exception) -> None:
    if isinstance(exc, MissingCapabilityError):
        raise HTTPException(
            status_code=424,
            detail={
                "code": "missing_models",
                "message": str(exc),
                "feature_id": exc.feature_id,
                "missing_requirements": exc.missing_requirements,
                "total_missing_bytes": exc.total_missing_bytes,
            },
        ) from exc
    if isinstance(exc, ResourceNotFoundError | FileNotFoundError):
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if isinstance(exc, ValueError):
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    raise HTTPException(status_code=500, detail=str(exc)) from exc


async def _save_upload_temp(file: UploadFile, outputs_dir: Path, prefix: str) -> Path:
    ext = Path(file.filename or "audio.wav").suffix.lower() or ".wav"
    target = outputs_dir / f".{prefix}_{uuid4().hex[:10]}{ext}"
    target.write_bytes(await file.read())
    return target


@router.get("/music/tracks")
async def list_music_tracks(request: Request) -> dict[str, object]:
    """List saved Music Studio tracks ordered newest first."""
    state = request.app.state
    async with state.db.session_factory() as session:
        rows = (
            await session.execute(
                select(MusicTrackRecord).order_by(MusicTrackRecord.created_at.desc())
            )
        ).scalars().all()
    return {
        "tracks": [serialize_music_track(row, state.settings.outputs_dir) for row in rows],
    }


@router.get("/music/tracks/{track_id}")
async def get_music_track(track_id: str, request: Request) -> dict[str, object]:
    """Fetch metadata for a single music track."""
    state = request.app.state
    async with state.db.session_factory() as session:
        row = await session.get(MusicTrackRecord, track_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Music track not found")
    return {"track": serialize_music_track(row, state.settings.outputs_dir)}


@router.get("/music/tracks/{track_id}/stems/{stem_name}")
async def serve_music_stem(track_id: str, stem_name: str, request: Request) -> FileResponse:
    """Serve an individual separated stem audio file safely from outputs_dir."""
    state = request.app.state
    async with state.db.session_factory() as session:
        row = await session.get(MusicTrackRecord, track_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Music track not found")

    try:
        stems_map = json.loads(row.stems_json or "{}")
    except (ValueError, TypeError):
        stems_map = {}

    raw_path = stems_map.get(stem_name) if isinstance(stems_map, dict) else None
    if not raw_path:
        raise HTTPException(status_code=404, detail=f"Stem '{stem_name}' not found")

    outputs_root = state.settings.outputs_dir.resolve()
    target = Path(str(raw_path)).resolve()
    if outputs_root not in target.parents and target != outputs_root:
        raise HTTPException(status_code=403, detail="Invalid stem path")
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Stem file missing on disk")
    return FileResponse(target, media_type="audio/wav", filename=f"{stem_name}.wav")


@router.post("/music/tracks/{track_id}/export")
async def export_track(
    track_id: str,
    payload: MusicExportRequest,
    request: Request,
) -> dict[str, object]:
    """Export a music track in WAV, MP3 (320kbps), or FLAC."""
    state = request.app.state
    async with state.db.session_factory() as session:
        row = await session.get(MusicTrackRecord, track_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Music track not found")

    src = Path(row.audio_path)
    if not src.is_file():
        raise HTTPException(status_code=404, detail="Track audio file missing on disk")

    out_name = f"export_{row.id[:12]}.{payload.output_format}"
    dst = state.settings.outputs_dir / out_name
    try:
        await asyncio.to_thread(export_music_audio, src, dst, payload.output_format)
    except _HANDLED_MUSIC_ERRORS as exc:
        _raise_music_http_error(exc)
    return {
        "filename": out_name,
        "audio_url": f"/api/v1/outputs/{out_name}",
        "output_format": payload.output_format,
    }


@router.post("/music/tracks/{track_id}/stems-zip")
async def bundle_stems_zip(track_id: str, request: Request) -> dict[str, object]:
    """Bundle all separated stems of a track into a downloadable ZIP archive."""
    state = request.app.state
    async with state.db.session_factory() as session:
        row = await session.get(MusicTrackRecord, track_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Music track not found")

    try:
        raw_stems = json.loads(row.stems_json or "{}")
    except (ValueError, TypeError):
        raw_stems = {}

    if not isinstance(raw_stems, dict) or not raw_stems:
        raise HTTPException(status_code=400, detail="Track has no separated stems yet")

    stem_paths = {str(k): Path(str(v)) for k, v in raw_stems.items()}
    zip_name = f"stems_{row.id[:12]}.zip"
    zip_path = state.settings.outputs_dir / zip_name
    try:
        count = await asyncio.to_thread(pack_stems_zip, stem_paths, zip_path, row.title)
    except _HANDLED_MUSIC_ERRORS as exc:
        _raise_music_http_error(exc)
    return {
        "filename": zip_name,
        "zip_url": f"/api/v1/outputs/{zip_name}",
        "count": count,
    }


@router.delete("/music/tracks/{track_id}")
async def delete_music_track(track_id: str, request: Request) -> dict[str, object]:
    """Delete a music track record and clean up its generated audio + stem folder."""
    state = request.app.state
    outputs_root = state.settings.outputs_dir.resolve()
    async with state.db.session_factory() as session:
        row = await session.get(MusicTrackRecord, track_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Music track not found")
        audio_path = Path(row.audio_path)
        await session.delete(row)
        await session.commit()

    if audio_path.is_file():
        resolved = audio_path.resolve()
        if resolved.parent == outputs_root:
            resolved.unlink(missing_ok=True)
    stems_dir = (outputs_root / f"stems_{track_id[:12]}").resolve()
    if stems_dir.is_dir() and stems_dir.parent == outputs_root:
        shutil.rmtree(stems_dir, ignore_errors=True)
    return {"deleted": True, "id": track_id}


@router.post("/music/generate")
async def generate_music(payload: MusicGenerateRequest, request: Request) -> dict[str, object]:
    """Generate a new song or instrumental track (Simple or Custom mode)."""
    if not payload.prompt.strip() and not payload.style_tags.strip() and not payload.lyrics.strip():
        raise HTTPException(status_code=400, detail="Provide a prompt, style tags, or lyrics")
    try:
        return await run_music_generate_pipeline(
            request.app.state,
            model_id=payload.model_id,
            title=payload.title,
            prompt=payload.prompt,
            lyrics=payload.lyrics,
            style_tags=payload.style_tags,
            instrumental=payload.instrumental,
            language=payload.language,
            bpm=payload.bpm,
            musical_key=payload.musical_key,
            duration_sec=payload.duration_sec,
            seed=payload.seed,
            use_lm_planner=payload.use_lm_planner,
            vocal_style=payload.vocal_style,
        )
    except _HANDLED_MUSIC_ERRORS as exc:
        _raise_music_http_error(exc)
    return {}


@router.post("/music/cover")
async def cover_music(
    request: Request,
    source_track_id: Annotated[str | None, Form()] = None,
    model_id: Annotated[str | None, Form()] = None,
    title: Annotated[str | None, Form()] = None,
    style_tags: Annotated[str, Form()] = "",
    lyrics: Annotated[str, Form()] = "",
    cover_strength: Annotated[float, Form()] = 0.65,
    instrumental: Annotated[bool, Form()] = False,
    language: Annotated[str | None, Form()] = None,
    seed: Annotated[int | None, Form()] = None,
    vocal_style: Annotated[str | None, Form()] = None,
    file: Annotated[UploadFile | None, File()] = None,
) -> dict[str, object]:
    """Create a Cover / Remix from an existing track or uploaded audio."""
    state = request.app.state
    if not style_tags.strip():
        raise HTTPException(status_code=400, detail="style_tags is required for Cover / Remix")
    tmp_upload: Path | None = None
    try:
        source_label: str | None = None
        if file is not None:
            tmp_upload = await _save_upload_temp(file, state.settings.outputs_dir, "cover_in")
            source_label = Path(file.filename or "Uploaded Cover").stem
        return await run_music_cover_pipeline(
            state,
            source_track_id=source_track_id or None,
            source_audio_path=tmp_upload,
            source_label=source_label,
            model_id=model_id or None,
            title=title,
            style_tags=style_tags,
            lyrics=lyrics,
            cover_strength=max(0.05, min(cover_strength, 1.0)),
            instrumental=instrumental,
            language=language or None,
            seed=seed,
            vocal_style=vocal_style,
        )
    except _HANDLED_MUSIC_ERRORS as exc:
        _raise_music_http_error(exc)
    finally:
        if tmp_upload is not None:
            tmp_upload.unlink(missing_ok=True)
    return {}


@router.post("/music/repaint")
async def repaint_music(payload: MusicRepaintRequest, request: Request) -> dict[str, object]:
    """Regenerate a [start, end] section of an existing track seamlessly."""
    try:
        return await run_music_repaint_pipeline(
            request.app.state,
            track_id=payload.track_id,
            repaint_start_sec=payload.repaint_start_sec,
            repaint_end_sec=payload.repaint_end_sec,
            model_id=payload.model_id,
            style_tags=payload.style_tags,
            lyrics=payload.lyrics,
            title=payload.title,
            seed=payload.seed,
        )
    except _HANDLED_MUSIC_ERRORS as exc:
        _raise_music_http_error(exc)
    return {}


@router.post("/music/stems")
async def separate_stems(
    request: Request,
    track_id: Annotated[str | None, Form()] = None,
    stems: Annotated[int, Form()] = 2,
    model_id: Annotated[str | None, Form()] = None,
    file: Annotated[UploadFile | None, File()] = None,
) -> dict[str, object]:
    """Separate a music track or uploaded song into 2 or 4 stems."""
    if stems not in {2, 4}:
        raise HTTPException(status_code=400, detail="stems must be 2 or 4")
    state = request.app.state
    tmp_upload: Path | None = None
    try:
        source_label: str | None = None
        if file is not None:
            tmp_upload = await _save_upload_temp(file, state.settings.outputs_dir, "stem_in")
            source_label = Path(file.filename or "Uploaded Song").stem
        return await run_music_stems_pipeline(
            state,
            track_id=track_id or None,
            source_audio_path=tmp_upload,
            source_label=source_label,
            stems=2 if stems == 2 else 4,
            model_id=model_id or None,
        )
    except _HANDLED_MUSIC_ERRORS as exc:
        _raise_music_http_error(exc)
    finally:
        if tmp_upload is not None:
            tmp_upload.unlink(missing_ok=True)
    return {}


@router.post("/music/voice-swap")
async def swap_singing_voice(
    request: Request,
    voice_id: Annotated[str, Form()],
    source_track_id: Annotated[str | None, Form()] = None,
    pitch_shift: Annotated[int, Form()] = 0,
    diffusion_steps: Annotated[int, Form()] = 35,
    vocal_gain_db: Annotated[float, Form()] = 0.0,
    instrumental_gain_db: Annotated[float, Form()] = 0.0,
    svc_model_id: Annotated[str | None, Form()] = None,
    stem_model_id: Annotated[str | None, Form()] = None,
    title: Annotated[str | None, Form()] = None,
    file: Annotated[UploadFile | None, File()] = None,
) -> dict[str, object]:
    """Swap singing vocals onto a saved voice from Voices while preserving melody & beat."""
    state = request.app.state
    tmp_upload: Path | None = None
    try:
        source_label: str | None = None
        if file is not None:
            tmp_upload = await _save_upload_temp(file, state.settings.outputs_dir, "swap_in")
            source_label = Path(file.filename or "Uploaded Song").stem
        return await run_music_voice_swap_pipeline(
            state,
            voice_id=voice_id,
            source_track_id=source_track_id or None,
            source_audio_path=tmp_upload,
            source_label=source_label,
            pitch_shift=max(-12, min(pitch_shift, 12)),
            diffusion_steps=max(10, min(diffusion_steps, 60)),
            vocal_gain_db=max(-12.0, min(vocal_gain_db, 12.0)),
            instrumental_gain_db=max(-12.0, min(instrumental_gain_db, 12.0)),
            svc_model_id=svc_model_id or None,
            stem_model_id=stem_model_id or None,
            title=title,
        )
    except _HANDLED_MUSIC_ERRORS as exc:
        _raise_music_http_error(exc)
    finally:
        if tmp_upload is not None:
            tmp_upload.unlink(missing_ok=True)
    return {}
