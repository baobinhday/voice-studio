"""Multi-track Timeline project CRUD, audio upload, and offline FFmpeg export routes."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy import delete, select

from ..db.models import ProjectRecord, TimelineClipRecord, TimelineTrackRecord
from ..media.timeline_mixer import (
    TimelineClipSpec,
    TimelineTrackSpec,
    probe_audio_duration,
    render_timeline_mix,
)

router = APIRouter(prefix="/api/v1")


class ProjectCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    project_type: str = "timeline"


class ProjectSaveRequest(BaseModel):
    name: str | None = None
    tracks: list[TimelineTrackSpec] = Field(default_factory=list)


class TimelineExportRequest(BaseModel):
    output_format: Literal["wav", "mp3", "flac", "m4b"] = "wav"
    normalize_lufs: float | None = Field(default=-16.0, ge=-30.0, le=-6.0)
    bgm_ducking: bool = True
    tracks: list[TimelineTrackSpec] | None = None


async def _load_project_payload(session, project: ProjectRecord) -> dict[str, object]:  # type: ignore[no-untyped-def]
    tracks = (
        await session.execute(
            select(TimelineTrackRecord)
            .where(TimelineTrackRecord.project_id == project.id)
            .order_by(TimelineTrackRecord.order_index.asc())
        )
    ).scalars().all()
    track_ids = [t.id for t in tracks]
    clips: list[TimelineClipRecord] = []
    if track_ids:
        clips = list(
            (
                await session.execute(
                    select(TimelineClipRecord)
                    .where(TimelineClipRecord.track_id.in_(track_ids))
                    .order_by(TimelineClipRecord.start_sec.asc())
                )
            )
            .scalars()
            .all()
        )

    clips_by_track: dict[str, list[dict[str, object]]] = {}
    for c in clips:
        clips_by_track.setdefault(c.track_id, []).append(
            {
                "id": c.id,
                "generation_id": c.generation_id,
                "label": c.label,
                "audio_path": c.audio_path,
                "audio_url": f"/api/v1/outputs/{Path(c.audio_path).name}",
                "start_sec": c.start_sec,
                "offset_sec": c.offset_sec,
                "duration_sec": c.duration_sec,
                "fade_in_sec": c.fade_in_sec,
                "fade_out_sec": c.fade_out_sec,
                "gain_db": c.gain_db,
            }
        )

    return {
        "id": project.id,
        "name": project.name,
        "project_type": project.project_type,
        "metadata": json.loads(project.metadata_json or "{}"),
        "created_at": project.created_at.isoformat(),
        "updated_at": project.updated_at.isoformat(),
        "tracks": [
            {
                "id": t.id,
                "name": t.name,
                "track_type": t.track_type,
                "order_index": t.order_index,
                "gain_db": t.gain_db,
                "pan": t.pan,
                "muted": t.muted,
                "solo": t.solo,
                "clips": clips_by_track.get(t.id, []),
            }
            for t in tracks
        ],
    }


@router.get("/projects")
async def list_projects(request: Request) -> dict[str, object]:
    """List saved timeline projects."""
    async with request.app.state.db.session_factory() as session:
        rows = (
            await session.execute(select(ProjectRecord).order_by(ProjectRecord.updated_at.desc()))
        ).scalars().all()
        items = [await _load_project_payload(session, proj) for proj in rows]
    return {"projects": items}


@router.post("/projects")
async def create_project(payload: ProjectCreateRequest, request: Request) -> dict[str, object]:
    """Create a new timeline project with default Voice and BGM tracks."""
    async with request.app.state.db.session_factory() as session:
        project = ProjectRecord(name=payload.name.strip(), project_type=payload.project_type)
        session.add(project)
        await session.flush()

        voice_track = TimelineTrackRecord(
            project_id=project.id,
            name="Voice 1",
            track_type="voice",
            order_index=0,
        )
        bgm_track = TimelineTrackRecord(
            project_id=project.id,
            name="Background Music",
            track_type="bgm",
            order_index=1,
            gain_db=-6.0,
        )
        session.add_all([voice_track, bgm_track])
        await session.commit()
        await session.refresh(project)
        return await _load_project_payload(session, project)


@router.get("/projects/{project_id}")
async def get_project(project_id: str, request: Request) -> dict[str, object]:
    """Fetch a single timeline project with tracks and clips."""
    async with request.app.state.db.session_factory() as session:
        project = await session.get(ProjectRecord, project_id)
        if project is None:
            raise HTTPException(status_code=404, detail="Project not found")
        return await _load_project_payload(session, project)


@router.put("/projects/{project_id}")
async def save_project(
    project_id: str,
    payload: ProjectSaveRequest,
    request: Request,
) -> dict[str, object]:
    """Replace tracks and clips for a timeline project."""
    async with request.app.state.db.session_factory() as session:
        project = await session.get(ProjectRecord, project_id)
        if project is None:
            raise HTTPException(status_code=404, detail="Project not found")

        if payload.name is not None:
            project.name = payload.name.strip() or project.name
        project.updated_at = datetime.now(UTC)

        await session.execute(
            delete(TimelineTrackRecord).where(TimelineTrackRecord.project_id == project.id)
        )
        for idx, track in enumerate(payload.tracks):
            t_rec = TimelineTrackRecord(
                id=track.id or str(uuid4()),
                project_id=project.id,
                name=track.name,
                track_type=track.track_type,
                order_index=idx,
                gain_db=track.gain_db,
                pan=track.pan,
                muted=track.muted,
                solo=track.solo,
            )
            session.add(t_rec)
            await session.flush()
            for clip in track.clips:
                c_rec = TimelineClipRecord(
                    id=clip.id or str(uuid4()),
                    track_id=t_rec.id,
                    generation_id=clip.generation_id,
                    label=clip.label,
                    audio_path=clip.audio_path,
                    start_sec=clip.start_sec,
                    offset_sec=clip.offset_sec,
                    duration_sec=clip.duration_sec,
                    fade_in_sec=clip.fade_in_sec,
                    fade_out_sec=clip.fade_out_sec,
                    gain_db=clip.gain_db,
                )
                session.add(c_rec)

        await session.commit()
        await session.refresh(project)
        return await _load_project_payload(session, project)


@router.delete("/projects/{project_id}")
async def delete_project(project_id: str, request: Request) -> dict[str, object]:
    """Delete a timeline project."""
    async with request.app.state.db.session_factory() as session:
        project = await session.get(ProjectRecord, project_id)
        if project is None:
            raise HTTPException(status_code=404, detail="Project not found")
        await session.delete(project)
        await session.commit()
    return {"deleted": True, "id": project_id}


@router.post("/projects/{project_id}/upload-audio")
async def upload_project_audio(
    project_id: str,
    request: Request,
    file: Annotated[UploadFile, File(...)],
) -> dict[str, object]:
    """Store a BGM or SFX audio asset for a timeline project and measure duration."""
    state = request.app.state
    async with state.db.session_factory() as session:
        project = await session.get(ProjectRecord, project_id)
        if project is None:
            raise HTTPException(status_code=404, detail="Project not found")

    ext = Path(file.filename or "asset.wav").suffix.lower() or ".wav"
    filename = f"asset_{uuid4().hex[:12]}{ext}"
    dst_path = state.settings.outputs_dir / filename
    dst_path.write_bytes(await file.read())
    duration_sec = await asyncio.to_thread(probe_audio_duration, dst_path)
    return {
        "filename": filename,
        "label": Path(file.filename or filename).stem,
        "audio_path": str(dst_path),
        "audio_url": f"/api/v1/outputs/{filename}",
        "duration_sec": duration_sec,
    }


def _resolve_clip_audio_path(outputs_root: Path, raw_audio_path: str) -> Path:
    """Resolve a timeline clip path strictly inside canonical outputs_root.

    Returns an identical 400 error for out-of-root, symlink-escaped, missing, or
    non-file paths to prevent both path traversal and filesystem existence probing.
    """
    trimmed = raw_audio_path.strip()
    if not trimmed or "\x00" in trimmed:
        raise HTTPException(status_code=400, detail="Invalid clip audio path")
    raw_path = Path(trimmed)
    if raw_path.is_absolute():
        candidate = raw_path
    else:
        if raw_path.drive or raw_path.root or any(part == ".." for part in raw_path.parts):
            raise HTTPException(status_code=400, detail="Invalid clip audio path")
        candidate = outputs_root / raw_path
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise HTTPException(status_code=400, detail="Invalid clip audio path") from exc
    if resolved == outputs_root or not resolved.is_relative_to(outputs_root) or not resolved.is_file():
        raise HTTPException(status_code=400, detail="Invalid clip audio path")
    return resolved


@router.post("/projects/{project_id}/export")
async def export_project(
    project_id: str,
    payload: TimelineExportRequest,
    request: Request,
) -> dict[str, object]:
    """Render multi-track timeline mixdown via FFmpeg on the PriorityJobQueue."""
    state = request.app.state
    async with state.db.session_factory() as session:
        project = await session.get(ProjectRecord, project_id)
        if project is None:
            raise HTTPException(status_code=404, detail="Project not found")
        if payload.tracks is not None:
            track_specs = payload.tracks
        else:
            proj_data = await _load_project_payload(session, project)
            track_specs = [
                TimelineTrackSpec(
                    id=t["id"],
                    name=t["name"],
                    track_type=t["track_type"],
                    order_index=t["order_index"],
                    gain_db=t["gain_db"],
                    pan=t["pan"],
                    muted=t["muted"],
                    solo=t["solo"],
                    clips=[
                        TimelineClipSpec(
                            id=c["id"],
                            generation_id=c["generation_id"],
                            label=c["label"],
                            audio_path=c["audio_path"],
                            start_sec=c["start_sec"],
                            offset_sec=c["offset_sec"],
                            duration_sec=c["duration_sec"],
                            fade_in_sec=c["fade_in_sec"],
                            fade_out_sec=c["fade_out_sec"],
                            gain_db=c["gain_db"],
                        )
                        for c in t["clips"]  # type: ignore[attr-defined]
                    ],
                )
                for t in proj_data["tracks"]  # type: ignore[attr-defined]
            ]

    state.settings.outputs_dir.mkdir(parents=True, exist_ok=True)
    outputs_root = state.settings.outputs_dir.resolve(strict=True)
    for tr in track_specs:
        for clip in tr.clips:
            clip.audio_path = str(_resolve_clip_audio_path(outputs_root, clip.audio_path))

    filename = f"timeline_{uuid4().hex[:10]}.{payload.output_format}"
    out_path = state.settings.outputs_dir / filename

    async def _run() -> dict[str, object]:
        _, duration_sec = await asyncio.to_thread(
            render_timeline_mix,
            track_specs,
            out_path,
            output_format=payload.output_format,
            normalize_lufs=payload.normalize_lufs,
            bgm_ducking=payload.bgm_ducking,
        )
        return {
            "filename": filename,
            "audio_path": str(out_path),
            "audio_url": f"/api/v1/outputs/{filename}",
            "duration_sec": duration_sec,
            "format": payload.output_format,
        }

    job_state, future = state.queue.submit("timeline_export", 2, _run)
    try:
        res = await future
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Timeline export failed: {exc}") from exc
    return {"job_id": job_state.id, **res}
