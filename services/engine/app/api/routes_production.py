"""Production suite routes: multi-speaker dialogue, SRT dubbing, batch TTS, and M4B audiobooks."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from ..core.inference import ResourceNotFoundError
from ..core.production import (
    AudiobookChapter,
    BatchItem,
    DialogueLine,
    bundle_outputs_zip,
    dub_srt_pipeline,
    export_audiobook_pipeline,
    parse_batch_csv,
    render_dialogue_pipeline,
    run_batch_pipeline,
)
from ..media.book_parser import MAX_BOOK_UPLOAD_BYTES, parse_ebook_bytes
from ..media.production_audio import VIDEO_MEDIA_EXTENSIONS
from ..media.srt_ops import SrtEntry, parse_srt
from ..security import _is_loopback_client

router = APIRouter(prefix="/api/v1")


class DialogueRequest(BaseModel):
    lines: list[DialogueLine] = Field(min_length=1)
    default_model_id: str | None = None
    pause_between_sec: float = Field(default=0.35, ge=0.0, le=5.0)
    normalize_lufs: float | None = Field(default=-16.0, ge=-30.0, le=-6.0)
    output_format: Literal["wav", "mp3", "flac"] = "wav"


class SrtParseRequest(BaseModel):
    srt_text: str


class SrtDubRequest(BaseModel):
    srt_text: str | None = None
    entries: list[SrtEntry] | None = None
    default_model_id: str | None = None
    default_voice_id: str | None = None
    time_stretch: bool = True
    max_speedup: float = Field(default=1.65, ge=1.0, le=3.0)
    normalize_lufs: float | None = Field(default=-16.0, ge=-30.0, le=-6.0)
    output_format: Literal["wav", "mp3", "flac", "mp4"] = "wav"
    video_path: str | None = None
    original_audio_mode: Literal["mute", "duck"] = "mute"
    original_volume: float = Field(default=0.2, ge=0.0, le=1.0)
    output_stem: str | None = Field(default=None, max_length=128)


class ZipBundleEntry(BaseModel):
    output_filename: str = Field(min_length=1, max_length=255)
    archive_name: str = Field(min_length=1, max_length=255)


class ZipPackageEntry(BaseModel):
    package_zip_filename: str = Field(min_length=1, max_length=255)
    folder_name: str = Field(min_length=1, max_length=128)


class DubBundleZipRequest(BaseModel):
    files: list[ZipBundleEntry] = Field(default_factory=list, max_length=200)
    packages: list[ZipPackageEntry] = Field(default_factory=list, max_length=200)


class BatchRequest(BaseModel):
    items: list[BatchItem] = Field(default_factory=list)
    csv_text: str | None = None
    default_model_id: str | None = None
    default_voice_id: str | None = None
    output_format: Literal["wav", "mp3", "flac"] = "wav"
    bundle_zip: bool = True


class AudiobookExportRequest(BaseModel):
    title: str = Field(min_length=1)
    author: str = "Voice Studio"
    chapters: list[AudiobookChapter] = Field(min_length=1)
    default_model_id: str | None = None
    default_voice_id: str | None = None
    normalize_lufs: float | None = Field(default=-16.0, ge=-30.0, le=-6.0)
    default_speed: float = Field(default=1.0, ge=0.5, le=2.0)
    sentence_pause_sec: float = Field(default=0.0, ge=0.0, le=5.0)
    newline_pause_sec: float = Field(default=0.0, ge=0.0, le=5.0)
    chapter_pause_sec: float = Field(default=1.5, ge=0.0, le=5.0)
    speak_chapter_title: bool = True
    output_format: Literal["m4b", "mp3"] = "m4b"
    cover_image_base64: str | None = None


@router.post("/tts/dialogue")
async def render_dialogue(payload: DialogueRequest, request: Request) -> dict[str, object]:
    """Synthesize and master a multi-speaker podcast/dialogue script."""
    try:
        return await render_dialogue_pipeline(
            request.app.state,
            lines=payload.lines,
            default_model_id=payload.default_model_id,
            pause_between_sec=payload.pause_between_sec,
            normalize_lufs=payload.normalize_lufs,
            output_format=payload.output_format,
        )
    except asyncio.CancelledError as exc:
        raise HTTPException(status_code=499, detail="Dialogue render cancelled") from exc
    except ResourceNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Dialogue render failed: {exc}") from exc


@router.post("/dubbing/srt/parse")
async def parse_srt_endpoint(payload: SrtParseRequest) -> dict[str, object]:
    """Parse raw SRT content into editable subtitle cues."""
    entries = parse_srt(payload.srt_text)
    return {"count": len(entries), "entries": [e.model_dump() for e in entries]}


@router.post("/dubbing/srt")
async def dub_srt(payload: SrtDubRequest, request: Request) -> dict[str, object]:
    """Synthesize timestamp-synced SRT dubbing with optional pitch-preserving time-stretch and MP4 mux."""
    resolved_video: Path | None = None
    if payload.video_path:
        if not _is_loopback_client(request):
            raise HTTPException(
                status_code=403,
                detail="Local video path dubbing is only permitted from localhost",
            )
        resolved_video = Path(payload.video_path).expanduser().resolve()
        if not resolved_video.is_file():
            raise HTTPException(status_code=404, detail="Source video file not found")
        if resolved_video.suffix.lower() not in VIDEO_MEDIA_EXTENSIONS:
            raise HTTPException(status_code=400, detail="Unsupported video file extension")

    if payload.output_format == "mp4" and resolved_video is None:
        raise HTTPException(status_code=400, detail="MP4 video export requires a source video")

    try:
        return await dub_srt_pipeline(
            request.app.state,
            srt_text=payload.srt_text,
            entries=payload.entries,
            default_model_id=payload.default_model_id,
            default_voice_id=payload.default_voice_id,
            time_stretch=payload.time_stretch,
            max_speedup=payload.max_speedup,
            normalize_lufs=payload.normalize_lufs,
            output_format=payload.output_format,
            video_path=resolved_video,
            original_audio_mode=payload.original_audio_mode,
            original_volume=payload.original_volume,
            output_stem=payload.output_stem,
        )
    except asyncio.CancelledError as exc:
        raise HTTPException(status_code=499, detail="SRT dubbing cancelled") from exc
    except ResourceNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"SRT dubbing failed: {exc}") from exc


@router.post("/dubbing/bundle-zip")
async def bundle_dubbing_zip(
    payload: DubBundleZipRequest,
    request: Request,
) -> dict[str, object]:
    """Bundle completed dubbing outputs or per-SRT packages into a single downloadable ZIP file."""
    if not payload.files and not payload.packages:
        raise HTTPException(status_code=400, detail="Provide at least one output file or package")
    pairs = [(entry.output_filename, entry.archive_name) for entry in payload.files]
    pkg_pairs = [(entry.package_zip_filename, entry.folder_name) for entry in payload.packages]
    try:
        return await asyncio.to_thread(
            bundle_outputs_zip,
            request.app.state.settings.outputs_dir,
            pairs,
            pkg_pairs,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"ZIP bundle failed: {exc}") from exc


@router.post("/batch")
async def run_batch(payload: BatchRequest, request: Request) -> dict[str, object]:
    """Run batch TTS generation from JSON items or CSV text and package into ZIP."""
    items = list(payload.items)
    if not items and payload.csv_text:
        items = parse_batch_csv(payload.csv_text)
    if not items:
        raise HTTPException(status_code=400, detail="Provide non-empty items or csv_text")
    try:
        return await run_batch_pipeline(
            request.app.state,
            items=items,
            default_model_id=payload.default_model_id,
            default_voice_id=payload.default_voice_id,
            output_format=payload.output_format,
            bundle_zip=payload.bundle_zip,
        )
    except asyncio.CancelledError as exc:
        raise HTTPException(status_code=499, detail="Batch synthesis cancelled") from exc
    except ResourceNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Batch synthesis failed: {exc}") from exc


@router.post("/audiobook/import")
async def import_audiobook_file(file: Annotated[UploadFile, File(...)]) -> dict[str, object]:
    """Parse an uploaded .epub, .txt, or .md file into audiobook chapters."""
    raw = await file.read(MAX_BOOK_UPLOAD_BYTES + 1)
    if len(raw) > MAX_BOOK_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Book file exceeds 25 MB limit")
    try:
        parsed = await asyncio.to_thread(parse_ebook_bytes, file.filename or "book.txt", raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    chapters = parsed.get("chapters") or []
    return {
        "title": parsed.get("title", "Audiobook"),
        "author": parsed.get("author", "Voice Studio"),
        "chapters": chapters,
        "chapters_count": len(chapters),
    }


@router.post("/audiobook/export")
async def export_audiobook(
    payload: AudiobookExportRequest,
    request: Request,
) -> dict[str, object]:
    """Synthesize chapters and export a chaptered .m4b or .mp3 audiobook."""
    try:
        return await export_audiobook_pipeline(
            request.app.state,
            title=payload.title,
            author=payload.author,
            chapters=payload.chapters,
            default_model_id=payload.default_model_id,
            default_voice_id=payload.default_voice_id,
            normalize_lufs=payload.normalize_lufs,
            default_speed=payload.default_speed,
            sentence_pause_sec=payload.sentence_pause_sec,
            newline_pause_sec=payload.newline_pause_sec,
            chapter_pause_sec=payload.chapter_pause_sec,
            speak_chapter_title=payload.speak_chapter_title,
            output_format=payload.output_format,
            cover_image_base64=payload.cover_image_base64,
        )
    except asyncio.CancelledError as exc:
        raise HTTPException(status_code=499, detail="Audiobook export cancelled") from exc
    except ResourceNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Audiobook export failed: {exc}") from exc
