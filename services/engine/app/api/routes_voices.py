# Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
"""Voice Profile Library and Zero-Shot Voice Cloning routes."""

from __future__ import annotations

import asyncio
import json
import re
import time
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import uuid4

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import select, update

from ..core.inference import ResourceNotFoundError, run_stt_pipeline, run_tts_pipeline
from ..core.model_voices import (
    apply_preset_voice_patch,
    build_voice_detail_payload,
    list_voice_profiles_from_db,
    serialize_voice_profile,
    validate_voice_meta_fields,
)
from ..db.models import ModelRecord, VoiceProfile, VoiceSample
from ..media.audio_ops import normalize_voice_sample

router = APIRouter(prefix="/api/v1")


class VoiceCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    language: str = "vi"
    description: str = ""
    default_model_id: str | None = None
    design_prompt: str | None = None
    tags: list[str] = Field(default_factory=list)


class VoiceUpdateRequest(BaseModel):
    name: str | None = None
    language: str | None = None
    description: str | None = None
    default_model_id: str | None = None
    design_prompt: str | None = None
    tags: list[str] | None = None
    gender: str | None = None
    age: str | None = None
    accent: str | None = None
    style: str | None = None
    favorite: bool | None = None
    reset_meta: bool = False


class AutoTranscribeRequest(BaseModel):
    sample_id: str | None = None
    stt_model_id: str | None = None


class SampleUpdateRequest(BaseModel):
    transcript: str


class VoicePreviewRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1000)
    model_id: str | None = None
    speed: float = Field(default=1.0, ge=0.5, le=2.0)


class VoiceDesignPreviewRequest(BaseModel):
    model_id: str = Field(min_length=1, max_length=255)
    design_prompt: str = Field(min_length=3, max_length=1000)
    preview_text: str = Field(min_length=1, max_length=600)
    language: str = "en"
    speed: float = Field(default=1.0, ge=0.5, le=2.0)


class VoiceDesignSaveRequest(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    preview_id: str = Field(pattern=r"^[0-9a-f]{16}$")
    design_prompt: str = Field(min_length=3, max_length=1000)
    preview_text: str = Field(min_length=1, max_length=600)
    language: str = "en"
    description: str = ""
    default_model_id: str | None = None
    clean_audio: bool = True
    tags: list[str] = Field(default_factory=list)


_DESIGN_PREVIEW_ID_RE = re.compile(r"^[0-9a-f]{16}$")
_DESIGN_PREVIEW_TTL_SEC = 7200.0


def _design_previews_dir(state: Any) -> Path:
    previews_dir = state.settings.outputs_dir / ".design_previews"
    previews_dir.mkdir(parents=True, exist_ok=True)
    return previews_dir


def _prune_stale_design_previews(previews_dir: Path) -> None:
    cutoff = time.time() - _DESIGN_PREVIEW_TTL_SEC
    for entry in previews_dir.glob("design_*.wav"):
        try:
            if entry.stat().st_mtime < cutoff:
                entry.unlink(missing_ok=True)
        except OSError:
            pass


@router.get("/voices")
async def list_voices(
    request: Request,
    type: Annotated[Literal["all", "cloned", "preset"], Query()] = "all",
    model_id: str | None = Query(default=None),
    favorite: bool | None = Query(default=None),
) -> dict[str, object]:
    """List voice profiles stored in SQLite (`cloned` + synced `preset` voices)."""
    voices = await list_voice_profiles_from_db(
        request.app.state,
        voice_type=type,
        model_id_or_repo=model_id,
        favorite=favorite,
    )
    return {
        "voices": voices,
        "preset_voices": [v for v in voices if v.get("type") == "preset"],
    }


@router.get("/voices/{voice_id}")
async def get_voice(
    voice_id: str,
    request: Request,
    model_id: str | None = Query(default=None),
) -> dict[str, object]:
    """Return enriched voice metadata, supported_tags, expression_support, and delivery_instructions."""
    detail = await build_voice_detail_payload(
        request.app.state,
        voice_id,
        model_id=model_id,
    )
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Voice '{voice_id}' not found")
    return detail


@router.post("/voices")
async def create_voice(payload: VoiceCreateRequest, request: Request) -> dict[str, object]:
    """Create a new voice profile."""
    async with request.app.state.db.session_factory() as session:
        profile = VoiceProfile(
            voice_type="cloned",
            name=payload.name.strip(),
            language=payload.language,
            description=payload.description,
            default_model_id=payload.default_model_id,
            design_prompt=payload.design_prompt,
            tags_json=json.dumps(payload.tags),
        )
        session.add(profile)
        await session.commit()
        await session.refresh(profile)
    return serialize_voice_profile(profile, [])


@router.patch("/voices/{voice_id}")
async def update_voice(
    voice_id: str,
    payload: VoiceUpdateRequest,
    request: Request,
) -> dict[str, object]:
    """Update cloned or preset voice profile metadata."""
    state = request.app.state
    try:
        validated = validate_voice_meta_fields(
            name=payload.name,
            gender=payload.gender,
            age=payload.age,
            accent=payload.accent,
            style=payload.style,
            language=payload.language,
            description=payload.description,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    async with state.db.session_factory() as session:
        profile = await session.get(VoiceProfile, voice_id)
        if profile is None:
            raise HTTPException(status_code=404, detail="Voice profile not found")

        owning_model: ModelRecord | None = None
        if profile.voice_type == "preset":
            if profile.source_model_id:
                owning_model = await session.get(ModelRecord, profile.source_model_id)
            await apply_preset_voice_patch(
                target=profile,
                record=owning_model,
                settings=state.settings,
                pool=state.pool,
                validated=validated,
                favorite=payload.favorite,
                reset_meta=payload.reset_meta,
            )
        else:
            if validated.get("name"):
                profile.name = validated["name"]
            if validated.get("language"):
                profile.language = validated["language"]
            if "description" in validated:
                profile.description = validated["description"]
            for field_name in ("gender", "age", "accent", "style"):
                if field_name in validated:
                    setattr(profile, field_name, validated[field_name])
            if payload.default_model_id is not None:
                profile.default_model_id = payload.default_model_id
            if payload.design_prompt is not None:
                profile.design_prompt = payload.design_prompt
            if payload.tags is not None:
                profile.tags_json = json.dumps(payload.tags)
            if payload.favorite is not None:
                profile.favorite = bool(payload.favorite)

        await session.commit()
        await session.refresh(profile)
        samples = (
            await session.execute(select(VoiceSample).where(VoiceSample.voice_id == profile.id))
        ).scalars().all()
    return serialize_voice_profile(
        profile,
        list(samples),
        model=owning_model,
        settings=state.settings,
    )


@router.delete("/voices/{voice_id}")
async def delete_voice(voice_id: str, request: Request) -> dict[str, object]:
    """Delete a cloned voice profile and remove stored sample audio files."""
    async with request.app.state.db.session_factory() as session:
        profile = await session.get(VoiceProfile, voice_id)
        if profile is None:
            raise HTTPException(status_code=404, detail="Voice profile not found")
        if profile.voice_type == "preset":
            raise HTTPException(
                status_code=400,
                detail=(
                    "Built-in model preset voices cannot be deleted individually; "
                    "remove the owning model to delete them."
                ),
            )
        samples = (
            await session.execute(select(VoiceSample).where(VoiceSample.voice_id == profile.id))
        ).scalars().all()
        sample_paths = [Path(s.audio_path) for s in samples]
        await session.execute(
            update(ModelRecord)
            .where(ModelRecord.default_voice == profile.id)
            .values(default_voice=None)
        )
        await session.delete(profile)
        await session.commit()

    for path in sample_paths:
        path.unlink(missing_ok=True)
    return {"deleted": True, "id": voice_id}


@router.post("/voices/{voice_id}/samples")
async def upload_voice_sample(
    voice_id: str,
    request: Request,
    file: Annotated[UploadFile, File(...)],
    transcript: Annotated[str, Form()] = "",
    auto_transcribe: Annotated[bool, Form()] = False,
    stt_model_id: Annotated[str | None, Form()] = None,
    trim_start_sec: Annotated[float | None, Form()] = None,
    trim_end_sec: Annotated[float | None, Form()] = None,
    clean_audio: Annotated[bool, Form()] = False,
) -> dict[str, object]:
    """Upload or record a reference sample, normalize to 24kHz mono WAV, and optionally transcribe."""
    if trim_start_sec is not None and trim_start_sec < 0:
        raise HTTPException(status_code=400, detail="trim_start_sec must be >= 0")
    if (
        trim_start_sec is not None
        and trim_end_sec is not None
        and trim_end_sec <= trim_start_sec
    ):
        raise HTTPException(
            status_code=400, detail="trim_end_sec must be greater than trim_start_sec"
        )

    state = request.app.state
    async with state.db.session_factory() as session:
        profile = await session.get(VoiceProfile, voice_id)
        if profile is None:
            raise HTTPException(status_code=404, detail="Voice profile not found")
        if profile.voice_type == "preset":
            raise HTTPException(
                status_code=400,
                detail="Cannot attach clone audio samples to a built-in model preset voice.",
            )

    raw_ext = Path(file.filename or "sample.wav").suffix or ".wav"
    tmp_src = state.settings.voices_dir / f".raw_{uuid4().hex[:10]}{raw_ext}"
    dst_wav = state.settings.voices_dir / f"voice_{voice_id[:8]}_{uuid4().hex[:10]}.wav"
    tmp_src.write_bytes(await file.read())
    try:
        duration_sec = await asyncio.to_thread(
            normalize_voice_sample,
            tmp_src,
            dst_wav,
            trim_start_sec=trim_start_sec,
            trim_end_sec=trim_end_sec,
            clean_audio=clean_audio,
        )
    except Exception as exc:
        dst_wav.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Invalid audio sample: {exc}") from exc
    finally:
        tmp_src.unlink(missing_ok=True)

    final_transcript = transcript.strip()
    if auto_transcribe and not final_transcript:
        try:
            stt_res = await run_stt_pipeline(
                state,
                model_id_or_repo=stt_model_id,
                audio_path=dst_wav,
                language=profile.language,
                priority=0,
            )
            final_transcript = str(stt_res.get("text", "")).strip()
        except ResourceNotFoundError:
            pass

    async with state.db.session_factory() as session:
        sample = VoiceSample(
            voice_id=voice_id,
            audio_path=str(dst_wav),
            transcript=final_transcript,
            duration_sec=duration_sec,
        )
        session.add(sample)
        await session.commit()
        await session.refresh(sample)

    return {
        "id": sample.id,
        "voice_id": sample.voice_id,
        "filename": dst_wav.name,
        "audio_url": f"/api/v1/voices/samples/{dst_wav.name}",
        "transcript": sample.transcript,
        "duration_sec": sample.duration_sec,
    }


@router.post("/voices/{voice_id}/auto-transcribe")
async def auto_transcribe_voice(
    voice_id: str,
    payload: AutoTranscribeRequest,
    request: Request,
) -> dict[str, object]:
    """Run local STT to populate a voice sample's reference transcript."""
    state = request.app.state
    async with state.db.session_factory() as session:
        profile = await session.get(VoiceProfile, voice_id)
        if profile is None:
            raise HTTPException(status_code=404, detail="Voice profile not found")
        if profile.voice_type == "preset":
            raise HTTPException(
                status_code=400,
                detail="Cannot auto-transcribe a built-in model preset voice.",
            )
        stmt = select(VoiceSample).where(VoiceSample.voice_id == voice_id)
        if payload.sample_id:
            stmt = stmt.where(VoiceSample.id == payload.sample_id)
        sample = (await session.execute(stmt)).scalars().first()
        if sample is None:
            raise HTTPException(status_code=404, detail="Voice sample not found")

    try:
        stt_res = await run_stt_pipeline(
            state,
            model_id_or_repo=payload.stt_model_id,
            audio_path=Path(sample.audio_path),
            language=profile.language,
            priority=0,
        )
    except ResourceNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    text = str(stt_res.get("text", "")).strip()
    async with state.db.session_factory() as session:
        db_sample = await session.get(VoiceSample, sample.id)
        if db_sample is not None:
            db_sample.transcript = text
            await session.commit()
    return {"sample_id": sample.id, "transcript": text}


@router.patch("/voices/{voice_id}/samples/{sample_id}")
async def update_voice_sample(
    voice_id: str,
    sample_id: str,
    payload: SampleUpdateRequest,
    request: Request,
) -> dict[str, object]:
    """Update a voice sample's reference transcript manually."""
    async with request.app.state.db.session_factory() as session:
        sample = await session.get(VoiceSample, sample_id)
        if sample is None or sample.voice_id != voice_id:
            raise HTTPException(status_code=404, detail="Voice sample not found")
        sample.transcript = payload.transcript.strip()
        await session.commit()
        await session.refresh(sample)
    return {
        "id": sample.id,
        "voice_id": sample.voice_id,
        "filename": Path(sample.audio_path).name,
        "audio_url": f"/api/v1/voices/samples/{Path(sample.audio_path).name}",
        "transcript": sample.transcript,
        "duration_sec": sample.duration_sec,
    }


@router.delete("/voices/{voice_id}/samples/{sample_id}")
async def delete_voice_sample(
    voice_id: str,
    sample_id: str,
    request: Request,
) -> dict[str, object]:
    """Delete a single voice sample record and its WAV file."""
    async with request.app.state.db.session_factory() as session:
        sample = await session.get(VoiceSample, sample_id)
        if sample is None or sample.voice_id != voice_id:
            raise HTTPException(status_code=404, detail="Voice sample not found")
        audio_path = Path(sample.audio_path)
        await session.delete(sample)
        await session.flush()
        # A voice left without samples cannot speak, so it stops being a model's default voice.
        await session.execute(
            update(ModelRecord)
            .where(
                ModelRecord.default_voice == voice_id,
                ~select(VoiceSample.id).where(VoiceSample.voice_id == voice_id).exists(),
            )
            .values(default_voice=None)
            .execution_options(synchronize_session=False)
        )
        await session.commit()
    audio_path.unlink(missing_ok=True)
    return {"deleted": True, "id": sample_id, "voice_id": voice_id}


@router.post("/voices/design/preview")
async def preview_voice_design(
    payload: VoiceDesignPreviewRequest,
    request: Request,
) -> dict[str, object]:
    """Synthesize an ephemeral Voice Design audition clip without polluting library or history."""
    state = request.app.state
    previews_dir = _design_previews_dir(state)
    _prune_stale_design_previews(previews_dir)

    preview_id = uuid4().hex[:16]
    preview_path = previews_dir / f"design_{preview_id}.wav"
    prompt = payload.design_prompt.strip()
    preview_text = payload.preview_text.strip()
    if len(prompt) < 3:
        raise HTTPException(status_code=400, detail="design_prompt must be at least 3 characters")
    if not preview_text:
        raise HTTPException(status_code=400, detail="preview_text cannot be empty")

    try:
        res = await run_tts_pipeline(
            state,
            model_id_or_repo=payload.model_id,
            text=preview_text,
            voice_id_or_name=None,
            speed=payload.speed,
            language=payload.language,
            extra_params={"voice_design_prompt": prompt, "lock_default_voice": True},
            priority=1,
            output_path=preview_path,
            record_history=False,
        )
    except ResourceNotFoundError as exc:
        preview_path.unlink(missing_ok=True)
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        preview_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        preview_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Voice design preview failed: {exc}") from exc

    return {
        "preview_id": preview_id,
        "audio_url": f"/api/v1/voices/design/previews/{preview_id}",
        "duration_sec": res["duration_sec"],
        "sample_rate": res["sample_rate"],
        "model_id": payload.model_id,
        "design_prompt": prompt,
        "preview_text": preview_text,
    }


@router.get("/voices/design/previews/{preview_id}")
async def serve_voice_design_preview(preview_id: str, request: Request) -> FileResponse:
    """Serve a temporary Voice Design audition WAV file safely."""
    if not _DESIGN_PREVIEW_ID_RE.fullmatch(preview_id):
        raise HTTPException(status_code=400, detail="Invalid design preview id")
    previews_root = _design_previews_dir(request.app.state).resolve()
    target = (previews_root / f"design_{preview_id}.wav").resolve()
    if target.parent != previews_root or not target.is_file():
        raise HTTPException(status_code=404, detail="Design preview not found")
    return FileResponse(target, media_type="audio/wav")


@router.post("/voices/design/save")
async def save_designed_voice(
    payload: VoiceDesignSaveRequest,
    request: Request,
) -> dict[str, object]:
    """Bake a chosen Voice Design preview take into a locked VoiceProfile + VoiceSample."""
    state = request.app.state
    previews_root = _design_previews_dir(state).resolve()
    preview_path = (previews_root / f"design_{payload.preview_id}.wav").resolve()
    if preview_path.parent != previews_root or not preview_path.is_file():
        raise HTTPException(status_code=404, detail="Design preview take not found or expired")

    dst_wav = state.settings.voices_dir / f"voice_design_{uuid4().hex[:10]}.wav"
    try:
        duration_sec = await asyncio.to_thread(
            normalize_voice_sample,
            preview_path,
            dst_wav,
            trim_end_sec=15.0,
            clean_audio=payload.clean_audio,
        )
    except Exception as exc:
        dst_wav.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Failed to bake voice sample: {exc}") from exc

    merged_tags = list(
        dict.fromkeys(["designed", *(tag.strip() for tag in payload.tags if tag.strip())])
    )
    async with state.db.session_factory() as session:
        profile = VoiceProfile(
            name=payload.name.strip(),
            language=payload.language,
            description=payload.description.strip(),
            default_model_id=payload.default_model_id,
            design_prompt=payload.design_prompt.strip(),
            tags_json=json.dumps(merged_tags),
        )
        session.add(profile)
        await session.flush()
        sample = VoiceSample(
            voice_id=profile.id,
            audio_path=str(dst_wav),
            transcript=payload.preview_text.strip(),
            duration_sec=duration_sec,
        )
        session.add(sample)
        await session.commit()
        await session.refresh(profile)
        await session.refresh(sample)

    preview_path.unlink(missing_ok=True)
    return serialize_voice_profile(profile, [sample])


@router.post("/voices/{voice_id}/preview")
async def preview_voice_clone(
    voice_id: str,
    payload: VoicePreviewRequest,
    request: Request,
) -> dict[str, object]:
    """Synthesize a quick zero-shot clone preview without polluting generation history."""
    state = request.app.state
    async with state.db.session_factory() as session:
        profile = await session.get(VoiceProfile, voice_id)
        if profile is None:
            raise HTTPException(status_code=404, detail="Voice profile not found")
        samples = (
            await session.execute(select(VoiceSample).where(VoiceSample.voice_id == voice_id))
        ).scalars().all()
    if not samples and not profile.design_prompt:
        raise HTTPException(
            status_code=400,
            detail="Voice profile requires at least one reference sample before previewing",
        )

    try:
        return await run_tts_pipeline(
            state,
            model_id_or_repo=payload.model_id or profile.default_model_id,
            text=payload.text,
            voice_id_or_name=voice_id,
            speed=payload.speed,
            language=profile.language,
            priority=1,
            record_history=False,
        )
    except ResourceNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Voice preview failed: {exc}") from exc


@router.get("/voices/samples/{filename}")
async def serve_voice_sample(filename: str, request: Request) -> FileResponse:
    """Serve a normalized voice sample WAV file safely."""
    voices_root = request.app.state.settings.voices_dir.resolve()
    target = (voices_root / Path(filename).name).resolve()
    if target.parent != voices_root or not target.is_file():
        raise HTTPException(status_code=404, detail="Voice sample not found")
    return FileResponse(target, media_type="audio/wav")
