"""Orchestration pipelines for Music Studio (Create, Cover, Repaint, Stems, Singing Voice Swap)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import re
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from sqlalchemy import select

from ..core.inference import (
    ResourceNotFoundError,
    resolve_effective_driver,
    resolve_voice_reference,
)
from ..db.models import ModelRecord, MusicTrackRecord
from ..hf.catalog import (
    get_model_capabilities,
    get_model_estimated_ram_bytes,
    resolve_feature_readiness,
)
from ..media.audio_ops import get_wav_duration_sec
from ..media.music_audio import ensure_wav_input, mix_vocal_and_instrumental
from ..workers.manager import DriverSpec, load_driver_registry


class MissingCapabilityError(LookupError):
    """Raised when no installed model satisfies the required task/capabilities."""

    def __init__(
        self,
        message: str,
        *,
        feature_id: str,
        missing_requirements: list[dict[str, Any]],
        total_missing_bytes: int,
    ) -> None:
        super().__init__(message)
        self.feature_id = feature_id
        self.missing_requirements = missing_requirements
        self.total_missing_bytes = total_missing_bytes


async def resolve_capable_model(
    state: Any,
    *,
    task_type: Literal["music", "stem", "svc"],
    model_id: str | None = None,
    required_capabilities: tuple[str, ...] = (),
    feature_id: str = "",
) -> tuple[ModelRecord, DriverSpec]:
    """Find an installed model + driver satisfying task_type and capabilities or raise 424-ready error."""
    registry = load_driver_registry(state.settings)
    async with state.db.session_factory() as session:
        rows = list(
            (await session.execute(select(ModelRecord).order_by(ModelRecord.created_at.desc())))
            .scalars()
            .all()
        )

    req_caps = set(required_capabilities)
    if model_id:
        candidate = next((r for r in rows if r.id == model_id or r.hf_repo_id == model_id), None)
        if candidate is None:
            raise ResourceNotFoundError(f"Model '{model_id}' not found")
        if candidate.task_type != task_type:
            raise ResourceNotFoundError(
                f"Model '{candidate.hf_repo_id}' has task '{candidate.task_type}', expected '{task_type}'"
            )
        caps = get_model_capabilities(
            repo_id=candidate.hf_repo_id,
            driver_id=candidate.driver_id,
            metadata_json=candidate.metadata_json,
            driver_registry=registry,
        )
        if not req_caps.issubset(caps):
            missing = sorted(req_caps - caps)
            readiness = resolve_feature_readiness(state.hardware, rows, registry)
            bundle = readiness.get(feature_id) or {}
            raise MissingCapabilityError(
                f"Model '{candidate.hf_repo_id}' lacks required capabilities: {', '.join(missing)}",
                feature_id=feature_id or f"{task_type}_capability",
                missing_requirements=list(bundle.get("missing_requirements") or []),
                total_missing_bytes=int(bundle.get("total_missing_bytes") or 0),
            )
        driver = await resolve_effective_driver(state, candidate)
        return candidate, driver

    matching: list[ModelRecord] = []
    for row in rows:
        if row.task_type != task_type:
            continue
        caps = get_model_capabilities(
            repo_id=row.hf_repo_id,
            driver_id=row.driver_id,
            metadata_json=row.metadata_json,
            driver_registry=registry,
        )
        if req_caps.issubset(caps):
            matching.append(row)

    if matching:
        chosen = next((r for r in matching if state.pool.get_loaded_worker(r.id) is not None), matching[0])
        driver = await resolve_effective_driver(state, chosen)
        return chosen, driver

    readiness = resolve_feature_readiness(state.hardware, rows, registry)
    bundle = readiness.get(feature_id) or {}
    raise MissingCapabilityError(
        f"No installed model satisfies task '{task_type}'"
        + (f" ({', '.join(required_capabilities)})" if required_capabilities else ""),
        feature_id=feature_id or f"{task_type}_missing",
        missing_requirements=list(bundle.get("missing_requirements") or []),
        total_missing_bytes=int(bundle.get("total_missing_bytes") or 0),
    )


async def _acquire_worker(
    state: Any,
    record: ModelRecord,
    driver: DriverSpec,
    *,
    task_type: Literal["music", "stem", "svc"],
    exclusive: bool = False,
    job_id: str | None = None,
) -> Any:
    if job_id and not state.provisioner.is_env_ready(driver):
        state.queue.update_progress(job_id, 0.08, {"stage": "provisioning_env"})
    python_exe = await state.provisioner.ensure_env(driver, state.hardware)
    if job_id and state.pool.get_loaded_worker(record.id) is None:
        state.queue.update_progress(job_id, 0.2, {"stage": "loading_model"})
    estimated_ram_bytes = get_model_estimated_ram_bytes(record.hf_repo_id, record.size_bytes)
    return await state.pool.acquire(
        model_id=record.id,
        hf_repo_id=record.hf_repo_id,
        task_type=task_type,
        driver_id=record.driver_id,
        model_dir=record.local_path,
        device=state.hardware.preferred_device,
        python_exe=python_exe,
        adapter_path=driver.adapter_path,
        config={
            "task_type": task_type,
            "hf_repo_id": record.hf_repo_id,
            "trust_remote_code": record.trust_remote_code_approved,
        },
        extra_pythonpath=state.settings.sdk_dir / "src",
        exclusive=exclusive,
        estimated_ram_bytes=estimated_ram_bytes,
    )


def _derive_track_title(title: str | None, prompt: str, style_tags: str, mode: str) -> str:
    if title and title.strip():
        return title.strip()[:180]
    src = prompt.strip() or style_tags.strip()
    if src:
        first_line = src.splitlines()[0].strip()
        return (first_line[:60] + ("..." if len(first_line) > 60 else "")) or f"Track ({mode})"
    return f"Music Track ({mode})"


def serialize_music_track(row: MusicTrackRecord, outputs_dir: Path) -> dict[str, Any]:
    """Convert ORM MusicTrackRecord into API-friendly JSON dict with URLs."""
    stems_raw: dict[str, str] = {}
    try:
        parsed = json.loads(row.stems_json or "{}")
        if isinstance(parsed, dict):
            stems_raw = {str(k): str(v) for k, v in parsed.items() if isinstance(v, str)}
    except (ValueError, TypeError):
        stems_raw = {}

    stems_api: dict[str, dict[str, Any]] = {}
    for stem_name, raw_path in stems_raw.items():
        path_obj = Path(raw_path)
        exists = path_obj.is_file()
        stems_api[stem_name] = {
            "name": stem_name,
            "filename": path_obj.name,
            "available": exists,
            "audio_url": f"/api/v1/music/tracks/{row.id}/stems/{stem_name}" if exists else None,
        }

    audio_file = Path(row.audio_path)
    return {
        "id": row.id,
        "title": row.title,
        "mode": row.mode,
        "parent_track_id": row.parent_track_id,
        "model_id": row.model_id,
        "voice_id": row.voice_id,
        "prompt": row.prompt,
        "lyrics": row.lyrics,
        "style_tags": row.style_tags,
        "instrumental": row.instrumental,
        "language": row.language,
        "bpm": row.bpm,
        "musical_key": row.musical_key,
        "duration_sec": row.duration_sec,
        "sample_rate": row.sample_rate,
        "seed": row.seed,
        "filename": audio_file.name,
        "audio_url": f"/api/v1/outputs/{audio_file.name}",
        "audio_path": row.audio_path,
        "stems": stems_api,
        "created_at": row.created_at.isoformat(),
    }


async def _persist_music_track(
    state: Any,
    *,
    track_id: str | None = None,
    title: str,
    mode: str,
    parent_track_id: str | None = None,
    model_id: str | None = None,
    voice_id: str | None = None,
    prompt: str = "",
    lyrics: str = "",
    style_tags: str = "",
    instrumental: bool = False,
    language: str | None = None,
    bpm: int | None = None,
    musical_key: str | None = None,
    duration_sec: float = 0.0,
    sample_rate: int = 44100,
    seed: int | None = None,
    audio_path: str,
    stems_map: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    async with state.db.session_factory() as session:
        rec = MusicTrackRecord(
            id=track_id or str(uuid4()),
            title=title,
            mode=mode,
            parent_track_id=parent_track_id,
            model_id=model_id,
            voice_id=voice_id,
            prompt=prompt,
            lyrics=lyrics,
            style_tags=style_tags,
            instrumental=instrumental,
            language=language,
            bpm=bpm,
            musical_key=musical_key,
            duration_sec=duration_sec,
            sample_rate=sample_rate,
            seed=seed,
            audio_path=audio_path,
            stems_json=json.dumps(stems_map or {}, ensure_ascii=False),
            params_json=json.dumps(params or {}, ensure_ascii=False),
        )
        session.add(rec)
        await session.commit()
        await session.refresh(rec)
        return serialize_music_track(rec, state.settings.outputs_dir)


_GIB = 1024**3
_LONG_SECTION_TAGS = ("intro", "outro", "instrumental", "solo", "interlude")
_SHORT_SECTION_TAGS = ("verse", "chorus", "bridge", "pre-chorus", "hook")

VOCAL_STYLE_TAGS: dict[str, str] = {
    "male": "male lead vocal",
    "female": "female lead vocal",
    "duet": "male and female duet vocals",
    "choir": "choir, layered group vocals",
}


def apply_vocal_style_tags(
    text: str,
    vocal_style: str | None,
    *,
    instrumental: bool = False,
) -> str:
    """Append the normalized vocal style tag to prompt/style_tags when applicable."""
    if instrumental or not vocal_style:
        return text
    tag = VOCAL_STYLE_TAGS.get(vocal_style.strip().lower())
    if not tag:
        return text
    trimmed = text.strip()
    if tag.lower() in trimmed.lower():
        return text
    return f"{trimmed}, {tag}" if trimmed else tag


def compute_max_music_duration_sec(hardware: Any, driver_id: str = "") -> int:
    """Compute hardware- and model-aware maximum music duration (seconds)."""
    total_ram_gib = float(getattr(hardware, "total_ram_bytes", 0) or 0) / _GIB
    vram_gib = float(getattr(hardware, "vram_bytes", 0) or 0) / _GIB
    os_name = str(getattr(hardware, "os", "") or "").lower()
    has_discrete_vram = vram_gib > 0.0 and os_name != "darwin"

    if (0.0 < total_ram_gib <= 16.5) or (
        has_discrete_vram and vram_gib <= 8.5 and total_ram_gib <= 24.5
    ):
        hw_cap = 180
    elif (0.0 < total_ram_gib <= 28.0) or (has_discrete_vram and vram_gib <= 16.5):
        hw_cap = 240
    else:
        hw_cap = 360

    normalized_driver = (driver_id or "").strip().lower()
    if normalized_driver == "transformers":
        return min(hw_cap, 30)
    if normalized_driver == "heartmula":
        return min(hw_cap, 240)
    return hw_cap


def estimate_lyrics_duration_sec(
    lyrics: str,
    *,
    bpm: int | None = None,
    instrumental: bool = False,
    max_sec: int = 240,
    min_sec: int = 30,
) -> float:
    """Estimate natural song duration (seconds) from lyrics, section tags, and BPM."""
    floor_sec = min(min_sec, max_sec)
    default_sec = float(max(floor_sec, min(60, max_sec)))
    if instrumental or not lyrics or not lyrics.strip():
        return default_sec

    tag_sec = 0.0
    has_intro_or_outro = False
    for raw_tag in re.findall(r"\[([^\]]+)\]", lyrics.lower()):
        if any(tok in raw_tag for tok in _LONG_SECTION_TAGS):
            tag_sec += 10.0
            if "intro" in raw_tag or "outro" in raw_tag:
                has_intro_or_outro = True
        elif any(tok in raw_tag for tok in _SHORT_SECTION_TAGS):
            tag_sec += 3.0

    lyric_lines: list[str] = []
    total_units = 0
    for raw_line in lyrics.splitlines():
        cleaned = re.sub(r"\[[^\]]*\]", " ", raw_line).strip()
        if not cleaned:
            continue
        lyric_lines.append(cleaned)
        cjk_chars = re.findall(r"[\u4e00-\u9fff\u3040-\u30ff]", cleaned)
        non_cjk = re.sub(r"[\u4e00-\u9fff\u3040-\u30ff]", " ", cleaned)
        words = [w for w in non_cjk.split() if w]
        total_units += len(cjk_chars) + len(words)

    if not lyric_lines:
        return default_sec

    effective_bpm = max(50, min(200, int(bpm))) if bpm else 100
    words_per_sec = max(0.9, min(2.6, 1.35 * (effective_bpm / 100.0)))
    vocal_sec = max(
        total_units / words_per_sec,
        len(lyric_lines) * (4.0 * (100.0 / effective_bpm)),
    )
    cushion_sec = 0.0 if has_intro_or_outro else 10.0
    raw_sec = tag_sec + vocal_sec + cushion_sec
    rounded = math.ceil(raw_sec / 5.0) * 5.0
    return float(max(floor_sec, min(max_sec, rounded)))


async def run_music_generate_pipeline(
    state: Any,
    *,
    model_id: str | None = None,
    title: str | None = None,
    prompt: str = "",
    lyrics: str = "",
    style_tags: str = "",
    instrumental: bool = False,
    language: str | None = None,
    bpm: int | None = None,
    musical_key: str | None = None,
    duration_sec: float | None = None,
    seed: int | None = None,
    use_lm_planner: bool = False,
    vocal_style: str | None = None,
) -> dict[str, Any]:
    """Generate an original music track (Simple, Custom, or Instrumental) via an isolated worker."""
    req_caps: tuple[str, ...] = ("instrumental",) if instrumental else ()
    record, driver = await resolve_capable_model(
        state,
        task_type="music",
        model_id=model_id,
        required_capabilities=req_caps,
        feature_id="music_core",
    )

    is_auto_duration = duration_sec is None or duration_sec <= 0
    max_cap = compute_max_music_duration_sec(state.hardware, record.driver_id)
    if is_auto_duration:
        effective_duration = estimate_lyrics_duration_sec(
            lyrics,
            bpm=bpm,
            instrumental=instrumental,
            max_sec=max_cap,
        )
    else:
        effective_duration = float(duration_sec)

    if style_tags.strip():
        effective_style_tags = apply_vocal_style_tags(
            style_tags, vocal_style, instrumental=instrumental
        )
        effective_prompt = prompt
    elif prompt.strip():
        tagged_prompt = apply_vocal_style_tags(
            prompt, vocal_style, instrumental=instrumental
        )
        effective_prompt = tagged_prompt
        effective_style_tags = tagged_prompt
    else:
        effective_prompt = prompt
        effective_style_tags = apply_vocal_style_tags(
            style_tags, vocal_style, instrumental=instrumental
        )

    track_id = str(uuid4())
    out_wav = state.settings.outputs_dir / f"music_{track_id[:12]}.wav"
    job_ref: dict[str, str] = {}

    async def _run() -> dict[str, Any]:
        jid = job_ref.get("id")
        worker = await _acquire_worker(
            state, record, driver, task_type="music", exclusive=True, job_id=jid
        )
        if jid:
            state.queue.update_progress(jid, 0.35, {"stage": "generating_audio"})

        res = await worker.call(
            "generate_music",
            {
                "mode": "create",
                "prompt": effective_prompt,
                "lyrics": lyrics,
                "style_tags": effective_style_tags,
                "instrumental": instrumental,
                "language": language,
                "bpm": bpm,
                "musical_key": musical_key,
                "duration_sec": effective_duration,
                "seed": seed,
                "output_path": str(out_wav),
                "extra_params": {
                    "use_lm_planner": use_lm_planner,
                    "auto_duration": is_auto_duration,
                    "max_duration_sec": max_cap,
                },
            },
            timeout=1200.0,
        )
        if jid:
            state.queue.update_progress(jid, 0.9, {"stage": "saving"})

        resolved_lyrics = str(res.get("lyrics") or lyrics)
        resolved_tags = str(res.get("style_tags") or effective_style_tags)
        resolved_title = _derive_track_title(title or res.get("title"), prompt, resolved_tags, "create")
        resolved_dur = float(res.get("duration_sec") or 0.0)
        if resolved_dur <= 0.0 and out_wav.is_file():
            with contextlib.suppress(Exception):
                resolved_dur = get_wav_duration_sec(out_wav)

        track = await _persist_music_track(
            state,
            track_id=track_id,
            title=resolved_title,
            mode="create",
            model_id=record.id,
            prompt=prompt,
            lyrics=resolved_lyrics,
            style_tags=resolved_tags,
            instrumental=instrumental,
            language=language,
            bpm=res.get("bpm") or bpm,
            musical_key=res.get("musical_key") or musical_key,
            duration_sec=resolved_dur,
            sample_rate=int(res.get("sample_rate") or 44100),
            seed=res.get("seed") if res.get("seed") is not None else seed,
            audio_path=str(res.get("audio_path") or out_wav),
        )
        return {"job_id": jid, "track": track}

    job_state, future = state.queue.submit("music_generate", 1, _run)
    job_ref["id"] = job_state.id
    return await future


async def run_music_cover_pipeline(
    state: Any,
    *,
    source_track_id: str | None = None,
    source_audio_path: Path | None = None,
    source_label: str | None = None,
    model_id: str | None = None,
    title: str | None = None,
    style_tags: str = "",
    lyrics: str = "",
    cover_strength: float = 0.65,
    instrumental: bool = False,
    language: str | None = None,
    seed: int | None = None,
    vocal_style: str | None = None,
) -> dict[str, Any]:
    """Create a genre-transferred cover/remix preserving melody from source track or uploaded audio."""
    record, driver = await resolve_capable_model(
        state,
        task_type="music",
        model_id=model_id,
        required_capabilities=("music_cover",),
        feature_id="music_cover",
    )

    parent_row: MusicTrackRecord | None = None
    if source_track_id:
        async with state.db.session_factory() as session:
            parent_row = await session.get(MusicTrackRecord, source_track_id)
        if parent_row is None:
            raise ResourceNotFoundError(f"Music track '{source_track_id}' not found")
        src_path = Path(parent_row.audio_path)
    elif source_audio_path is not None:
        src_path = source_audio_path
    else:
        raise ValueError("Either source_track_id or an uploaded audio file is required")

    if not src_path.is_file():
        raise FileNotFoundError(f"Source audio file not found: {src_path}")

    track_id = str(uuid4())
    out_wav = state.settings.outputs_dir / f"music_{track_id[:12]}.wav"
    tmp_wav = state.settings.outputs_dir / f".music_src_{uuid4().hex[:10]}.wav"
    job_ref: dict[str, str] = {}

    async def _run() -> dict[str, Any]:
        jid = job_ref.get("id")
        try:
            if jid:
                state.queue.update_progress(jid, 0.08, {"stage": "preparing_audio"})
            prepared_src = await asyncio.to_thread(ensure_wav_input, src_path, tmp_wav)
            dur = get_wav_duration_sec(prepared_src)

            worker = await _acquire_worker(
                state, record, driver, task_type="music", exclusive=True, job_id=jid
            )
            if jid:
                state.queue.update_progress(jid, 0.4, {"stage": "generating_audio"})

            effective_lyrics = (
                lyrics
                if lyrics.strip()
                else (parent_row.lyrics if parent_row is not None and not instrumental else "")
            )
            effective_style_tags = apply_vocal_style_tags(
                style_tags, vocal_style, instrumental=instrumental
            )
            res = await worker.call(
                "generate_music",
                {
                    "mode": "cover",
                    "prompt": effective_style_tags,
                    "style_tags": effective_style_tags,
                    "lyrics": effective_lyrics,
                    "instrumental": instrumental,
                    "language": language,
                    "duration_sec": max(10.0, dur),
                    "seed": seed,
                    "source_audio_path": str(prepared_src),
                    "cover_strength": cover_strength,
                    "output_path": str(out_wav),
                },
                timeout=900.0,
            )

            if jid:
                state.queue.update_progress(jid, 0.9, {"stage": "saving"})
            fallback_title = (
                f"{parent_row.title} (Cover)"
                if parent_row
                else (source_label or "Music Cover")
            )
            resolved_tags = str(res.get("style_tags") or effective_style_tags)
            resolved_title = _derive_track_title(title or fallback_title, style_tags, resolved_tags, "cover")
            track = await _persist_music_track(
                state,
                track_id=track_id,
                title=resolved_title,
                mode="cover",
                parent_track_id=parent_row.id if parent_row else None,
                model_id=record.id,
                prompt=style_tags,
                lyrics=str(res.get("lyrics") or effective_lyrics),
                style_tags=resolved_tags,
                instrumental=instrumental,
                language=language,
                bpm=res.get("bpm"),
                musical_key=res.get("musical_key"),
                duration_sec=float(res.get("duration_sec") or dur),
                sample_rate=int(res.get("sample_rate") or 44100),
                seed=res.get("seed") if res.get("seed") is not None else seed,
                audio_path=str(res.get("audio_path") or out_wav),
                params={"cover_strength": cover_strength},
            )
            return {"job_id": jid, "track": track}
        finally:
            tmp_wav.unlink(missing_ok=True)

    job_state, future = state.queue.submit("music_cover", 1, _run)
    job_ref["id"] = job_state.id
    return await future


async def run_music_repaint_pipeline(
    state: Any,
    *,
    track_id: str,
    repaint_start_sec: float,
    repaint_end_sec: float,
    model_id: str | None = None,
    style_tags: str = "",
    lyrics: str = "",
    title: str | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Regenerate a bounded [start, end] section of an existing track seamlessly."""
    record, driver = await resolve_capable_model(
        state,
        task_type="music",
        model_id=model_id,
        required_capabilities=("music_repaint",),
        feature_id="music_repaint",
    )

    async with state.db.session_factory() as session:
        parent_row = await session.get(MusicTrackRecord, track_id)
    if parent_row is None:
        raise ResourceNotFoundError(f"Music track '{track_id}' not found")

    src_path = Path(parent_row.audio_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"Track audio not found: {src_path}")
    total_dur = parent_row.duration_sec or get_wav_duration_sec(src_path)
    if repaint_start_sec < 0 or repaint_end_sec <= repaint_start_sec or repaint_end_sec > total_dur + 0.25:
        raise ValueError(
            f"Invalid repaint window [{repaint_start_sec}, {repaint_end_sec}] for {total_dur:.2f}s track"
        )

    new_track_id = str(uuid4())
    out_wav = state.settings.outputs_dir / f"music_{new_track_id[:12]}.wav"
    job_ref: dict[str, str] = {}

    async def _run() -> dict[str, Any]:
        jid = job_ref.get("id")
        worker = await _acquire_worker(
            state, record, driver, task_type="music", exclusive=True, job_id=jid
        )
        if jid:
            state.queue.update_progress(jid, 0.4, {"stage": "repainting"})

        effective_tags = style_tags.strip() or parent_row.style_tags
        effective_lyrics = lyrics if lyrics.strip() else parent_row.lyrics
        res = await worker.call(
            "generate_music",
            {
                "mode": "repaint",
                "prompt": effective_tags,
                "style_tags": effective_tags,
                "lyrics": effective_lyrics,
                "instrumental": parent_row.instrumental,
                "language": parent_row.language,
                "bpm": parent_row.bpm,
                "musical_key": parent_row.musical_key,
                "duration_sec": max(5.0, total_dur),
                "seed": seed,
                "source_audio_path": str(src_path),
                "repaint_start_sec": repaint_start_sec,
                "repaint_end_sec": min(repaint_end_sec, total_dur),
                "output_path": str(out_wav),
            },
            timeout=900.0,
        )

        if jid:
            state.queue.update_progress(jid, 0.9, {"stage": "saving"})
        resolved_title = _derive_track_title(
            title or f"{parent_row.title} (Repaint)",
            effective_tags,
            effective_tags,
            "repaint",
        )
        track = await _persist_music_track(
            state,
            track_id=new_track_id,
            title=resolved_title,
            mode="repaint",
            parent_track_id=parent_row.id,
            model_id=record.id,
            prompt=effective_tags,
            lyrics=str(res.get("lyrics") or effective_lyrics),
            style_tags=str(res.get("style_tags") or effective_tags),
            instrumental=parent_row.instrumental,
            language=parent_row.language,
            bpm=res.get("bpm") or parent_row.bpm,
            musical_key=res.get("musical_key") or parent_row.musical_key,
            duration_sec=float(res.get("duration_sec") or total_dur),
            sample_rate=int(res.get("sample_rate") or 44100),
            seed=res.get("seed") if res.get("seed") is not None else seed,
            audio_path=str(res.get("audio_path") or out_wav),
            params={"repaint_start_sec": repaint_start_sec, "repaint_end_sec": repaint_end_sec},
        )
        return {"job_id": jid, "track": track}

    job_state, future = state.queue.submit("music_repaint", 1, _run)
    job_ref["id"] = job_state.id
    return await future


async def run_music_stems_pipeline(
    state: Any,
    *,
    track_id: str | None = None,
    source_audio_path: Path | None = None,
    source_label: str | None = None,
    stems: Literal[2, 4] = 2,
    model_id: str | None = None,
) -> dict[str, Any]:
    """Separate a music track or uploaded audio file into 2 or 4 stems."""
    req_caps: tuple[str, ...] = ("stem_4",) if stems == 4 else ("stem_2",)
    record, driver = await resolve_capable_model(
        state,
        task_type="stem",
        model_id=model_id,
        required_capabilities=req_caps,
        feature_id="music_stems",
    )

    existing_track: MusicTrackRecord | None = None
    if track_id:
        async with state.db.session_factory() as session:
            existing_track = await session.get(MusicTrackRecord, track_id)
        if existing_track is None:
            raise ResourceNotFoundError(f"Music track '{track_id}' not found")
        src_path = Path(existing_track.audio_path)
    elif source_audio_path is not None:
        src_path = source_audio_path
    else:
        raise ValueError("Either track_id or an uploaded audio file is required")

    if not src_path.is_file():
        raise FileNotFoundError(f"Source audio not found: {src_path}")

    target_track_id = existing_track.id if existing_track else str(uuid4())
    stems_dir = state.settings.outputs_dir / f"stems_{target_track_id[:12]}"
    tmp_wav = state.settings.outputs_dir / f".stem_src_{uuid4().hex[:10]}.wav"
    job_ref: dict[str, str] = {}

    async def _run() -> dict[str, Any]:
        jid = job_ref.get("id")
        try:
            if jid:
                state.queue.update_progress(jid, 0.1, {"stage": "preparing_audio"})
            prepared = await asyncio.to_thread(ensure_wav_input, src_path, tmp_wav)

            worker = await _acquire_worker(state, record, driver, task_type="stem", job_id=jid)
            if jid:
                state.queue.update_progress(jid, 0.35, {"stage": "separating_stems"})
            res = await worker.call(
                "separate_stems",
                {
                    "audio_path": str(prepared),
                    "output_dir": str(stems_dir),
                    "stems": stems,
                },
                timeout=600.0,
            )
            stem_files = {
                str(k): str(v) for k, v in (res.get("stems") or {}).items() if isinstance(v, str)
            }

            if existing_track is not None:
                async with state.db.session_factory() as session:
                    db_track = await session.get(MusicTrackRecord, existing_track.id)
                    if db_track is None:
                        raise ResourceNotFoundError(f"Music track '{existing_track.id}' not found")
                    merged_stems: dict[str, str] = {}
                    with contextlib.suppress(ValueError, TypeError):
                        loaded = json.loads(db_track.stems_json or "{}")
                        if isinstance(loaded, dict):
                            merged_stems.update({str(k): str(v) for k, v in loaded.items()})
                    merged_stems.update(stem_files)
                    db_track.stems_json = json.dumps(merged_stems, ensure_ascii=False)
                    await session.commit()
                    await session.refresh(db_track)
                    track_payload = serialize_music_track(db_track, state.settings.outputs_dir)
            else:
                persisted_wav = state.settings.outputs_dir / f"music_{target_track_id[:12]}.wav"
                await asyncio.to_thread(ensure_wav_input, src_path, persisted_wav)
                track_payload = await _persist_music_track(
                    state,
                    track_id=target_track_id,
                    title=source_label or "Uploaded Track",
                    mode="stems",
                    model_id=record.id,
                    duration_sec=float(res.get("duration_sec") or get_wav_duration_sec(persisted_wav)),
                    sample_rate=int(res.get("sample_rate") or 44100),
                    audio_path=str(persisted_wav),
                    stems_map=stem_files,
                )

            return {"job_id": jid, "track": track_payload}
        finally:
            tmp_wav.unlink(missing_ok=True)

    job_state, future = state.queue.submit("music_stems", 1, _run)
    job_ref["id"] = job_state.id
    return await future


async def run_music_voice_swap_pipeline(
    state: Any,
    *,
    voice_id: str,
    source_track_id: str | None = None,
    source_audio_path: Path | None = None,
    source_label: str | None = None,
    pitch_shift: int = 0,
    diffusion_steps: int = 35,
    vocal_gain_db: float = 0.0,
    instrumental_gain_db: float = 0.0,
    svc_model_id: str | None = None,
    stem_model_id: str | None = None,
    title: str | None = None,
) -> dict[str, Any]:
    """Sequential Singing Voice Swap: Stem split (Audio Separator) -> SVC conversion (Amphion Vevo) -> FFmpeg mix."""
    # Preflight check BOTH required roles upfront so HTTP 424 triggers cleanly if either is missing.
    stem_record, stem_driver = await resolve_capable_model(
        state,
        task_type="stem",
        model_id=stem_model_id,
        required_capabilities=("stem_2",),
        feature_id="music_voice_swap",
    )
    svc_record, svc_driver = await resolve_capable_model(
        state,
        task_type="svc",
        model_id=svc_model_id,
        required_capabilities=("voice_cloning",),
        feature_id="music_voice_swap",
    )

    voice_profile, voice_sample = await resolve_voice_reference(state, voice_id)
    if voice_profile is None or voice_sample is None or not Path(voice_sample.audio_path).is_file():
        raise ResourceNotFoundError(
            f"Voice profile '{voice_id}' with a valid reference audio sample is required for Voice Swap"
        )

    parent_row: MusicTrackRecord | None = None
    if source_track_id:
        async with state.db.session_factory() as session:
            parent_row = await session.get(MusicTrackRecord, source_track_id)
        if parent_row is None:
            raise ResourceNotFoundError(f"Music track '{source_track_id}' not found")
        src_path = Path(parent_row.audio_path)
    elif source_audio_path is not None:
        src_path = source_audio_path
    else:
        raise ValueError("Either source_track_id or an uploaded audio file is required")

    if not src_path.is_file():
        raise FileNotFoundError(f"Source audio not found: {src_path}")

    new_track_id = str(uuid4())
    out_wav = state.settings.outputs_dir / f"music_{new_track_id[:12]}.wav"
    tmp_src_wav = state.settings.outputs_dir / f".swap_src_{uuid4().hex[:10]}.wav"
    tmp_converted_vocal = state.settings.outputs_dir / f".swap_voc_{uuid4().hex[:10]}.wav"
    job_ref: dict[str, str] = {}

    async def _run() -> dict[str, Any]:
        jid = job_ref.get("id")
        try:
            vocal_path: Path | None = None
            instrumental_path: Path | None = None
            if parent_row is not None:
                with contextlib.suppress(ValueError, TypeError):
                    existing_stems = json.loads(parent_row.stems_json or "{}")
                    if isinstance(existing_stems, dict):
                        v_cand = existing_stems.get("vocals")
                        i_cand = existing_stems.get("instrumental")
                        if v_cand and i_cand and Path(v_cand).is_file() and Path(i_cand).is_file():
                            vocal_path = Path(v_cand)
                            instrumental_path = Path(i_cand)

            if vocal_path is None or instrumental_path is None:
                if jid:
                    state.queue.update_progress(jid, 0.1, {"stage": "preparing_audio"})
                prepared = await asyncio.to_thread(ensure_wav_input, src_path, tmp_src_wav)
                stems_dir = state.settings.outputs_dir / (
                    f"stems_{parent_row.id[:12]}" if parent_row else f"stems_{new_track_id[:12]}"
                )
                stem_worker = await _acquire_worker(
                    state, stem_record, stem_driver, task_type="stem", job_id=jid
                )
                if jid:
                    state.queue.update_progress(jid, 0.25, {"stage": "separating_stems"})
                try:
                    stem_res = await stem_worker.call(
                        "separate_stems",
                        {
                            "audio_path": str(prepared),
                            "output_dir": str(stems_dir),
                            "stems": 2,
                        },
                        timeout=600.0,
                    )
                finally:
                    # Free stem separator memory before loading SVC model.
                    await state.pool.unload_model(stem_record.id)

                stems_map = stem_res.get("stems") or {}
                vocal_path = Path(str(stems_map.get("vocals") or ""))
                instrumental_path = Path(str(stems_map.get("instrumental") or ""))
                if parent_row is not None and vocal_path.is_file() and instrumental_path.is_file():
                    async with state.db.session_factory() as session:
                        db_parent = await session.get(MusicTrackRecord, parent_row.id)
                        if db_parent is not None:
                            db_parent.stems_json = json.dumps(
                                {"vocals": str(vocal_path), "instrumental": str(instrumental_path)},
                                ensure_ascii=False,
                            )
                            await session.commit()

            if not vocal_path.is_file() or not instrumental_path.is_file():
                raise RuntimeError("Failed to obtain separated vocal and instrumental stems")

            svc_worker = await _acquire_worker(
                state, svc_record, svc_driver, task_type="svc", job_id=jid
            )
            if jid:
                state.queue.update_progress(jid, 0.55, {"stage": "converting_vocal"})
            try:
                await svc_worker.call(
                    "convert_voice",
                    {
                        "source_audio_path": str(vocal_path),
                        "target_voice_path": voice_sample.audio_path,
                        "output_path": str(tmp_converted_vocal),
                        "f0_condition": True,
                        "auto_f0_adjust": False,
                        "pitch_shift": int(pitch_shift),
                        "diffusion_steps": int(diffusion_steps),
                        "cfg_rate": 0.7,
                    },
                    timeout=900.0,
                )
            finally:
                await state.pool.unload_model(svc_record.id)

            if jid:
                state.queue.update_progress(jid, 0.85, {"stage": "mixing"})
            duration_sec = await asyncio.to_thread(
                mix_vocal_and_instrumental,
                tmp_converted_vocal,
                instrumental_path,
                out_wav,
                vocal_gain_db=vocal_gain_db,
                instrumental_gain_db=instrumental_gain_db,
                normalize_lufs=-14.0,
            )

            default_title = (
                f"{parent_row.title} ({voice_profile.name})"
                if parent_row
                else f"{source_label or 'Song'} ({voice_profile.name})"
            )
            track = await _persist_music_track(
                state,
                track_id=new_track_id,
                title=title.strip() if title and title.strip() else default_title,
                mode="voice_swap",
                parent_track_id=parent_row.id if parent_row else None,
                model_id=svc_record.id,
                voice_id=voice_profile.id,
                prompt=parent_row.prompt if parent_row else "",
                lyrics=parent_row.lyrics if parent_row else "",
                style_tags=parent_row.style_tags if parent_row else "",
                instrumental=False,
                language=parent_row.language if parent_row else None,
                bpm=parent_row.bpm if parent_row else None,
                musical_key=parent_row.musical_key if parent_row else None,
                duration_sec=duration_sec,
                sample_rate=44100,
                audio_path=str(out_wav),
                stems_map={"vocals": str(vocal_path), "instrumental": str(instrumental_path)},
                params={
                    "pitch_shift": pitch_shift,
                    "vocal_gain_db": vocal_gain_db,
                    "instrumental_gain_db": instrumental_gain_db,
                },
            )
            return {"job_id": jid, "track": track}
        finally:
            tmp_src_wav.unlink(missing_ok=True)
            tmp_converted_vocal.unlink(missing_ok=True)

    job_state, future = state.queue.submit("music_voice_swap", 1, _run)
    job_ref["id"] = job_state.id
    return await future
