"""Hugging Face Model Hub inspection, installation, and model pool management routes."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import quote
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import select

from ..core.inference import ResourceNotFoundError, resolve_effective_driver, run_tts_pipeline
from ..core.model_voices import (
    CUSTOMIZABLE_VOICE_META_FIELDS,
    VOICE_PRESET_OVERRIDES_SETTING_KEY,
    apply_voice_override,
    discover_model_voices,
    find_bundled_voice_sample,
    preset_override_key,
    voice_preview_cache_dir,
    voice_preview_cache_key,
)
from ..db.models import ModelRecord, SettingRecord
from ..hf.catalog import (
    FEATURE_BUNDLES,
    CatalogTaskFilter,
    ModelTaskType,
    compute_model_dependents,
    get_compatible_catalog,
    get_model_capabilities,
    get_model_estimated_ram_bytes,
    get_model_requires_tasks,
    repo_id_variants,
    resolve_feature_readiness,
    resolve_install_plan,
    summarize_hardware,
)
from ..hf.downloader import (
    SecurityApprovalRequiredError,
    install_bundle_job,
    install_hf_model_job,
    mark_repo_dismissed,
    sync_local_hf_cache_report,
)
from ..hf.inspector import inspect_repo_sync, search_hf_models_sync
from ..media.audio_ops import get_wav_duration_sec
from ..workers.manager import load_driver_registry

router = APIRouter(prefix="/api/v1")


async def _installed_repo_map(request: Request) -> dict[str, dict[str, Any]]:
    state = request.app.state
    pool_slots = state.pool.status()["slots"]
    loaded_ids = {slot["model_id"] for slot in pool_slots.values()}
    async with state.db.session_factory() as session:
        rows = (await session.execute(select(ModelRecord))).scalars().all()
    mapping: dict[str, dict[str, Any]] = {}
    for row in rows:
        info = {"id": row.id, "loaded": row.id in loaded_ids}
        for variant in repo_id_variants(row.hf_repo_id):
            mapping[variant] = info
    return mapping


def _annotate_installed(
    items: list[dict[str, Any]],
    installed_map: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    annotated: list[dict[str, Any]] = []
    for item in items:
        repo_id = str(item["repo_id"])
        candidates = [repo_id.lower(), *(str(a).lower() for a in (item.get("aliases") or []))]
        candidates.extend(sorted(repo_id_variants(repo_id)))
        match = next((installed_map[c] for c in candidates if c in installed_map), None)
        annotated.append(
            {
                **item,
                "installed": match is not None,
                "installed_model_id": match["id"] if match else None,
                "loaded": bool(match["loaded"]) if match else False,
            }
        )
    return annotated


class InspectRequest(BaseModel):
    repo_id: str
    hf_token: str | None = None


class InstallRequest(BaseModel):
    repo_id: str
    driver_override: str | None = None
    trust_remote_code_approved: bool = False
    hf_token: str | None = None
    include_dependencies: bool = True


class InstallBundleRequest(BaseModel):
    bundle_id: str | None = None
    repo_ids: list[str] = Field(default_factory=list)
    overrides: dict[str, str] = Field(default_factory=dict)
    include_dependencies: bool = True
    trust_remote_code_approved: bool = False
    hf_token: str | None = None


@router.get("/hf/catalog")
async def hf_catalog(
    request: Request,
    task: Annotated[CatalogTaskFilter | None, Query()] = None,
    smooth_only: bool = Query(default=False),
) -> dict[str, object]:
    """Return popular curated models compatible with host hardware."""
    state = request.app.state
    items = get_compatible_catalog(state.hardware, task=task, smooth_only=smooth_only)
    installed_map = await _installed_repo_map(request)
    return {
        "hardware": summarize_hardware(state.hardware),
        "items": _annotate_installed(items, installed_map),
    }


@router.get("/hf/bundles")
async def hf_bundles(request: Request) -> dict[str, object]:
    """Return capability readiness & missing dependencies for multi-model features."""
    state = request.app.state
    registry = load_driver_registry(state.settings)
    async with state.db.session_factory() as session:
        installed = (await session.execute(select(ModelRecord))).scalars().all()
    readiness = resolve_feature_readiness(state.hardware, list(installed), registry)
    return {
        "hardware": summarize_hardware(state.hardware),
        "bundles": readiness,
    }


@router.get("/hf/search")
async def hf_search(
    request: Request,
    q: str = Query(default=""),
    task: Annotated[CatalogTaskFilter | None, Query()] = None,
    limit: int = Query(default=12, ge=1, le=30),
    compatible_only: bool = Query(default=True),
    smooth_only: bool = Query(default=False),
) -> dict[str, object]:
    """Search Hugging Face Hub models filtered for host hardware compatibility."""
    state = request.app.state
    try:
        result = await asyncio.to_thread(
            search_hf_models_sync,
            q,
            task,
            limit,
            state.settings.hf_token,
            None,
            state.hardware,
            compatible_only,
            smooth_only,
        )
        installed_map = await _installed_repo_map(request)
        return {
            "items": _annotate_installed(result["items"], installed_map),
            "filtered_out_count": result["filtered_out_count"],
            "hardware": summarize_hardware(state.hardware),
        }
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Hugging Face search failed: {exc}") from exc


@router.post("/hf/inspect")
async def hf_inspect(payload: InspectRequest, request: Request) -> dict[str, object]:
    """Inspect a Hugging Face repo for task type, driver routing, size, and security."""
    state = request.app.state
    try:
        res = await asyncio.to_thread(
            inspect_repo_sync,
            payload.repo_id,
            state.hardware,
            payload.hf_token or state.settings.hf_token,
        )
        return res.model_dump()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"HF inspect failed: {exc}") from exc


@router.post("/hf/install")
async def hf_install(payload: InstallRequest, request: Request) -> dict[str, object]:
    """Enqueue resumable model download (plus required task dependencies if enabled)."""
    state = request.app.state
    try:
        if payload.include_dependencies and not payload.driver_override:
            registry = load_driver_registry(state.settings)
            async with state.db.session_factory() as session:
                installed = list((await session.execute(select(ModelRecord))).scalars().all())
            plan = resolve_install_plan(
                state.hardware,
                installed,
                registry,
                repo_ids=[payload.repo_id],
                include_dependencies=True,
            )
            if len(plan) > 1:
                job_id, _future = await install_bundle_job(
                    plan=plan,
                    bundle_id=f"deps:{payload.repo_id}",
                    bundle_name=payload.repo_id.split("/")[-1],
                    trust_remote_code_approved=payload.trust_remote_code_approved,
                    settings=state.settings,
                    db=state.db,
                    event_bus=state.event_bus,
                    hardware=state.hardware,
                    queue=state.queue,
                    hf_token=payload.hf_token,
                    provisioner=state.provisioner,
                    downloads=getattr(state, "downloads", None),
                )
                return {"job_id": job_id, "status": "queued", "plan": plan}

        job_id, _future = await install_hf_model_job(
            repo_id=payload.repo_id,
            driver_override=payload.driver_override,
            trust_remote_code_approved=payload.trust_remote_code_approved,
            settings=state.settings,
            db=state.db,
            event_bus=state.event_bus,
            hardware=state.hardware,
            queue=state.queue,
            hf_token=payload.hf_token,
            provisioner=state.provisioner,
            downloads=getattr(state, "downloads", None),
        )
        return {"job_id": job_id, "status": "queued"}
    except SecurityApprovalRequiredError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"HF install failed: {exc}") from exc


@router.post("/hf/install-bundle")
async def hf_install_bundle(payload: InstallBundleRequest, request: Request) -> dict[str, object]:
    """Install a capability bundle or custom repo list together with missing dependencies."""
    state = request.app.state
    if not payload.bundle_id and not payload.repo_ids:
        raise HTTPException(status_code=400, detail="bundle_id or repo_ids is required")

    registry = load_driver_registry(state.settings)
    async with state.db.session_factory() as session:
        installed = list((await session.execute(select(ModelRecord))).scalars().all())

    try:
        plan = resolve_install_plan(
            state.hardware,
            installed,
            registry,
            bundle_id=payload.bundle_id,
            repo_ids=payload.repo_ids,
            overrides=payload.overrides,
            include_dependencies=payload.include_dependencies,
        )
        if not plan:
            return {"job_id": None, "status": "already_satisfied", "plan": [], "already_satisfied": True}

        spec = FEATURE_BUNDLES.get(payload.bundle_id or "")
        bundle_name = spec.name_en if spec else (payload.bundle_id or "Custom Bundle")
        job_id, _future = await install_bundle_job(
            plan=plan,
            bundle_id=payload.bundle_id or "custom",
            bundle_name=bundle_name,
            trust_remote_code_approved=payload.trust_remote_code_approved,
            settings=state.settings,
            db=state.db,
            event_bus=state.event_bus,
            hardware=state.hardware,
            queue=state.queue,
            hf_token=payload.hf_token,
            provisioner=state.provisioner,
            downloads=getattr(state, "downloads", None),
        )
        return {"job_id": job_id, "status": "queued", "plan": plan, "already_satisfied": False}
    except SecurityApprovalRequiredError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"HF bundle install failed: {exc}") from exc


class DownloadActionRequest(BaseModel):
    """Target repository ID for pause, resume, or cancel download actions."""

    repo_id: str = Field(min_length=1)


@router.get("/hf/downloads")
async def hf_downloads(request: Request) -> dict[str, object]:
    """List active and paused Hugging Face model downloads."""
    downloads = getattr(request.app.state, "downloads", None)
    items = downloads.list_downloads() if downloads is not None else []
    return {"downloads": items}


@router.post("/hf/downloads/pause")
async def hf_download_pause(
    payload: DownloadActionRequest,
    request: Request,
) -> dict[str, object]:
    """Pause an active download while preserving partial `.incomplete` cache files."""
    state = request.app.state
    downloads = getattr(state, "downloads", None)
    if downloads is None:
        raise HTTPException(status_code=404, detail="No active download found for repo")
    paused = await downloads.pause(payload.repo_id, event_bus=state.event_bus, queue=state.queue)
    if paused is None:
        raise HTTPException(status_code=404, detail=f"No active download for '{payload.repo_id}'")
    return {"status": "paused", "download": paused}


@router.post("/hf/downloads/resume")
async def hf_download_resume(
    payload: DownloadActionRequest,
    request: Request,
) -> dict[str, object]:
    """Resume a paused single-repo or multi-repo bundle download."""
    state = request.app.state
    downloads = getattr(state, "downloads", None)
    if downloads is None:
        raise HTTPException(status_code=404, detail="No paused download found for repo")
    spec = downloads.get_resume_spec(payload.repo_id)
    if spec is None:
        raise HTTPException(status_code=404, detail=f"No paused download for '{payload.repo_id}'")

    try:
        if spec.get("kind") == "bundle":
            job_id, _future = await install_bundle_job(
                plan=list(spec.get("plan") or []),
                bundle_id=str(spec.get("bundle_id") or "custom"),
                bundle_name=str(spec.get("bundle_name") or "Bundle"),
                trust_remote_code_approved=bool(spec.get("trust_remote_code_approved")),
                settings=state.settings,
                db=state.db,
                event_bus=state.event_bus,
                hardware=state.hardware,
                queue=state.queue,
                hf_token=spec.get("hf_token"),
                provisioner=state.provisioner,
                downloads=downloads,
            )
        else:
            job_id, _future = await install_hf_model_job(
                repo_id=str(spec.get("repo_id") or payload.repo_id),
                driver_override=spec.get("driver_override"),
                trust_remote_code_approved=bool(spec.get("trust_remote_code_approved")),
                settings=state.settings,
                db=state.db,
                event_bus=state.event_bus,
                hardware=state.hardware,
                queue=state.queue,
                hf_token=spec.get("hf_token"),
                provisioner=state.provisioner,
                downloads=downloads,
            )
        downloads.mark_resumed(payload.repo_id)
        return {"job_id": job_id, "status": "queued", "repo_id": payload.repo_id}
    except SecurityApprovalRequiredError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"HF resume failed: {exc}") from exc


@router.post("/hf/downloads/cancel")
async def hf_download_cancel(
    payload: DownloadActionRequest,
    request: Request,
) -> dict[str, object]:
    """Cancel an active or paused download and clean up `.incomplete` partial blobs."""
    state = request.app.state
    downloads = getattr(state, "downloads", None)
    if downloads is None:
        raise HTTPException(status_code=404, detail="No active or paused download found for repo")
    result = await downloads.cancel(
        payload.repo_id,
        hf_home=state.settings.hf_home,
        event_bus=state.event_bus,
        queue=state.queue,
    )
    if result is None:
        raise HTTPException(
            status_code=404,
            detail=f"No active or paused download for '{payload.repo_id}'",
        )
    return result


@router.post("/hf/rescan")
async def hf_rescan_cache(request: Request) -> dict[str, object]:
    """Scan local `HF_HOME` cache for completed audio models and reconcile stale entries."""
    state = request.app.state
    report = await sync_local_hf_cache_report(
        settings=state.settings,
        db=state.db,
        hardware=state.hardware,
        respect_dismissed=False,
    )
    for item in [*report["pruned"], *report["repaired"]]:
        await state.pool.unload_model(str(item["id"]))
    return report


@router.get("/drivers")
async def list_drivers(request: Request) -> dict[str, object]:
    """List built-in drivers and user adapter plugins."""
    registry = load_driver_registry(request.app.state.settings)
    return {
        "drivers": [
            {
                "id": spec.manifest.id,
                "name": spec.manifest.name,
                "version": spec.manifest.version,
                "task": spec.manifest.task,
                "is_builtin": spec.is_builtin,
                "capabilities": spec.manifest.capabilities.model_dump(),
            }
            for spec in registry.values()
        ]
    }


@router.get("/models")
async def list_models(request: Request) -> dict[str, object]:
    """List all installed models along with active pool slot, capabilities, and dependent info."""
    state = request.app.state
    registry = load_driver_registry(state.settings)
    pool_slots = state.pool.status()["slots"]
    loaded_ids = {slot["model_id"] for slot in pool_slots.values()}
    async with state.db.session_factory() as session:
        rows = list(
            (await session.execute(select(ModelRecord).order_by(ModelRecord.created_at.desc())))
            .scalars()
            .all()
        )

    return {
        "models": [
            {
                "id": m.id,
                "hf_repo_id": m.hf_repo_id,
                "revision_sha": m.revision_sha,
                "task_type": m.task_type,
                "driver_id": m.driver_id,
                "local_path": m.local_path,
                "size_bytes": m.size_bytes,
                "trust_remote_code_approved": m.trust_remote_code_approved,
                "status": m.status,
                "loaded": m.id in loaded_ids,
                "estimated_ram_bytes": get_model_estimated_ram_bytes(m.hf_repo_id, m.size_bytes),
                "capabilities": sorted(
                    get_model_capabilities(
                        repo_id=m.hf_repo_id,
                        driver_id=m.driver_id,
                        metadata_json=m.metadata_json,
                        driver_registry=registry,
                    )
                ),
                "requires_tasks": get_model_requires_tasks(
                    repo_id=m.hf_repo_id,
                    driver_id=m.driver_id,
                    driver_registry=registry,
                ),
                "dependents": compute_model_dependents(m, rows, registry),
            }
            for m in rows
        ]
    }


_VOICE_PREVIEW_KEY_RE = re.compile(r"^[0-9a-f]{24}$")

_VOICE_PREVIEW_SAMPLE_TEXTS: dict[str, str] = {
    "vi": "Xin chào, đây là giọng đọc mẫu của Voice Studio Pro Max.",
    "en": "Hello, this is a sample of my voice in Voice Studio Pro Max.",
    "zh": "你好，这是来自 Voice Studio Pro Max 的声音示例。",
    "ja": "こんにちは、これは Voice Studio Pro Max の音声サンプルです。",
    "ko": "안녕하세요, 이것은 Voice Studio Pro Max의 음성 샘플입니다.",
    "es": "Hola, esta es una muestra de voz en Voice Studio Pro Max.",
    "fr": "Bonjour, ceci est un extrait de voix dans Voice Studio Pro Max.",
}


class ModelVoicePreviewRequest(BaseModel):
    voice_id: str = "__default__"
    language: str | None = None


@router.get("/models/voice-previews/{cache_key}")
async def serve_model_voice_preview(cache_key: str, request: Request) -> FileResponse:
    """Serve a persistent disk-cached preset voice audition WAV file."""
    if not _VOICE_PREVIEW_KEY_RE.fullmatch(cache_key):
        raise HTTPException(status_code=400, detail="Invalid voice preview cache key")
    cache_root = voice_preview_cache_dir(request.app.state.settings).resolve()
    target = (cache_root / f"{cache_key}.wav").resolve()
    if target.parent != cache_root or not target.is_file():
        raise HTTPException(status_code=404, detail="Voice preview not found")
    return FileResponse(target, media_type="audio/wav")


_ALLOWED_VOICE_GENDERS = frozenset({"", "male", "female"})
_ALLOWED_VOICE_AGES = frozenset({"", "child", "teen", "young", "adult", "mature", "senior"})
_ALLOWED_VOICE_ACCENTS = frozenset({"", "north", "central", "south", "us", "uk"})
_ALLOWED_VOICE_STYLES = frozenset(
    {
        "",
        "story",
        "conversational",
        "news",
        "promo",
        "documentary",
        "podcast",
        "educational",
        "dramatic",
        "playful",
        "calm",
    }
)


class ModelVoiceMetaPatchRequest(BaseModel):
    voice_id: str = Field(min_length=1, max_length=255)
    name: str | None = Field(default=None, max_length=128)
    gender: str | None = None
    age: str | None = None
    accent: str | None = None
    style: str | None = None
    language: str | None = Field(default=None, max_length=32)
    description: str | None = Field(default=None, max_length=500)
    favorite: bool | None = None
    reset_meta: bool = False


async def _load_preset_overrides(session: Any) -> dict[str, dict[str, Any]]:
    row = await session.get(SettingRecord, VOICE_PRESET_OVERRIDES_SETTING_KEY)
    if row is None or not row.value_json:
        return {}
    try:
        parsed = json.loads(row.value_json)
        if isinstance(parsed, dict):
            return {str(k): dict(v) for k, v in parsed.items() if isinstance(v, dict)}
    except ValueError:
        pass
    return {}


async def _save_preset_overrides(
    session: Any,
    overrides: dict[str, dict[str, Any]],
) -> None:
    row = await session.get(SettingRecord, VOICE_PRESET_OVERRIDES_SETTING_KEY)
    payload_json = json.dumps(overrides, ensure_ascii=False)
    if row is None:
        session.add(SettingRecord(key=VOICE_PRESET_OVERRIDES_SETTING_KEY, value_json=payload_json))
    else:
        row.value_json = payload_json
    await session.commit()


def _merge_voice_overrides(
    voices: list[dict[str, Any]],
    hf_repo_id: str,
    overrides: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        apply_voice_override(
            v,
            overrides.get(preset_override_key(hf_repo_id, str(v.get("id") or ""))),
        )
        for v in voices
    ]


@router.get("/models/{model_id}/voices")
async def list_model_voices(model_id: str, request: Request) -> dict[str, object]:
    """Return built-in preset voices associated with an installed model."""
    state = request.app.state
    async with state.db.session_factory() as session:
        record = await session.get(ModelRecord, model_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Model not found")
        overrides = await _load_preset_overrides(session)

    source, voices = await discover_model_voices(record, state.settings, state.pool)
    merged = _merge_voice_overrides(voices, record.hf_repo_id, overrides)
    return {
        "model_id": record.id,
        "hf_repo_id": record.hf_repo_id,
        "driver_id": record.driver_id,
        "source": source,
        "voices": merged,
    }


@router.patch("/models/{model_id}/voices/meta")
async def patch_model_voice_meta(
    model_id: str,
    payload: ModelVoiceMetaPatchRequest,
    request: Request,
) -> dict[str, object]:
    """Customize metadata or toggle favorite status for a model preset voice without mutating HF cache."""
    state = request.app.state
    raw_vid = payload.voice_id.strip()
    if not raw_vid:
        raise HTTPException(status_code=400, detail="voice_id cannot be empty")

    validated: dict[str, str] = {}
    if payload.gender is not None:
        g = payload.gender.strip().lower()
        if g not in _ALLOWED_VOICE_GENDERS:
            raise HTTPException(status_code=400, detail=f"Invalid gender '{payload.gender}'")
        validated["gender"] = g
    if payload.age is not None:
        a = payload.age.strip().lower()
        if a not in _ALLOWED_VOICE_AGES:
            raise HTTPException(status_code=400, detail=f"Invalid age '{payload.age}'")
        validated["age"] = a
    if payload.accent is not None:
        ac = payload.accent.strip().lower()
        if ac not in _ALLOWED_VOICE_ACCENTS:
            raise HTTPException(status_code=400, detail=f"Invalid accent '{payload.accent}'")
        validated["accent"] = ac
    if payload.style is not None:
        st = payload.style.strip().lower()
        if st not in _ALLOWED_VOICE_STYLES:
            raise HTTPException(status_code=400, detail=f"Invalid style '{payload.style}'")
        validated["style"] = st
    if payload.language is not None:
        validated["language"] = payload.language.strip().lower()
    if payload.description is not None:
        validated["description"] = payload.description.strip()
    if payload.name is not None:
        validated["name"] = payload.name.strip()

    async with state.db.session_factory() as session:
        record = await session.get(ModelRecord, model_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Model not found")

        overrides = await _load_preset_overrides(session)
        key = preset_override_key(record.hf_repo_id, raw_vid)
        entry = dict(overrides.get(key) or {})

        if payload.reset_meta:
            for field in CUSTOMIZABLE_VOICE_META_FIELDS:
                entry.pop(field, None)
        else:
            for field, val in validated.items():
                if field == "name" and not val:
                    entry.pop("name", None)
                else:
                    entry[field] = val

        if payload.favorite is not None:
            if payload.favorite:
                entry["favorite"] = True
            else:
                entry.pop("favorite", None)

        if entry:
            overrides[key] = entry
        else:
            overrides.pop(key, None)

        await _save_preset_overrides(session, overrides)

    _, voices = await discover_model_voices(record, state.settings, state.pool)
    merged = _merge_voice_overrides(voices, record.hf_repo_id, overrides)
    target = next((v for v in merged if v.get("id") == raw_vid), None)
    if target is None:
        target = apply_voice_override(
            {
                "id": raw_vid,
                "name": raw_vid,
                "description": "",
                "language": "",
                "gender": "",
                "age": "",
                "accent": "",
                "style": "",
                "is_default": False,
                "preview_audio_url": None,
                "preview_cached": False,
            },
            entry or None,
        )
    return {"voice": target}


@router.get("/models/{model_id}/voices/bundled")
async def serve_bundled_voice_sample(
    model_id: str,
    request: Request,
    voice_id: str = Query(..., min_length=1),
) -> FileResponse:
    """Serve an existing bundled reference WAV packaged inside a model repository."""
    state = request.app.state
    async with state.db.session_factory() as session:
        record = await session.get(ModelRecord, model_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Model not found")

    sample_path = find_bundled_voice_sample(record, state.settings, voice_id)
    if sample_path is None:
        raise HTTPException(status_code=404, detail="Bundled voice sample not found")
    return FileResponse(sample_path, media_type="audio/wav")


@router.post("/models/{model_id}/voices/preview")
async def preview_model_preset_voice(
    model_id: str,
    payload: ModelVoicePreviewRequest,
    request: Request,
) -> dict[str, object]:
    """Return or synthesize-and-cache a short audition WAV for a built-in preset voice."""
    state = request.app.state
    async with state.db.session_factory() as session:
        record = await session.get(ModelRecord, model_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Model not found")

    raw_vid = payload.voice_id.strip()
    is_default_voice = not raw_vid or raw_vid == "__default__"

    if not is_default_voice:
        bundled = find_bundled_voice_sample(record, state.settings, raw_vid)
        if bundled is not None:
            return {
                "audio_url": f"/api/v1/models/{record.id}/voices/bundled?voice_id={quote(raw_vid, safe='')}",
                "cached": True,
                "duration_sec": round(get_wav_duration_sec(bundled), 3),
            }

    cache_key = voice_preview_cache_key(record.hf_repo_id, "__default__" if is_default_voice else raw_vid)
    cache_dir = voice_preview_cache_dir(state.settings)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{cache_key}.wav"
    audio_url = f"/api/v1/models/voice-previews/{cache_key}"

    if cache_path.is_file() and cache_path.stat().st_size > 44:
        return {
            "audio_url": audio_url,
            "cached": True,
            "duration_sec": round(get_wav_duration_sec(cache_path), 3),
        }

    resolved_lang = (payload.language or "").strip().lower().split("-", 1)[0]
    if not resolved_lang:
        _, discovered = await discover_model_voices(record, state.settings, state.pool)
        if not is_default_voice:
            matched = next((v for v in discovered if v["id"] == raw_vid), None)
            if matched:
                resolved_lang = str(matched.get("language") or "")
        elif discovered:
            default_item = next((v for v in discovered if v.get("is_default")), discovered[0])
            resolved_lang = str(default_item.get("language") or "")

    if not resolved_lang:
        repo_lower = record.hf_repo_id.lower()
        driver_lower = record.driver_id.lower()
        is_vi_model = (
            "vieneu" in repo_lower
            or "vieneu" in driver_lower
            or "zerotts" in repo_lower
            or "zerotts" in driver_lower
            or "vixtts" in repo_lower
            or "viet" in repo_lower
        )
        resolved_lang = "vi" if is_vi_model else "en"

    sample_text = _VOICE_PREVIEW_SAMPLE_TEXTS.get(
        resolved_lang,
        _VOICE_PREVIEW_SAMPLE_TEXTS["en"],
    )
    tmp_path = cache_dir / f".tmp_{cache_key}_{uuid4().hex[:8]}.wav"

    try:
        res = await run_tts_pipeline(
            state,
            model_id_or_repo=record.id,
            text=sample_text,
            voice_id_or_name=None if is_default_voice else f"preset:{raw_vid}",
            speed=1.0,
            language=resolved_lang,
            extra_params={"lock_default_voice": True},
            priority=1,
            output_path=tmp_path,
            record_history=False,
        )
        tmp_path.replace(cache_path)
    except ResourceNotFoundError as exc:
        tmp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        tmp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Voice preview failed: {exc}") from exc

    return {
        "audio_url": audio_url,
        "cached": False,
        "duration_sec": res["duration_sec"],
    }


async def _activate_model_record(
    state: Any,
    record: ModelRecord,
    driver: Any,
    *,
    job_id: str | None = None,
) -> dict[str, object]:
    """Ensure driver uv environment exists and warm-load the model worker into the pool."""
    if job_id and not state.provisioner.is_env_ready(driver):
        state.queue.update_progress(job_id, 0.15, {"stage": "provisioning"})
    python_exe = await state.provisioner.ensure_env(driver, state.hardware)
    if job_id:
        state.queue.update_progress(job_id, 0.65, {"stage": "loading"})
    task_type: ModelTaskType = (
        record.task_type
        if record.task_type in {"tts", "stt", "music", "stem", "svc"}
        else "tts"
    )  # type: ignore[assignment]
    await state.pool.acquire(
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
        estimated_ram_bytes=get_model_estimated_ram_bytes(record.hf_repo_id, record.size_bytes),
    )
    return {"loaded": True, "model_id": record.id, "pool": state.pool.status()}


@router.post("/models/{model_id}/load")
async def load_model(
    model_id: str,
    request: Request,
    async_mode: bool = Query(default=False, alias="async"),
) -> dict[str, object]:
    """Provision driver uv venv (if needed) and warm-load model into pool slot."""
    state = request.app.state
    async with state.db.session_factory() as session:
        record = await session.get(ModelRecord, model_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Model not found")

    try:
        driver = await resolve_effective_driver(state, record)
    except ResourceNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not async_mode:
        try:
            return await _activate_model_record(state, record, driver)
        except TimeoutError as exc:
            raise HTTPException(
                status_code=504,
                detail=f"Model activation timed out: {exc}",
            ) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Model activation failed: {exc}",
            ) from exc

    initial_stage = "loading" if state.provisioner.is_env_ready(driver) else "provisioning"
    job_ref: dict[str, str] = {}

    async def _run_load() -> dict[str, object]:
        return await _activate_model_record(state, record, driver, job_id=job_ref.get("id"))

    job_state, _future = state.queue.submit_background(
        "model_load",
        _run_load,
        meta={
            "model_id": record.id,
            "repo_id": record.hf_repo_id,
            "stage": initial_stage,
        },
        dedupe_key=f"model_load:{record.id}",
    )
    job_ref["id"] = job_state.id
    return {
        "loaded": False,
        "status": "loading",
        "job_id": job_state.id,
        "model_id": record.id,
    }


@router.post("/models/{model_id}/unload")
async def unload_model(model_id: str, request: Request) -> dict[str, object]:
    """Unload a loaded model and terminate its worker process."""
    unloaded = await request.app.state.pool.unload_model(model_id)
    return {"unloaded": unloaded, "pool": request.app.state.pool.status()}


@router.post("/models/unload-all")
async def unload_all(request: Request) -> dict[str, object]:
    """Unload all active models to free RAM/VRAM."""
    count = await request.app.state.pool.unload_all()
    return {"unloaded_count": count, "pool": request.app.state.pool.status()}


@router.delete("/models/{model_id}")
async def delete_model(model_id: str, request: Request) -> dict[str, object]:
    """Unload model and remove its SQLite record."""
    state = request.app.state
    await state.pool.unload_model(model_id)
    async with state.db.session_factory() as session:
        record = await session.get(ModelRecord, model_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Model not found")
        await mark_repo_dismissed(session, record.hf_repo_id)
        await session.delete(record)
        await session.commit()
    return {"deleted": True, "model_id": model_id, "note": str(Path(record.local_path))}
