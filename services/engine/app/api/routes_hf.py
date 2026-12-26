# Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
"""Hugging Face Model Hub inspection, installation, and model pool management routes."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import quote
from uuid import uuid4

import httpx
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, select, update

from ..core.inference import ResourceNotFoundError, resolve_effective_driver, run_tts_pipeline
from ..core.model_voices import (
    apply_preset_voice_patch,
    cleanup_model_preset_assets,
    discover_model_voices,
    find_bundled_voice_sample,
    invalidate_preset_sync_cache,
    serialize_model_preset_item,
    sync_model_preset_voices,
    validate_voice_meta_fields,
    voice_preview_cache_dir,
    voice_preview_cache_key,
)
from ..db.models import GenerationRecord, ModelRecord, MusicTrackRecord, VoiceProfile, VoiceSample
from ..hf.catalog import (
    FEATURE_BUNDLES,
    CatalogTaskFilter,
    ModelTaskType,
    compute_model_dependents,
    detect_native_runtime_hint,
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
from ..media.text_processor import resolve_model_expression_support, resolve_model_supported_tags
from ..workers.manager import (
    acquire_driver_worker,
    load_driver_registry,
    resolve_effective_native_binary_name,
    resolve_native_binary_for_driver,
)
from ..workers.runtimes import (
    detect_local_model_format,
    is_format_compatible_with_native_binary,
)

logger = logging.getLogger(__name__)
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


_HF_METRICS_TTL_SEC = 6 * 60 * 60
_HF_METRICS_CACHE: dict[str, tuple[int, int]] = {}
_HF_METRICS_FETCHED_AT: float = 0.0
_HF_METRICS_IN_FLIGHT = False


def _tier_sort_rank(tier: str) -> int:
    return {"optimal": 0, "compatible": 1, "heavy": 2}.get(tier, 3)


async def _get_cached_hf_metrics(
    repo_ids: list[str],
    endpoint: str,
    token: str | None,
) -> dict[str, tuple[int, int]]:
    global _HF_METRICS_IN_FLIGHT
    if os.environ.get("VOICE_STUDIO_DISABLE_HF_METRICS", "").lower() in {"1", "true"}:
        return {}
    now = time.monotonic()
    fresh = _HF_METRICS_FETCHED_AT > 0 and (now - _HF_METRICS_FETCHED_AT) < _HF_METRICS_TTL_SEC
    if fresh and all(r.lower() in _HF_METRICS_CACHE for r in repo_ids):
        return dict(_HF_METRICS_CACHE)

    missing = [r for r in repo_ids if not fresh or r.lower() not in _HF_METRICS_CACHE]
    if missing and not _HF_METRICS_IN_FLIGHT:
        _HF_METRICS_IN_FLIGHT = True
        base = endpoint.rstrip("/")
        headers = {"Authorization": f"Bearer {token.strip()}"} if (token and token.strip()) else {}

        async def _fetch_all() -> None:
            global _HF_METRICS_FETCHED_AT, _HF_METRICS_IN_FLIGHT
            sem = asyncio.Semaphore(8)
            try:
                async with httpx.AsyncClient(timeout=3.0, headers=headers) as client:
                    async def _one(rid: str) -> None:
                        async with sem:
                            try:
                                resp = await client.get(f"{base}/api/models/{rid}")
                                if resp.status_code == 200:
                                    data = resp.json()
                                    _HF_METRICS_CACHE[rid.lower()] = (
                                        int(data.get("downloads") or 0),
                                        int(data.get("likes") or 0),
                                    )
                            except Exception as exc:  # noqa: BLE001 - metrics are optional
                                logger.debug("HF metrics fetch failed for %s: %s", rid, exc)

                    await asyncio.gather(*(_one(r) for r in missing))
                _HF_METRICS_FETCHED_AT = time.monotonic()
            finally:
                _HF_METRICS_IN_FLIGHT = False

        task = asyncio.create_task(_fetch_all())
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=1.8)
        except TimeoutError:
            pass
    return dict(_HF_METRICS_CACHE)


async def _model_usage_counts_by_repo(request: Request) -> dict[str, int]:
    state = request.app.state
    usage_by_id: dict[str, int] = {}
    async with state.db.session_factory() as session:
        for model_cls in (GenerationRecord, MusicTrackRecord):
            rows = (
                await session.execute(
                    select(model_cls.model_id, func.count())
                    .where(model_cls.model_id.is_not(None))
                    .group_by(model_cls.model_id)
                )
            ).all()
            for model_id, cnt in rows:
                if model_id:
                    usage_by_id[str(model_id)] = usage_by_id.get(str(model_id), 0) + int(cnt or 0)
        models = (await session.execute(select(ModelRecord))).scalars().all()

    by_variant: dict[str, int] = {}
    for m in models:
        cnt = usage_by_id.get(m.id, 0)
        for variant in repo_id_variants(m.hf_repo_id):
            by_variant[variant] = by_variant.get(variant, 0) + cnt
    return by_variant


@router.get("/hf/catalog")
async def hf_catalog(
    request: Request,
    task: Annotated[CatalogTaskFilter | None, Query()] = None,
    smooth_only: bool = Query(default=False),
    sort: str = Query(default="recommended"),
) -> dict[str, object]:
    """Return popular curated models compatible with host hardware."""
    state = request.app.state
    items = get_compatible_catalog(state.hardware, task=task, smooth_only=smooth_only)
    installed_map = await _installed_repo_map(request)
    usage_map = await _model_usage_counts_by_repo(request)
    endpoint = os.environ.get("HF_ENDPOINT") or "https://huggingface.co"
    repo_ids = [str(it.get("repo_id") or "") for it in items if it.get("repo_id")]
    metrics = await _get_cached_hf_metrics(repo_ids, endpoint, state.settings.hf_token)

    annotated = _annotate_installed(items, installed_map)
    for item in annotated:
        rid = str(item.get("repo_id") or "")
        candidates = set(repo_id_variants(rid))
        for alias in item.get("aliases") or []:
            candidates.add(str(alias).lower())
        dl, likes = metrics.get(rid.lower(), (0, 0))
        item["downloads"] = dl
        item["likes"] = likes
        item["usage_count"] = sum(usage_map.get(c, 0) for c in candidates)

    def _sort_key(it: dict[str, Any]) -> tuple[int, int, int, int, int]:
        downloads = int(it.get("downloads") or 0)
        usage = int(it.get("usage_count") or 0)
        installed_rank = 0 if it.get("installed") else 1
        native_rank = 0 if it.get("native_supported") else 1
        feat_rank = 0 if it.get("featured") else 1
        compat = it.get("compatibility") or {}
        tier = _tier_sort_rank(str(compat.get("tier") or ""))
        ram = int(it.get("estimated_ram_bytes") or 0)
        if sort == "downloads":
            return (-downloads, feat_rank, tier, ram, native_rank)
        if sort == "usage":
            return (-usage, installed_rank, -downloads, tier, native_rank)
        if sort == "ram":
            return (ram, tier, -downloads, feat_rank, native_rank)
        return (native_rank, feat_rank, tier, -downloads, ram)

    annotated.sort(key=_sort_key)
    return {
        "hardware": summarize_hardware(state.hardware),
        "items": annotated,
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
        annotated_search = _annotate_installed(result["items"], installed_map)
        for s_item in annotated_search:
            nat = detect_native_runtime_hint(
                str(s_item.get("repo_id") or ""),
                str(s_item.get("recommended_driver") or ""),
                list(s_item.get("tags") or []),
            )
            s_item["native_supported"] = nat is not None
            s_item["native_runtime"] = nat
        return {
            "items": annotated_search,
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
        invalidate_preset_sync_cache(state, str(item["id"]))
    for item in report["discovered"]:
        invalidate_preset_sync_cache(state, str(item["id"]))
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


def _model_requires_reference_audio(
    repo_id: str,
    driver_id: str,
    driver_requires_ref: bool,
) -> bool:
    if driver_requires_ref:
        return True
    repo_low = repo_id.lower()
    if (
        "qwen3-tts" in repo_low
        and "-base" in repo_low
        and "customvoice" not in repo_low
        and "voicedesign" not in repo_low
    ):
        return True
    return driver_id == "cosyvoice" and ("cosyvoice2" in repo_low or "cosyvoice3" in repo_low)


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

    def _resolve_installed_native(m: ModelRecord) -> str | None:
        spec = registry.get(m.driver_id)
        if spec is None:
            return None
        local_path = Path(m.local_path)
        native_bin = resolve_effective_native_binary_name(
            spec, local_path if local_path.exists() else None
        )
        if not native_bin:
            return None
        if local_path.exists():
            fmt = detect_local_model_format(local_path)
            if not is_format_compatible_with_native_binary(native_bin, fmt):
                return None
            stem = Path(native_bin).name.removesuffix(".exe")
            if stem == "vs-worker-onnx":
                return "onnx"
            if stem == "vs-worker-gguf":
                return "gguf"
            if stem == "vs-worker-whisper":
                return "whisper"
        return detect_native_runtime_hint(m.hf_repo_id, m.driver_id, [])

    models_out: list[dict[str, object]] = []
    for m in rows:
        nat_rt = _resolve_installed_native(m)
        slot_rt = next(
            (slot.get("runtime") for slot in pool_slots.values() if slot.get("model_id") == m.id),
            None,
        )
        models_out.append(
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
                "runtime": slot_rt or ("native" if nat_rt is not None else "python"),
                "native_supported": nat_rt is not None,
                "native_runtime": nat_rt,
                "estimated_ram_bytes": get_model_estimated_ram_bytes(m.hf_repo_id, m.size_bytes),
                "capabilities": sorted(
                    get_model_capabilities(
                        repo_id=m.hf_repo_id,
                        driver_id=m.driver_id,
                        metadata_json=m.metadata_json,
                        driver_registry=registry,
                    )
                ),
                "requires_reference_audio": _model_requires_reference_audio(
                    m.hf_repo_id,
                    m.driver_id,
                    bool(
                        m.driver_id in registry
                        and registry[m.driver_id].manifest.capabilities.requires_reference_audio
                    ),
                ),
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
                "requires_tasks": get_model_requires_tasks(
                    repo_id=m.hf_repo_id,
                    driver_id=m.driver_id,
                    driver_registry=registry,
                ),
                "dependents": compute_model_dependents(m, rows, registry),
                "default_voice": m.default_voice,
            }
        )
    return {"models": models_out}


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


@router.get("/models/{model_id}/voices")
async def list_model_voices(model_id: str, request: Request) -> dict[str, object]:
    """Sync and return built-in preset voices associated with an installed model."""
    state = request.app.state
    async with state.db.session_factory() as session:
        record = await session.get(ModelRecord, model_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Model not found")
        source, synced = await sync_model_preset_voices(
            session=session,
            record=record,
            settings=state.settings,
            pool=state.pool,
        )
        await session.commit()

    invalidate_preset_sync_cache(state, record.id)
    registry = load_driver_registry(state.settings)
    driver_emotions = (
        list(registry[record.driver_id].manifest.capabilities.emotions)
        if record.driver_id in registry
        else []
    )
    supported_tags = resolve_model_supported_tags(
        repo_id=record.hf_repo_id,
        driver_id=record.driver_id,
        task_type=record.task_type,
        driver_emotions=driver_emotions,
    )
    expression_support = resolve_model_expression_support(
        repo_id=record.hf_repo_id,
        driver_id=record.driver_id,
        task_type=record.task_type,
        is_cloned_voice=False,
    )
    serialized = [
        {
            **serialize_model_preset_item(row, model=record, settings=state.settings),
            "supported_tags": supported_tags,
            "expression_support": expression_support,
        }
        for row in synced
    ]
    return {
        "model_id": record.id,
        "hf_repo_id": record.hf_repo_id,
        "driver_id": record.driver_id,
        "source": source,
        "supported_tags": supported_tags,
        "expression_support": expression_support,
        "default_voice": record.default_voice,
        "voices": serialized,
    }


class DefaultVoiceRequest(BaseModel):
    voice_id: str | None = Field(default=None, max_length=300)


@router.put("/models/{model_id}/default-voice")
async def set_default_voice(
    model_id: str,
    payload: DefaultVoiceRequest,
    request: Request,
) -> dict[str, object]:
    """Set the voice a model uses when a request names none (`null` restores the built-in one)."""
    state = request.app.state
    voice = (payload.voice_id or "").strip() or None
    async with state.db.session_factory() as session:
        record = await session.get(ModelRecord, model_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Model not found")
        if record.task_type != "tts":
            raise HTTPException(
                status_code=400, detail="Only text-to-speech models have a default voice"
            )
        if voice and voice.startswith("preset:"):
            vid = voice.removeprefix("preset:")
            _, synced = await sync_model_preset_voices(
                session=session,
                record=record,
                settings=state.settings,
                pool=state.pool,
            )
            if not any(row.preset_voice_id == vid for row in synced):
                raise HTTPException(status_code=404, detail=f"This model has no voice '{vid}'")
        elif voice:
            profile = await session.get(VoiceProfile, voice)
            if profile is None or profile.voice_type != "cloned":
                raise HTTPException(status_code=404, detail=f"Saved voice '{voice}' not found")
            driver = load_driver_registry(state.settings).get(record.driver_id)
            if driver is None or not driver.manifest.capabilities.voice_cloning:
                raise HTTPException(
                    status_code=400, detail="This model does not support saved voices"
                )
            sample_stmt = select(VoiceSample).where(VoiceSample.voice_id == profile.id)
            if (await session.execute(sample_stmt)).scalars().first() is None:
                raise HTTPException(
                    status_code=400, detail="Add an audio sample to this voice first"
                )
        stmt = update(ModelRecord).where(ModelRecord.id == model_id)
        if voice and not voice.startswith("preset:"):
            # Checked again in the update itself, in case the voice was deleted meanwhile.
            stmt = stmt.where(select(VoiceSample.id).where(VoiceSample.voice_id == voice).exists())
        result = await session.execute(
            stmt.values(default_voice=voice).execution_options(synchronize_session=False)
        )
        await session.commit()
        if result.rowcount == 0:
            raise HTTPException(
                status_code=404, detail="The model or voice is no longer available"
            )
    return {"model_id": model_id, "default_voice": voice}


@router.patch("/models/{model_id}/voices/meta")
async def patch_model_voice_meta(
    model_id: str,
    payload: ModelVoiceMetaPatchRequest,
    request: Request,
) -> dict[str, object]:
    """Customize metadata or toggle favorite status for a model preset voice in `voice_profiles`."""
    state = request.app.state
    raw_vid = payload.voice_id.strip()
    if not raw_vid:
        raise HTTPException(status_code=400, detail="voice_id cannot be empty")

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
        record = await session.get(ModelRecord, model_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Model not found")

        _, synced = await sync_model_preset_voices(
            session=session,
            record=record,
            settings=state.settings,
            pool=state.pool,
        )
        target_row = next((r for r in synced if r.preset_voice_id == raw_vid), None)
        if target_row is None:
            target_row = VoiceProfile(
                voice_type="preset",
                source_model_id=record.id,
                preset_voice_id=raw_vid,
                name=raw_vid,
                language="en",
                description="",
                default_model_id=record.id,
                tags_json="[]",
            )
            session.add(target_row)

        await apply_preset_voice_patch(
            target=target_row,
            record=record,
            settings=state.settings,
            pool=state.pool,
            validated=validated,
            favorite=payload.favorite,
            reset_meta=payload.reset_meta,
        )
        await session.commit()
        await session.refresh(target_row)

    return {"voice": serialize_model_preset_item(target_row, model=record, settings=state.settings)}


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
    if raw_vid in {"", "__default__"} and (record.default_voice or "").startswith("preset:"):
        # Audition the default the user set. A saved voice has its own sample to play instead.
        raw_vid = (record.default_voice or "").removeprefix("preset:")
    is_default_voice = not raw_vid or raw_vid == "__default__"

    if not is_default_voice:
        bundled = find_bundled_voice_sample(record, state.settings, raw_vid)
        if bundled is not None:
            return {
                "audio_url": f"/api/v1/models/{record.id}/voices/bundled?voice_id={quote(raw_vid, safe='')}",
                "cached": True,
                "duration_sec": round(get_wav_duration_sec(bundled), 3),
                "sample_text": None,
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
            "sample_text": sample_text,
        }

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
        "sample_text": sample_text,
    }


async def _activate_model_record(
    state: Any,
    record: ModelRecord,
    driver: Any,
    *,
    job_id: str | None = None,
) -> dict[str, object]:
    """Ensure driver runtime/env exists and warm-load the model worker into the pool."""
    task_type: ModelTaskType = (
        record.task_type
        if record.task_type in {"tts", "stt", "music", "stem", "svc"}
        else "tts"
    )  # type: ignore[assignment]
    await acquire_driver_worker(
        state,
        record,
        driver,
        task_type=task_type,
        job_id=job_id,
        estimated_ram_bytes=get_model_estimated_ram_bytes(record.hf_repo_id, record.size_bytes),
    )
    if task_type == "tts":
        async with state.db.session_factory() as session:
            await sync_model_preset_voices(
                session=session,
                record=record,
                settings=state.settings,
                pool=state.pool,
            )
            await session.commit()
        invalidate_preset_sync_cache(state, record.id)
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

    initial_stage = (
        "loading"
        if (
            resolve_native_binary_for_driver(driver, record.local_path, state.settings) is not None
            or state.provisioner.is_env_ready(driver)
        )
        else "provisioning"
    )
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
    """Unload model, remove its SQLite record, and clean up associated preset voice assets."""
    state = request.app.state
    await state.pool.unload_model(model_id)
    async with state.db.session_factory() as session:
        record = await session.get(ModelRecord, model_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Model not found")
        cleaned_assets = await cleanup_model_preset_assets(
            session=session,
            record=record,
            settings=state.settings,
            pool=state.pool,
        )
        await mark_repo_dismissed(session, record.hf_repo_id)
        await session.delete(record)
        await session.commit()
    invalidate_preset_sync_cache(state, model_id)
    return {
        "deleted": True,
        "model_id": model_id,
        "note": str(Path(record.local_path)),
        "cleaned_preset_assets": cleaned_assets,
    }
