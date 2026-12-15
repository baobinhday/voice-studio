"""System status, health check, job management, and SSE event stream routes."""

from __future__ import annotations

import asyncio
import os
import signal
from pathlib import Path

import psutil
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from sqlalchemy import delete

from ..db.models import GenerationRecord
from ..media.audio_ops import resolve_ffmpeg
from ..security import _is_loopback_client

router = APIRouter()
psutil.cpu_percent(interval=None)


def _app_rss_bytes() -> int:
    """Return total resident memory (bytes) of the FastAPI engine and worker subprocesses."""
    try:
        proc = psutil.Process(os.getpid())
        total = proc.memory_info().rss
        for child in proc.children(recursive=True):
            try:
                total += child.memory_info().rss
            except (psutil.Error, OSError):
                continue
        return total
    except (psutil.Error, OSError):
        return 0


@router.get("/health")
async def health() -> dict[str, str]:
    """Lightweight liveness probe with service fingerprint."""
    return {"status": "ok", "service": "voice-studio-engine"}


@router.get("/api/v1/system/status")
async def system_status(request: Request) -> dict[str, object]:
    """Return host hardware, RAM/VRAM usage, active slots, and runtime config."""
    state = request.app.state
    vm = psutil.virtual_memory()
    return {
        "status": "ok",
        "hardware": state.hardware.model_dump(),
        "memory": {
            "total_bytes": vm.total,
            "available_bytes": vm.available,
            "used_bytes": vm.used,
            "percent": vm.percent,
            "app_rss_bytes": _app_rss_bytes(),
        },
        "cpu": {
            "percent": round(psutil.cpu_percent(interval=None), 1),
        },
        "pool": state.pool.status(),
        "jobs": state.queue.list_jobs()[:20],
        "config": {
            "hf_home": str(state.settings.hf_home),
            "data_dir": str(state.settings.data_dir),
            "lan_mode": state.settings.lan_mode,
            "idle_unload_sec": state.settings.idle_unload_sec,
        },
    }


@router.get("/api/v1/events")
async def stream_events(request: Request) -> StreamingResponse:
    """Server-Sent Events stream for downloads, jobs, and model pool updates."""
    return StreamingResponse(
        request.app.state.event_bus.subscribe(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/api/v1/jobs")
async def list_jobs(request: Request) -> dict[str, object]:
    """List recent queued, running, and completed background jobs."""
    return {"jobs": request.app.state.queue.list_jobs()}


@router.post("/api/v1/jobs/{job_id}/cancel")
async def cancel_job(job_id: str, request: Request) -> dict[str, object]:
    """Cancel a queued or running job."""
    cancelled = request.app.state.queue.cancel(job_id)
    if not cancelled:
        raise HTTPException(status_code=404, detail="Job not found or already finished")
    return {"cancelled": True, "job_id": job_id}


def _dir_stats(folder: Path) -> dict[str, object]:
    """Return byte size and non-symlink regular file count for a directory."""
    if not folder.exists():
        return {"path": str(folder), "bytes": 0, "files": 0, "exists": False}

    total_bytes = 0
    file_count = 0
    stack: list[Path] = [folder]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            total_bytes += entry.stat(follow_symlinks=False).st_size
                            file_count += 1
                    except OSError:
                        continue
        except OSError:
            continue
    return {"path": str(folder), "bytes": total_bytes, "files": file_count, "exists": True}


def _has_ffmpeg() -> bool:
    try:
        resolve_ffmpeg()
        return True
    except FileNotFoundError:
        return False


@router.get("/api/v1/system/storage")
async def storage_stats(request: Request) -> dict[str, object]:
    """Return disk usage breakdown across models, runtime envs, outputs, and voice samples."""
    settings = request.app.state.settings

    def _collect() -> dict[str, object]:
        hf_home = _dir_stats(settings.hf_home)
        envs = _dir_stats(settings.envs_dir)
        outputs = _dir_stats(settings.outputs_dir)
        voices = _dir_stats(settings.voices_dir)
        data_dir = _dir_stats(settings.data_dir)
        total_bytes = (
            int(hf_home["bytes"])
            + int(envs["bytes"])
            + int(outputs["bytes"])
            + int(voices["bytes"])
        )
        return {
            "hf_home": hf_home,
            "envs": envs,
            "outputs": outputs,
            "voices": voices,
            "data_dir": data_dir,
            "total_bytes": total_bytes,
            "ffmpeg_available": _has_ffmpeg(),
        }

    return await asyncio.to_thread(_collect)


@router.post("/api/v1/system/clear-outputs")
async def clear_outputs(request: Request) -> dict[str, int]:
    """Delete generated output files and clear generation history from loopback."""
    if not _is_loopback_client(request):
        raise HTTPException(
            status_code=403,
            detail="Clear outputs endpoint is restricted to loopback clients",
        )
    state = request.app.state
    outputs_dir = state.settings.outputs_dir
    deleted_files = 0
    freed_bytes = 0
    if outputs_dir.is_dir():
        for item in outputs_dir.iterdir():
            if item.is_file() and not item.is_symlink():
                try:
                    size = item.stat().st_size
                    item.unlink()
                    deleted_files += 1
                    freed_bytes += size
                except OSError:
                    continue

    async with state.db.session_factory() as session:
        await session.execute(delete(GenerationRecord))
        await session.commit()

    return {"deleted_files": deleted_files, "freed_bytes": freed_bytes}


@router.post("/api/v1/system/shutdown")
async def shutdown_engine(request: Request) -> dict[str, str]:
    """Trigger graceful engine shutdown when called from loopback."""
    if not _is_loopback_client(request):
        raise HTTPException(
            status_code=403,
            detail="Shutdown endpoint is restricted to loopback clients",
        )
    asyncio.get_running_loop().call_later(0.05, os.kill, os.getpid(), signal.SIGTERM)
    return {"status": "shutting_down"}
