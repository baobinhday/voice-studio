"""Resumable Hugging Face model downloader with security enforcement."""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
import time
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from tqdm.std import tqdm as StdTqdm

from ..config import Settings
from ..core.events import EventBus
from ..core.hardware import HardwareProfile
from ..core.queue import PriorityJobQueue
from ..db.database import Database
from ..db.models import ModelRecord
from .inspector import HFInspectResult, inspect_repo_sync


class SecurityApprovalRequiredError(ValueError):
    """Raised when a model requires trust_remote_code approval from the user."""


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


class _NullTqdmFile:
    """Silent writable sink so tqdm updates track bytes without writing to stderr."""

    def write(self, text: str) -> int:
        return len(text)

    def flush(self) -> None:
        return None

    def isatty(self) -> bool:
        return False


_NULL_TQDM_FILE = _NullTqdmFile()


class _DownloadProgressTracker:
    """Thread-safe byte & file progress aggregator publishing throttled SSE updates."""

    def __init__(
        self,
        *,
        repo_id: str,
        revision_sha: str,
        estimated_total_bytes: int,
        event_bus: EventBus,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        self._repo_id = repo_id
        self._revision_sha = revision_sha
        self._estimated_total_bytes = max(0, int(estimated_total_bytes))
        self._event_bus = event_bus
        self._loop = loop
        self._lock = threading.Lock()

        self._transfer_bytes = 0
        self._reconstruct_bytes = 0
        self._reconstruct_total = 0
        self._files_done = 0
        self._files_total = 0
        self._max_progress = 0.0

        now = time.monotonic()
        self._last_emit_ts = now
        self._last_emitted_progress = 0.0
        self._last_speed_ts = now
        self._last_speed_bytes = 0
        self._speed_bps = 0.0
        self._closed = False

    def close(self) -> None:
        """Stop emitting further downloading progress events (guards late tqdm callbacks)."""
        with self._lock:
            self._closed = True

    def _emit(self, payload: dict[str, Any]) -> None:
        if self._closed:
            return

        def _publish() -> None:
            if not self._closed:
                self._event_bus.publish("download.progress", payload)

        with contextlib.suppress(RuntimeError):
            self._loop.call_soon_threadsafe(_publish)

    def emit_initial(self) -> None:
        """Emit initial 0% event with estimated disk size."""
        self._emit(
            {
                "repo_id": self._repo_id,
                "revision_sha": self._revision_sha,
                "status": "downloading",
                "progress": 0.0,
                "downloaded_bytes": 0,
                "total_bytes": self._estimated_total_bytes,
                "speed_bytes_per_sec": 0.0,
                "files_done": 0,
                "files_total": 0,
            }
        )

    def on_bar_update(self, bar_kind: str, n: float, total: float, *, force: bool = False) -> None:
        """Merge updates from snapshot_download progress bars and emit throttled SSE events."""
        with self._lock:
            if self._closed:
                return
            clean_n = max(0, int(n))
            clean_total = max(0, int(total))

            if bar_kind == "transfer":
                self._transfer_bytes = max(self._transfer_bytes, clean_n)
            elif bar_kind == "reconstruct":
                self._reconstruct_bytes = max(self._reconstruct_bytes, clean_n)
                self._reconstruct_total = max(self._reconstruct_total, clean_total)
            elif bar_kind == "files":
                self._files_done = max(self._files_done, clean_n)
                self._files_total = max(self._files_total, clean_total)

            downloaded_bytes = max(self._transfer_bytes, self._reconstruct_bytes)
            total_bytes = max(self._estimated_total_bytes, self._reconstruct_total, downloaded_bytes)

            if total_bytes > 0 and downloaded_bytes > 0:
                raw_progress = min(0.99, downloaded_bytes / total_bytes)
            elif self._files_total > 0 and self._files_done > 0:
                raw_progress = min(0.99, self._files_done / self._files_total)
            else:
                raw_progress = 0.0

            progress = round(max(self._max_progress, raw_progress), 4)
            self._max_progress = progress

            now = time.monotonic()
            speed_dt = now - self._last_speed_ts
            if speed_dt >= 0.5:
                delta_bytes = max(0, downloaded_bytes - self._last_speed_bytes)
                inst_bps = delta_bytes / speed_dt
                self._speed_bps = (
                    inst_bps
                    if self._speed_bps <= 0.0
                    else (0.65 * self._speed_bps + 0.35 * inst_bps)
                )
                self._last_speed_ts = now
                self._last_speed_bytes = downloaded_bytes

            emit_dt = now - self._last_emit_ts
            progress_jump = progress - self._last_emitted_progress
            if not force and emit_dt < 0.25 and progress_jump < 0.01:
                return

            self._last_emit_ts = now
            self._last_emitted_progress = progress
            payload = {
                "repo_id": self._repo_id,
                "revision_sha": self._revision_sha,
                "status": "downloading",
                "progress": progress,
                "downloaded_bytes": downloaded_bytes,
                "total_bytes": total_bytes,
                "speed_bytes_per_sec": round(self._speed_bps, 1),
                "files_done": self._files_done,
                "files_total": self._files_total,
            }

        self._emit(payload)


def _make_progress_tqdm_class(tracker: _DownloadProgressTracker) -> type[StdTqdm]:
    """Create a headless StdTqdm subclass hooked into `_DownloadProgressTracker`."""

    class _TrackedTqdm(StdTqdm):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs.pop("name", None)
            kwargs.pop("log_level", None)
            kwargs["disable"] = False
            kwargs["file"] = _NULL_TQDM_FILE
            kwargs.setdefault("mininterval", 0.2)

            desc = str(kwargs.get("desc", "") or "")
            unit = str(kwargs.get("unit", "") or "")
            if "downloading bytes" in desc.lower():
                self._bar_kind = "transfer"
            elif unit == "B":
                self._bar_kind = "reconstruct"
            else:
                self._bar_kind = "files"

            super().__init__(*args, **kwargs)
            tracker.on_bar_update(
                self._bar_kind,
                float(self.n or 0),
                float(self.total or 0),
                force=False,
            )

        def update(self, n: float | None = 1) -> bool | None:
            res = super().update(n)
            tracker.on_bar_update(self._bar_kind, float(self.n or 0), float(self.total or 0))
            return res

        def refresh(self, *args: Any, **kwargs: Any) -> None:
            super().refresh(*args, **kwargs)
            tracker.on_bar_update(self._bar_kind, float(self.n or 0), float(self.total or 0))

    return _TrackedTqdm


async def install_hf_model_job(
    *,
    repo_id: str,
    driver_override: str | None,
    trust_remote_code_approved: bool,
    settings: Settings,
    db: Database,
    event_bus: EventBus,
    hardware: HardwareProfile,
    queue: PriorityJobQueue,
    hf_token: str | None = None,
) -> tuple[str, asyncio.Future[dict[str, Any]]]:
    """Inspect repo, validate security gate, and enqueue resumable download."""
    inspect_res: HFInspectResult = await asyncio.to_thread(
        inspect_repo_sync,
        repo_id,
        hardware,
        hf_token or settings.hf_token,
    )

    if inspect_res.security.requires_trust_remote_code and not trust_remote_code_approved:
        raise SecurityApprovalRequiredError(
            "Repository requires trust_remote_code=True; explicit user approval is mandatory."
        )

    chosen_driver = driver_override or inspect_res.recommended_driver
    chosen_task = inspect_res.task_type if inspect_res.task_type != "unknown" else "tts"

    async def _run_download() -> dict[str, Any]:
        loop = asyncio.get_running_loop()
        tracker = _DownloadProgressTracker(
            repo_id=inspect_res.repo_id,
            revision_sha=inspect_res.revision_sha,
            estimated_total_bytes=inspect_res.estimated_disk_bytes,
            event_bus=event_bus,
            loop=loop,
        )
        tracker.emit_initial()
        try:
            local_path_str = await asyncio.to_thread(
                snapshot_download,
                repo_id=inspect_res.repo_id,
                revision=inspect_res.revision_sha,
                cache_dir=str(settings.hf_home),
                token=hf_token or settings.hf_token,
                tqdm_class=_make_progress_tqdm_class(tracker),
            )
            local_path = Path(local_path_str)
            actual_size = await asyncio.to_thread(_dir_size_bytes, local_path)

            async with db.session_factory() as session:
                record = await _upsert_model_record(
                    session=session,
                    inspect_res=inspect_res,
                    driver_id=chosen_driver,
                    task_type=chosen_task,
                    local_path=str(local_path),
                    size_bytes=actual_size,
                    approved=trust_remote_code_approved,
                )
                payload = {
                    "id": record.id,
                    "hf_repo_id": record.hf_repo_id,
                    "revision_sha": record.revision_sha,
                    "task_type": record.task_type,
                    "driver_id": record.driver_id,
                    "local_path": record.local_path,
                    "size_bytes": record.size_bytes,
                    "status": record.status,
                }

            tracker.close()
            event_bus.publish(
                "download.progress",
                {
                    "repo_id": inspect_res.repo_id,
                    "revision_sha": inspect_res.revision_sha,
                    "status": "completed",
                    "progress": 1.0,
                    "downloaded_bytes": actual_size,
                    "total_bytes": actual_size,
                    "speed_bytes_per_sec": 0.0,
                    "model": payload,
                },
            )
            return payload
        except Exception as exc:
            tracker.close()
            event_bus.publish(
                "download.progress",
                {
                    "repo_id": inspect_res.repo_id,
                    "revision_sha": inspect_res.revision_sha,
                    "status": "failed",
                    "progress": 0.0,
                    "error": str(exc),
                },
            )
            raise
        finally:
            tracker.close()

    job_state, future = queue.submit(
        "hf_install",
        2,
        _run_download,
        meta={"repo_id": inspect_res.repo_id},
    )
    return job_state.id, future


async def _upsert_model_record(
    *,
    session: AsyncSession,
    inspect_res: HFInspectResult,
    driver_id: str,
    task_type: str,
    local_path: str,
    size_bytes: int,
    approved: bool,
) -> ModelRecord:
    stmt = select(ModelRecord).where(ModelRecord.hf_repo_id == inspect_res.repo_id)
    existing = (await session.execute(stmt)).scalar_one_or_none()
    meta_json = json.dumps(
        {
            "pipeline_tag": inspect_res.pipeline_tag,
            "capabilities": inspect_res.capabilities,
            "security": inspect_res.security.model_dump(),
        }
    )
    if existing is None:
        record = ModelRecord(
            hf_repo_id=inspect_res.repo_id,
            revision_sha=inspect_res.revision_sha,
            task_type=task_type,
            driver_id=driver_id,
            local_path=local_path,
            size_bytes=size_bytes,
            trust_remote_code_approved=approved,
            status="ready",
            metadata_json=meta_json,
        )
        session.add(record)
    else:
        record = existing
        record.revision_sha = inspect_res.revision_sha
        record.task_type = task_type
        record.driver_id = driver_id
        record.local_path = local_path
        record.size_bytes = size_bytes
        record.trust_remote_code_approved = approved
        record.status = "ready"
        record.metadata_json = meta_json

    await session.commit()
    await session.refresh(record)
    return record
