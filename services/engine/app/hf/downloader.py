"""Resumable Hugging Face model downloader with security enforcement."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from huggingface_hub import constants as hf_constants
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
from ..workers.manager import load_driver_registry
from .catalog import find_catalog_entry
from .inspector import HFInspectResult, inspect_repo_sync

logger = logging.getLogger(__name__)

_XET_FALLBACK_LOCK = threading.Lock()
_XET_FALLBACK_REFCOUNT = 0
_XET_ORIG_DISABLED = False


class SecurityApprovalRequiredError(ValueError):
    """Raised when a model requires trust_remote_code approval from the user."""


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


@contextlib.contextmanager
def _disable_xet_temporarily() -> Iterator[None]:
    """Thread-safely force HF_HUB_DISABLE_XET=True during HTTP fallback retries."""
    global _XET_FALLBACK_REFCOUNT, _XET_ORIG_DISABLED
    with _XET_FALLBACK_LOCK:
        if _XET_FALLBACK_REFCOUNT == 0:
            _XET_ORIG_DISABLED = bool(hf_constants.HF_HUB_DISABLE_XET)
            hf_constants.HF_HUB_DISABLE_XET = True
        _XET_FALLBACK_REFCOUNT += 1
    try:
        yield
    finally:
        with _XET_FALLBACK_LOCK:
            _XET_FALLBACK_REFCOUNT -= 1
            if _XET_FALLBACK_REFCOUNT == 0:
                hf_constants.HF_HUB_DISABLE_XET = _XET_ORIG_DISABLED


def _is_non_retryable_hf_error(exc: Exception) -> bool:
    """Return True for auth/not-found errors that HTTP fallback cannot resolve."""
    status_code = getattr(getattr(exc, "response", None), "status_code", None)
    if status_code in {401, 403, 404}:
        return True
    return type(exc).__name__ in {
        "RepositoryNotFoundError",
        "GatedRepoError",
        "RevisionNotFoundError",
    }


def _env_xet_disabled() -> bool:
    return (
        os.environ.get("HF_HUB_DISABLE_XET", "").strip().lower() in {"1", "true", "yes"}
        or bool(hf_constants.HF_HUB_DISABLE_XET)
    )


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
    """Thread-safe per-bar byte & file progress aggregator publishing staged SSE updates."""

    def __init__(
        self,
        *,
        repo_id: str,
        revision_sha: str,
        estimated_total_bytes: int,
        event_bus: EventBus,
        loop: asyncio.AbstractEventLoop,
        bundle_meta: dict[str, Any] | None = None,
    ) -> None:
        self._repo_id = repo_id
        self._revision_sha = revision_sha
        self._estimated_total_bytes = max(0, int(estimated_total_bytes))
        self._event_bus = event_bus
        self._loop = loop
        self._bundle_meta = dict(bundle_meta) if bundle_meta else {}
        self._lock = threading.Lock()

        self._bars: dict[int | str, tuple[str, int, int]] = {}
        self._bar_seq = 0
        self._max_progress = 0.0
        self._status = "downloading"

        now = time.monotonic()
        self._last_activity_ts = now
        self._last_emit_ts = now
        self._last_emitted_progress = 0.0
        self._last_speed_ts = now
        self._last_speed_bytes = 0
        self._speed_bps = 0.0
        self._closed = False

    def allocate_bar_id(self) -> int:
        """Return a unique bar ID for a tqdm instance."""
        with self._lock:
            self._bar_seq += 1
            return self._bar_seq

    def idle_seconds(self) -> float:
        """Return seconds elapsed since the last forward byte or file update."""
        with self._lock:
            return time.monotonic() - self._last_activity_ts

    def close(self) -> None:
        """Stop emitting further downloading progress events (guards late tqdm callbacks)."""
        with self._lock:
            self._closed = True

    def reset_for_fallback(self) -> None:
        """Clear accumulated bars before an HTTP fallback retry while keeping progress monotonic."""
        with self._lock:
            now = time.monotonic()
            self._bars.clear()
            self._last_activity_ts = now
            self._last_speed_ts = now
            self._last_speed_bytes = 0
            self._speed_bps = 0.0
            self._status = "downloading"

    def _emit(self, payload: dict[str, Any], *, immediate: bool = False) -> None:
        if self._closed:
            return
        if self._bundle_meta:
            payload = {**self._bundle_meta, **payload}

        if immediate:
            same_loop = False
            try:
                same_loop = asyncio.get_running_loop() is self._loop
            except RuntimeError:
                same_loop = False
            if same_loop:
                self._event_bus.publish("download.progress", payload)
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

    def emit_finalizing(self) -> None:
        """Emit finalizing status when disk flush/DB upsert happens after download."""
        self._emit_terminal_stage("finalizing")

    def emit_provisioning(self) -> None:
        """Emit provisioning status while driver uv runtime is pre-installed post-download."""
        self._emit_terminal_stage("provisioning")

    def _emit_terminal_stage(self, stage_status: str) -> None:
        with self._lock:
            if self._closed:
                return
            self._max_progress = max(self._max_progress, 0.99)
            self._status = stage_status
            self._speed_bps = 0.0
            files_done = max((n for kind, n, _t in self._bars.values() if kind == "files"), default=0)
            files_total = max(
                (t for kind, _n, t in self._bars.values() if kind == "files"), default=0
            )
            downloaded = max(
                self._estimated_total_bytes,
                sum(n for kind, n, _t in self._bars.values() if kind in {"transfer", "file_bytes"}),
            )
            payload = {
                "repo_id": self._repo_id,
                "revision_sha": self._revision_sha,
                "status": stage_status,
                "progress": self._max_progress,
                "downloaded_bytes": downloaded,
                "total_bytes": max(self._estimated_total_bytes, downloaded),
                "speed_bytes_per_sec": 0.0,
                "files_done": files_done,
                "files_total": files_total,
            }
        self._emit(payload, immediate=True)

    def on_bar_update(
        self,
        bar_kind: str,
        n: float,
        total: float,
        *,
        force: bool = False,
        bar_id: int | None = None,
    ) -> None:
        """Merge updates from snapshot_download progress bars and emit throttled SSE updates."""
        with self._lock:
            if self._closed:
                return
            normalized_kind = "xet_reconstruct" if bar_kind == "reconstruct" else bar_kind
            clean_n = max(0, int(n))
            clean_total = max(0, int(total))

            key: int | str = bar_id if bar_id is not None else f"kind:{normalized_kind}"
            prev_n, prev_total = self._bars.get(key, (normalized_kind, 0, 0))[1:]
            next_n = max(prev_n, clean_n)
            next_total = max(prev_total, clean_total)
            self._bars[key] = (normalized_kind, next_n, next_total)

            now = time.monotonic()
            if next_n > prev_n:
                self._last_activity_ts = now

            transfer_n = sum(v_n for k, v_n, _ in self._bars.values() if k == "transfer")
            transfer_t = sum(v_t for k, _, v_t in self._bars.values() if k == "transfer")
            xet_rec_n = sum(v_n for k, v_n, _ in self._bars.values() if k == "xet_reconstruct")
            xet_rec_t = sum(v_t for k, _, v_t in self._bars.values() if k == "xet_reconstruct")
            file_n = sum(v_n for k, v_n, _ in self._bars.values() if k == "file_bytes")
            file_t = sum(v_t for k, _, v_t in self._bars.values() if k == "file_bytes")
            files_done = max((v_n for k, v_n, _ in self._bars.values() if k == "files"), default=0)
            files_total = max((v_t for k, _, v_t in self._bars.values() if k == "files"), default=0)

            network_bytes = transfer_n if (transfer_n > 0 or transfer_t > 0) else file_n
            downloaded_bytes = max(network_bytes, xet_rec_n)
            total_bytes = max(
                self._estimated_total_bytes,
                transfer_t,
                xet_rec_t,
                file_t,
                downloaded_bytes,
            )

            if xet_rec_t > 0:
                net_ratio = min(1.0, network_bytes / max(total_bytes, 1))
                rec_ratio = min(1.0, xet_rec_n / max(xet_rec_t, 1))
                raw_progress = min(0.99, 0.90 * net_ratio + 0.09 * rec_ratio)
                status = "finalizing" if net_ratio >= 0.995 else "downloading"
            elif total_bytes > 0 and network_bytes > 0:
                net_ratio = min(1.0, network_bytes / total_bytes)
                if files_total > 0 and files_done < files_total:
                    raw_progress = min(0.95, net_ratio * 0.95)
                    status = "downloading"
                else:
                    raw_progress = min(0.98, net_ratio * 0.98)
                    status = (
                        "finalizing"
                        if (raw_progress >= 0.98 or (files_total > 0 and files_done >= files_total))
                        else "downloading"
                    )
            elif files_total > 0 and files_done > 0:
                raw_progress = min(0.98, (files_done / files_total) * 0.98)
                status = "finalizing" if files_done >= files_total else "downloading"
            else:
                raw_progress = 0.0
                status = "downloading"

            progress = round(max(self._max_progress, raw_progress), 4)
            self._max_progress = progress

            speed_dt = now - self._last_speed_ts
            if speed_dt >= 0.5:
                delta_bytes = max(0, network_bytes - self._last_speed_bytes)
                inst_bps = delta_bytes / speed_dt
                self._speed_bps = (
                    inst_bps
                    if self._speed_bps <= 0.0
                    else (0.65 * self._speed_bps + 0.35 * inst_bps)
                )
                self._last_speed_ts = now
                self._last_speed_bytes = network_bytes

            emit_dt = now - self._last_emit_ts
            progress_jump = progress - self._last_emitted_progress
            status_changed = status != self._status
            if not force and not status_changed and emit_dt < 0.25 and progress_jump < 0.01:
                return

            self._status = status
            self._last_emit_ts = now
            self._last_emitted_progress = progress
            payload = {
                "repo_id": self._repo_id,
                "revision_sha": self._revision_sha,
                "status": status,
                "progress": progress,
                "downloaded_bytes": downloaded_bytes,
                "total_bytes": total_bytes,
                "speed_bytes_per_sec": round(self._speed_bps, 1),
                "files_done": files_done,
                "files_total": files_total,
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
            lower_desc = desc.lower()
            self._bar_id = tracker.allocate_bar_id()
            if "downloading bytes" in lower_desc:
                self._bar_kind = "transfer"
            elif "reconstruct" in lower_desc:
                self._bar_kind = "xet_reconstruct"
            elif unit == "B":
                self._bar_kind = "file_bytes"
            else:
                self._bar_kind = "files"

            super().__init__(*args, **kwargs)
            tracker.on_bar_update(
                self._bar_kind,
                float(self.n or 0),
                float(self.total or 0),
                force=False,
                bar_id=self._bar_id,
            )

        def update(self, n: float | None = 1) -> bool | None:
            res = super().update(n)
            tracker.on_bar_update(
                self._bar_kind,
                float(self.n or 0),
                float(self.total or 0),
                bar_id=self._bar_id,
            )
            return res

        def refresh(self, *args: Any, **kwargs: Any) -> None:
            super().refresh(*args, **kwargs)
            tracker.on_bar_update(
                self._bar_kind,
                float(self.n or 0),
                float(self.total or 0),
                bar_id=self._bar_id,
            )

    return _TrackedTqdm


async def _run_snapshot_with_watchdog(
    download_fn: Callable[[], str],
    tracker: _DownloadProgressTracker,
    stall_timeout_sec: float,
) -> str:
    """Run synchronous snapshot_download in a worker thread while guarding against silent stalls."""
    task: asyncio.Task[str] = asyncio.create_task(asyncio.to_thread(download_fn))
    # Prevent "Task exception was never retrieved" if watchdog abandons a stalled thread.
    task.add_done_callback(lambda t: t.exception() if not t.cancelled() else None)
    poll_interval = min(5.0, max(0.05, stall_timeout_sec / 4.0))

    while not task.done():
        await asyncio.wait({task}, timeout=poll_interval)
        if task.done():
            break
        if tracker.idle_seconds() >= stall_timeout_sec:
            task.cancel()
            raise TimeoutError(
                f"Download stalled with no progress for {int(stall_timeout_sec)}s"
            )
    return await task


async def _download_and_register_single_repo(
    *,
    inspect_res: HFInspectResult,
    driver_override: str | None,
    trust_remote_code_approved: bool,
    settings: Settings,
    db: Database,
    event_bus: EventBus,
    hardware: HardwareProfile,
    hf_token: str | None = None,
    provisioner: Any | None = None,
    bundle_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute single-repo snapshot download, DB upsert, and optional runtime provisioning."""
    chosen_driver = driver_override or inspect_res.recommended_driver
    chosen_task = inspect_res.task_type if inspect_res.task_type != "unknown" else "tts"

    loop = asyncio.get_running_loop()
    tracker = _DownloadProgressTracker(
        repo_id=inspect_res.repo_id,
        revision_sha=inspect_res.revision_sha,
        estimated_total_bytes=inspect_res.estimated_disk_bytes,
        event_bus=event_bus,
        loop=loop,
        bundle_meta=bundle_meta,
    )
    tracker.emit_initial()
    stall_timeout = float(
        os.environ.get("VOICE_STUDIO_DOWNLOAD_STALL_TIMEOUT_SEC", "90") or 90
    )

    def _invoke_snapshot() -> str:
        catalog_entry = find_catalog_entry(inspect_res.repo_id)
        snapshot_kwargs: dict[str, Any] = {
            "repo_id": inspect_res.repo_id,
            "revision": inspect_res.revision_sha,
            "cache_dir": str(settings.hf_home),
            "token": hf_token or settings.hf_token,
            "max_workers": 4,
            "etag_timeout": 20.0,
            "tqdm_class": _make_progress_tqdm_class(tracker),
        }
        if catalog_entry and catalog_entry.allow_patterns:
            snapshot_kwargs["allow_patterns"] = catalog_entry.allow_patterns
        return str(snapshot_download(**snapshot_kwargs))

    def _invoke_http_fallback() -> str:
        with _disable_xet_temporarily():
            return _invoke_snapshot()

    try:
        try:
            local_path_str = await _run_snapshot_with_watchdog(
                _invoke_snapshot, tracker, stall_timeout
            )
        except Exception as exc:
            if _is_non_retryable_hf_error(exc) or _env_xet_disabled():
                raise
            logger.warning(
                "Primary HF download attempt failed for %s (%s); retrying via HTTP fallback",
                inspect_res.repo_id,
                exc,
            )
            tracker.reset_for_fallback()
            local_path_str = await _run_snapshot_with_watchdog(
                _invoke_http_fallback, tracker, stall_timeout
            )

        tracker.emit_finalizing()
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
            payload: dict[str, Any] = {
                "id": record.id,
                "hf_repo_id": record.hf_repo_id,
                "revision_sha": record.revision_sha,
                "task_type": record.task_type,
                "driver_id": record.driver_id,
                "local_path": record.local_path,
                "size_bytes": record.size_bytes,
                "status": record.status,
            }

        if provisioner is not None:
            driver_spec = load_driver_registry(settings).get(chosen_driver)
            if driver_spec is not None and not provisioner.is_env_ready(driver_spec):
                tracker.emit_provisioning()
                try:
                    await provisioner.ensure_env(driver_spec, hardware)
                    payload["env_ready"] = True
                except Exception as prov_exc:  # noqa: BLE001 - best-effort pre-provisioning
                    logger.warning(
                        "Post-download runtime pre-provisioning failed for %s (%s): %s",
                        inspect_res.repo_id,
                        chosen_driver,
                        prov_exc,
                    )

        tracker.close()
        event_bus.publish(
            "download.progress",
            {
                **(bundle_meta or {}),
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
                **(bundle_meta or {}),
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
    provisioner: Any | None = None,
) -> tuple[str, asyncio.Future[dict[str, Any]]]:
    """Inspect repo, validate security gate, and run resumable background download."""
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

    async def _run_download() -> dict[str, Any]:
        return await _download_and_register_single_repo(
            inspect_res=inspect_res,
            driver_override=driver_override,
            trust_remote_code_approved=trust_remote_code_approved,
            settings=settings,
            db=db,
            event_bus=event_bus,
            hardware=hardware,
            hf_token=hf_token,
            provisioner=provisioner,
        )

    job_state, future = queue.submit_background(
        "hf_install",
        _run_download,
        meta={"repo_id": inspect_res.repo_id},
        dedupe_key=f"hf_install:{inspect_res.repo_id.lower()}",
    )
    return job_state.id, future


async def install_bundle_job(
    *,
    plan: list[dict[str, Any]],
    bundle_id: str,
    bundle_name: str,
    trust_remote_code_approved: bool,
    settings: Settings,
    db: Database,
    event_bus: EventBus,
    hardware: HardwareProfile,
    queue: PriorityJobQueue,
    hf_token: str | None = None,
    provisioner: Any | None = None,
) -> tuple[str, asyncio.Future[dict[str, Any]]]:
    """Inspect all repos in a dependency bundle and install them sequentially in one job."""
    if not plan:
        raise ValueError("Install bundle plan is empty")

    token = hf_token or settings.hf_token
    inspected: list[HFInspectResult] = []
    for item in plan:
        res: HFInspectResult = await asyncio.to_thread(
            inspect_repo_sync,
            str(item["repo_id"]),
            hardware,
            token,
        )
        if res.security.requires_trust_remote_code and not trust_remote_code_approved:
            raise SecurityApprovalRequiredError(
                f"Repository '{res.repo_id}' requires trust_remote_code=True; explicit user approval is mandatory."
            )
        inspected.append(res)

    total = len(inspected)

    async def _run_bundle() -> dict[str, Any]:
        installed_models: list[dict[str, Any]] = []
        for idx, inspect_res in enumerate(inspected, start=1):
            async with db.session_factory() as session:
                existing = (
                    await session.execute(
                        select(ModelRecord).where(ModelRecord.hf_repo_id == inspect_res.repo_id)
                    )
                ).scalar_one_or_none()
            if existing is not None:
                continue

            bundle_meta = {
                "bundle_id": bundle_id,
                "bundle_name": bundle_name,
                "bundle_step": idx,
                "bundle_total": total,
            }
            payload = await _download_and_register_single_repo(
                inspect_res=inspect_res,
                driver_override=None,
                trust_remote_code_approved=trust_remote_code_approved,
                settings=settings,
                db=db,
                event_bus=event_bus,
                hardware=hardware,
                hf_token=hf_token,
                provisioner=provisioner,
                bundle_meta=bundle_meta,
            )
            installed_models.append(payload)

        return {"bundle_id": bundle_id, "installed": installed_models, "count": len(installed_models)}

    first_repo = inspected[0].repo_id
    job_state, future = queue.submit_background(
        "hf_install",
        _run_bundle,
        meta={
            "repo_id": first_repo,
            "bundle_id": bundle_id,
            "repo_ids": [r.repo_id for r in inspected],
        },
        dedupe_key=f"hf_bundle:{bundle_id}:{','.join(r.repo_id.lower() for r in inspected)}",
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
