"""Resumable Hugging Face model downloader with security enforcement."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import json
import logging
import os
import shutil
import sys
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
from ..core.model_voices import cleanup_model_preset_assets, sync_model_preset_voices
from ..core.queue import PriorityJobQueue
from ..db.database import Database
from ..db.models import ModelRecord, SettingRecord
from ..workers.manager import load_driver_registry, resolve_native_binary_for_driver
from .catalog import (
    _pipeline_tag_for_task,
    estimate_ram_from_metadata,
    evaluate_compatibility,
    find_catalog_entry,
    repo_id_variants,
)
from .inspector import (
    CACHE_WEIGHT_EXTENSIONS,
    NON_WEIGHT_AUX_FILENAMES,
    HFInspectResult,
    _build_security_report,
    _classify_task,
    _select_driver,
    inspect_repo_sync,
    is_auxiliary_audio_repo,
    is_supported_mlx_audio_config,
    is_supported_transformers_config,
)

DISMISSED_HF_REPOS_SETTING_KEY = "dismissed_hf_repos"

logger = logging.getLogger(__name__)

_ORIG_SNAPSHOT_DOWNLOAD = snapshot_download

_XET_FALLBACK_LOCK = threading.Lock()
_XET_FALLBACK_REFCOUNT = 0
_XET_ORIG_DISABLED = False


class SecurityApprovalRequiredError(ValueError):
    """Raised when a model requires trust_remote_code approval from the user."""


class _DownloadInterrupted(Exception):
    """Internal signal raised when an active download is paused or cancelled."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class _SubprocessWorkerError(RuntimeError):
    """Wraps a structured error returned by `app.hf.download_worker`."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_type: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_type = error_type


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
    status_code = getattr(exc, "status_code", None) or getattr(
        getattr(exc, "response", None), "status_code", None
    )
    if status_code in {401, 403, 404}:
        return True
    err_name = str(getattr(exc, "error_type", None) or type(exc).__name__)
    return err_name in {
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


def cleanup_incomplete_hf_cache(hf_home: Path, repo_id: str) -> int:
    """Remove `.incomplete` partial downloads for `repo_id` and empty orphaned repo dirs."""
    repo_folder = f"models--{repo_id.replace('/', '--')}"
    candidates = [hf_home / repo_folder, hf_home / "hub" / repo_folder]
    removed = 0
    for repo_dir in candidates:
        if not repo_dir.exists():
            continue
        for inc_file in list(repo_dir.rglob("*.incomplete")):
            if inc_file.is_file():
                with contextlib.suppress(OSError):
                    inc_file.unlink()
                    removed += 1
        snapshots_dir = repo_dir / "snapshots"
        has_snapshots = snapshots_dir.exists() and any(snapshots_dir.iterdir())
        if not has_snapshots:
            shutil.rmtree(repo_dir, ignore_errors=True)
    return removed


class DownloadRegistry:
    """Thread-safe registry tracking active subprocesses and paused HF downloads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active: dict[str, dict[str, Any]] = {}
        self._paused: dict[str, dict[str, Any]] = {}

    def register_active(
        self,
        repo_id: str,
        *,
        initial_snapshot: dict[str, Any],
        resume_spec: dict[str, Any],
        hf_home: Path,
        job_id: str | None = None,
    ) -> object:
        """Register an active download and clear any matching paused entry."""
        token = object()
        with self._lock:
            self._paused.pop(repo_id, None)
            self._active[repo_id] = {
                "token": token,
                "repo_id": repo_id,
                "proc": None,
                "cancel_reason": None,
                "latest_snapshot": dict(initial_snapshot),
                "resume_spec": copy.deepcopy(resume_spec),
                "hf_home": hf_home,
                "job_id": job_id,
            }
        return token

    def attach_job_id(self, repo_id: str, job_id: str) -> None:
        """Associate a PriorityJobQueue job_id with an active download entry."""
        with self._lock:
            entry = self._active.get(repo_id)
            if entry is not None:
                entry["job_id"] = job_id

    def attach_process(self, repo_id: str, proc: asyncio.subprocess.Process) -> None:
        """Attach subprocess handle and terminate immediately if already paused/cancelled."""
        should_kill = False
        with self._lock:
            entry = self._active.get(repo_id)
            if entry is None:
                should_kill = True
            else:
                entry["proc"] = proc
                if entry.get("cancel_reason") in {"pause", "cancel"}:
                    should_kill = True
        if should_kill:
            with contextlib.suppress(ProcessLookupError):
                proc.terminate()

    def update_snapshot(self, repo_id: str, snapshot: dict[str, Any]) -> None:
        """Update latest known download progress payload for an active repo."""
        with self._lock:
            entry = self._active.get(repo_id)
            if entry is not None and entry.get("cancel_reason") is None:
                entry["latest_snapshot"] = dict(snapshot)

    def get_cancel_reason(self, repo_id: str) -> str | None:
        """Return `'pause'`, `'cancel'`, or None for an active download."""
        with self._lock:
            entry = self._active.get(repo_id)
            return str(entry["cancel_reason"]) if entry and entry.get("cancel_reason") else None

    def unregister_active(self, repo_id: str, token: object | None = None) -> str | None:
        """Remove an active download entry matching `token` and return its cancel_reason."""
        with self._lock:
            entry = self._active.get(repo_id)
            if entry is None:
                return None
            if token is not None and entry.get("token") is not token:
                return None
            self._active.pop(repo_id, None)
            reason = entry.get("cancel_reason")
            return str(reason) if reason else None

    def is_active(self, repo_id: str) -> bool:
        with self._lock:
            return repo_id in self._active

    def is_paused(self, repo_id: str) -> bool:
        with self._lock:
            return repo_id in self._paused

    def list_downloads(self) -> list[dict[str, Any]]:
        """Return snapshots for all currently paused and active downloads.

        A paused or cancelled job stays registered until it unwinds, so skip it here.
        """
        with self._lock:
            paused = [dict(v["snapshot"]) for v in self._paused.values()]
            active = [
                dict(v["latest_snapshot"])
                for v in self._active.values()
                if v.get("cancel_reason") is None
            ]
            return active + paused

    def get_resume_spec(self, repo_id: str) -> dict[str, Any] | None:
        """Return a deep copy of the stored resume specification for a paused download."""
        with self._lock:
            paused = self._paused.get(repo_id)
            if paused is None:
                return None
            return copy.deepcopy(paused["resume_spec"])

    def mark_resumed(self, repo_id: str) -> None:
        """Remove a paused download record after resume starts."""
        with self._lock:
            self._paused.pop(repo_id, None)

    async def pause(
        self,
        repo_id: str,
        *,
        event_bus: EventBus | None = None,
        queue: PriorityJobQueue | None = None,
    ) -> dict[str, Any] | None:
        """Signal pause, terminate subprocess, preserve incomplete blobs, and emit paused snapshot."""
        proc: asyncio.subprocess.Process | None = None
        job_id: str | None = None
        paused_snap: dict[str, Any] | None = None
        with self._lock:
            entry = self._active.get(repo_id)
            if entry is None:
                paused = self._paused.get(repo_id)
                return dict(paused["snapshot"]) if paused is not None else None
            entry["cancel_reason"] = "pause"
            proc = entry.get("proc")
            job_id = entry.get("job_id")
            paused_snap = {
                **entry["latest_snapshot"],
                "status": "paused",
                "speed_bytes_per_sec": 0.0,
            }
            self._paused[repo_id] = {
                "repo_id": repo_id,
                "snapshot": paused_snap,
                "resume_spec": copy.deepcopy(entry["resume_spec"]),
                "hf_home": entry["hf_home"],
            }
        if proc is not None:
            with contextlib.suppress(ProcessLookupError):
                proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                with contextlib.suppress(Exception):
                    await proc.wait()
        if queue is not None and job_id:
            queue.cancel(job_id)
            await asyncio.sleep(0)
        if event_bus is not None and paused_snap is not None:
            event_bus.publish("download.progress", paused_snap)
        return dict(paused_snap)

    async def cancel(
        self,
        repo_id: str,
        *,
        hf_home: Path | None = None,
        event_bus: EventBus | None = None,
        queue: PriorityJobQueue | None = None,
    ) -> dict[str, Any] | None:
        """Terminate download, remove partial `.incomplete` files, and emit cancelled status."""
        proc: asyncio.subprocess.Process | None = None
        job_id: str | None = None
        target_hf_home: Path | None = hf_home
        snapshot_meta: dict[str, Any] = {}
        found = False
        with self._lock:
            entry = self._active.get(repo_id)
            if entry is not None:
                found = True
                entry["cancel_reason"] = "cancel"
                proc = entry.get("proc")
                job_id = entry.get("job_id")
                target_hf_home = entry.get("hf_home") or hf_home
                snapshot_meta = dict(entry.get("latest_snapshot") or {})
            paused = self._paused.pop(repo_id, None)
            if paused is not None:
                found = True
                target_hf_home = paused.get("hf_home") or target_hf_home
                if not snapshot_meta:
                    snapshot_meta = dict(paused.get("snapshot") or {})

        if not found:
            return None

        if proc is not None:
            with contextlib.suppress(ProcessLookupError):
                proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                with contextlib.suppress(Exception):
                    await proc.wait()

        if queue is not None and job_id:
            queue.cancel(job_id)

        removed_files = 0
        if target_hf_home is not None:
            removed_files = await asyncio.to_thread(
                cleanup_incomplete_hf_cache, target_hf_home, repo_id
            )

        cancelled_payload: dict[str, Any] = {
            **{
                k: snapshot_meta[k]
                for k in ("bundle_id", "bundle_name", "bundle_step", "bundle_total", "revision_sha")
                if k in snapshot_meta
            },
            "repo_id": repo_id,
            "status": "cancelled",
            "progress": 0.0,
            "downloaded_bytes": 0,
            "total_bytes": int(snapshot_meta.get("total_bytes") or 0),
            "speed_bytes_per_sec": 0.0,
        }
        if event_bus is not None:
            event_bus.publish("download.progress", cancelled_payload)

        return {
            "repo_id": repo_id,
            "status": "cancelled",
            "removed_files": removed_files,
        }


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
        on_snapshot: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self._repo_id = repo_id
        self._revision_sha = revision_sha
        self._estimated_total_bytes = max(0, int(estimated_total_bytes))
        self._event_bus = event_bus
        self._loop = loop
        self._bundle_meta = dict(bundle_meta) if bundle_meta else {}
        self._on_snapshot = on_snapshot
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
        self._last_payload: dict[str, Any] = {
            **self._bundle_meta,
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

    def last_payload(self) -> dict[str, Any]:
        """Return the latest merged download progress snapshot."""
        with self._lock:
            return dict(self._last_payload)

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
        with self._lock:
            self._last_payload = dict(payload)
        if self._on_snapshot is not None:
            self._on_snapshot(payload)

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

            snapshot_payload = {
                **self._bundle_meta,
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
            self._last_payload = dict(snapshot_payload)
            if self._on_snapshot is not None:
                self._on_snapshot(snapshot_payload)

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


def _make_progress_tqdm_class(
    tracker: _DownloadProgressTracker,
    cancel_reason_fn: Callable[[], str | None] | None = None,
) -> type[StdTqdm]:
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
            if cancel_reason_fn is not None:
                reason = cancel_reason_fn()
                if reason is not None:
                    raise _DownloadInterrupted(reason)
            res = super().update(n)
            tracker.on_bar_update(
                self._bar_kind,
                float(self.n or 0),
                float(self.total or 0),
                bar_id=self._bar_id,
            )
            return res

        def refresh(self, *args: Any, **kwargs: Any) -> None:
            if cancel_reason_fn is not None:
                reason = cancel_reason_fn()
                if reason is not None:
                    raise _DownloadInterrupted(reason)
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


async def _run_snapshot_subprocess(
    *,
    repo_id: str,
    revision: str,
    cache_dir: str,
    token: str | None,
    allow_patterns: list[str] | None,
    disable_xet: bool,
    tracker: _DownloadProgressTracker,
    stall_timeout_sec: float,
    downloads: DownloadRegistry | None,
) -> str:
    """Run `app.hf.download_worker` in an interruptible subprocess and stream bar updates."""
    engine_root = str(Path(__file__).resolve().parents[2])
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "app.hf.download_worker",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=engine_root,
    )
    if downloads is not None:
        downloads.attach_process(repo_id, proc)

    job_payload = json.dumps(
        {
            "repo_id": repo_id,
            "revision": revision,
            "cache_dir": cache_dir,
            "token": token,
            "allow_patterns": allow_patterns,
            "disable_xet": disable_xet,
        }
    ).encode("utf-8")

    assert proc.stdin is not None
    assert proc.stdout is not None
    assert proc.stderr is not None
    proc.stdin.write(job_payload + b"\n")
    await proc.stdin.drain()
    proc.stdin.close()

    stderr_task: asyncio.Task[bytes] = asyncio.create_task(proc.stderr.read())
    poll_interval = min(5.0, max(0.05, stall_timeout_sec / 4.0))
    local_path: str | None = None
    worker_error: dict[str, Any] | None = None

    try:
        while True:
            if downloads is not None:
                reason = downloads.get_cancel_reason(repo_id)
                if reason is not None:
                    raise asyncio.CancelledError(reason)

            try:
                raw_line = await asyncio.wait_for(
                    proc.stdout.readline(),
                    timeout=poll_interval,
                )
            except TimeoutError:
                if downloads is not None:
                    reason = downloads.get_cancel_reason(repo_id)
                    if reason is not None:
                        raise asyncio.CancelledError(reason) from None
                if tracker.idle_seconds() >= stall_timeout_sec:
                    raise TimeoutError(
                        f"Download stalled with no progress for {int(stall_timeout_sec)}s"
                    ) from None
                continue

            if not raw_line:
                break

            try:
                msg = json.loads(raw_line.decode("utf-8", errors="replace").strip())
            except json.JSONDecodeError:
                continue

            msg_type = msg.get("type")
            if msg_type == "bar":
                tracker.on_bar_update(
                    str(msg.get("bar_kind", "transfer")),
                    float(msg.get("n", 0) or 0),
                    float(msg.get("total", 0) or 0),
                    bar_id=int(msg["bar_id"]) if msg.get("bar_id") is not None else None,
                )
            elif msg_type == "done":
                local_path = str(msg.get("local_path") or "")
            elif msg_type == "error":
                worker_error = msg

        returncode = await proc.wait()
        stderr_bytes = await stderr_task
    finally:
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                with contextlib.suppress(Exception):
                    await proc.wait()
        if not stderr_task.done():
            stderr_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await stderr_task

    if downloads is not None:
        reason = downloads.get_cancel_reason(repo_id)
        if reason is not None:
            raise asyncio.CancelledError(reason)

    if local_path:
        return local_path
    if worker_error is not None:
        raise _SubprocessWorkerError(
            str(worker_error.get("error") or "Download worker failed"),
            status_code=worker_error.get("status_code"),
            error_type=worker_error.get("error_type"),
        )
    stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
    raise RuntimeError(
        f"Download worker exited with code {returncode}"
        + (f": {stderr_text[:500]}" if stderr_text else "")
    )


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
    downloads: DownloadRegistry | None = None,
    resume_spec: dict[str, Any] | None = None,
    job_id: str | None = None,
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
        on_snapshot=(
            (lambda snap: downloads.update_snapshot(inspect_res.repo_id, snap))
            if downloads is not None
            else None
        ),
    )

    active_token: object | None = None
    if downloads is not None:
        effective_resume_spec = resume_spec or {
            "kind": "single",
            "repo_id": inspect_res.repo_id,
            "driver_override": driver_override,
            "trust_remote_code_approved": trust_remote_code_approved,
            "hf_token": hf_token,
        }
        active_token = downloads.register_active(
            inspect_res.repo_id,
            initial_snapshot=tracker.last_payload(),
            resume_spec=effective_resume_spec,
            hf_home=settings.hf_home,
            job_id=job_id,
        )

    tracker.emit_initial()
    stall_timeout = float(
        os.environ.get("VOICE_STUDIO_DOWNLOAD_STALL_TIMEOUT_SEC", "90") or 90
    )

    catalog_entry = find_catalog_entry(inspect_res.repo_id)
    allow_patterns = catalog_entry.allow_patterns if catalog_entry else None
    cancel_reason_fn = (
        (lambda: downloads.get_cancel_reason(inspect_res.repo_id))
        if downloads is not None
        else None
    )

    def _invoke_snapshot() -> str:
        snapshot_kwargs: dict[str, Any] = {
            "repo_id": inspect_res.repo_id,
            "revision": inspect_res.revision_sha,
            "cache_dir": str(settings.hf_home),
            "token": hf_token or settings.hf_token,
            "max_workers": 4,
            "etag_timeout": 20.0,
            "tqdm_class": _make_progress_tqdm_class(tracker, cancel_reason_fn=cancel_reason_fn),
        }
        if allow_patterns:
            snapshot_kwargs["allow_patterns"] = allow_patterns
        return str(snapshot_download(**snapshot_kwargs))

    def _invoke_http_fallback() -> str:
        with _disable_xet_temporarily():
            return _invoke_snapshot()

    async def _execute_attempt(*, fallback_http: bool) -> str:
        if downloads is not None and downloads.get_cancel_reason(inspect_res.repo_id):
            raise asyncio.CancelledError(downloads.get_cancel_reason(inspect_res.repo_id))
        use_subprocess = snapshot_download is _ORIG_SNAPSHOT_DOWNLOAD
        if use_subprocess:
            return await _run_snapshot_subprocess(
                repo_id=inspect_res.repo_id,
                revision=inspect_res.revision_sha,
                cache_dir=str(settings.hf_home),
                token=hf_token or settings.hf_token,
                allow_patterns=allow_patterns,
                disable_xet=fallback_http or _env_xet_disabled(),
                tracker=tracker,
                stall_timeout_sec=stall_timeout,
                downloads=downloads,
            )
        fn = _invoke_http_fallback if fallback_http else _invoke_snapshot
        return await _run_snapshot_with_watchdog(fn, tracker, stall_timeout)

    try:
        try:
            local_path_str = await _execute_attempt(fallback_http=False)
        except _DownloadInterrupted as intr:
            raise asyncio.CancelledError(intr.reason) from intr
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if (
                _is_non_retryable_hf_error(exc)
                or _env_xet_disabled()
                or (downloads is not None and downloads.get_cancel_reason(inspect_res.repo_id))
            ):
                raise
            logger.warning(
                "Primary HF download attempt failed for %s (%s); retrying via HTTP fallback",
                inspect_res.repo_id,
                exc,
            )
            tracker.reset_for_fallback()
            try:
                local_path_str = await _execute_attempt(fallback_http=True)
            except _DownloadInterrupted as intr:
                raise asyncio.CancelledError(intr.reason) from intr

        if downloads is not None and downloads.get_cancel_reason(inspect_res.repo_id):
            raise asyncio.CancelledError(downloads.get_cancel_reason(inspect_res.repo_id))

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
                settings=settings,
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
            if downloads is not None and downloads.get_cancel_reason(inspect_res.repo_id):
                raise asyncio.CancelledError(downloads.get_cancel_reason(inspect_res.repo_id))
            driver_spec = load_driver_registry(settings).get(chosen_driver)
            if (
                driver_spec is not None
                and resolve_native_binary_for_driver(driver_spec, local_path, settings) is None
                and not provisioner.is_env_ready(driver_spec)
            ):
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
    except asyncio.CancelledError:
        tracker.close()
        reason = downloads.get_cancel_reason(inspect_res.repo_id) if downloads is not None else None
        if reason == "pause":
            if downloads is not None and not downloads.is_paused(inspect_res.repo_id):
                await downloads.pause(inspect_res.repo_id, event_bus=event_bus)
            elif downloads is None:
                snap = tracker.last_payload()
                snap["status"] = "paused"
                snap["speed_bytes_per_sec"] = 0.0
                event_bus.publish("download.progress", snap)
        else:
            await asyncio.to_thread(
                cleanup_incomplete_hf_cache, settings.hf_home, inspect_res.repo_id
            )
            if reason is None:
                snap = tracker.last_payload()
                event_bus.publish(
                    "download.progress",
                    {
                        **(bundle_meta or {}),
                        "repo_id": inspect_res.repo_id,
                        "revision_sha": inspect_res.revision_sha,
                        "status": "cancelled",
                        "progress": 0.0,
                        "downloaded_bytes": 0,
                        "total_bytes": int(snap.get("total_bytes") or 0),
                        "speed_bytes_per_sec": 0.0,
                    },
                )
        raise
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
        if downloads is not None:
            downloads.unregister_active(inspect_res.repo_id, token=active_token)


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
    downloads: DownloadRegistry | None = None,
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

    job_id_ref: list[str] = []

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
            downloads=downloads,
            job_id=job_id_ref[0] if job_id_ref else None,
        )

    job_state, future = queue.submit_background(
        "hf_install",
        _run_download,
        meta={"repo_id": inspect_res.repo_id},
        dedupe_key=f"hf_install:{inspect_res.repo_id.lower()}",
    )
    job_id_ref.append(job_state.id)
    if downloads is not None:
        downloads.attach_job_id(inspect_res.repo_id, job_state.id)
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
    downloads: DownloadRegistry | None = None,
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
    job_id_ref: list[str] = []

    async def _run_bundle() -> dict[str, Any]:
        installed_models: list[dict[str, Any]] = []
        bundle_resume_spec = {
            "kind": "bundle",
            "plan": copy.deepcopy(plan),
            "bundle_id": bundle_id,
            "bundle_name": bundle_name,
            "trust_remote_code_approved": trust_remote_code_approved,
            "hf_token": hf_token,
        }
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
                downloads=downloads,
                resume_spec=bundle_resume_spec,
                job_id=job_id_ref[0] if job_id_ref else None,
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
    job_id_ref.append(job_state.id)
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
    settings: Settings | None = None,
) -> ModelRecord:
    await unmark_repo_dismissed(session, inspect_res.repo_id)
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

    await session.flush()
    if settings is not None and task_type == "tts":
        await sync_model_preset_voices(session=session, record=record, settings=settings, pool=None)
    await session.commit()
    await session.refresh(record)
    return record


async def _load_dismissed_repos(session: AsyncSession) -> list[str]:
    row = await session.get(SettingRecord, DISMISSED_HF_REPOS_SETTING_KEY)
    if row is None or not row.value_json:
        return []
    try:
        parsed = json.loads(row.value_json)
        if isinstance(parsed, list):
            return [str(item) for item in parsed if isinstance(item, str) and item.strip()]
    except (ValueError, TypeError):
        pass
    return []


async def mark_repo_dismissed(session: AsyncSession, repo_id: str) -> None:
    """Record a deleted repo ID so startup cache scan does not immediately re-import it."""
    variants = repo_id_variants(repo_id)
    if not variants:
        return
    current = await _load_dismissed_repos(session)
    existing_lower = {item.lower() for item in current}
    updated = list(current)
    entry = find_catalog_entry(repo_id)
    canonical = entry.repo_id if entry is not None else repo_id.strip()
    if canonical.lower() not in existing_lower:
        updated.append(canonical)
    if repo_id.strip().lower() not in existing_lower and repo_id.strip().lower() != canonical.lower():
        updated.append(repo_id.strip())
    serialized = json.dumps(updated)
    row = await session.get(SettingRecord, DISMISSED_HF_REPOS_SETTING_KEY)
    if row is None:
        session.add(SettingRecord(key=DISMISSED_HF_REPOS_SETTING_KEY, value_json=serialized))
    else:
        row.value_json = serialized


async def unmark_repo_dismissed(session: AsyncSession, repo_id: str) -> None:
    """Clear any dismissed-cache markers matching `repo_id` or its aliases."""
    variants = repo_id_variants(repo_id)
    if not variants:
        return
    current = await _load_dismissed_repos(session)
    if not current:
        return
    filtered = [item for item in current if not (repo_id_variants(item) & variants)]
    if len(filtered) != len(current):
        row = await session.get(SettingRecord, DISMISSED_HF_REPOS_SETTING_KEY)
        if row is not None:
            row.value_json = json.dumps(filtered)


def _resolve_snapshot_dir(model_dir: Path) -> tuple[Path | None, str]:
    snapshots_dir = model_dir / "snapshots"
    if not snapshots_dir.is_dir():
        return None, "main"
    ref_main = model_dir / "refs" / "main"
    if ref_main.is_file():
        with contextlib.suppress(OSError):
            sha = ref_main.read_text(encoding="utf-8").strip()
            candidate = snapshots_dir / sha
            if sha and candidate.is_dir() and any(candidate.iterdir()):
                return candidate, sha

    subdirs = [d for d in snapshots_dir.iterdir() if d.is_dir() and any(d.iterdir())]
    if not subdirs:
        return None, "main"
    newest = max(subdirs, key=lambda d: d.stat().st_mtime)
    return newest, newest.name


def _is_within_dir(path: Path, parent: Path) -> bool:
    """Return True if `path` is equal to or nested inside `parent`."""
    try:
        resolved_path = path.resolve()
        resolved_parent = parent.resolve()
    except OSError:
        resolved_path = path
        resolved_parent = parent
    return resolved_path == resolved_parent or resolved_parent in resolved_path.parents


def _collect_snapshot_files(snapshot_dir: Path) -> list[str]:
    """Collect visible file paths relative to a cached snapshot directory."""
    filenames: list[str] = []
    for file_path in snapshot_dir.rglob("*"):
        if not file_path.is_file():
            continue
        if any(part.startswith(".") for part in file_path.relative_to(snapshot_dir).parts):
            continue
        filenames.append(file_path.relative_to(snapshot_dir).as_posix())
    return filenames


def _validate_snapshot_weights(snapshot_dir: Path, filenames: list[str]) -> tuple[bool, str | None]:
    """Verify a cached snapshot holds non-empty weights and complete index shards."""
    if not filenames:
        return False, "empty_snapshot"

    has_real_weight = False
    for rel in filenames:
        lowered = rel.lower()
        basename = Path(lowered).name
        if basename in NON_WEIGHT_AUX_FILENAMES or basename.startswith("rng_state"):
            continue
        if not lowered.endswith(CACHE_WEIGHT_EXTENSIONS):
            continue
        try:
            if (snapshot_dir / rel).stat().st_size > 0:
                has_real_weight = True
                break
        except OSError:
            continue

    if not has_real_weight:
        return False, "missing_weights"

    for rel in filenames:
        lowered = rel.lower()
        if not lowered.endswith((".safetensors.index.json", ".bin.index.json")):
            continue
        index_path = snapshot_dir / rel
        try:
            data = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False, "incomplete_shards"
        if not isinstance(data, dict) or not isinstance(data.get("weight_map"), dict):
            continue
        shards = {
            str(val) for val in data["weight_map"].values() if isinstance(val, str) and val.strip()
        }
        for shard in shards:
            shard_path = index_path.parent / shard
            try:
                if not shard_path.is_file() or shard_path.stat().st_size <= 0:
                    return False, "incomplete_shards"
            except OSError:
                return False, "incomplete_shards"

    return True, None


def _inspect_local_snapshot_sync(
    *,
    raw_repo_id: str,
    snapshot_dir: Path,
    revision_sha: str,
    hardware: HardwareProfile,
    available_drivers: set[str],
) -> tuple[dict[str, Any] | None, str | None]:
    """Validate weights, supported task/driver/architecture, and hardware compatibility locally."""
    catalog_entry = find_catalog_entry(raw_repo_id)
    canonical_repo_id = catalog_entry.repo_id if catalog_entry is not None else raw_repo_id

    filenames = _collect_snapshot_files(snapshot_dir)
    valid_weights, weight_reason = _validate_snapshot_weights(snapshot_dir, filenames)
    if not valid_weights:
        return None, weight_reason

    config_data: dict[str, Any] = {}
    cfg_path = snapshot_dir / "config.json"
    if cfg_path.is_file():
        with contextlib.suppress(OSError, ValueError):
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                config_data = loaded

    size_bytes = _dir_size_bytes(snapshot_dir)
    if catalog_entry is not None:
        task_type = catalog_entry.task_type
        driver_id = catalog_entry.recommended_driver
        capabilities: dict[str, Any] = {c: True for c in catalog_entry.capabilities}
        tags = list(catalog_entry.tags)
        required_accelerators: list[str] | None = list(catalog_entry.required_accelerators)
        excluded_os: list[str] | None = list(catalog_entry.excluded_os)
        est_ram = catalog_entry.estimated_ram_bytes
    else:
        if is_auxiliary_audio_repo(canonical_repo_id):
            return None, "auxiliary_repo"
        classified = _classify_task(canonical_repo_id, None, [], config_data)
        if classified not in {"tts", "stt", "music", "stem", "svc"}:
            return None, "unsupported_task"
        task_type = classified
        driver_id, _ = _select_driver(canonical_repo_id, filenames, [], config_data, hardware)
        if driver_id == "onnx-gguf":
            return None, "unsupported_driver"
        if driver_id == "transformers" and not is_supported_transformers_config(
            task_type, config_data
        ):
            return None, "unsupported_architecture"
        if driver_id == "mlx-audio" and not is_supported_mlx_audio_config(config_data):
            return None, "unsupported_architecture"
        capabilities = {}
        tags = []
        required_accelerators = None
        excluded_os = None
        est_ram = estimate_ram_from_metadata(canonical_repo_id, tags, size_bytes)

    if available_drivers and driver_id not in available_drivers:
        return None, "missing_driver"

    compat = evaluate_compatibility(
        repo_id=canonical_repo_id,
        task_type=task_type,
        pipeline_tag=_pipeline_tag_for_task(task_type),
        tags=tags,
        driver=driver_id,
        estimated_ram_bytes=est_ram,
        hardware=hardware,
        required_accelerators=required_accelerators,
        excluded_os=excluded_os,
    )
    if not compat.compatible:
        return None, compat.reason_code

    security = _build_security_report(filenames, config_data)
    meta_json = json.dumps(
        {
            "pipeline_tag": None,
            "capabilities": capabilities,
            "security": security.model_dump(),
            "discovered_from_cache": True,
        }
    )
    return (
        {
            "hf_repo_id": canonical_repo_id,
            "revision_sha": revision_sha,
            "task_type": task_type,
            "driver_id": driver_id,
            "local_path": str(snapshot_dir),
            "size_bytes": size_bytes,
            "trust_remote_code_approved": False,
            "metadata_json": meta_json,
        },
        None,
    )


def _scan_hf_cache_candidates_sync(
    *,
    hf_home: Path,
    hardware: HardwareProfile,
    known_repos: set[str],
    known_paths: set[str],
    dismissed: set[str],
    available_drivers: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Scan direct `hf_home/models--*` caches (excluding `hub/`) for valid runnable models."""
    if not hf_home.is_dir():
        return [], []

    try:
        entries = sorted(hf_home.iterdir(), key=lambda p: p.name.lower())
    except OSError:
        return [], []

    drivers = available_drivers or set()
    discovered: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    seen_variants: set[str] = set(known_repos)

    for model_dir in entries:
        if not model_dir.is_dir() or not model_dir.name.startswith("models--"):
            continue
        parts = model_dir.name[len("models--") :].split("--", 1)
        if len(parts) != 2 or not parts[0] or not parts[1]:
            continue
        raw_repo_id = f"{parts[0]}/{parts[1]}"
        catalog_entry = find_catalog_entry(raw_repo_id)
        canonical_repo_id = catalog_entry.repo_id if catalog_entry is not None else raw_repo_id
        variants = repo_id_variants(raw_repo_id) | repo_id_variants(canonical_repo_id)
        if (variants & seen_variants) or (variants & dismissed):
            continue

        blobs_dir = model_dir / "blobs"
        if blobs_dir.is_dir() and any(blobs_dir.glob("*.incomplete")):
            skipped.append({"repo_id": canonical_repo_id, "reason": "incomplete_download"})
            continue

        snapshot_dir, revision_sha = _resolve_snapshot_dir(model_dir)
        if snapshot_dir is None:
            skipped.append({"repo_id": canonical_repo_id, "reason": "empty_snapshot"})
            continue
        try:
            resolved_snap = str(snapshot_dir.resolve())
        except OSError:
            resolved_snap = str(snapshot_dir)
        if resolved_snap in known_paths:
            continue

        cand, reason = _inspect_local_snapshot_sync(
            raw_repo_id=raw_repo_id,
            snapshot_dir=snapshot_dir,
            revision_sha=revision_sha,
            hardware=hardware,
            available_drivers=drivers,
        )
        if cand is None:
            skipped.append({"repo_id": canonical_repo_id, "reason": reason or "unsupported"})
            continue

        cand["_variants"] = variants
        cand["_resolved_path"] = resolved_snap
        discovered.append(cand)
        seen_variants.update(variants)
        known_paths.add(resolved_snap)

    return discovered, skipped


def _scan_and_reconcile_fs_sync(
    *,
    hf_home: Path,
    hardware: HardwareProfile,
    available_drivers: set[str],
    existing_rows: list[dict[str, Any]],
    dismissed: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]], list[dict[str, str]]]:
    """Validate existing DB cache records against `hf_home` and discover new valid snapshots."""
    all_valid, _ = _scan_hf_cache_candidates_sync(
        hf_home=hf_home,
        hardware=hardware,
        known_repos=set(),
        known_paths=set(),
        dismissed=set(),
        available_drivers=available_drivers,
    )
    valid_by_variant: dict[str, dict[str, Any]] = {}
    for cand in all_valid:
        for variant in cand.get("_variants", set()):
            valid_by_variant.setdefault(variant, cand)

    retained_repos: set[str] = set()
    retained_paths: set[str] = set()
    repairs: list[dict[str, Any]] = []
    prunes: list[dict[str, str]] = []

    for row in existing_rows:
        row_variants = repo_id_variants(row["hf_repo_id"])
        row_path = Path(row["local_path"])
        is_from_hub = _is_within_dir(row_path, hf_home / "hub")
        is_cache_imported = bool(row["is_cache_imported"])

        invalid_reason: str | None = None
        if is_from_hub:
            invalid_reason = "hub_cache_excluded"
        elif is_cache_imported:
            if not row_path.is_dir():
                invalid_reason = "missing_path"
            else:
                if row_path.parent.name == "snapshots":
                    blobs_dir = row_path.parent.parent / "blobs"
                    if blobs_dir.is_dir() and any(blobs_dir.glob("*.incomplete")):
                        invalid_reason = "incomplete_download"
                if invalid_reason is None:
                    checked, reason = _inspect_local_snapshot_sync(
                        raw_repo_id=row["hf_repo_id"],
                        snapshot_dir=row_path,
                        revision_sha=row["revision_sha"],
                        hardware=hardware,
                        available_drivers=available_drivers,
                    )
                    if checked is None:
                        invalid_reason = reason or "invalid_cache"

        if invalid_reason is None:
            retained_repos.update(row_variants)
            retained_paths.add(row["resolved_path"])
            continue

        replacement = next(
            (
                valid_by_variant[v]
                for v in sorted(row_variants)
                if v in valid_by_variant
                and valid_by_variant[v]["_resolved_path"] not in retained_paths
                and not (valid_by_variant[v]["_variants"] & retained_repos)
            ),
            None,
        )
        if replacement is not None:
            repairs.append({"row_id": row["id"], "candidate": replacement})
            retained_repos.update(replacement["_variants"])
            retained_paths.add(replacement["_resolved_path"])
        else:
            prunes.append(
                {
                    "id": row["id"],
                    "hf_repo_id": row["hf_repo_id"],
                    "reason": invalid_reason,
                }
            )

    new_candidates, skipped = _scan_hf_cache_candidates_sync(
        hf_home=hf_home,
        hardware=hardware,
        known_repos=set(retained_repos),
        known_paths=set(retained_paths),
        dismissed=dismissed,
        available_drivers=available_drivers,
    )
    for item in [*repairs, *new_candidates]:
        cand = item.get("candidate", item)
        cand.pop("_variants", None)
        cand.pop("_resolved_path", None)
    return new_candidates, repairs, prunes, skipped


async def sync_local_hf_cache_report(
    *,
    settings: Settings,
    db: Database,
    hardware: HardwareProfile,
    respect_dismissed: bool = True,
) -> dict[str, Any]:
    """Scan local `HF_HOME` snapshots, clean broken hub records, and register valid models."""
    available_drivers = set(load_driver_registry(settings).keys())

    async with db.session_factory() as session:
        rows = list((await session.execute(select(ModelRecord))).scalars().all())
        existing_rows: list[dict[str, Any]] = []
        for row in rows:
            meta: dict[str, Any] = {}
            if row.metadata_json:
                with contextlib.suppress(ValueError, TypeError):
                    parsed = json.loads(row.metadata_json)
                    if isinstance(parsed, dict):
                        meta = parsed
            try:
                resolved_path = str(Path(row.local_path).resolve())
            except OSError:
                resolved_path = row.local_path
            existing_rows.append(
                {
                    "id": row.id,
                    "hf_repo_id": row.hf_repo_id,
                    "revision_sha": row.revision_sha,
                    "local_path": row.local_path,
                    "resolved_path": resolved_path,
                    "is_cache_imported": bool(meta.get("discovered_from_cache")),
                }
            )

        dismissed: set[str] = set()
        if respect_dismissed:
            for item in await _load_dismissed_repos(session):
                dismissed.update(repo_id_variants(item))

    candidates, repairs, pruned, skipped = await asyncio.to_thread(
        _scan_and_reconcile_fs_sync,
        hf_home=settings.hf_home,
        hardware=hardware,
        available_drivers=available_drivers,
        existing_rows=existing_rows,
        dismissed=dismissed,
    )

    registered: list[dict[str, Any]] = []
    repaired: list[dict[str, Any]] = []
    if candidates or repairs or pruned:
        async with db.session_factory() as session:
            for item in pruned:
                stale = await session.get(ModelRecord, item["id"])
                if stale is not None:
                    await cleanup_model_preset_assets(
                        session=session,
                        record=stale,
                        settings=settings,
                        pool=None,
                    )
                    await session.delete(stale)

            for item in repairs:
                target = await session.get(ModelRecord, item["row_id"])
                cand = item["candidate"]
                if target is None:
                    continue
                target.hf_repo_id = cand["hf_repo_id"]
                target.revision_sha = cand["revision_sha"]
                target.task_type = cand["task_type"]
                target.driver_id = cand["driver_id"]
                target.local_path = cand["local_path"]
                target.size_bytes = cand["size_bytes"]
                target.status = "ready"
                target.metadata_json = cand["metadata_json"]
                repaired.append(
                    {
                        "id": target.id,
                        "hf_repo_id": target.hf_repo_id,
                        "task_type": target.task_type,
                        "driver_id": target.driver_id,
                        "local_path": target.local_path,
                        "size_bytes": target.size_bytes,
                    }
                )

            new_records: list[ModelRecord] = []
            for cand in candidates:
                if not respect_dismissed:
                    await unmark_repo_dismissed(session, cand["hf_repo_id"])
                record = ModelRecord(
                    hf_repo_id=cand["hf_repo_id"],
                    revision_sha=cand["revision_sha"],
                    task_type=cand["task_type"],
                    driver_id=cand["driver_id"],
                    local_path=cand["local_path"],
                    size_bytes=cand["size_bytes"],
                    trust_remote_code_approved=cand["trust_remote_code_approved"],
                    status="ready",
                    metadata_json=cand["metadata_json"],
                )
                session.add(record)
                new_records.append(record)

            if new_records:
                await session.flush()
            for item in repairs:
                repaired_rec = await session.get(ModelRecord, item["row_id"])
                if repaired_rec is not None and repaired_rec.task_type == "tts":
                    await sync_model_preset_voices(
                        session=session, record=repaired_rec, settings=settings, pool=None
                    )
            for record in new_records:
                if record.task_type == "tts":
                    await sync_model_preset_voices(
                        session=session, record=record, settings=settings, pool=None
                    )
                registered.append(
                    {
                        "id": record.id,
                        "hf_repo_id": record.hf_repo_id,
                        "task_type": record.task_type,
                        "driver_id": record.driver_id,
                        "local_path": record.local_path,
                        "size_bytes": record.size_bytes,
                    }
                )
            await session.commit()

    return {
        "discovered": registered,
        "count": len(registered),
        "repaired": repaired,
        "repaired_count": len(repaired),
        "pruned": pruned,
        "pruned_count": len(pruned),
        "skipped": skipped,
        "skipped_count": len(skipped),
    }


async def sync_local_hf_cache(
    *,
    settings: Settings,
    db: Database,
    hardware: HardwareProfile,
    respect_dismissed: bool = True,
) -> list[dict[str, Any]]:
    """Scan local `HF_HOME` snapshots and register missing complete audio models in SQLite."""
    report = await sync_local_hf_cache_report(
        settings=settings,
        db=db,
        hardware=hardware,
        respect_dismissed=respect_dismissed,
    )
    return list(report["discovered"])
