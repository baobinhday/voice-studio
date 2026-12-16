"""Priority Job Queue (P0 Dictation > P1 Interactive > P2 Batch)."""

from __future__ import annotations

import asyncio
import contextlib
import itertools
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from .events import EventBus

JobPriority = Literal[0, 1, 2]


@dataclass(order=True)
class _QueuedItem:
    priority: int
    seq: int
    job_id: str = field(compare=False)
    coro_factory: Callable[[], Awaitable[dict[str, Any]]] = field(compare=False)
    future: asyncio.Future[dict[str, Any]] = field(compare=False)


@dataclass
class JobState:
    """In-memory snapshot of a queued, running, or completed job."""

    id: str
    job_type: str
    priority: int
    status: str = "queued"
    progress: float = 0.0
    error_message: str | None = None
    result: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "job_type": self.job_type,
            "priority": self.priority,
            "status": self.status,
            "progress": self.progress,
            "error_message": self.error_message,
            "result": self.result,
            "meta": self.meta,
            "created_at": self.created_at,
        }


class PriorityJobQueue:
    """Single-worker async priority queue preventing GPU/RAM contention."""

    def __init__(self, event_bus: EventBus) -> None:
        self._event_bus = event_bus
        self._queue: asyncio.PriorityQueue[_QueuedItem] = asyncio.PriorityQueue()
        self._seq = itertools.count()
        self._jobs: dict[str, JobState] = {}
        self._cancelled: set[str] = set()
        self._active_task: asyncio.Task[dict[str, Any]] | None = None
        self._active_job_id: str | None = None
        self._runner_task: asyncio.Task[None] | None = None

    def start(self) -> None:
        """Start the background queue worker loop."""
        if self._runner_task is None or self._runner_task.done():
            self._runner_task = asyncio.create_task(self._worker_loop(), name="priority-job-queue")

    async def stop(self) -> None:
        """Cancel active task and stop the worker loop gracefully."""
        if self._active_task and not self._active_task.done():
            self._active_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._active_task
        if self._runner_task and not self._runner_task.done():
            self._runner_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._runner_task

    def list_jobs(self) -> list[dict[str, Any]]:
        """Return recent jobs sorted newest first."""
        return [j.to_dict() for j in reversed(list(self._jobs.values()))]

    def get_job(self, job_id: str) -> JobState | None:
        return self._jobs.get(job_id)

    def submit(
        self,
        job_type: str,
        priority: JobPriority,
        coro_factory: Callable[[], Awaitable[dict[str, Any]]],
        meta: dict[str, Any] | None = None,
    ) -> tuple[JobState, asyncio.Future[dict[str, Any]]]:
        """Enqueue a job and return its state and completion future."""
        loop = asyncio.get_running_loop()
        job_id = str(uuid4())
        state = JobState(
            id=job_id,
            job_type=job_type,
            priority=priority,
            meta=dict(meta or {}),
        )
        self._jobs[job_id] = state
        future: asyncio.Future[dict[str, Any]] = loop.create_future()

        item = _QueuedItem(
            priority=priority,
            seq=next(self._seq),
            job_id=job_id,
            coro_factory=coro_factory,
            future=future,
        )
        self._queue.put_nowait(item)
        self._event_bus.publish("job.status", state.to_dict())
        return state, future

    def is_cancelled(self, job_id: str) -> bool:
        return job_id in self._cancelled

    def update_progress(
        self,
        job_id: str,
        progress: float,
        meta: dict[str, Any] | None = None,
    ) -> None:
        state = self._jobs.get(job_id)
        if state is None:
            return
        state.progress = max(0.0, min(1.0, progress))
        if meta:
            state.meta.update(meta)
        self._event_bus.publish("job.status", state.to_dict())

    def cancel(self, job_id: str) -> bool:
        """Mark a queued job cancelled or cancel the currently active task."""
        state = self._jobs.get(job_id)
        if state is None or state.status in {"completed", "failed", "cancelled"}:
            return False

        self._cancelled.add(job_id)
        if self._active_job_id == job_id and self._active_task and not self._active_task.done():
            self._active_task.cancel()
        else:
            state.status = "cancelled"
            self._event_bus.publish("job.status", state.to_dict())
        return True

    async def _worker_loop(self) -> None:
        while True:
            item = await self._queue.get()
            state = self._jobs[item.job_id]
            try:
                if item.job_id in self._cancelled:
                    state.status = "cancelled"
                    if not item.future.done():
                        item.future.cancel()
                    self._event_bus.publish("job.status", state.to_dict())
                    continue

                state.status = "running"
                self._active_job_id = item.job_id
                self._event_bus.publish("job.status", state.to_dict())

                self._active_task = asyncio.create_task(item.coro_factory())
                result = await self._active_task
                state.status = "completed"
                state.progress = 1.0
                state.result = result
                if not item.future.done():
                    item.future.set_result(result)
            except asyncio.CancelledError:
                state.status = "cancelled"
                if not item.future.done():
                    item.future.cancel()
            except Exception as exc:  # noqa: BLE001 - capture arbitrary job failure into JobState
                state.status = "failed"
                state.error_message = str(exc)
                if not item.future.done():
                    item.future.set_exception(exc)
            finally:
                self._active_job_id = None
                self._active_task = None
                self._event_bus.publish("job.status", state.to_dict())
                self._queue.task_done()
