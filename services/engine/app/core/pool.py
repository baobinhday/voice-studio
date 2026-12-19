"""Smart Dual-Slot LRU Model Pool (1 TTS + 1 STT; automatic Single-Slot < 16GB)."""

from __future__ import annotations

import asyncio
import contextlib
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import psutil

from ..config import Settings
from ..workers.manager import WorkerProcess, build_sanitized_env
from .events import EventBus

SlotMode = Literal["dual", "single"]
SlotTaskType = Literal["tts", "stt", "music", "stem", "svc"]


@dataclass
class LoadedSlot:
    """Represents a warm model worker occupying a pool slot."""

    model_id: str
    hf_repo_id: str
    task_type: SlotTaskType
    driver_id: str
    worker: WorkerProcess
    runtime_kind: Literal["python", "native"] = "python"
    pinned: bool = False
    loaded_at: float = field(default_factory=time.monotonic)
    last_used_at: float = field(default_factory=time.monotonic)
    chunks_processed: int = 0

    def rss_bytes(self) -> int:
        rss_fn = getattr(self.worker, "rss_bytes", None)
        return int(rss_fn()) if callable(rss_fn) else 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "hf_repo_id": self.hf_repo_id,
            "task_type": self.task_type,
            "driver_id": self.driver_id,
            "runtime": self.runtime_kind,
            "pinned": self.pinned,
            "rss_bytes": self.rss_bytes(),
            "idle_sec": round(time.monotonic() - self.last_used_at, 1),
        }


class ModelPool:
    """Manages warm isolated worker subprocesses with Dual/Single-Slot LRU eviction."""

    def __init__(
        self,
        settings: Settings,
        event_bus: EventBus,
        slot_mode: SlotMode,
        idle_unload_sec: int = 300,
    ) -> None:
        self._settings = settings
        self._event_bus = event_bus
        self._slot_mode: SlotMode = slot_mode
        self._idle_unload_sec = idle_unload_sec
        self._slots: dict[str, LoadedSlot] = {}
        self._lock = asyncio.Lock()
        self._reaper_task: asyncio.Task[None] | None = None

    @property
    def slot_mode(self) -> SlotMode:
        return self._slot_mode

    def start_reaper(self) -> None:
        if self._idle_unload_sec <= 0:
            return
        if self._reaper_task is None or self._reaper_task.done():
            self._reaper_task = asyncio.create_task(self._reaper_loop(), name="model-pool-reaper")

    async def stop(self) -> None:
        if self._reaper_task and not self._reaper_task.done():
            self._reaper_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._reaper_task
        await self.unload_all()

    def total_workers_rss_bytes(self) -> int:
        """Return total resident memory (bytes) summed across all active worker subprocesses."""
        return sum(slot.rss_bytes() for slot in self._slots.values())

    def status(self) -> dict[str, Any]:
        """Return current slot occupancy snapshot."""
        return {
            "slot_mode": self._slot_mode,
            "idle_unload_sec": self._idle_unload_sec,
            "total_workers_rss_bytes": self.total_workers_rss_bytes(),
            "slots": {key: slot.to_dict() for key, slot in self._slots.items()},
        }

    def get_loaded_worker(self, model_id: str) -> WorkerProcess | None:
        """Return the live worker subprocess if model_id is currently loaded, without loading."""
        for slot in self._slots.values():
            if slot.model_id == model_id and slot.worker.is_alive:
                return slot.worker
        return None

    def _should_evict_other_slots(
        self,
        *,
        task_type: SlotTaskType,
        estimated_ram_bytes: int,
        exclusive: bool,
    ) -> bool:
        """Decide whether all other warm slots must be evicted to protect RAM/VRAM."""
        if exclusive or task_type == "music":
            return True
        vm = psutil.virtual_memory()
        if task_type in {"stem", "svc"}:
            min_headroom = max(estimated_ram_bytes + 2 * 1024**3, 8 * 1024**3)
            return float(vm.percent) >= 80.0 or int(vm.available) < min_headroom
        if estimated_ram_bytes > 0:
            return int(vm.available) < (estimated_ram_bytes + 1 * 1024**3)
        return False

    async def _evict_for_ram_pressure_unlocked(
        self,
        *,
        keep_key: str | None,
        required_headroom_bytes: int,
        ram_percent_limit: float = 82.0,
    ) -> bool:
        """Evict unpinned LRU (heaviest RSS tie-break) slots until RAM headroom is restored."""
        evicted_any = False
        estimated_reclaimed = 0
        while True:
            vm = psutil.virtual_memory()
            projected_avail = int(vm.available) + estimated_reclaimed
            under_percent_pressure = float(vm.percent) >= ram_percent_limit
            under_headroom_pressure = (
                required_headroom_bytes > 0 and projected_avail < required_headroom_bytes
            )
            if not under_percent_pressure and not under_headroom_pressure:
                break
            if evicted_any and not under_headroom_pressure and estimated_reclaimed > 0:
                # Re-check avoids wiping pinned slots when psutil is statically mocked in tests.
                total = max(int(getattr(vm, "total", 0) or 0), 1)
                if ((float(vm.percent) / 100.0) * total - estimated_reclaimed) / total * 100.0 < ram_percent_limit:
                    break

            candidates = [
                (key, slot) for key, slot in self._slots.items() if key != keep_key
            ]
            if not candidates:
                break
            # Prefer evicting unpinned, least-recently-used, heaviest-RSS workers first.
            victim_key, victim_slot = min(
                candidates,
                key=lambda item: (item[1].pinned, item[1].last_used_at, -item[1].rss_bytes()),
            )
            estimated_reclaimed += max(victim_slot.rss_bytes(), 1)
            await self._evict_slot_unlocked(victim_key)
            evicted_any = True
        return evicted_any

    async def acquire(
        self,
        *,
        model_id: str,
        hf_repo_id: str,
        task_type: SlotTaskType,
        driver_id: str,
        model_dir: str,
        device: str,
        python_exe: Path | None = None,
        adapter_path: Path | None = None,
        native_binary: Path | None = None,
        runtime_kind: Literal["python", "native"] = "python",
        pinned: bool = False,
        config: dict[str, Any] | None = None,
        extra_pythonpath: Path | None = None,
        exclusive: bool = False,
        estimated_ram_bytes: int = 0,
    ) -> WorkerProcess:
        """Acquire a loaded worker for the requested model, evicting LRU or tight-RAM slots."""
        evict_others = self._should_evict_other_slots(
            task_type=task_type,
            estimated_ram_bytes=estimated_ram_bytes,
            exclusive=exclusive,
        )
        slot_key = "shared" if self._slot_mode == "single" else task_type
        async with self._lock:
            existing = self._slots.get(slot_key)
            if existing is not None:
                if existing.model_id == model_id and existing.worker.is_alive:
                    existing.last_used_at = time.monotonic()
                    if pinned:
                        existing.pinned = True
                    if evict_others:
                        other_keys = [k for k in list(self._slots.keys()) if k != slot_key]
                        for other_key in other_keys:
                            await self._evict_slot_unlocked(other_key)
                        if other_keys:
                            self._publish_pool_status()
                    return existing.worker
                await self._evict_slot_unlocked(slot_key)

            evicted_any = False
            if evict_others:
                for other_key in list(self._slots.keys()):
                    await self._evict_slot_unlocked(other_key)
                    evicted_any = True
            else:
                if "music" in self._slots and slot_key != "music":
                    await self._evict_slot_unlocked("music")
                    evicted_any = True
                required_headroom = (
                    max(estimated_ram_bytes + 2 * 1024**3, 8 * 1024**3)
                    if task_type in {"stem", "svc"}
                    else (estimated_ram_bytes + 1 * 1024**3 if estimated_ram_bytes > 0 else 0)
                )
                if required_headroom > 0 and await self._evict_for_ram_pressure_unlocked(
                    keep_key=slot_key,
                    required_headroom_bytes=required_headroom,
                ):
                    evicted_any = True

            if native_binary is not None:
                worker = WorkerProcess(
                    env=build_sanitized_env(self._settings),
                    native_binary=native_binary,
                )
            else:
                worker = WorkerProcess(
                    python_exe=python_exe,
                    adapter_path=adapter_path,
                    env=build_sanitized_env(self._settings),
                    extra_pythonpath=extra_pythonpath,
                )
            await worker.start()
            try:
                await worker.call(
                    "load",
                    {
                        "model_dir": model_dir,
                        "device": device,
                        "config": config or {},
                    },
                    timeout=300.0,
                )
            except Exception:
                await worker.terminate()
                if evicted_any:
                    self._publish_pool_status()
                raise

            effective_runtime: Literal["python", "native"] = (
                "native" if native_binary is not None else runtime_kind
            )
            self._slots[slot_key] = LoadedSlot(
                model_id=model_id,
                hf_repo_id=hf_repo_id,
                task_type=task_type,
                driver_id=driver_id,
                worker=worker,
                runtime_kind=effective_runtime,
                pinned=pinned,
            )
            self._publish_pool_status()
            return worker

    async def unload_model(self, model_id: str) -> bool:
        """Unload a specific model from its active slot if loaded."""
        async with self._lock:
            target_key = next(
                (key for key, slot in self._slots.items() if slot.model_id == model_id),
                None,
            )
            if target_key is None:
                return False
            await self._evict_slot_unlocked(target_key)
            self._publish_pool_status()
            return True

    async def unload_all(self) -> int:
        """Unload all active model workers and reclaim memory/VRAM."""
        async with self._lock:
            keys = list(self._slots.keys())
            for key in keys:
                await self._evict_slot_unlocked(key)
            if keys:
                self._publish_pool_status()
            return len(keys)

    async def set_slot_mode(self, mode: SlotMode) -> None:
        """Switch between dual and single slot mode, evicting LRU if needed."""
        async with self._lock:
            self._slot_mode = mode
            if mode == "single" and len(self._slots) > 1:
                # Keep only the most recently used slot as 'shared'
                newest_key = max(self._slots, key=lambda k: self._slots[k].last_used_at)
                for key in list(self._slots.keys()):
                    if key != newest_key:
                        await self._evict_slot_unlocked(key)
                kept = self._slots.pop(newest_key)
                self._slots["shared"] = kept
            elif mode == "dual" and "shared" in self._slots:
                shared_slot = self._slots.pop("shared")
                self._slots[shared_slot.task_type] = shared_slot
            self._publish_pool_status()

    def set_idle_unload_sec(self, seconds: int) -> None:
        """Update idle unload threshold."""
        self._idle_unload_sec = max(0, seconds)

    def record_chunk_and_should_recycle(
        self,
        model_id: str,
        *,
        max_chunks: int = 50,
        ram_percent_limit: float = 85.0,
        max_worker_rss_bytes: int | None = None,
    ) -> bool:
        """Track completed chunks and signal recycling on count (Python only) or RAM pressure."""
        for slot in self._slots.values():
            if slot.model_id == model_id and slot.worker.is_alive:
                slot.chunks_processed += 1
                slot.last_used_at = time.monotonic()
                if max_worker_rss_bytes is not None and slot.rss_bytes() >= max_worker_rss_bytes:
                    return True
                if slot.runtime_kind != "native" and slot.chunks_processed >= max_chunks:
                    return True
                if slot.chunks_processed >= 5:
                    return float(psutil.virtual_memory().percent) >= ram_percent_limit
                return False
        return False

    async def recycle_model(self, model_id: str) -> None:
        """Terminate and unload a worker so OS/Metal/CUDA arenas are fully reclaimed."""
        await self.unload_model(model_id)

    async def _evict_slot_unlocked(self, slot_key: str) -> None:
        slot = self._slots.pop(slot_key, None)
        if slot is None:
            return
        with contextlib.suppress(Exception):
            await slot.worker.call("unload", {}, timeout=15.0)
        await slot.worker.terminate()

    def _publish_pool_status(self) -> None:
        self._event_bus.publish("pool.status", self.status())

    async def _reaper_loop(self) -> None:
        interval = max(5.0, min(30.0, self._idle_unload_sec / 4))
        while True:
            await asyncio.sleep(interval)
            now = time.monotonic()
            mem_percent = float(psutil.virtual_memory().percent)
            async with self._lock:
                expired = [
                    key
                    for key, slot in self._slots.items()
                    if (now - slot.last_used_at) >= self._idle_unload_sec
                    and not (slot.pinned and mem_percent < 75.0)
                ]
                for key in expired:
                    await self._evict_slot_unlocked(key)
                evicted_pressure = False
                if mem_percent >= 85.0 and len(self._slots) > 1:
                    unpinned = [
                        (key, slot) for key, slot in self._slots.items() if not slot.pinned
                    ]
                    if unpinned:
                        victim_key, _ = min(
                            unpinned,
                            key=lambda item: (item[1].last_used_at, -item[1].rss_bytes()),
                        )
                        await self._evict_slot_unlocked(victim_key)
                        evicted_pressure = True
                if expired or evicted_pressure:
                    self._publish_pool_status()
