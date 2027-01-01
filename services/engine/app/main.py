# Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
"""FastAPI application entrypoint, routers, MCP mount, and lifespan manager."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import Any

import psutil
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import select

from .api.routes_adapters import router as adapters_router
from .api.routes_hf import router as hf_router
from .api.routes_inference import router as inference_router
from .api.routes_music import router as music_router
from .api.routes_openai import router as openai_router
from .api.routes_production import router as production_router
from .api.routes_settings import router as settings_router
from .api.routes_settings import write_network_config
from .api.routes_system import router as system_router
from .api.routes_timeline import router as timeline_router
from .api.routes_voices import router as voices_router
from .config import Settings
from .core.events import EventBus
from .core.hardware import detect_hardware
from .core.model_voices import sync_all_installed_model_presets
from .core.pool import ModelPool
from .core.queue import PriorityJobQueue
from .db.database import Database
from .db.models import ApiKeyRecord, SettingRecord
from .hf.downloader import DownloadRegistry, sync_local_hf_cache_report
from .mcp.server import build_mcp_asgi_app, create_mcp_server
from .security import SecurityMiddleware, SecurityRuntimeState
from .workers.manager import EnvProvisioner


async def _watch_parent_pid(parent_pid: int, interval_sec: float = 1.5) -> None:
    """Terminate the engine cleanly if the desktop parent process disappears."""
    while True:
        await asyncio.sleep(interval_sec)
        if not psutil.pid_exists(parent_pid):
            os.kill(os.getpid(), signal.SIGTERM)
            return


def _parse_parent_pid() -> int | None:
    raw = os.environ.get("VOICE_STUDIO_PARENT_PID", "").strip()
    if not raw.isdigit():
        return None
    pid = int(raw)
    return pid if pid > 0 and pid != os.getpid() else None


class _JsonErrorMiddleware:
    """Convert unhandled HTTP exceptions into 500 JSON responses inside CORSMiddleware."""

    def __init__(self, app: Any) -> None:
        self._app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self._app(scope, receive, send)
            return
        response_started = False

        async def _tracked_send(message: Any) -> None:
            nonlocal response_started
            if message.get("type") == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self._app(scope, receive, _tracked_send)
        except Exception as exc:
            logging.getLogger("voice_studio.api").exception(
                "Unhandled server error on %s %s",
                scope.get("method", "?"),
                scope.get("path", "?"),
            )
            if response_started:
                raise
            resp = JSONResponse(
                status_code=500,
                content={"detail": str(exc) or exc.__class__.__name__},
            )
            await resp(scope, receive, send)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the Voice Studio FastAPI orchestrator."""
    cfg = settings or Settings()

    mcp_server = create_mcp_server(lambda: app)
    mcp_asgi_app = build_mcp_asgi_app(mcp_server)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg.ensure_dirs()
        hardware = detect_hardware()
        db = Database(cfg.db_path)
        await db.init_schema()

        security_state = SecurityRuntimeState(lan_mode=cfg.lan_mode)
        if cfg.api_key_hash:
            security_state.active_key_hashes.add(cfg.api_key_hash)

        saved_slot_mode = hardware.recommended_slot_mode
        configured_port = cfg.port
        async with db.session_factory() as session:
            key_rows = (
                await session.execute(select(ApiKeyRecord).where(ApiKeyRecord.revoked.is_(False)))
            ).scalars().all()
            for row in key_rows:
                security_state.active_key_hashes.add(row.key_hash)

            setting_rows = (await session.execute(select(SettingRecord))).scalars().all()
            saved = {s.key: json.loads(s.value_json) for s in setting_rows}
            if isinstance(saved.get("hf_home"), str):
                cfg.hf_home = Path(saved["hf_home"]).expanduser()
                cfg.hf_home.mkdir(parents=True, exist_ok=True)
                os.environ["HF_HOME"] = str(cfg.hf_home)
            if saved.get("hf_token"):
                cfg.hf_token = str(saved["hf_token"])
            if isinstance(saved.get("idle_unload_sec"), int):
                cfg.idle_unload_sec = saved["idle_unload_sec"]
            if saved.get("slot_mode") in {"dual", "single"}:
                saved_slot_mode = saved["slot_mode"]
            if isinstance(saved.get("lan_mode"), bool) and security_state.active_key_hashes:
                security_state.lan_mode = saved["lan_mode"]
                cfg.lan_mode = saved["lan_mode"]
            if isinstance(saved.get("port"), int) and 1024 <= saved["port"] <= 65535:
                configured_port = saved["port"]

        write_network_config(cfg.network_file, security_state.lan_mode, configured_port)

        try:
            cache_report = await sync_local_hf_cache_report(
                settings=cfg, db=db, hardware=hardware, respect_dismissed=True
            )
            if (
                cache_report["count"]
                or cache_report["repaired_count"]
                or cache_report["pruned_count"]
            ):
                logging.getLogger(__name__).info(
                    "HF cache sync: discovered=%d, repaired=%d, pruned=%d, skipped=%d",
                    cache_report["count"],
                    cache_report["repaired_count"],
                    cache_report["pruned_count"],
                    cache_report["skipped_count"],
                )
        except Exception:
            logging.getLogger(__name__).warning(
                "Failed to scan local HF_HOME cache on startup", exc_info=True
            )

        try:
            synced_presets = await sync_all_installed_model_presets(
                db=db, settings=cfg, pool=None
            )
            if synced_presets:
                logging.getLogger(__name__).info(
                    "Synced %d model preset voice(s) into voice_profiles", synced_presets
                )
        except Exception:
            logging.getLogger(__name__).warning(
                "Failed to sync model preset voices on startup", exc_info=True
            )

        event_bus = EventBus()
        queue = PriorityJobQueue(event_bus)
        pool = ModelPool(
            settings=cfg,
            event_bus=event_bus,
            slot_mode=saved_slot_mode,
            idle_unload_sec=cfg.idle_unload_sec,
        )
        provisioner = EnvProvisioner(cfg)
        downloads = DownloadRegistry()

        app.state.settings = cfg
        app.state.configured_port = configured_port
        app.state.security_state = security_state
        app.state.hardware = hardware
        app.state.db = db
        app.state.event_bus = event_bus
        app.state.queue = queue
        app.state.pool = pool
        app.state.provisioner = provisioner
        app.state.downloads = downloads
        app.state.mcp_server = mcp_server

        queue.start()
        pool.start_reaper()
        parent_pid = _parse_parent_pid()
        watchdog_task = (
            asyncio.create_task(_watch_parent_pid(parent_pid)) if parent_pid is not None else None
        )
        cfg.runtime_file.write_text(
            json.dumps({"host": cfg.host, "port": cfg.port, "pid": os.getpid()}),
            encoding="utf-8",
        )
        async with AsyncExitStack() as stack:
            await stack.enter_async_context(mcp_server.session_manager.run())
            try:
                yield
            finally:
                if watchdog_task is not None:
                    watchdog_task.cancel()
                    try:
                        await watchdog_task
                    except asyncio.CancelledError:
                        pass
                await queue.stop()
                await pool.stop()
                await db.close()
                cfg.runtime_file.unlink(missing_ok=True)

    app = FastAPI(title="Voice Studio Engine", version="1.1.10", lifespan=lifespan)
    app.add_middleware(SecurityMiddleware, settings=cfg)
    app.add_middleware(_JsonErrorMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:1420",
            "http://127.0.0.1:1420",
            "tauri://localhost",
            "http://tauri.localhost",
            "https://tauri.localhost",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(system_router)
    app.include_router(hf_router)
    app.include_router(inference_router)
    app.include_router(music_router)
    app.include_router(voices_router)
    app.include_router(adapters_router)
    app.include_router(production_router)
    app.include_router(timeline_router)
    app.include_router(settings_router)
    app.include_router(openai_router)
    # Mount MCP Streamable HTTP endpoint (/mcp) after API routers
    app.mount("/", mcp_asgi_app)
    return app


app = create_app()
