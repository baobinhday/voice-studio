"""Tests for health, system status, DNS rebinding guard, and LAN Bearer auth."""

from __future__ import annotations

from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from app.config import Settings
from app.main import create_app
from app.security import hash_api_key


@pytest.mark.asyncio
async def test_health_and_system_status(tmp_path: Path) -> None:
    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    app = create_app(cfg)
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1") as client,
    ):
            res = await client.get("/health")
            assert res.status_code == 200
            assert res.json() == {"status": "ok", "service": "voice-studio-engine"}

            sys_res = await client.get("/api/v1/system/status")
            assert sys_res.status_code == 200
            body = sys_res.json()
            assert body["status"] == "ok"
            assert body["hardware"]["recommended_slot_mode"] in {"dual", "single"}
            assert body["memory"]["app_rss_bytes"] > 0
            assert isinstance(body["cpu"]["percent"], (int, float))
            assert body["cpu"]["percent"] >= 0
            assert "pool" in body


@pytest.mark.asyncio
async def test_dns_rebinding_host_and_origin_guard(tmp_path: Path) -> None:
    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf", lan_mode=False)
    app = create_app(cfg)
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1") as client,
    ):
            bad_host = await client.get("/api/v1/system/status", headers={"Host": "evil.com:6868"})
            assert bad_host.status_code == 403

            for origin in (
                "https://evil.com",
                "http://localhost.evil.com",
                "http://127.0.0.1.evil.com:6868",
                "http://localhost:65536",
            ):
                bad_origin = await client.get(
                    "/api/v1/system/status", headers={"Origin": origin}
                )
                assert bad_origin.status_code == 403, origin

            for origin in ("http://localhost:5173", "tauri://localhost"):
                ok_origin = await client.get(
                    "/api/v1/system/status", headers={"Origin": origin}
                )
                assert ok_origin.status_code == 200, origin


@pytest.mark.asyncio
async def test_lan_mode_bearer_auth(tmp_path: Path) -> None:
    raw_key = "vs_test_secret_token"
    cfg = Settings(
        data_dir=tmp_path / "data",
        hf_home=tmp_path / "hf",
        lan_mode=True,
        api_key_hash=hash_api_key(raw_key),
    )
    app = create_app(cfg)
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app, client=("192.168.1.50", 54321))
        async with AsyncClient(transport=transport, base_url="http://192.168.1.10") as client:
            unauth = await client.get("/api/v1/system/status")
            assert unauth.status_code == 401

            wrong = await client.get(
                "/api/v1/system/status",
                headers={"Authorization": "Bearer wrong_key"},
            )
            assert wrong.status_code == 401

            ok = await client.get(
                "/api/v1/system/status",
                headers={"Authorization": f"Bearer {raw_key}"},
            )
            assert ok.status_code == 200


@pytest.mark.asyncio
async def test_system_shutdown_loopback_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import signal

    killed: list[tuple[int, int]] = []
    monkeypatch.setattr("app.api.routes_system.os.kill", lambda pid, sig: killed.append((pid, sig)))

    raw_key = "vs_test_secret_token"
    cfg = Settings(
        data_dir=tmp_path / "data",
        hf_home=tmp_path / "hf",
        lan_mode=True,
        api_key_hash=hash_api_key(raw_key),
    )
    app = create_app(cfg)
    async with app.router.lifespan_context(app):
        lan_transport = ASGITransport(app=app, client=("192.168.1.50", 54321))
        async with AsyncClient(transport=lan_transport, base_url="http://192.168.1.10") as lan:
            denied = await lan.post(
                "/api/v1/system/shutdown",
                headers={"Authorization": f"Bearer {raw_key}"},
            )
            assert denied.status_code == 403
            assert killed == []

        local_transport = ASGITransport(app=app, client=("127.0.0.1", 54321))
        async with AsyncClient(transport=local_transport, base_url="http://127.0.0.1") as local:
            ok = await local.post("/api/v1/system/shutdown")
            assert ok.status_code == 200
            assert ok.json() == {"status": "shutting_down"}
            await asyncio.sleep(0.1)
            assert len(killed) == 1
            assert killed[0][1] == signal.SIGTERM
