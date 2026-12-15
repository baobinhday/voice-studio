"""Dynamic Settings (HF_HOME, HF_TOKEN, slot mode, LAN mode) & Bearer API Key routes."""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy import select

from ..db.models import ApiKeyRecord, SettingRecord
from ..security import _is_loopback_client, generate_api_key, hash_api_key

router = APIRouter(prefix="/api/v1")


class SettingsUpdateRequest(BaseModel):
    lan_mode: bool | None = None
    port: int | None = Field(default=None, ge=1024, le=65535)
    hf_home: str | None = None
    hf_token: str | None = None
    clear_hf_token: bool = False
    idle_unload_sec: int | None = Field(default=None, ge=0, le=86400)
    slot_mode: Literal["dual", "single"] | None = None


class ApiKeyCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=128)


async def _upsert_setting(session: Any, key: str, value: Any) -> None:
    rec = await session.get(SettingRecord, key)
    encoded = json.dumps(value)
    if rec is None:
        session.add(SettingRecord(key=key, value_json=encoded))
    else:
        rec.value_json = encoded


def _detect_lan_ip() -> str | None:
    """Return the primary non-loopback local network IPv4 address if available."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            ip = str(sock.getsockname()[0])
        return ip if ip and not ip.startswith("127.") else None
    except OSError:
        return None


def _is_port_available(port: int, *, check_lan: bool = False) -> bool:
    """Return True if the TCP port can be bound cleanly without conflict."""
    bind_host = "0.0.0.0" if check_lan else "127.0.0.1"
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind((bind_host, port))
        return True
    except OSError:
        return False


def write_network_config(network_file: Path, lan_mode: bool, port: int = 6868) -> None:
    """Persist LAN bind flag and configured port for the desktop sidecar & bridge."""
    network_file.parent.mkdir(parents=True, exist_ok=True)
    network_file.write_text(
        json.dumps({"lan_mode": lan_mode, "port": port}),
        encoding="utf-8",
    )


@router.get("/settings")
async def get_settings(request: Request) -> dict[str, object]:
    """Return runtime settings (secrets redacted to boolean indicators)."""
    state = request.app.state
    lan_ip = _detect_lan_ip()
    configured_port = getattr(state, "configured_port", state.settings.port)
    return {
        "lan_mode": state.security_state.lan_mode,
        "hf_home": str(state.settings.hf_home),
        "data_dir": str(state.settings.data_dir),
        "idle_unload_sec": state.settings.idle_unload_sec,
        "slot_mode": state.pool.slot_mode,
        "hf_token_configured": bool(state.settings.hf_token),
        "active_api_keys_count": len(state.security_state.active_key_hashes),
        "port": state.settings.port,
        "configured_port": configured_port,
        "bind_host": state.settings.host,
        "lan_ip": lan_ip,
        "lan_url": f"http://{lan_ip}:{state.settings.port}" if lan_ip else None,
    }


@router.patch("/settings")
async def update_settings(
    payload: SettingsUpdateRequest,
    request: Request,
) -> dict[str, object]:
    """Update persistent settings; enforce >= 1 active API key before enabling LAN mode."""
    state = request.app.state

    if payload.lan_mode is True and not state.security_state.active_key_hashes:
        raise HTTPException(
            status_code=400,
            detail="Create at least one active Bearer API key before enabling LAN mode.",
        )

    effective_lan = (
        payload.lan_mode if payload.lan_mode is not None else state.security_state.lan_mode
    )
    if (
        payload.port is not None
        and payload.port != state.settings.port
        and not _is_port_available(payload.port, check_lan=effective_lan)
    ):
        raise HTTPException(
            status_code=409,
            detail=f"Port {payload.port} is already in use by another application.",
        )

    async with state.db.session_factory() as session:
        if payload.lan_mode is not None:
            state.security_state.lan_mode = payload.lan_mode
            state.settings.lan_mode = payload.lan_mode
            await _upsert_setting(session, "lan_mode", payload.lan_mode)

        if payload.port is not None:
            state.configured_port = payload.port
            await _upsert_setting(session, "port", payload.port)

        if payload.lan_mode is not None or payload.port is not None:
            write_network_config(
                state.settings.network_file,
                state.security_state.lan_mode,
                getattr(state, "configured_port", state.settings.port),
            )

        if payload.hf_home is not None:
            new_hf_home = Path(payload.hf_home).expanduser().resolve()
            new_hf_home.mkdir(parents=True, exist_ok=True)
            state.settings.hf_home = new_hf_home
            os.environ["HF_HOME"] = str(new_hf_home)
            await _upsert_setting(session, "hf_home", str(new_hf_home))

        if payload.hf_token is not None:
            cleaned_tok = payload.hf_token.strip() or None
            state.settings.hf_token = cleaned_tok
            await _upsert_setting(session, "hf_token", cleaned_tok)
        elif payload.clear_hf_token:
            state.settings.hf_token = None
            await _upsert_setting(session, "hf_token", None)

        if payload.idle_unload_sec is not None:
            state.settings.idle_unload_sec = payload.idle_unload_sec
            state.pool.set_idle_unload_sec(payload.idle_unload_sec)
            await _upsert_setting(session, "idle_unload_sec", payload.idle_unload_sec)

        if payload.slot_mode is not None:
            await state.pool.set_slot_mode(payload.slot_mode)
            await _upsert_setting(session, "slot_mode", payload.slot_mode)

        await session.commit()

    return await get_settings(request)


@router.get("/api-keys")
async def list_api_keys(request: Request) -> dict[str, object]:
    """List active (non-revoked) API keys; expose stored secret_key only to loopback UI."""
    is_local = _is_loopback_client(request)
    async with request.app.state.db.session_factory() as session:
        rows = (
            await session.execute(
                select(ApiKeyRecord)
                .where(ApiKeyRecord.revoked.is_(False))
                .order_by(ApiKeyRecord.created_at.desc())
            )
        ).scalars().all()
    return {
        "api_keys": [
            {
                "id": k.id,
                "name": k.name,
                "key_prefix": k.key_prefix,
                "secret_key": k.secret_key if is_local else None,
                "created_at": k.created_at.isoformat(),
            }
            for k in rows
        ]
    }


@router.post("/api-keys")
async def create_api_key(payload: ApiKeyCreateRequest, request: Request) -> dict[str, object]:
    """Generate a new Bearer API key and store it locally for loopback retrieval."""
    state = request.app.state
    raw_key = generate_api_key()
    key_hash = hash_api_key(raw_key)
    key_prefix = raw_key[:10]

    async with state.db.session_factory() as session:
        rec = ApiKeyRecord(
            name=payload.name.strip(),
            key_prefix=key_prefix,
            key_hash=key_hash,
            secret_key=raw_key,
            revoked=False,
        )
        session.add(rec)
        await session.commit()
        await session.refresh(rec)

    state.security_state.active_key_hashes.add(key_hash)
    return {
        "id": rec.id,
        "name": rec.name,
        "key_prefix": rec.key_prefix,
        "api_key": raw_key,
        "created_at": rec.created_at.isoformat(),
    }


@router.delete("/api-keys/{key_id}")
async def revoke_api_key(key_id: str, request: Request) -> dict[str, object]:
    """Revoke an API key and fail-safe disable LAN mode if no active keys remain."""
    state = request.app.state
    async with state.db.session_factory() as session:
        rec = await session.get(ApiKeyRecord, key_id)
        if rec is None or rec.revoked:
            raise HTTPException(status_code=404, detail="API key not found")
        rec.revoked = True
        state.security_state.active_key_hashes.discard(rec.key_hash)

        lan_disabled = False
        if state.security_state.lan_mode and not state.security_state.active_key_hashes:
            state.security_state.lan_mode = False
            state.settings.lan_mode = False
            await _upsert_setting(session, "lan_mode", False)
            write_network_config(
                state.settings.network_file,
                False,
                getattr(state, "configured_port", state.settings.port),
            )
            lan_disabled = True

        await session.commit()

    return {
        "revoked": True,
        "id": key_id,
        "lan_mode": state.security_state.lan_mode,
        "lan_auto_disabled": lan_disabled,
    }
