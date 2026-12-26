"""Network security middleware: DNS rebinding guard and LAN multi-key Bearer auth."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from .config import Settings

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]", "testserver"}
# Any port is accepted, but the host must match exactly.
ALLOWED_ORIGINS = (
    "http://127.0.0.1",
    "http://localhost",
    "tauri://localhost",
    "http://tauri.localhost",
    "https://tauri.localhost",
)
_ALLOWED_ORIGIN_RE = re.compile(
    rf"(?:{'|'.join(map(re.escape, ALLOWED_ORIGINS))})(?::([0-9]{{1,5}}))?"
)


def _is_allowed_origin(origin: str) -> bool:
    match = _ALLOWED_ORIGIN_RE.fullmatch(origin)
    return match is not None and int(match[1] or 0) <= 65535


@dataclass
class SecurityRuntimeState:
    """Mutable runtime security state shared between Settings API and SecurityMiddleware."""

    lan_mode: bool = False
    active_key_hashes: set[str] = field(default_factory=set)


def hash_api_key(raw_key: str) -> str:
    """Hash an API key with SHA-256 for storage."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def generate_api_key() -> str:
    """Generate a high-entropy Voice Studio Bearer key."""
    return f"vs_{secrets.token_urlsafe(32)}"


def _strip_port(host_header: str) -> str:
    value = host_header.strip().lower()
    if value.startswith("["):
        end = value.find("]")
        return value[: end + 1] if end != -1 else value
    return value.split(":", 1)[0]


def _is_loopback_client(request: Request) -> bool:
    if request.client is None:
        return True
    return request.client.host in {"127.0.0.1", "::1", "testclient"}


class SecurityMiddleware(BaseHTTPMiddleware):
    """Enforce loopback-only Host/Origin checks or Bearer authentication in LAN mode."""

    def __init__(self, app: Callable[..., Awaitable[Response]], settings: Settings) -> None:
        super().__init__(app)
        self._settings = settings

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        if request.url.path == "/health":
            return await call_next(request)

        origin = request.headers.get("origin")
        if origin and not _is_allowed_origin(origin):
            return JSONResponse(status_code=403, content={"detail": "Disallowed Origin header"})

        sec_state: SecurityRuntimeState | None = getattr(
            request.app.state, "security_state", None
        )
        lan_mode = sec_state.lan_mode if sec_state is not None else self._settings.lan_mode

        if not lan_mode:
            host = _strip_port(request.headers.get("host", "127.0.0.1"))
            if host not in LOOPBACK_HOSTS:
                return JSONResponse(
                    status_code=403,
                    content={"detail": "Disallowed Host header (DNS rebinding guard)"},
                )
            return await call_next(request)

        # LAN mode: require Bearer API key for non-loopback clients
        if _is_loopback_client(request):
            return await call_next(request)

        active_hashes = (
            set(sec_state.active_key_hashes)
            if sec_state is not None
            else ({self._settings.api_key_hash} if self._settings.api_key_hash else set())
        )
        if not active_hashes:
            return JSONResponse(
                status_code=403,
                content={"detail": "LAN mode enabled without configured API key"},
            )

        auth_header = request.headers.get("authorization", "")
        if not auth_header.lower().startswith("bearer "):
            return JSONResponse(status_code=401, content={"detail": "Missing Bearer token"})

        provided_hash = hash_api_key(auth_header[7:].strip())
        if not any(hmac.compare_digest(provided_hash, expected) for expected in active_hashes):
            return JSONResponse(status_code=401, content={"detail": "Invalid API key"})

        return await call_next(request)
