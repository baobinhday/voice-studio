"""User Adapter Plugin management routes with explicit security approval gate."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import yaml
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel
from voice_studio_sdk import AdapterManifest

from ..core.hardware import HardwareProfile
from ..workers.manager import load_driver_registry

router = APIRouter(prefix="/api/v1")

VALID_ADAPTER_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,62}$")


def _evaluate_driver_host_status(
    manifest: AdapterManifest,
    hardware: HardwareProfile,
    envs_dir: Path,
) -> dict[str, object]:
    """Compute host compatibility, supported accelerators, and venv install readiness."""
    hw_map = manifest.hardware or {}
    if not hw_map:
        supported_accelerators = list(hardware.accelerators)
        compatible = True
    else:
        os_name = hardware.os.lower()
        arch = hardware.arch.lower()
        if os_name == "darwin" and arch in {"arm64", "aarch64"}:
            candidates = hw_map.get("darwin_arm64", hw_map.get("darwin", []))
        elif os_name == "darwin":
            candidates = hw_map.get("darwin_x86_64", hw_map.get("darwin", []))
        elif os_name == "windows":
            candidates = hw_map.get("win32", hw_map.get("windows", []))
        else:
            candidates = hw_map.get(os_name, [])
        allowed = {acc.lower() for acc in candidates}
        supported_accelerators = [acc for acc in hardware.accelerators if acc.lower() in allowed]
        compatible = len(supported_accelerators) > 0

    env_dir = envs_dir / manifest.id
    markers = (env_dir / ".provisioned", env_dir / ".installed-version")
    env_ready = any(
        m.is_file() and m.read_text(encoding="utf-8").strip() == manifest.version
        for m in markers
    )

    return {
        "env_ready": env_ready,
        "compatible": compatible,
        "supported_accelerators": supported_accelerators,
    }


class AdapterImportRequest(BaseModel):
    source_dir: str
    approved: bool = False


@router.get("/adapters")
async def list_adapters(request: Request) -> dict[str, object]:
    """List built-in drivers and imported user adapter plugins."""
    settings = request.app.state.settings
    hardware: HardwareProfile = request.app.state.hardware
    registry = load_driver_registry(settings)

    items: list[dict[str, object]] = []
    for spec in registry.values():
        host_status = _evaluate_driver_host_status(spec.manifest, hardware, settings.envs_dir)
        items.append(
            {
                "id": spec.manifest.id,
                "name": spec.manifest.name,
                "version": spec.manifest.version,
                "task": spec.manifest.task,
                "is_builtin": spec.is_builtin,
                "capabilities": spec.manifest.capabilities.model_dump(),
                "dependencies": spec.manifest.dependencies,
                "hf_match": spec.manifest.hf_match,
                "hardware": spec.manifest.hardware,
                "path": str(spec.adapter_path.parent),
                **host_status,
            }
        )

    items.sort(
        key=lambda item: (
            not bool(item["compatible"]),
            not bool(item["is_builtin"]),
            str(item["name"]).lower(),
        )
    )
    return {"adapters": items}


@router.post("/adapters/import")
async def import_adapter(payload: AdapterImportRequest, request: Request) -> dict[str, object]:
    """Validate and install a user Adapter Plugin (manifest.yaml + adapter.py)."""
    if not payload.approved:
        raise HTTPException(
            status_code=400,
            detail="Custom adapter plugins execute arbitrary Python code and require explicit user approval.",
        )

    src_dir = Path(payload.source_dir).expanduser().resolve()
    manifest_file = src_dir / "manifest.yaml"
    adapter_file = src_dir / "adapter.py"
    if not src_dir.is_dir() or not manifest_file.is_file() or not adapter_file.is_file():
        raise HTTPException(
            status_code=400,
            detail="Adapter directory must contain both manifest.yaml and adapter.py",
        )

    try:
        raw = yaml.safe_load(manifest_file.read_text(encoding="utf-8")) or {}
        manifest = AdapterManifest.model_validate(raw)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid manifest.yaml: {exc}") from exc

    if not VALID_ADAPTER_ID_RE.match(manifest.id):
        raise HTTPException(
            status_code=400,
            detail="Adapter id must match ^[a-z0-9][a-z0-9_-]{1,62}$",
        )

    registry = load_driver_registry(request.app.state.settings)
    existing = registry.get(manifest.id)
    if existing and existing.is_builtin:
        raise HTTPException(
            status_code=400,
            detail=f"Cannot overwrite built-in driver '{manifest.id}'",
        )

    dest_dir = (request.app.state.settings.adapters_dir / manifest.id).resolve()
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    shutil.copytree(src_dir, dest_dir)
    return {
        "imported": True,
        "id": manifest.id,
        "name": manifest.name,
        "version": manifest.version,
        "path": str(dest_dir),
    }


@router.delete("/adapters/{adapter_id}")
async def delete_adapter(adapter_id: str, request: Request) -> dict[str, object]:
    """Uninstall a user adapter plugin (built-in drivers cannot be removed)."""
    registry = load_driver_registry(request.app.state.settings)
    spec = registry.get(adapter_id)
    if spec is None:
        raise HTTPException(status_code=404, detail="Adapter not found")
    if spec.is_builtin:
        raise HTTPException(status_code=400, detail="Cannot delete built-in driver")

    shutil.rmtree(spec.adapter_path.parent, ignore_errors=True)
    venv_dir = request.app.state.settings.envs_dir / adapter_id
    if venv_dir.exists():
        shutil.rmtree(venv_dir, ignore_errors=True)
    return {"deleted": True, "id": adapter_id}
