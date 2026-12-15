"""Zero-RAM discovery of built-in preset voices packaged with installed models."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import Any

from ..config import Settings
from ..db.models import ModelRecord
from .pool import ModelPool

_KOKORO_FALLBACK_PRESETS: list[dict[str, Any]] = [
    {"id": "af_heart", "name": "Heart (Female US)", "description": "Warm expressive US English", "language": "en", "is_default": True},
    {"id": "af_bella", "name": "Bella (Female US)", "description": "Clear US English", "language": "en", "is_default": False},
    {"id": "af_nicole", "name": "Nicole (Female US)", "description": "Soft conversational US English", "language": "en", "is_default": False},
    {"id": "af_sarah", "name": "Sarah (Female US)", "description": "Calm narration US English", "language": "en", "is_default": False},
    {"id": "af_sky", "name": "Sky (Female US)", "description": "Bright US English", "language": "en", "is_default": False},
    {"id": "am_adam", "name": "Adam (Male US)", "description": "Deep US English", "language": "en", "is_default": False},
    {"id": "am_michael", "name": "Michael (Male US)", "description": "Steady US English", "language": "en", "is_default": False},
    {"id": "bf_emma", "name": "Emma (Female UK)", "description": "British English", "language": "en", "is_default": False},
    {"id": "bm_george", "name": "George (Male UK)", "description": "British English", "language": "en", "is_default": False},
]


def _clean_voice_description(raw_label: str, name: str) -> str:
    cleaned = raw_label.strip().lstrip("⭐").strip()
    prefix = f"{name} —"
    if cleaned.startswith(prefix):
        cleaned = cleaned[len(prefix) :].strip()
    return cleaned or name


def _parse_voice_list(raw_list: list[Any], default_voice: str) -> list[dict[str, Any]]:
    voices: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_list):
        if not isinstance(item, dict):
            continue
        vid = str(item.get("id") or item.get("name") or "").strip()
        if not vid:
            continue
        name = str(item.get("name") or vid).strip()
        raw_desc = str(item.get("description") or item.get("label") or name)
        desc = _clean_voice_description(raw_desc, name)
        is_default = (vid == default_voice) if default_voice else bool(item.get("is_default", idx == 0))
        voices.append(
            {
                "id": vid,
                "name": name,
                "description": desc,
                "language": str(item.get("language") or "vi"),
                "is_default": is_default,
            }
        )
    return voices


def parse_vieneu_voices_json(path: Path) -> list[dict[str, Any]]:
    """Parse VieNeu-TTS voices.json / manifest.json metadata without loading model weights."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []

    if isinstance(raw, list):
        return _parse_voice_list(raw, "")

    if not isinstance(raw, dict):
        return []

    default_voice = str(raw.get("default_voice") or raw.get("default") or "").strip()
    if isinstance(raw.get("voices"), list):
        return _parse_voice_list(raw["voices"], default_voice)

    presets_obj = raw.get("presets") if isinstance(raw.get("presets"), dict) else None
    if presets_obj is None:
        presets_obj = {
            k: v for k, v in raw.items() if isinstance(v, dict) and k not in {"default_voice", "default", "meta"}
        }

    voices: list[dict[str, Any]] = []
    for idx, (vid, info) in enumerate(presets_obj.items()):
        if not isinstance(info, dict):
            continue
        name = str(info.get("name") or vid).strip()
        raw_desc = str(info.get("description") or info.get("label") or name)
        desc = _clean_voice_description(raw_desc, name)
        is_default = (vid == default_voice) if default_voice else (idx == 0)
        voices.append(
            {
                "id": str(vid),
                "name": name,
                "description": desc,
                "language": str(info.get("language") or "vi"),
                "is_default": is_default,
            }
        )
    return voices


def _candidate_model_dirs(record: ModelRecord, settings: Settings) -> list[Path]:
    candidate_dirs: list[Path] = []
    local_dir = Path(record.local_path)
    if local_dir.is_dir():
        candidate_dirs.append(local_dir)

    repo_slug = f"models--{record.hf_repo_id.replace('/', '--')}"
    for root in (settings.hf_home, settings.hf_home / "hub"):
        snapshots_dir = root / repo_slug / "snapshots"
        if snapshots_dir.is_dir():
            snaps = sorted(
                (p for p in snapshots_dir.iterdir() if p.is_dir()),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            candidate_dirs.extend(snaps)
    return candidate_dirs


def _vieneu_voice_filename(repo_id: str) -> str:
    lower = repo_id.lower()
    if "turbo" in lower:
        return "voices_v3_turbo.json"
    if "nano" in lower:
        return "voices_v3_nano.json"
    return "voices.json"


def _find_vieneu_sdk_asset(settings: Settings, filename: str) -> Path | None:
    env_root = settings.envs_dir / "vieneu-tts"
    if not env_root.is_dir():
        return None
    patterns = (
        f"lib/python*/site-packages/vieneu/assets/{filename}",
        f"Lib/site-packages/vieneu/assets/{filename}",
    )
    for pattern in patterns:
        for match in sorted(env_root.glob(pattern)):
            if match.is_file():
                return match
    return None


def _read_presets_mapping(path: Path) -> tuple[str, dict[str, dict[str, Any]]]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "", {}
    if not isinstance(raw, dict):
        return "", {}
    default_voice = str(raw.get("default_voice") or raw.get("default") or "").strip()
    presets_obj = raw.get("presets") if isinstance(raw.get("presets"), dict) else None
    if presets_obj is None:
        return default_voice, {}
    cleaned = {str(k): v for k, v in presets_obj.items() if isinstance(v, dict)}
    return default_voice, cleaned


def _find_vieneu_voices(record: ModelRecord, settings: Settings) -> list[dict[str, Any]]:
    filename = _vieneu_voice_filename(record.hf_repo_id)
    sdk_asset = _find_vieneu_sdk_asset(settings, filename)
    repo_override: Path | None = None
    for folder in _candidate_model_dirs(record, settings):
        candidate = folder / filename
        if candidate.is_file():
            repo_override = candidate
            break

    merged: dict[str, dict[str, Any]] = {}
    default_voice = ""
    for src in (sdk_asset, repo_override):
        if src is None:
            continue
        src_default, src_presets = _read_presets_mapping(src)
        if src_presets:
            merged.update(src_presets)
        if src_default:
            default_voice = src_default

    if not merged:
        return []

    voices: list[dict[str, Any]] = []
    for idx, (vid, info) in enumerate(merged.items()):
        name = str(info.get("name") or vid).strip()
        raw_desc = str(info.get("description") or info.get("label") or name)
        is_default = (vid == default_voice) if default_voice else (idx == 0)
        voices.append(
            {
                "id": vid,
                "name": name,
                "description": _clean_voice_description(raw_desc, name),
                "language": str(info.get("language") or "vi"),
                "is_default": is_default,
            }
        )
    return voices


def _find_manifest_voices(record: ModelRecord, settings: Settings) -> list[dict[str, Any]]:
    candidate_dirs = _candidate_model_dirs(record, settings)
    relative_candidates = (
        "voices_v3_turbo.json",
        "voices_v3_nano.json",
        "voices.json",
        "voices/manifest.json",
        "gguf/voices/manifest.json",
        "onnx/voices/manifest.json",
    )
    for folder in candidate_dirs:
        for rel in relative_candidates:
            candidate = folder / rel
            if candidate.is_file():
                parsed = parse_vieneu_voices_json(candidate)
                if parsed:
                    return parsed
        for extra in sorted(folder.glob("voices*.json")):
            parsed = parse_vieneu_voices_json(extra)
            if parsed:
                return parsed
        for nested in sorted(folder.glob("**/voices/manifest.json")):
            parsed = parse_vieneu_voices_json(nested)
            if parsed:
                return parsed
    return []


def _find_kokoro_voices(record: ModelRecord) -> list[dict[str, Any]]:
    voices_dir = Path(record.local_path) / "voices"
    if voices_dir.is_dir():
        files = sorted(
            p for p in voices_dir.iterdir() if p.is_file() and p.suffix in {".pt", ".safetensors"}
        )
        if files:
            return [
                {
                    "id": p.stem,
                    "name": p.stem,
                    "description": f"Kokoro speaker ({p.stem})",
                    "language": "en",
                    "is_default": p.stem == "af_heart" or idx == 0,
                }
                for idx, p in enumerate(files)
            ]
    return list(_KOKORO_FALLBACK_PRESETS)


async def discover_model_voices(
    record: ModelRecord,
    settings: Settings,
    pool: ModelPool,
) -> tuple[str, list[dict[str, Any]]]:
    """Discover built-in voices: live worker first, then authoritative SDK asset/manifest (0 RAM)."""
    worker = pool.get_loaded_worker(record.id)
    if worker is not None:
        with contextlib.suppress(Exception):
            res = await worker.call("list_voices", {}, timeout=15.0)
            worker_voices = res.get("voices") or []
            if worker_voices:
                return "worker", worker_voices

    is_vieneu = "vieneu" in record.driver_id.lower() or "vieneu" in record.hf_repo_id.lower()
    if is_vieneu:
        vieneu_voices = _find_vieneu_voices(record, settings)
        if vieneu_voices:
            return "manifest", vieneu_voices

    manifest_voices = _find_manifest_voices(record, settings)
    if manifest_voices:
        return "manifest", manifest_voices

    if "kokoro" in record.driver_id.lower() or "kokoro" in record.hf_repo_id.lower():
        return "builtin", _find_kokoro_voices(record)

    return "none", []
