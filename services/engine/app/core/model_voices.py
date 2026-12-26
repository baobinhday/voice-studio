# Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
"""Zero-RAM discovery of built-in preset voices packaged with installed models."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import quote

from sqlalchemy import delete, select

from ..config import Settings
from ..db.models import ModelRecord, SettingRecord, VoiceProfile, VoiceSample
from ..media.text_processor import (
    delivery_tag_to_instruction,
    resolve_model_expression_support,
    resolve_model_supported_tags,
)
from ..workers.manager import (
    DriverSpec,
    load_driver_registry,
    resolve_native_binary_for_driver,
)
from .pool import ModelPool

_KOKORO_LANG_MAP: dict[str, tuple[str, str]] = {
    "a": ("en", "us"),
    "b": ("en", "uk"),
    "e": ("es", "es"),
    "f": ("fr", "fr"),
    "h": ("hi", "in"),
    "i": ("it", "it"),
    "j": ("ja", "jp"),
    "p": ("pt", "br"),
    "z": ("zh", "cn"),
}

_KOKORO_PREFIX_RE = re.compile(r"^([abefhijpz])([fm])_(.+)$", re.IGNORECASE)
_TRAILING_PARENS_RE = re.compile(r"\s*\(([^()]+)\)\s*$")
_NON_ASCII_LETTER_RE = re.compile(r"[^\x00-\x7f]")

_VIETNAMESE_NAME_MAP: dict[str, str] = {
    "binh": "Bình",
    "tuyen": "Tuyên",
    "vinh": "Vĩnh",
    "doan": "Đoan",
    "ngoc": "Ngọc",
    "dung": "Dung",
    "ly": "Ly",
    "huong": "Hương",
    "minh": "Minh",
    "lan": "Lan",
    "linh": "Linh",
    "khoa": "Khoa",
    "thao": "Thảo",
    "trinh": "Trinh",
    "hoa": "Hoa",
    "huy": "Huy",
    "son": "Sơn",
    "tuan": "Tuấn",
    "hung": "Hùng",
    "ha": "Hà",
    "mai": "Mai",
    "chau": "Châu",
    "phuc": "Phúc",
    "phat": "Phát",
    "vy": "Vy",
    "nhi": "Nhi",
    "quang": "Quang",
    "hanh": "Hạnh",
    "trung": "Trung",
    "duy": "Duy",
    "maichi": "Mai Chi",
    "baotrang": "Bảo Trang",
    "kimoanh": "Kim Oanh",
    "minhquan": "Minh Quân",
    "hoangnam": "Hoàng Nam",
    "thuyduong": "Thùy Dương",
    "ngocanh": "Ngọc Anh",
    "quocbao": "Quốc Bảo",
    "tuananh": "Tuấn Anh",
}

_VIXTTS_STANDARD_PRESETS: dict[str, dict[str, str]] = {
    "vi_sample": {"name": "Vietnamese Default", "gender": "", "style": "", "language": "vi"},
    "nam-calm": {"name": "Nam Điềm Đạm", "gender": "male", "style": "calm", "language": "vi"},
    "nam-cham": {"name": "Nam Chậm Rãi", "gender": "male", "style": "calm", "language": "vi"},
    "nam-nhanh": {"name": "Nam Năng Động", "gender": "male", "style": "promo", "language": "vi"},
    "nam-truyen-cam": {"name": "Nam Truyền Cảm", "gender": "male", "style": "story", "language": "vi"},
    "nu-calm": {"name": "Nữ Điềm Đạm", "gender": "female", "style": "calm", "language": "vi"},
    "nu-cham": {"name": "Nữ Chậm Rãi", "gender": "female", "style": "calm", "language": "vi"},
    "nu-luu-loat": {"name": "Nữ Lưu Loát", "gender": "female", "style": "news", "language": "vi"},
    "nu-nhan-nha": {"name": "Nữ Nhấn Nhá", "gender": "female", "style": "dramatic", "language": "vi"},
    "nu-nhe-nhang": {"name": "Nữ Nhẹ Nhàng", "gender": "female", "style": "calm", "language": "vi"},
}

_XTTS_V2_FEMALE_SPEAKERS: frozenset[str] = frozenset(
    {
        "Claribel Dervla",
        "Daisy Studious",
        "Gracie Wise",
        "Tammie Ema",
        "Alison Dietlinde",
        "Ana Florence",
        "Annmarie Nele",
        "Asya Anara",
        "Brenda Stern",
        "Gitta Nikolina",
        "Henriette Usha",
        "Sofia Hellen",
        "Tammy Grit",
        "Tanja Adelina",
        "Vjollca Johnnie",
        "Nova Hogarth",
        "Maja Ruoho",
        "Uta Obando",
        "Lidiya Szekeres",
        "Chandra MacFarland",
        "Szofi Granger",
        "Camilla Holmström",
        "Lilya Stainthorpe",
        "Zofija Kendrick",
        "Narelle Moon",
        "Barbora MacLean",
        "Alexandra Hisakawa",
        "Alma María",
        "Rosemary Okafor",
    }
)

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
        entry: dict[str, Any] = {
            "id": vid,
            "name": name,
            "description": desc,
            "language": str(item.get("language") or "vi"),
            "is_default": is_default,
        }
        for key in ("gender", "age", "accent", "style"):
            val = str(item.get(key) or "").strip()
            if val:
                entry[key] = val
        voices.append(entry)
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
        entry: dict[str, Any] = {
            "id": str(vid),
            "name": name,
            "description": desc,
            "language": str(info.get("language") or "vi"),
            "is_default": is_default,
        }
        for key in ("gender", "age", "accent", "style"):
            val = str(info.get(key) or "").strip()
            if val:
                entry[key] = val
        voices.append(entry)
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
        entry: dict[str, Any] = {
            "id": vid,
            "name": name,
            "description": _clean_voice_description(raw_desc, name),
            "language": str(info.get("language") or "vi"),
            "is_default": is_default,
        }
        for key in ("gender", "age", "accent", "style"):
            val = str(info.get(key) or "").strip()
            if val:
                entry[key] = val
        voices.append(entry)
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


def _zerotts_user_voices_dir() -> Path:
    override = os.environ.get("ZEROTTS_VOICES_HOME", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".zerotts" / "voices"


def _zerotts_voice_entry(vid: str, meta_path: Path | None) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    if meta_path is not None and meta_path.is_file():
        with contextlib.suppress(OSError, ValueError):
            raw = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                meta = raw

    name = str(meta.get("name") or vid).strip() or vid
    language = str(meta.get("language") or "vi").strip() or "vi"
    desc = str(meta.get("description") or meta.get("label") or "").strip()
    if not desc:
        parts = [
            str(meta.get(key) or "").strip()
            for key in ("gender", "accent", "style", "register")
            if str(meta.get(key) or "").strip()
        ]
        desc = ", ".join(parts) if parts else f"ZeroTTS voice ({vid})"
    entry: dict[str, Any] = {
        "id": vid,
        "name": name,
        "description": desc,
        "language": language,
        "is_default": False,
    }
    for key in ("gender", "age", "accent", "style"):
        val = str(meta.get(key) or "").strip()
        if val:
            entry[key] = val
    return entry


def _find_zerotts_voices(record: ModelRecord, settings: Settings) -> list[dict[str, Any]]:
    roots = [folder / "voices" for folder in _candidate_model_dirs(record, settings)]
    roots.append(_zerotts_user_voices_dir())

    by_id: dict[str, dict[str, Any]] = {}
    for root in roots:
        if not root.is_dir():
            continue
        for item in sorted(root.iterdir()):
            if item.is_dir():
                has_pack = (
                    (item / "voice.npz").is_file()
                    or (item / "meta.json").is_file()
                    or any(item.glob("*.npz"))
                )
                if has_pack:
                    by_id[item.name] = _zerotts_voice_entry(item.name, item / "meta.json")
            elif item.is_file() and item.suffix.lower() == ".npz":
                by_id[item.stem] = _zerotts_voice_entry(item.stem, None)

    voices = list(by_id.values())
    if not voices:
        return []
    has_maichi = any(v["id"] == "maichi" for v in voices)
    for idx, entry in enumerate(voices):
        entry["is_default"] = (entry["id"] == "maichi") if has_maichi else (idx == 0)
    return voices


_XTTS_V2_FALLBACK_SPEAKERS: tuple[str, ...] = (
    "Claribel Dervla",
    "Daisy Studious",
    "Gracie Wise",
    "Tammie Ema",
    "Alison Dietlinde",
    "Ana Florence",
    "Annmarie Nele",
    "Asya Anara",
    "Brenda Stern",
    "Gitta Nikolina",
    "Henriette Usha",
    "Sofia Hellen",
    "Tammy Grit",
    "Tanja Adelina",
    "Vjollca Johnnie",
    "Andrew Chipper",
    "Badr Odhiambo",
    "Dionisio Schuyler",
    "Royston Min",
    "Viktor Eka",
    "Abrahan Mack",
    "Adde Michal",
    "Baldur Sanjin",
    "Craig Gutsy",
    "Damien Black",
    "Gilberto Mathias",
    "Ilkin Urbano",
    "Kazuhiko Atallah",
    "Ludvig Milivoj",
    "Suad Qasim",
    "Torcull Diarmuid",
    "Viktor Menelaos",
    "Zacharie Aimilios",
    "Nova Hogarth",
    "Maja Ruoho",
    "Uta Obando",
    "Lidiya Szekeres",
    "Chandra MacFarland",
    "Szofi Granger",
    "Camilla Holmström",
    "Lilya Stainthorpe",
    "Zofija Kendrick",
    "Narelle Moon",
    "Barbora MacLean",
    "Alexandra Hisakawa",
    "Alma María",
    "Rosemary Okafor",
    "Ige Behringer",
    "Filip Traverse",
    "Damjan Chapman",
    "Wulf Carlevaro",
    "Aaron Dreschner",
    "Kumar Dahl",
    "Eugenio Mataracı",
    "Ferran Simen",
    "Xavier Hayasaka",
    "Luis Moray",
    "Marcos Rudaski",
)

_VIXTTS_SAMPLE_LABELS: dict[str, tuple[str, str]] = {
    "vi_sample": ("Vietnamese Default", "vi"),
    "nam-calm": ("Nam (Calm)", "vi"),
    "nam-cham": ("Nam (Chậm / Slow)", "vi"),
    "nam-nhanh": ("Nam (Nhanh / Fast)", "vi"),
    "nam-truyen-cam": ("Nam (Truyền cảm)", "vi"),
    "nu-calm": ("Nữ (Calm)", "vi"),
    "nu-cham": ("Nữ (Chậm / Slow)", "vi"),
    "nu-luu-loat": ("Nữ (Lưu loát)", "vi"),
    "nu-nhan-nha": ("Nữ (Nhấn nhá)", "vi"),
    "nu-nhe-nhang": ("Nữ (Nhẹ nhàng)", "vi"),
}


def _xtts_v2_speaker_entries() -> list[dict[str, Any]]:
    return [
        {
            "id": sid,
            "name": sid,
            "description": "XTTS-v2 built-in speaker",
            "language": "en",
            "is_default": sid == "Claribel Dervla",
        }
        for sid in _XTTS_V2_FALLBACK_SPEAKERS
    ]


def _find_coqui_xtts_voices(record: ModelRecord, settings: Settings) -> list[dict[str, Any]]:
    is_vixtts = "vixtts" in record.hf_repo_id.lower()
    for folder in _candidate_model_dirs(record, settings):
        if (folder / "speakers_xtts.pth").is_file() and not is_vixtts:
            return _xtts_v2_speaker_entries()

        candidates: list[Path] = []
        vi_root = folder / "vi_sample.wav"
        if vi_root.is_file():
            candidates.append(vi_root)
        samples_dir = folder / "samples"
        if samples_dir.is_dir():
            candidates.extend(sorted(samples_dir.glob("*.wav")))
        if candidates:
            seen: set[str] = set()
            has_vi_default = any(p.stem == "vi_sample" for p in candidates)
            voices: list[dict[str, Any]] = []
            for idx, wav_path in enumerate(candidates):
                vid = wav_path.stem
                if vid in seen:
                    continue
                seen.add(vid)
                label, lang = _VIXTTS_SAMPLE_LABELS.get(
                    vid.lower(),
                    (vid.replace("-", " ").replace("_", " ").title(), "vi" if is_vixtts else "en"),
                )
                voices.append(
                    {
                        "id": vid,
                        "name": label,
                        "description": f"Built-in reference voice ({wav_path.name})",
                        "language": lang,
                        "is_default": (vid == "vi_sample") if has_vi_default else (idx == 0),
                    }
                )
            return voices

    if "xtts-v2" in record.hf_repo_id.lower():
        return _xtts_v2_speaker_entries()
    return []


def voice_preview_cache_dir(settings: Settings) -> Path:
    """Return directory storing persistent disk-cached model preset preview WAVs."""
    return settings.outputs_dir / ".voice_previews"


def voice_preview_cache_key(hf_repo_id: str, voice_id: str | None) -> str:
    """Compute a deterministic, filesystem-safe 24-hex cache key for a preset voice preview."""
    raw_vid = (voice_id or "").strip()
    normalized_vid = "__default__" if not raw_vid or raw_vid == "__default__" else raw_vid
    seed = f"{hf_repo_id.strip().lower()}::{normalized_vid}"
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()[:24]


def find_bundled_voice_sample(
    record: ModelRecord,
    settings: Settings,
    voice_id: str,
) -> Path | None:
    """Locate an existing bundled reference WAV packaged inside the model repo (e.g. viXTTS)."""
    vid = voice_id.strip()
    if not vid or "/" in vid or "\\" in vid or ".." in vid:
        return None
    for folder in _candidate_model_dirs(record, settings):
        if vid == "vi_sample":
            vi_root = folder / "vi_sample.wav"
            if vi_root.is_file():
                return vi_root
        samples_dir = folder / "samples"
        if samples_dir.is_dir():
            resolved_dir = samples_dir.resolve()
            candidate = (samples_dir / f"{vid}.wav").resolve()
            if candidate.parent == resolved_dir and candidate.is_file():
                return candidate
    return None


def _normalize_language_code(raw: str | None, fallback: str = "") -> str:
    val = (raw or "").strip().lower().replace("_", "-")
    if not val:
        return fallback
    primary = val.split("-", 1)[0]
    aliases = {"jp": "ja", "cn": "zh", "vn": "vi", "kr": "ko", "eng": "en", "vie": "vi"}
    return aliases.get(primary, primary)


def _strip_meta_prefix(text: str) -> str:
    cleaned = text.strip().lstrip("⭐").strip()
    cleaned = re.sub(r"^[—\-–:·\s]+", "", cleaned).strip()
    return cleaned


def _extract_accent(text: str) -> tuple[str, str]:
    """Extract canonical accent code and return text with region phrases stripped."""
    lowered = text.lower()
    region_rules: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("north", ("miền bắc", "mien bac", "bắc bộ", "bac bo", "hà nội", "ha noi", "northern")),
        ("central", ("miền trung", "mien trung", "trung bộ", "trung bo", "huế", "hue", "đà nẵng", "da nang", "central")),
        ("south", ("miền nam", "mien nam", "nam bộ", "nam bo", "sài gòn", "sai gon", "tp.hcm", "southern")),
        ("us", ("female us", "male us", "american english", "us english", "(us)")),
        ("uk", ("female uk", "male uk", "british english", "uk english", "(uk)")),
    )
    accent = ""
    scrubbed = lowered
    for code, phrases in region_rules:
        for phrase in phrases:
            if phrase in scrubbed:
                if not accent:
                    accent = code
                scrubbed = scrubbed.replace(phrase, " ")

    # Match standalone region tokens like "· Bắc ·" or "accent: north/south"
    standalone_rules: tuple[tuple[str, str], ...] = (
        ("north", r"\b(?:bắc|bac|north)\b"),
        ("central", r"\b(?:trung|central)\b"),
        ("south", r"\b(?:south)\b"),
        ("us", r"\bus\b"),
        ("uk", r"\buk\b"),
    )
    for code, pattern in standalone_rules:
        if re.search(pattern, scrubbed):
            if not accent:
                accent = code
            scrubbed = re.sub(pattern, " ", scrubbed)
    return accent, scrubbed


def _extract_gender(text: str, raw_gender: str = "") -> str:
    explicit = raw_gender.strip().lower()
    if explicit in {"male", "nam", "m", "man", "boy"}:
        return "male"
    if explicit in {"female", "nữ", "nu", "f", "woman", "girl"}:
        return "female"

    # Strip region phrases ("miền nam", "nam bộ", etc.) BEFORE matching standalone "nam"
    _, scrubbed = _extract_accent(text)
    if re.search(r"\b(?:female|nữ|nu|woman|girl|cô gái|giọng nữ)\b", scrubbed):
        return "female"
    if re.search(r"\b(?:male|nam|man|boy|chàng trai|giọng nam)\b", scrubbed):
        return "male"
    return ""


def _extract_age(text: str, raw_age: str = "") -> str:
    haystack = f"{raw_age} {text}".lower()
    age_rules: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("child", ("child", "kid", "trẻ em", "thiếu nhi", "bé ")),
        ("teen", ("teen", "teenager", "thiếu niên", "học sinh")),
        ("young", ("young", "20s", "youth", "trẻ trung", "thanh niên")),
        ("senior", ("senior", "elderly", "60s", "70s", "cao tuổi", "lớn tuổi", "ông lão", "bà lão")),
        ("mature", ("mature", "middle-aged", "40s", "50s", "trung niên", "chững chạc")),
        ("adult", ("adult", "30s", "trưởng thành")),
    )
    for code, keywords in age_rules:
        if any(kw in haystack for kw in keywords):
            return code
    return ""


def _extract_style(text: str, raw_style: str = "") -> str:
    haystack = f"{raw_style} {text}".lower()
    style_rules: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("story", ("story", "truyện", "truyền cảm", "kể chuyện", "narrat")),
        ("news", ("news", "tin tức", "phát thanh", "broadcast", "lưu loát")),
        ("promo", ("promo", "energetic", "quảng cáo", "năng động", "sôi nổi", "nhanh")),
        ("documentary", ("documentary", "tài liệu", "thuyết minh")),
        ("podcast", ("podcast", "review")),
        ("educational", ("educational", "guide", "giáo dục", "hướng dẫn", "giảng")),
        ("dramatic", ("dramatic", "trailer", "kịch tính", "nhấn nhá")),
        ("playful", ("playful", "animated", "vui nhộn", "hoạt hình")),
        ("calm", ("calm", "nhẹ nhàng", "điềm đạm", "chậm", "asmr", "soothing", "warm", "ấm áp", "soft")),
        ("conversational", ("conversational", "tự nhiên", "đời thường", "trò chuyện")),
    )
    for code, keywords in style_rules:
        if any(kw in haystack for kw in keywords):
            return code
    return ""


def _normalize_display_name(raw_name: str, vid: str) -> tuple[str, str]:
    """Strip trailing parenthetical metadata and format slug/ASCII names nicely."""
    cleaned = _strip_meta_prefix(raw_name or vid)
    paren_meta = ""
    match = _TRAILING_PARENS_RE.search(cleaned)
    if match:
        paren_meta = match.group(1).strip()
        base = cleaned[: match.start()].strip()
        if base:
            cleaned = base

    if _NON_ASCII_LETTER_RE.search(cleaned):
        return cleaned, paren_meta

    slug_key = re.sub(r"[\s_\-]+", "", cleaned).lower()
    if slug_key in _VIETNAMESE_NAME_MAP:
        return _VIETNAMESE_NAME_MAP[slug_key], paren_meta

    tokens = [tok for tok in re.split(r"[\s_\-]+", cleaned) if tok]
    if not tokens:
        return vid, paren_meta

    if any("_" in raw_name or "-" in raw_name for _ in (0,)) or cleaned.islower():
        mapped_tokens = [_VIETNAMESE_NAME_MAP.get(tok.lower(), tok.title()) for tok in tokens]
        return " ".join(mapped_tokens), paren_meta
    return " ".join(tokens), paren_meta


def normalize_model_voice(
    raw: dict[str, Any],
    *,
    record: ModelRecord,
    settings: Settings,
) -> dict[str, Any]:
    """Return a clean, standardized preset voice entry without altering its model-side ID."""
    vid = str(raw.get("id") or raw.get("name") or "").strip()
    raw_name = str(raw.get("name") or vid).strip()
    raw_desc = _strip_meta_prefix(str(raw.get("description") or raw.get("label") or ""))
    lang = _normalize_language_code(str(raw.get("language") or ""))
    gender = ""
    age = ""
    accent = ""
    style = ""
    display_name = raw_name or vid
    paren_meta = ""

    repo_lower = record.hf_repo_id.lower()
    driver_lower = record.driver_id.lower()
    is_kokoro = "kokoro" in driver_lower or "kokoro" in repo_lower
    is_coqui_xtts = "xtts-v2" in repo_lower or (
        "coqui" in driver_lower and "vixtts" not in repo_lower
    )

    kokoro_match = _KOKORO_PREFIX_RE.match(vid) if is_kokoro else None
    if kokoro_match:
        lang_code, gender_code, stem = kokoro_match.groups()
        lang, accent = _KOKORO_LANG_MAP.get(lang_code.lower(), (lang or "en", ""))
        gender = "female" if gender_code.lower() == "f" else "male"
        display_name = " ".join(part.title() for part in re.split(r"[_\-]+", stem) if part)
    elif vid.lower() in _VIXTTS_STANDARD_PRESETS:
        spec = _VIXTTS_STANDARD_PRESETS[vid.lower()]
        display_name = spec["name"]
        gender = spec["gender"]
        style = spec["style"]
        lang = lang or spec["language"]
    else:
        display_name, paren_meta = _normalize_display_name(raw_name, vid)

    if is_coqui_xtts and vid in set(_XTTS_V2_FALLBACK_SPEAKERS):
        gender = "female" if vid in _XTTS_V2_FEMALE_SPEAKERS else "male"
        age = "adult"

    combined_meta = " ".join(part for part in (paren_meta, raw_desc) if part)
    if not gender:
        gender = _extract_gender(combined_meta, str(raw.get("gender") or ""))
    if not accent:
        accent, _ = _extract_accent(f"{raw.get('accent') or ''} {combined_meta}")
    if not age:
        age = _extract_age(combined_meta, str(raw.get("age") or ""))
    if not style:
        style = _extract_style(combined_meta, str(raw.get("style") or ""))

    if not lang:
        is_vi_model = (
            "vieneu" in repo_lower
            or "vieneu" in driver_lower
            or "zerotts" in repo_lower
            or "zerotts" in driver_lower
            or "vixtts" in repo_lower
            or "viet" in repo_lower
        )
        lang = "vi" if is_vi_model else "en"

    clean_desc = _clean_voice_description(raw_desc, display_name) if raw_desc else ""
    if clean_desc == display_name:
        clean_desc = ""

    preview_audio_url, preview_cached = compute_preset_preview_info(record, settings, vid)

    return {
        "id": vid,
        "name": display_name,
        "description": clean_desc,
        "language": lang,
        "gender": gender,
        "age": age,
        "accent": accent,
        "style": style,
        "is_default": bool(raw.get("is_default", False)),
        "preview_audio_url": preview_audio_url,
        "preview_cached": preview_cached,
        "favorite": False,
        "is_customized": False,
    }


def compute_preset_preview_info(
    record: ModelRecord,
    settings: Settings,
    raw_vid: str,
) -> tuple[str | None, bool]:
    """Compute preview WAV URL and cache status for a model preset voice ID."""
    bundled = find_bundled_voice_sample(record, settings, raw_vid)
    if bundled is not None:
        return f"/api/v1/models/{record.id}/voices/bundled?voice_id={quote(raw_vid, safe='')}", True

    cache_key = voice_preview_cache_key(record.hf_repo_id, raw_vid)
    cached_wav = voice_preview_cache_dir(settings) / f"{cache_key}.wav"
    if cached_wav.is_file() and cached_wav.stat().st_size > 44:
        return f"/api/v1/models/voice-previews/{cache_key}", True
    return None, False


VOICE_PRESET_OVERRIDES_SETTING_KEY = "voice_preset_overrides"
CUSTOMIZABLE_VOICE_META_FIELDS: tuple[str, ...] = (
    "name",
    "gender",
    "age",
    "accent",
    "style",
    "language",
    "description",
)
ALLOWED_VOICE_GENDERS = frozenset({"", "male", "female"})
ALLOWED_VOICE_AGES = frozenset({"", "child", "teen", "young", "adult", "mature", "senior"})
ALLOWED_VOICE_ACCENTS = frozenset({"", "north", "central", "south", "us", "uk"})
ALLOWED_VOICE_STYLES = frozenset(
    {
        "",
        "story",
        "conversational",
        "news",
        "promo",
        "documentary",
        "podcast",
        "educational",
        "dramatic",
        "playful",
        "calm",
    }
)


def validate_voice_meta_fields(
    *,
    name: str | None = None,
    gender: str | None = None,
    age: str | None = None,
    accent: str | None = None,
    style: str | None = None,
    language: str | None = None,
    description: str | None = None,
) -> dict[str, str]:
    """Validate and normalize editable voice metadata fields (raises ValueError on invalid attr)."""
    validated: dict[str, str] = {}
    checks: tuple[tuple[str, str | None, frozenset[str]], ...] = (
        ("gender", gender, ALLOWED_VOICE_GENDERS),
        ("age", age, ALLOWED_VOICE_AGES),
        ("accent", accent, ALLOWED_VOICE_ACCENTS),
        ("style", style, ALLOWED_VOICE_STYLES),
    )
    for field_name, raw_val, allowed in checks:
        if raw_val is None:
            continue
        cleaned = raw_val.strip().lower()
        if cleaned not in allowed:
            raise ValueError(f"Invalid {field_name} '{raw_val}'")
        validated[field_name] = cleaned
    if language is not None:
        validated["language"] = language.strip().lower()
    if description is not None:
        validated["description"] = description.strip()
    if name is not None:
        validated["name"] = name.strip()
    return validated


async def apply_preset_voice_patch(
    *,
    target: VoiceProfile,
    record: ModelRecord | None,
    settings: Settings,
    pool: ModelPool | None,
    validated: dict[str, str],
    favorite: bool | None = None,
    reset_meta: bool = False,
) -> None:
    """Apply validated metadata edits, favorite toggle, or default reset onto a preset row."""
    raw_vid = (target.preset_voice_id or target.id).strip()
    if reset_meta:
        if record is not None:
            _, default_voices = await discover_model_voices(record, settings, pool)
            default_item = next(
                (v for v in default_voices if str(v.get("id") or "").strip() == raw_vid),
                None,
            )
            if default_item is not None:
                target.name = str(default_item.get("name") or raw_vid)
                target.gender = str(default_item.get("gender") or "")
                target.age = str(default_item.get("age") or "")
                target.accent = str(default_item.get("accent") or "")
                target.style = str(default_item.get("style") or "")
                target.language = str(default_item.get("language") or "en")
                target.description = str(default_item.get("description") or "")
        target.is_customized = False
    else:
        has_meta_edit = False
        for field_name, val in validated.items():
            if field_name == "name":
                if val:
                    target.name = val
                    has_meta_edit = True
            else:
                setattr(target, field_name, val)
                has_meta_edit = True
        if has_meta_edit:
            target.is_customized = True

    if favorite is not None:
        target.favorite = bool(favorite)


def preset_override_key(hf_repo_id: str, voice_id: str) -> str:
    """Return canonical SQLite override map key for a model preset voice."""
    return f"{hf_repo_id.strip().lower()}::{voice_id.strip()}"


def apply_voice_override(
    voice: dict[str, Any],
    override: dict[str, Any] | None,
) -> dict[str, Any]:
    """Merge user metadata overrides and favorite status onto a normalized preset voice."""
    merged = dict(voice)
    if not isinstance(override, dict) or not override:
        merged["favorite"] = False
        merged["is_customized"] = False
        return merged

    merged["favorite"] = bool(override.get("favorite", False))
    is_customized = False
    for field in CUSTOMIZABLE_VOICE_META_FIELDS:
        if field not in override or override[field] is None:
            continue
        val = str(override[field]).strip()
        if field == "name":
            if val:
                merged["name"] = val
                is_customized = True
        else:
            merged[field] = val
            is_customized = True
    merged["is_customized"] = is_customized
    return merged


QWEN3_CUSTOM_SPEAKERS: tuple[tuple[str, str, str, str, str], ...] = (
    ("Vivian", "Vivian", "female", "zh", "Bright, slightly edgy young female voice (native Chinese)."),
    ("Serena", "Serena", "female", "zh", "Warm, gentle young female voice (native Chinese)."),
    ("Uncle_Fu", "Uncle Fu", "male", "zh", "Seasoned male voice with a low, mellow timbre (native Chinese)."),
    ("Dylan", "Dylan", "male", "zh", "Youthful Beijing male voice with clear, natural timbre."),
    ("Eric", "Eric", "male", "zh", "Lively Chengdu male voice with a slightly husky brightness."),
    ("Ryan", "Ryan", "male", "en", "Dynamic male voice with strong rhythmic drive (native English)."),
    ("Aiden", "Aiden", "male", "en", "Sunny American male voice with a clear midrange."),
    ("Ono_Anna", "Ono Anna", "female", "ja", "Playful Japanese female voice with a light, nimble timbre."),
    ("Sohee", "Sohee", "female", "ko", "Warm Korean female voice with rich emotion."),
)


def _find_qwen3_custom_voices(record: ModelRecord) -> list[dict[str, Any]]:
    repo_low = record.hf_repo_id.lower()
    if "customvoice" not in repo_low and "custom-voice" not in repo_low:
        return []
    return [
        {
            "id": sid,
            "name": name,
            "gender": gender,
            "language": lang,
            "description": desc,
            "is_default": idx == 0,
        }
        for idx, (sid, name, gender, lang, desc) in enumerate(QWEN3_CUSTOM_SPEAKERS)
    ]


def _find_native_vieneu_voices(record: ModelRecord, settings: Settings) -> list[dict[str, Any]]:
    """Return the model's own voices when a compiled worker runs this VieNeu model.

    v3 models ship a manifest; the older GGUF models ship `voices.json`.
    """
    driver = load_driver_registry(settings).get(record.driver_id)
    if driver is None or driver.manifest.id != "vieneu-tts":
        return []
    if resolve_native_binary_for_driver(driver, record.local_path, settings) is None:
        return []
    folders = _candidate_model_dirs(record, settings)
    for relative in ("gguf/voices/manifest.json", "voices.json"):
        for folder in folders:
            if voices := parse_vieneu_voices_json(folder / relative):
                return voices
    return []


async def discover_model_voices(
    record: ModelRecord,
    settings: Settings,
    pool: ModelPool | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Discover built-in voices: live worker first, then authoritative SDK asset/manifest (0 RAM).

    Native VieNeu workers read their voices from the model's own files, so those are used directly:
    the voice ids stay the same whether or not the model is loaded.
    """
    raw_voices = _find_native_vieneu_voices(record, settings)
    source = "manifest" if raw_voices else "none"

    worker = pool.get_loaded_worker(record.id) if pool is not None else None
    if worker is not None and not raw_voices:
        with contextlib.suppress(Exception):
            res = await worker.call("list_voices", {}, timeout=15.0)
            worker_voices = res.get("voices") or []
            if worker_voices:
                source = "worker"
                raw_voices = list(worker_voices)

    if not raw_voices:
        is_vieneu = "vieneu" in record.driver_id.lower() or "vieneu" in record.hf_repo_id.lower()
        is_zerotts = "zerotts" in record.driver_id.lower() or "zerotts" in record.hf_repo_id.lower()
        is_coqui = "coqui" in record.driver_id.lower() or "xtts" in record.hf_repo_id.lower()
        repo_low = record.hf_repo_id.lower()
        is_qwen3_custom = (
            "qwen3" in record.driver_id.lower() or "qwen3-tts" in repo_low
        ) and ("customvoice" in repo_low or "custom-voice" in repo_low)

        if is_vieneu and (vieneu_voices := _find_vieneu_voices(record, settings)):
            source, raw_voices = "manifest", vieneu_voices
        elif is_zerotts and (zerotts_voices := _find_zerotts_voices(record, settings)):
            source, raw_voices = "manifest", zerotts_voices
        elif is_coqui and (coqui_voices := _find_coqui_xtts_voices(record, settings)):
            source, raw_voices = "builtin", coqui_voices
        elif is_qwen3_custom and (qwen_voices := _find_qwen3_custom_voices(record)):
            source, raw_voices = "builtin", qwen_voices
        elif manifest_voices := _find_manifest_voices(record, settings):
            source, raw_voices = "manifest", manifest_voices
        elif "kokoro" in record.driver_id.lower() or "kokoro" in record.hf_repo_id.lower():
            source, raw_voices = "builtin", _find_kokoro_voices(record)

    normalized = [
        normalize_model_voice(item, record=record, settings=settings)
        for item in raw_voices
        if isinstance(item, dict)
    ]
    return source, normalized


async def load_preset_overrides(session: Any) -> dict[str, dict[str, Any]]:
    """Load persisted preset voice metadata overrides and favorites from SQLite."""
    row = await session.get(SettingRecord, VOICE_PRESET_OVERRIDES_SETTING_KEY)
    if row is None or not row.value_json:
        return {}
    try:
        parsed = json.loads(row.value_json)
        if isinstance(parsed, dict):
            return {str(k): dict(v) for k, v in parsed.items() if isinstance(v, dict)}
    except ValueError:
        pass
    return {}


async def save_preset_overrides(
    session: Any,
    overrides: dict[str, dict[str, Any]],
) -> None:
    """Persist preset voice overrides into the current SQLAlchemy session without committing."""
    row = await session.get(SettingRecord, VOICE_PRESET_OVERRIDES_SETTING_KEY)
    payload_json = json.dumps(overrides, ensure_ascii=False)
    if row is None:
        session.add(SettingRecord(key=VOICE_PRESET_OVERRIDES_SETTING_KEY, value_json=payload_json))
    else:
        row.value_json = payload_json


def merge_voice_overrides(
    voices: list[dict[str, Any]],
    hf_repo_id: str,
    overrides: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Apply saved metadata overrides and favorites onto normalized preset voices."""
    return [
        apply_voice_override(
            v,
            overrides.get(preset_override_key(hf_repo_id, str(v.get("id") or ""))),
        )
        for v in voices
    ]


async def sync_model_preset_voices(
    *,
    session: Any,
    record: ModelRecord,
    settings: Settings,
    pool: ModelPool | None = None,
) -> tuple[str, list[VoiceProfile]]:
    """Sync a TTS model's built-in voices into `voice_profiles` without clobbering user edits."""
    existing_rows = list(
        (
            await session.execute(
                select(VoiceProfile).where(
                    VoiceProfile.source_model_id == record.id,
                    VoiceProfile.voice_type == "preset",
                )
            )
        )
        .scalars()
        .all()
    )
    if record.task_type != "tts":
        return "none", []

    source, discovered = await discover_model_voices(record, settings, pool)
    if not discovered:
        return source, existing_rows

    legacy_overrides = await load_preset_overrides(session)
    existing_by_vid: dict[str, VoiceProfile] = {
        str(r.preset_voice_id): r for r in existing_rows if r.preset_voice_id
    }

    discovered_ids: list[str] = []
    for item in discovered:
        raw_vid = str(item.get("id") or "").strip()
        if not raw_vid:
            continue
        if raw_vid not in discovered_ids:
            discovered_ids.append(raw_vid)
        is_def = bool(item.get("is_default", False))
        row = existing_by_vid.get(raw_vid)
        if row is None:
            override = legacy_overrides.get(preset_override_key(record.hf_repo_id, raw_vid))
            merged = apply_voice_override(item, override)
            row = VoiceProfile(
                voice_type="preset",
                source_model_id=record.id,
                preset_voice_id=raw_vid,
                name=str(merged.get("name") or raw_vid),
                language=str(merged.get("language") or "en"),
                description=str(merged.get("description") or ""),
                default_model_id=record.id,
                tags_json="[]",
                gender=str(merged.get("gender") or ""),
                age=str(merged.get("age") or ""),
                accent=str(merged.get("accent") or ""),
                style=str(merged.get("style") or ""),
                favorite=bool(merged.get("favorite", False)),
                is_default=bool(merged.get("is_default", False)),
                is_customized=bool(merged.get("is_customized", False)),
            )
            session.add(row)
            existing_by_vid[raw_vid] = row
        else:
            row.is_default = is_def
            row.default_model_id = record.id
            if not row.is_customized:
                row.name = str(item.get("name") or raw_vid)
                row.language = str(item.get("language") or "en")
                row.description = str(item.get("description") or "")
                row.gender = str(item.get("gender") or "")
                row.age = str(item.get("age") or "")
                row.accent = str(item.get("accent") or "")
                row.style = str(item.get("style") or "")

    await session.flush()
    refreshed = list(
        (
            await session.execute(
                select(VoiceProfile).where(
                    VoiceProfile.source_model_id == record.id,
                    VoiceProfile.voice_type == "preset",
                )
            )
        )
        .scalars()
        .all()
    )
    by_vid = {str(r.preset_voice_id): r for r in refreshed if r.preset_voice_id}
    ordered = [by_vid[vid] for vid in discovered_ids if vid in by_vid]
    return source, ordered


async def sync_all_installed_model_presets(
    *,
    db: Any,
    settings: Settings,
    pool: ModelPool | None = None,
) -> int:
    """Purge orphaned preset rows and sync presets for all installed TTS models."""
    total = 0
    async with db.session_factory() as session:
        model_rows = (await session.execute(select(ModelRecord))).scalars().all()
        valid_ids = {m.id for m in model_rows}
        preset_rows = (
            await session.execute(select(VoiceProfile).where(VoiceProfile.voice_type == "preset"))
        ).scalars().all()
        orphan_ids = [
            p.id for p in preset_rows if not p.source_model_id or p.source_model_id not in valid_ids
        ]
        if orphan_ids:
            await session.execute(delete(VoiceProfile).where(VoiceProfile.id.in_(orphan_ids)))

        for model in model_rows:
            if model.task_type == "tts":
                _, synced = await sync_model_preset_voices(
                    session=session,
                    record=model,
                    settings=settings,
                    pool=pool,
                )
                total += len(synced)
        await session.commit()
    return total


def invalidate_preset_sync_cache(state: Any, model_id: str | None = None) -> None:
    """Clear in-process lazy-sync marker so updated/reloaded models re-sync presets cleanly."""
    synced_ids = getattr(state, "_preset_synced_model_ids", None)
    if not isinstance(synced_ids, set):
        return
    if model_id is None:
        synced_ids.clear()
    else:
        synced_ids.discard(model_id)


async def ensure_installed_presets_synced(
    state: Any,
    *,
    model_id_or_repo: str | None = None,
    force: bool = False,
) -> None:
    """Lazily sync TTS model preset voices once per process (handles externally seeded DB rows)."""
    synced_ids = getattr(state, "_preset_synced_model_ids", None)
    if not isinstance(synced_ids, set):
        synced_ids = set()
        with contextlib.suppress(Exception):
            state._preset_synced_model_ids = synced_ids

    model_filter = (model_id_or_repo or "").strip().lower()
    pool = getattr(state, "pool", None)
    async with state.db.session_factory() as session:
        rows = (
            await session.execute(select(ModelRecord).where(ModelRecord.task_type == "tts"))
        ).scalars().all()
        if model_filter:
            rows = [
                r
                for r in rows
                if r.id.lower() == model_filter or r.hf_repo_id.strip().lower() == model_filter
            ]
        dirty = False
        for record in rows:
            if force or record.id not in synced_ids:
                await sync_model_preset_voices(
                    session=session,
                    record=record,
                    settings=state.settings,
                    pool=pool,
                )
                synced_ids.add(record.id)
                dirty = True
        if dirty:
            await session.commit()


def _empty_supported_tags() -> dict[str, object]:
    return {"sounds": [], "delivery": [], "pause": "[pause Xs]", "syntax": "pause_only"}


def _empty_expression_support() -> dict[str, object]:
    return {
        "supports_emotion_tone": False,
        "emotion_presets": [],
        "supports_style_prompt": False,
        "style_prompt_mode": "none",
        "structured_style_hint": None,
    }


def _find_model_by_ref(models: list[ModelRecord], model_ref: str | None) -> ModelRecord | None:
    needle = (model_ref or "").strip().lower()
    if not needle:
        return None
    for m in models:
        if m.id.lower() == needle or m.hf_repo_id.strip().lower() == needle:
            return m
    return None


def _model_tags_and_expression(
    model: ModelRecord,
    registry: dict[str, DriverSpec],
    *,
    is_cloned_voice: bool,
) -> tuple[dict[str, object], dict[str, object]]:
    driver_emotions = (
        list(registry[model.driver_id].manifest.capabilities.emotions)
        if model.driver_id in registry
        else []
    )
    supported_tags = resolve_model_supported_tags(
        repo_id=model.hf_repo_id,
        driver_id=model.driver_id,
        task_type=model.task_type,
        driver_emotions=driver_emotions,
    )
    expression_support = resolve_model_expression_support(
        repo_id=model.hf_repo_id,
        driver_id=model.driver_id,
        task_type=model.task_type,
        is_cloned_voice=is_cloned_voice,
    )
    return supported_tags, expression_support


def _compute_voice_capabilities(
    profile: VoiceProfile,
    models: list[ModelRecord],
    registry: dict[str, DriverSpec],
    loaded_ids: set[str],
    override_model_id: str | None = None,
) -> dict[str, object]:
    tts_models = [m for m in models if (m.task_type or "").lower() == "tts"]
    if profile.voice_type == "preset":
        model_id = profile.source_model_id or profile.default_model_id
        owner = _find_model_by_ref(models, model_id)
        if owner is None:
            return {
                "supported_tags": _empty_supported_tags(),
                "expression_support": _empty_expression_support(),
            }
        supported_tags, expression_support = _model_tags_and_expression(
            owner, registry, is_cloned_voice=False
        )
        return {
            "supported_tags": supported_tags,
            "expression_support": expression_support,
        }

    cloning_models = [
        m
        for m in tts_models
        if m.driver_id in registry and bool(registry[m.driver_id].manifest.capabilities.voice_cloning)
    ]
    effective_model = (
        _find_model_by_ref(models, override_model_id)
        or _find_model_by_ref(models, profile.default_model_id)
        or next((m for m in cloning_models if m.id in loaded_ids), None)
        or (cloning_models[0] if cloning_models else None)
        or (tts_models[0] if tts_models else None)
    )
    if effective_model is not None:
        supported_tags, expression_support = _model_tags_and_expression(
            effective_model, registry, is_cloned_voice=True
        )
    else:
        supported_tags, expression_support = _empty_supported_tags(), _empty_expression_support()

    compatible_models: list[dict[str, object]] = []
    for m in cloning_models:
        m_tags, m_expr = _model_tags_and_expression(m, registry, is_cloned_voice=True)
        compatible_models.append(
            {
                "id": m.id,
                "hf_repo_id": m.hf_repo_id,
                "driver_id": m.driver_id,
                "loaded": m.id in loaded_ids,
                "supported_tags": m_tags,
                "expression_support": m_expr,
            }
        )

    return {
        "effective_model_id": effective_model.id if effective_model is not None else None,
        "effective_hf_repo_id": (
            effective_model.hf_repo_id if effective_model is not None else None
        ),
        "supported_tags": supported_tags,
        "expression_support": expression_support,
        "compatible_models": compatible_models,
    }


def serialize_voice_profile(
    profile: VoiceProfile,
    samples: list[VoiceSample],
    *,
    model: ModelRecord | None = None,
    settings: Settings | None = None,
    models: list[ModelRecord] | None = None,
    registry: dict[str, DriverSpec] | None = None,
    loaded_ids: set[str] | None = None,
    override_model_id: str | None = None,
) -> dict[str, Any]:
    """Serialize any VoiceProfile row (cloned, designed, or model preset) into API/MCP format."""
    tags: list[str] = []
    if profile.tags_json:
        with contextlib.suppress(ValueError, TypeError):
            parsed = json.loads(profile.tags_json)
            if isinstance(parsed, list):
                tags = [str(item) for item in parsed if isinstance(item, str)]

    payload: dict[str, Any] = {
        "id": profile.id,
        "type": profile.voice_type,
        "name": profile.name,
        "language": profile.language,
        "description": profile.description,
        "default_model_id": profile.default_model_id,
        "design_prompt": profile.design_prompt,
        "tags": tags,
        "gender": profile.gender,
        "age": profile.age,
        "accent": profile.accent,
        "style": profile.style,
        "favorite": bool(profile.favorite),
        "is_default": bool(profile.is_default),
        "is_customized": bool(profile.is_customized),
        "created_at": profile.created_at.isoformat(),
        "samples": [
            {
                "id": s.id,
                "voice_id": s.voice_id,
                "filename": Path(s.audio_path).name,
                "audio_url": f"/api/v1/voices/samples/{Path(s.audio_path).name}",
                "transcript": s.transcript,
                "duration_sec": s.duration_sec,
            }
            for s in samples
        ],
    }

    if profile.voice_type == "preset":
        raw_vid = (profile.preset_voice_id or "").strip()
        model_id = profile.source_model_id or profile.default_model_id
        payload.update(
            {
                "source_model_id": model_id,
                "model_id": model_id,
                "preset_voice_id": raw_vid,
                "voice_id": raw_vid,
                "scoped_id": f"preset:{model_id}:{raw_vid}" if model_id and raw_vid else None,
                "hf_repo_id": model.hf_repo_id if model is not None else None,
                "driver_id": model.driver_id if model is not None else None,
                "preview_audio_url": None,
                "preview_cached": False,
            }
        )
        if model is not None and settings is not None and raw_vid:
            preview_url, preview_cached = compute_preset_preview_info(model, settings, raw_vid)
            payload["preview_audio_url"] = preview_url
            payload["preview_cached"] = preview_cached
    if models is not None and registry is not None:
        payload.update(
            _compute_voice_capabilities(
                profile,
                models,
                registry,
                loaded_ids or set(),
                override_model_id=override_model_id,
            )
        )
    return payload


def serialize_model_preset_item(
    profile: VoiceProfile,
    *,
    model: ModelRecord,
    settings: Settings,
) -> dict[str, Any]:
    """Serialize a preset VoiceProfile row into the `ModelPresetVoice` picker schema."""
    raw_vid = (profile.preset_voice_id or profile.id).strip()
    preview_url, preview_cached = compute_preset_preview_info(model, settings, raw_vid)
    return {
        "id": raw_vid,
        "profile_id": profile.id,
        "name": profile.name,
        "description": profile.description,
        "language": profile.language,
        "gender": profile.gender,
        "age": profile.age,
        "accent": profile.accent,
        "style": profile.style,
        "is_default": bool(profile.is_default),
        "preview_audio_url": preview_url,
        "preview_cached": preview_cached,
        "favorite": bool(profile.favorite),
        "is_customized": bool(profile.is_customized),
    }


async def list_voice_profiles_from_db(
    state: Any,
    *,
    voice_type: str = "all",
    model_id_or_repo: str | None = None,
    favorite: bool | None = None,
    current_presets_only: bool = False,
) -> list[dict[str, Any]]:
    """Query VoiceProfile rows directly from SQLite with optional type/model/favorite filters.

    `current_presets_only` with a model filter leaves out saved presets the model no longer offers.
    """
    if voice_type != "cloned":
        await ensure_installed_presets_synced(state, model_id_or_repo=model_id_or_repo)

    model_filter = (model_id_or_repo or "").strip().lower()
    registry = load_driver_registry(state.settings)
    pool_status = state.pool.status()
    loaded_ids = {slot["model_id"] for slot in pool_status.get("slots", {}).values()}
    async with state.db.session_factory() as session:
        models = list((await session.execute(select(ModelRecord))).scalars().all())
        models_by_id = {m.id: m for m in models}
        matched_model_ids: set[str] | None = None
        if model_filter:
            matched_model_ids = {
                m.id
                for m in models
                if m.id.lower() == model_filter or m.hf_repo_id.strip().lower() == model_filter
            }

        current_preset_ids: set[str] | None = None
        if current_presets_only and matched_model_ids and voice_type != "cloned":
            current_preset_ids = set()
            for m in models:
                if m.id in matched_model_ids:
                    _, synced = await sync_model_preset_voices(
                        session=session, record=m, settings=state.settings, pool=state.pool
                    )
                    current_preset_ids.update(row.id for row in synced)
            await session.commit()

        stmt = select(VoiceProfile)
        if voice_type in {"cloned", "preset"}:
            stmt = stmt.where(VoiceProfile.voice_type == voice_type)
        if favorite is not None:
            stmt = stmt.where(VoiceProfile.favorite == favorite)
        profiles = list((await session.execute(stmt)).scalars().all())
        samples = (await session.execute(select(VoiceSample))).scalars().all()

    samples_by_voice: dict[str, list[VoiceSample]] = {}
    for sample in samples:
        samples_by_voice.setdefault(sample.voice_id, []).append(sample)

    filtered: list[VoiceProfile] = []
    for p in profiles:
        if matched_model_ids is not None:
            if p.voice_type == "preset" and p.source_model_id not in matched_model_ids:
                continue
            if p.voice_type == "cloned" and voice_type == "preset":
                continue
        if (
            current_preset_ids is not None
            and p.voice_type == "preset"
            and p.id not in current_preset_ids
        ):
            continue
        filtered.append(p)

    filtered.sort(
        key=lambda p: (
            not bool(p.favorite),
            0 if p.voice_type == "cloned" else 1,
            not bool(p.is_default),
            -p.created_at.timestamp(),
        )
    )
    return [
        serialize_voice_profile(
            p,
            samples_by_voice.get(p.id, []),
            model=models_by_id.get(p.source_model_id or ""),
            settings=state.settings,
            models=models,
            registry=registry,
            loaded_ids=loaded_ids,
            override_model_id=model_id_or_repo,
        )
        for p in filtered
    ]


async def resolve_voice_profile_by_ref(
    state: Any,
    voice_ref: str,
) -> tuple[VoiceProfile | None, list[VoiceSample], list[ModelRecord]]:
    """Resolve a voice profile by UUID, `preset:<model>:<vid>`, `preset:<vid>`, `preset_voice_id`, or `name`."""
    trimmed = (voice_ref or "").strip()
    if not trimmed:
        return None, [], []
    await ensure_installed_presets_synced(state)

    async with state.db.session_factory() as session:
        models = list((await session.execute(select(ModelRecord))).scalars().all())
        direct = await session.get(VoiceProfile, trimmed)
        target: VoiceProfile | None = direct

        if target is None:
            all_rows = list((await session.execute(select(VoiceProfile))).scalars().all())
            low = trimmed.lower()

            if low.startswith("preset:"):
                body = trimmed[len("preset:") :].strip()
                if ":" in body:
                    model_key, vid = body.split(":", 1)
                    model_key = model_key.strip()
                    vid_low = vid.strip().lower()
                    matched_model = _find_model_by_ref(models, model_key)
                    matched_mid = matched_model.id if matched_model is not None else model_key
                    target = next(
                        (
                            r
                            for r in all_rows
                            if r.voice_type == "preset"
                            and (r.preset_voice_id or "").lower() == vid_low
                            and (r.source_model_id or "").lower() == matched_mid.lower()
                        ),
                        None,
                    )
                if target is None:
                    body_low = body.lower()
                    target = next(
                        (
                            r
                            for r in all_rows
                            if r.voice_type == "preset"
                            and (r.preset_voice_id or "").lower() == body_low
                        ),
                        None,
                    )

            if target is None:
                target = next(
                    (
                        r
                        for r in all_rows
                        if r.voice_type == "preset"
                        and (r.preset_voice_id or "").lower() == low
                    ),
                    None,
                )

            if target is None:
                name_matches = [r for r in all_rows if r.name.lower() == low]
                name_matches.sort(key=lambda r: (r.voice_type != "cloned", not bool(r.favorite)))
                target = name_matches[0] if name_matches else None

        if target is None:
            return None, [], models
        samples = list(
            (
                await session.execute(
                    select(VoiceSample).where(VoiceSample.voice_id == target.id)
                )
            ).scalars().all()
        )
        return target, samples, models


async def build_voice_detail_payload(
    state: Any,
    voice_ref: str,
    model_id: str | None = None,
) -> dict[str, Any] | None:
    """Build the enriched voice detail payload (`voice`, `delivery_instructions`, `usage_hint`)."""
    target, samples, models = await resolve_voice_profile_by_ref(state, voice_ref)
    if target is None:
        return None
    registry = load_driver_registry(state.settings)
    pool_status = state.pool.status()
    loaded_ids = {slot["model_id"] for slot in pool_status.get("slots", {}).values()}
    models_by_id = {m.id: m for m in models}
    voice_val = serialize_voice_profile(
        target,
        samples,
        model=models_by_id.get(target.source_model_id or ""),
        settings=state.settings,
        models=models,
        registry=registry,
        loaded_ids=loaded_ids,
        override_model_id=model_id,
    )

    relevant_delivery: set[str] = set()
    sup = voice_val.get("supported_tags") or {}
    if isinstance(sup, dict):
        for tag in sup.get("delivery") or []:
            if isinstance(tag, str):
                relevant_delivery.add(tag)
    for cm in voice_val.get("compatible_models") or []:
        if isinstance(cm, dict):
            cm_sup = cm.get("supported_tags") or {}
            if isinstance(cm_sup, dict):
                for tag in cm_sup.get("delivery") or []:
                    if isinstance(tag, str):
                        relevant_delivery.add(tag)

    delivery_instructions: dict[str, str] = {}
    for tag in sorted(relevant_delivery):
        inst = delivery_tag_to_instruction(tag)
        if inst:
            delivery_instructions[tag] = inst

    voice_id_for_call = voice_val.get("scoped_id") or voice_val.get("id") or ""
    voice_name = voice_val.get("name") or ""
    expr = voice_val.get("expression_support") or {}
    sounds_len = len(sup.get("sounds") or []) if isinstance(sup, dict) else 0
    delivery_len = len(sup.get("delivery") or []) if isinstance(sup, dict) else 0
    supports_emo = bool(expr.get("supports_emotion_tone")) if isinstance(expr, dict) else False
    style_mode = str(expr.get("style_prompt_mode") or "none") if isinstance(expr, dict) else "none"

    caps_parts = ["[pause Xs]"]
    if sounds_len > 0:
        caps_parts.append(f"{sounds_len} sound tag(s)")
    if delivery_len > 0:
        caps_parts.append(f"{delivery_len} delivery tag(s)")
    if supports_emo:
        caps_parts.append("emotion presets")
    if style_mode == "structured_omnivoice":
        caps_parts.append("structured OmniVoice style_prompt")
    elif style_mode == "freeform":
        caps_parts.append("freeform style_prompt")

    return {
        "voice": voice_val,
        "delivery_instructions": delivery_instructions,
        "usage_hint": (
            f"Pass voice='{voice_id_for_call}' ({voice_name}). "
            f"Supported controls: {', '.join(caps_parts)}."
        ),
    }


async def collect_installed_preset_voices(
    state: Any,
    *,
    model_id_or_repo: str | None = None,
) -> list[dict[str, Any]]:
    """Collect built-in preset voices across installed TTS models from `voice_profiles`."""
    return await list_voice_profiles_from_db(
        state,
        voice_type="preset",
        model_id_or_repo=model_id_or_repo,
    )


async def cleanup_model_preset_assets(
    *,
    session: Any,
    record: ModelRecord,
    settings: Settings,
    pool: ModelPool | None = None,
) -> int:
    """Delete preset VoiceProfile rows, overrides, and preview WAVs for a deleted/pruned model."""
    existing_preset_rows = (
        await session.execute(
            select(VoiceProfile).where(
                VoiceProfile.source_model_id == record.id,
                VoiceProfile.voice_type == "preset",
            )
        )
    ).scalars().all()
    db_preset_vids = {
        str(r.preset_voice_id).strip() for r in existing_preset_rows if r.preset_voice_id
    }
    if existing_preset_rows:
        await session.execute(
            delete(VoiceProfile).where(
                VoiceProfile.source_model_id == record.id,
                VoiceProfile.voice_type == "preset",
            )
        )
    cleaned = len(existing_preset_rows)

    repo_lower = record.hf_repo_id.strip().lower()
    rows = (await session.execute(select(ModelRecord))).scalars().all()
    has_other_same_repo = any(
        r.id != record.id and r.hf_repo_id.strip().lower() == repo_lower for r in rows
    )
    if has_other_same_repo:
        return cleaned

    discovered_voices: list[dict[str, Any]] = []
    with contextlib.suppress(Exception):
        _, discovered_voices = await discover_model_voices(record, settings, pool)

    overrides = await load_preset_overrides(session)
    prefix = f"{repo_lower}::"
    removed_keys = [k for k in overrides if k.startswith(prefix)]
    if removed_keys:
        remaining = {k: v for k, v in overrides.items() if not k.startswith(prefix)}
        await save_preset_overrides(session, remaining)

    voice_ids: set[str] = {"__default__", *db_preset_vids}
    for v in discovered_voices:
        vid = str(v.get("id") or "").strip()
        if vid:
            voice_ids.add(vid)
    for k in removed_keys:
        vid = k[len(prefix) :].strip()
        if vid:
            voice_ids.add(vid)

    cleaned += len(removed_keys)
    cache_dir = voice_preview_cache_dir(settings)
    for vid in voice_ids:
        cache_path = cache_dir / f"{voice_preview_cache_key(record.hf_repo_id, vid)}.wav"
        if cache_path.is_file():
            with contextlib.suppress(OSError):
                cache_path.unlink(missing_ok=True)
                cleaned += 1
    return cleaned
