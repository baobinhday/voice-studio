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

from sqlalchemy import select

from ..config import Settings
from ..db.models import ModelRecord, SettingRecord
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

    preview_audio_url: str | None = None
    preview_cached = False
    bundled = find_bundled_voice_sample(record, settings, vid)
    if bundled is not None:
        preview_cached = True
        preview_audio_url = f"/api/v1/models/{record.id}/voices/bundled?voice_id={quote(vid, safe='')}"
    else:
        cache_key = voice_preview_cache_key(record.hf_repo_id, vid)
        cached_wav = voice_preview_cache_dir(settings) / f"{cache_key}.wav"
        if cached_wav.is_file() and cached_wav.stat().st_size > 44:
            preview_cached = True
            preview_audio_url = f"/api/v1/models/voice-previews/{cache_key}"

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


async def discover_model_voices(
    record: ModelRecord,
    settings: Settings,
    pool: ModelPool | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Discover built-in voices: live worker first, then authoritative SDK asset/manifest (0 RAM)."""
    source = "none"
    raw_voices: list[dict[str, Any]] = []

    worker = pool.get_loaded_worker(record.id) if pool is not None else None
    if worker is not None:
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

        if is_vieneu and (vieneu_voices := _find_vieneu_voices(record, settings)):
            source, raw_voices = "manifest", vieneu_voices
        elif is_zerotts and (zerotts_voices := _find_zerotts_voices(record, settings)):
            source, raw_voices = "manifest", zerotts_voices
        elif is_coqui and (coqui_voices := _find_coqui_xtts_voices(record, settings)):
            source, raw_voices = "builtin", coqui_voices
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


async def collect_installed_preset_voices(
    state: Any,
    *,
    model_id_or_repo: str | None = None,
) -> list[dict[str, Any]]:
    """Collect built-in preset voices across installed TTS models (Zero-RAM)."""
    model_filter = (model_id_or_repo or "").strip().lower()
    async with state.db.session_factory() as session:
        rows = (
            await session.execute(
                select(ModelRecord)
                .where(ModelRecord.task_type == "tts")
                .order_by(ModelRecord.created_at.desc())
            )
        ).scalars().all()
        if model_filter:
            rows = [
                r
                for r in rows
                if r.id.lower() == model_filter or r.hf_repo_id.strip().lower() == model_filter
            ]
        overrides = await load_preset_overrides(session)

    pool = getattr(state, "pool", None)
    collected: list[dict[str, Any]] = []
    for record in rows:
        _, raw_voices = await discover_model_voices(record, state.settings, pool)
        if not raw_voices:
            continue
        merged = merge_voice_overrides(raw_voices, record.hf_repo_id, overrides)
        merged.sort(key=lambda v: (not bool(v.get("favorite")), not bool(v.get("is_default"))))
        for v in merged:
            raw_vid = str(v.get("id") or "").strip()
            if not raw_vid:
                continue
            collected.append(
                {
                    "id": f"preset:{raw_vid}",
                    "voice_id": raw_vid,
                    "scoped_id": f"preset:{record.id}:{raw_vid}",
                    "type": "preset",
                    "name": str(v.get("name") or raw_vid),
                    "description": str(v.get("description") or ""),
                    "language": str(v.get("language") or ""),
                    "gender": str(v.get("gender") or ""),
                    "age": str(v.get("age") or ""),
                    "accent": str(v.get("accent") or ""),
                    "style": str(v.get("style") or ""),
                    "favorite": bool(v.get("favorite", False)),
                    "is_default": bool(v.get("is_default", False)),
                    "is_customized": bool(v.get("is_customized", False)),
                    "preview_audio_url": v.get("preview_audio_url"),
                    "preview_cached": bool(v.get("preview_cached", False)),
                    "model_id": record.id,
                    "hf_repo_id": record.hf_repo_id,
                    "driver_id": record.driver_id,
                }
            )
    return collected


async def cleanup_model_preset_assets(
    *,
    session: Any,
    record: ModelRecord,
    settings: Settings,
    pool: ModelPool | None = None,
) -> int:
    """Remove saved preset overrides and preview WAV caches when a model is deleted/pruned."""
    repo_lower = record.hf_repo_id.strip().lower()
    rows = (await session.execute(select(ModelRecord))).scalars().all()
    has_other_same_repo = any(
        r.id != record.id and r.hf_repo_id.strip().lower() == repo_lower for r in rows
    )
    if has_other_same_repo:
        return 0

    discovered_voices: list[dict[str, Any]] = []
    with contextlib.suppress(Exception):
        _, discovered_voices = await discover_model_voices(record, settings, pool)

    overrides = await load_preset_overrides(session)
    prefix = f"{repo_lower}::"
    removed_keys = [k for k in overrides if k.startswith(prefix)]
    if removed_keys:
        remaining = {k: v for k, v in overrides.items() if not k.startswith(prefix)}
        await save_preset_overrides(session, remaining)

    voice_ids: set[str] = {"__default__"}
    for v in discovered_voices:
        vid = str(v.get("id") or "").strip()
        if vid:
            voice_ids.add(vid)
    for k in removed_keys:
        vid = k[len(prefix) :].strip()
        if vid:
            voice_ids.add(vid)

    cleaned = len(removed_keys)
    cache_dir = voice_preview_cache_dir(settings)
    for vid in voice_ids:
        cache_path = cache_dir / f"{voice_preview_cache_key(record.hf_repo_id, vid)}.wav"
        if cache_path.is_file():
            with contextlib.suppress(OSError):
                cache_path.unlink(missing_ok=True)
                cleaned += 1
    return cleaned
