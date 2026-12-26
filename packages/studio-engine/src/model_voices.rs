// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
//! Zero-RAM preset voice discovery, normalization, SQLite sync, and preview cache helpers.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::config::Settings;
use crate::db::{Database, ModelRow, NewVoiceProfile, VoiceProfilePatch, VoiceProfileRow};
use crate::error::AppError;
use crate::workers::{ModelPool, load_driver_registry, resolve_native_binary_for_driver};

const ALLOWED_GENDERS: &[&str] = &["", "male", "female"];
const ALLOWED_AGES: &[&str] = &["", "child", "teen", "young", "adult", "mature", "senior"];
const ALLOWED_ACCENTS: &[&str] = &["", "north", "central", "south", "us", "uk"];
const ALLOWED_STYLES: &[&str] = &[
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
];

const VIETNAMESE_NAMES: &[(&str, &str)] = &[
    ("binh", "Bình"),
    ("tuyen", "Tuyên"),
    ("vinh", "Vĩnh"),
    ("doan", "Đoan"),
    ("ngoc", "Ngọc"),
    ("dung", "Dung"),
    ("ly", "Ly"),
    ("huong", "Hương"),
    ("minh", "Minh"),
    ("lan", "Lan"),
    ("linh", "Linh"),
    ("khoa", "Khoa"),
    ("thao", "Thảo"),
    ("trinh", "Trinh"),
    ("hoa", "Hoa"),
    ("huy", "Huy"),
    ("son", "Sơn"),
    ("tuan", "Tuấn"),
    ("hung", "Hùng"),
    ("ha", "Hà"),
    ("mai", "Mai"),
    ("chau", "Châu"),
    ("phuc", "Phúc"),
    ("phat", "Phát"),
    ("vy", "Vy"),
    ("nhi", "Nhi"),
    ("quang", "Quang"),
    ("hanh", "Hạnh"),
    ("trung", "Trung"),
    ("duy", "Duy"),
    ("maichi", "Mai Chi"),
    ("baotrang", "Bảo Trang"),
    ("kimoanh", "Kim Oanh"),
    ("minhquan", "Minh Quân"),
    ("hoangnam", "Hoàng Nam"),
    ("thuyduong", "Thùy Dương"),
    ("ngocanh", "Ngọc Anh"),
    ("quocbao", "Quốc Bảo"),
    ("tuananh", "Tuấn Anh"),
];

const VIXTTS_PRESETS: &[(&str, &str, &str, &str, &str)] = &[
    ("vi_sample", "Vietnamese Default", "", "", "vi"),
    ("nam-calm", "Nam Điềm Đạm", "male", "calm", "vi"),
    ("nam-cham", "Nam Chậm Rãi", "male", "calm", "vi"),
    ("nam-nhanh", "Nam Năng Động", "male", "promo", "vi"),
    ("nam-truyen-cam", "Nam Truyền Cảm", "male", "story", "vi"),
    ("nu-calm", "Nữ Điềm Đạm", "female", "calm", "vi"),
    ("nu-cham", "Nữ Chậm Rãi", "female", "calm", "vi"),
    ("nu-luu-loat", "Nữ Lưu Loát", "female", "news", "vi"),
    ("nu-nhan-nha", "Nữ Nhấn Nhá", "female", "dramatic", "vi"),
    ("nu-nhe-nhang", "Nữ Nhẹ Nhàng", "female", "calm", "vi"),
];

const XTTS_V2_FEMALE_SPEAKERS: &[&str] = &[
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
];

const XTTS_V2_SPEAKERS: &[&str] = &[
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
];

const KOKORO_FALLBACK_PRESETS: &[(&str, &str, &str, bool)] = &[
    ("af_heart", "Heart (Female US)", "Warm expressive US English", true),
    ("af_bella", "Bella (Female US)", "Clear US English", false),
    ("af_nicole", "Nicole (Female US)", "Soft conversational US English", false),
    ("af_sarah", "Sarah (Female US)", "Calm narration US English", false),
    ("af_sky", "Sky (Female US)", "Bright US English", false),
    ("am_adam", "Adam (Male US)", "Deep US English", false),
    ("am_michael", "Michael (Male US)", "Steady US English", false),
    ("bf_emma", "Emma (Female UK)", "British English", false),
    ("bm_george", "George (Male UK)", "British English", false),
];

const ORPHEUS_PRESETS: &[(&str, &str, &str, &str, bool)] = &[
    ("tara", "Tara (Female)", "female", "Warm, conversational English voice (default)", true),
    ("leah", "Leah (Female)", "female", "Expressive English female voice", false),
    ("jess", "Jess (Female)", "female", "Natural English female voice", false),
    ("leo", "Leo (Male)", "male", "Balanced English male voice", false),
    ("dan", "Dan (Male)", "male", "Friendly English male voice", false),
    ("mia", "Mia (Female)", "female", "Bright English female voice", false),
    ("zac", "Zac (Male)", "male", "Energetic English male voice", false),
    ("zoe", "Zoe (Female)", "female", "Calm, smooth English female voice", false),
];

const VIBEVOICE_REALTIME_PRESETS: &[(&str, &str, &str, &str, bool)] = &[
    ("en-Emma_woman", "Emma (Female EN)", "female", "en", true),
    ("en-Grace_woman", "Grace (Female EN)", "female", "en", false),
    ("en-Carter_man", "Carter (Male EN)", "male", "en", false),
    ("en-Davis_man", "Davis (Male EN)", "male", "en", false),
    ("en-Frank_man", "Frank (Male EN)", "male", "en", false),
    ("en-Mike_man", "Mike (Male EN)", "male", "en", false),
    ("in-Samuel_man", "Samuel (Male IN-EN)", "male", "en", false),
    ("de-Spk0_man", "Speaker 0 (Male DE)", "male", "de", false),
    ("de-Spk1_woman", "Speaker 1 (Female DE)", "female", "de", false),
    ("fr-Spk0_man", "Speaker 0 (Male FR)", "male", "fr", false),
    ("fr-Spk1_woman", "Speaker 1 (Female FR)", "female", "fr", false),
    ("it-Spk0_woman", "Speaker 0 (Female IT)", "female", "it", false),
    ("it-Spk1_man", "Speaker 1 (Male IT)", "male", "it", false),
    ("jp-Spk0_man", "Speaker 0 (Male JA)", "male", "ja", false),
    ("jp-Spk1_woman", "Speaker 1 (Female JA)", "female", "ja", false),
    ("kr-Spk0_woman", "Speaker 0 (Female KO)", "female", "ko", false),
    ("kr-Spk1_man", "Speaker 1 (Male KO)", "male", "ko", false),
    ("nl-Spk0_man", "Speaker 0 (Male NL)", "male", "nl", false),
    ("pl-Spk0_man", "Speaker 0 (Male PL)", "male", "pl", false),
    ("pt-Spk0_woman", "Speaker 0 (Female PT)", "female", "pt", false),
    ("sp-Spk0_woman", "Speaker 0 (Female ES)", "female", "es", false),
];

const LIBRA_PRESETS: &[(&str, &str, &str, bool)] = &[
    ("nina", "Nina", "female", true),
    ("sofia", "Sofia", "female", false),
    ("aliya", "Aliya", "female", false),
    ("omar", "Omar", "male", false),
    ("jon", "Jon", "male", false),
    ("bob", "Bob", "male", false),
    ("maya", "Maya", "female", false),
    ("sam", "Sam", "male", false),
];

const SUPERTONIC_PRESETS: &[(&str, &str, &str, &str, bool)] = &[
    ("F1", "F1 (Female 1)", "female", "Supertonic 3 preset style (Female, 31 languages)", true),
    ("F2", "F2 (Female 2)", "female", "Supertonic 3 preset style (Female, 31 languages)", false),
    ("F3", "F3 (Female 3)", "female", "Supertonic 3 preset style (Female, 31 languages)", false),
    ("F4", "F4 (Female 4)", "female", "Supertonic 3 preset style (Female, 31 languages)", false),
    ("F5", "F5 (Female 5)", "female", "Supertonic 3 preset style (Female, 31 languages)", false),
    ("M1", "M1 (Male 1)", "male", "Supertonic 3 preset style (Male, 31 languages)", false),
    ("M2", "M2 (Male 2)", "male", "Supertonic 3 preset style (Male, 31 languages)", false),
    ("M3", "M3 (Male 3)", "male", "Supertonic 3 preset style (Male, 31 languages)", false),
    ("M4", "M4 (Male 4)", "male", "Supertonic 3 preset style (Male, 31 languages)", false),
    ("M5", "M5 (Male 5)", "male", "Supertonic 3 preset style (Male, 31 languages)", false),
];

/// Normalized built-in preset voice entry discovered from a worker or local model assets.
#[derive(Debug, Clone)]
pub struct DiscoveredVoice {
    pub id: String,
    pub name: String,
    pub description: String,
    pub language: String,
    pub gender: String,
    pub age: String,
    pub accent: String,
    pub style: String,
    pub is_default: bool,
}

/// Validated metadata edits accepted by `PATCH /api/v1/models/{id}/voices/meta`.
#[derive(Debug, Clone, Default)]
pub struct ValidatedVoiceMeta {
    pub name: Option<String>,
    pub gender: Option<String>,
    pub age: Option<String>,
    pub accent: Option<String>,
    pub style: Option<String>,
    pub language: Option<String>,
    pub description: Option<String>,
}

/// Return the disk directory storing cached preset audition WAV files.
#[must_use]
pub fn voice_preview_cache_dir(settings: &Settings) -> PathBuf {
    settings.outputs_dir().join(".voice_previews")
}

/// Compute the deterministic 24-hex cache key shared with the Python engine.
#[must_use]
pub fn voice_preview_cache_key(hf_repo_id: &str, voice_id: Option<&str>) -> String {
    let raw_vid = voice_id.unwrap_or("").trim();
    let norm_vid = if raw_vid.is_empty() || raw_vid == "__default__" {
        "__default__"
    } else {
        raw_vid
    };
    let seed = format!("{}::{norm_vid}", hf_repo_id.trim().to_ascii_lowercase());
    let digest = Sha256::digest(seed.as_bytes());
    let mut hex = String::with_capacity(24);
    for byte in &digest[..12] {
        hex.push_str(&format!("{byte:02x}"));
    }
    hex
}

/// Return `true` only for a lowercase 24-char hexadecimal preview cache key.
#[must_use]
pub fn is_valid_preview_cache_key(key: &str) -> bool {
    key.len() == 24 && key.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Percent-encode a query parameter value according to RFC 3986 unreserved characters.
#[must_use]
pub fn percent_encode_query(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for byte in raw.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

/// Return the localized audition sentence used when synthesizing a preset voice preview.
#[must_use]
pub fn preview_sample_text(lang: &str) -> &'static str {
    match lang.trim().to_ascii_lowercase().split('-').next().unwrap_or("en") {
        "vi" => "Xin chào, đây là giọng đọc mẫu của Voice Studio Pro Max.",
        "zh" => "你好，这是来自 Voice Studio Pro Max 的声音示例。",
        "ja" => "こんにちは、これは Voice Studio Pro Max の音声サンプルです。",
        "ko" => "안녕하세요, 이것은 Voice Studio Pro Max의 음성 샘플입니다。",
        "es" => "Hola, esta es una muestra de voz en Voice Studio Pro Max.",
        "fr" => "Bonjour, ceci est un extrait de voix dans Voice Studio Pro Max.",
        _ => "Hello, this is a sample of my voice in Voice Studio Pro Max.",
    }
}

/// Candidate local directories holding weights/assets for `model`.
#[must_use]
pub fn candidate_model_dirs(model: &ModelRow, settings: &Settings) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let local = Path::new(&model.local_path);
    if local.is_dir() {
        dirs.push(local.to_path_buf());
    }
    let repo_slug = format!("models--{}", model.hf_repo_id.replace('/', "--"));
    for root in [settings.hf_home.clone(), settings.hf_home.join("hub")] {
        let snapshots_dir = root.join(&repo_slug).join("snapshots");
        let Ok(entries) = fs::read_dir(&snapshots_dir) else {
            continue;
        };
        let mut snaps: Vec<(SystemTime, PathBuf)> = entries
            .flatten()
            .filter_map(|entry| {
                let p = entry.path();
                if !p.is_dir() {
                    return None;
                }
                let mtime = entry
                    .metadata()
                    .and_then(|m| m.modified())
                    .unwrap_or(SystemTime::UNIX_EPOCH);
                Some((mtime, p))
            })
            .collect();
        snaps.sort_by(|a, b| b.0.cmp(&a.0));
        dirs.extend(snaps.into_iter().map(|(_, p)| p));
    }
    dirs
}

/// Locate a bundled WAV reference sample inside a model repository while preventing path traversal.
#[must_use]
pub fn find_bundled_voice_sample(
    model: &ModelRow,
    settings: &Settings,
    voice_id: &str,
) -> Option<PathBuf> {
    let vid = voice_id.trim();
    if vid.is_empty()
        || vid.contains('/')
        || vid.contains('\\')
        || vid.contains("..")
        || vid.contains('\0')
    {
        return None;
    }
    for folder in candidate_model_dirs(model, settings) {
        if vid == "vi_sample" {
            let vi_root = folder.join("vi_sample.wav");
            if vi_root.is_file() {
                return Some(vi_root);
            }
        }
        let samples_dir = folder.join("samples");
        if samples_dir.is_dir()
            && let Ok(canon_dir) = samples_dir.canonicalize()
            && let Ok(canon_file) = samples_dir.join(format!("{vid}.wav")).canonicalize()
            && canon_file.parent() == Some(canon_dir.as_path())
            && canon_file.is_file()
        {
            return Some(canon_file);
        }
    }
    None
}

/// Compute `(preview_audio_url, preview_cached)` for a preset voice ID.
#[must_use]
pub fn compute_preset_preview_info(
    model: &ModelRow,
    settings: &Settings,
    raw_vid: &str,
) -> (Option<String>, bool) {
    if find_bundled_voice_sample(model, settings, raw_vid).is_some() {
        let encoded = percent_encode_query(raw_vid);
        return (
            Some(format!("/api/v1/models/{}/voices/bundled?voice_id={encoded}", model.id)),
            true,
        );
    }
    let key = voice_preview_cache_key(&model.hf_repo_id, Some(raw_vid));
    let wav = voice_preview_cache_dir(settings).join(format!("{key}.wav"));
    if wav.is_file()
        && fs::metadata(&wav).is_ok_and(|m| m.len() > 44)
    {
        return (Some(format!("/api/v1/models/voice-previews/{key}")), true);
    }
    (None, false)
}

/// Validate editable voice metadata fields against the canonical allowed attribute sets.
pub fn validate_voice_meta_fields(
    name: Option<&str>,
    gender: Option<&str>,
    age: Option<&str>,
    accent: Option<&str>,
    style: Option<&str>,
    language: Option<&str>,
    description: Option<&str>,
) -> Result<ValidatedVoiceMeta, AppError> {
    let check_enum = |field: &str, raw: Option<&str>, allowed: &[&str]| -> Result<Option<String>, AppError> {
        let Some(v) = raw else {
            return Ok(None);
        };
        let cleaned = v.trim().to_ascii_lowercase();
        if !allowed.contains(&cleaned.as_str()) {
            return Err(AppError::BadRequest(format!("Invalid {field} '{v}'")));
        }
        Ok(Some(cleaned))
    };
    Ok(ValidatedVoiceMeta {
        name: name.map(|v| v.trim().to_string()),
        gender: check_enum("gender", gender, ALLOWED_GENDERS)?,
        age: check_enum("age", age, ALLOWED_AGES)?,
        accent: check_enum("accent", accent, ALLOWED_ACCENTS)?,
        style: check_enum("style", style, ALLOWED_STYLES)?,
        language: language.map(|v| v.trim().to_ascii_lowercase()),
        description: description.map(|v| v.trim().to_string()),
    })
}

/// Return `true` if `repo_id` or `driver_id` indicates a Vietnamese-first TTS model.
#[must_use]
pub fn is_vietnamese_model_hint(model: &ModelRow) -> bool {
    let repo = model.hf_repo_id.to_ascii_lowercase();
    let driver = model.driver_id.to_ascii_lowercase();
    repo.contains("vieneu")
        || driver.contains("vieneu")
        || repo.contains("zerotts")
        || driver.contains("zerotts")
        || repo.contains("supertonic")
        || driver.contains("supertonic")
        || repo.contains("vixtts")
        || repo.contains("gwen-tts")
        || repo.contains("g-omnivoice")
        || repo.contains("viet")
}

const QWEN3_CUSTOM_SPEAKERS: &[(&str, &str, &str, &str, &str)] = &[
    (
        "Vivian",
        "Vivian",
        "female",
        "zh",
        "Bright, slightly edgy young female voice (native Chinese).",
    ),
    (
        "Serena",
        "Serena",
        "female",
        "zh",
        "Warm, gentle young female voice (native Chinese).",
    ),
    (
        "Uncle_Fu",
        "Uncle Fu",
        "male",
        "zh",
        "Seasoned male voice with a low, mellow timbre (native Chinese).",
    ),
    (
        "Dylan",
        "Dylan",
        "male",
        "zh",
        "Youthful Beijing male voice with clear, natural timbre.",
    ),
    (
        "Eric",
        "Eric",
        "male",
        "zh",
        "Lively Chengdu male voice with a slightly husky brightness.",
    ),
    (
        "Ryan",
        "Ryan",
        "male",
        "en",
        "Dynamic male voice with strong rhythmic drive (native English).",
    ),
    (
        "Aiden",
        "Aiden",
        "male",
        "en",
        "Sunny American male voice with a clear midrange.",
    ),
    (
        "Ono_Anna",
        "Ono Anna",
        "female",
        "ja",
        "Playful Japanese female voice with a light, nimble timbre.",
    ),
    (
        "Sohee",
        "Sohee",
        "female",
        "ko",
        "Warm Korean female voice with rich emotion.",
    ),
];

fn find_qwen3_custom_voices(model: &ModelRow) -> Vec<Value> {
    let repo_low = model.hf_repo_id.to_ascii_lowercase();
    if !repo_low.contains("customvoice") && !repo_low.contains("custom-voice") {
        return Vec::new();
    }
    QWEN3_CUSTOM_SPEAKERS
        .iter()
        .enumerate()
        .map(|(idx, (id, name, gender, lang, desc))| {
            json!({
                "id": id,
                "name": name,
                "gender": gender,
                "language": lang,
                "description": desc,
                "is_default": idx == 0,
            })
        })
        .collect()
}

/// Discover built-in preset voices (live worker first, then zero-RAM on-disk manifests/assets).
///
/// Native VieNeu workers read their voices from the model's own files, so those are used directly:
/// the voice ids stay the same whether or not the model is loaded.
pub async fn discover_model_voices(
    model: &ModelRow,
    settings: &Settings,
    pool: Option<&ModelPool>,
) -> (String, Vec<DiscoveredVoice>) {
    let mut source = "none";
    let mut raw_voices: Vec<Value> = Vec::new();

    if runs_on_native_vieneu_worker(model, settings)
        && let Some(v) = non_empty(find_native_vieneu_voices(model, settings))
    {
        source = "manifest";
        raw_voices = v;
    }

    if raw_voices.is_empty()
        && let Some(p) = pool
        && let Some(worker) = p.get_loaded_worker(&model.id).await
        && let Ok(res) = worker
            .call("list_voices", json!({}), Duration::from_secs(15), None)
            .await
        && let Some(arr) = res.get("voices").and_then(Value::as_array)
        && !arr.is_empty()
    {
        source = "worker";
        raw_voices = arr.clone();
    }

    if raw_voices.is_empty() {
        let driver = model.driver_id.to_ascii_lowercase();
        let repo = model.hf_repo_id.to_ascii_lowercase();
        let is_vieneu = driver.contains("vieneu") || repo.contains("vieneu");
        let is_zerotts = driver.contains("zerotts") || repo.contains("zerotts");
        let is_supertonic = driver.contains("supertonic") || repo.contains("supertonic");
        let is_orpheus = driver.contains("orpheus") || repo.contains("orpheus");
        let is_vibevoice = driver == "vibevoice-tts" || repo.contains("vibevoice-realtime");
        let is_libra = driver == "libra-tts" || repo.contains("libra-tts");
        let is_pocket = driver == "pocket-tts" || repo.contains("pocket-tts");
        let is_kittentts = repo.contains("kitten-tts") || repo.contains("kittentts");
        let is_coqui = driver.contains("coqui") || repo.contains("xtts");
        let is_kokoro =
            driver.contains("kokoro") || repo.contains("kokoro") || repo.contains("paradee");
        let is_qwen3_custom = (driver.contains("qwen3") || repo.contains("qwen3-tts"))
            && (repo.contains("customvoice") || repo.contains("custom-voice"));

        if is_vieneu && let Some(v) = non_empty(find_vieneu_voices(model, settings)) {
            source = "manifest";
            raw_voices = v;
        } else if is_zerotts && let Some(v) = non_empty(find_zerotts_voices(model, settings)) {
            source = "manifest";
            raw_voices = v;
        } else if is_supertonic {
            source = "builtin";
            raw_voices = find_supertonic_voices(model, settings);
        } else if is_orpheus {
            source = "builtin";
            raw_voices = find_orpheus_voices();
        } else if is_vibevoice {
            source = "builtin";
            raw_voices = find_vibevoice_voices();
        } else if is_libra {
            source = "builtin";
            raw_voices = find_libra_voices(model);
        } else if is_pocket {
            source = "builtin";
            raw_voices = find_pocket_tts_voices();
        } else if is_kittentts {
            source = "builtin";
            raw_voices = find_kittentts_voices(model);
        } else if is_coqui && let Some(v) = non_empty(find_coqui_xtts_voices(model, settings)) {
            source = "builtin";
            raw_voices = v;
        } else if is_qwen3_custom && let Some(v) = non_empty(find_qwen3_custom_voices(model)) {
            source = "builtin";
            raw_voices = v;
        } else if let Some(v) = non_empty(find_manifest_voices(model, settings)) {
            source = "manifest";
            raw_voices = v;
        } else if is_kokoro {
            source = "builtin";
            raw_voices = find_kokoro_voices(model);
        }
    }

    let normalized = raw_voices
        .iter()
        .filter_map(|item| normalize_model_voice(item, model))
        .collect();
    (source.to_string(), normalized)
}

/// Sync a TTS model's built-in preset voices into `voice_profiles` without overwriting user edits.
pub async fn sync_model_preset_voices(
    db: &Database,
    model: &ModelRow,
    settings: &Settings,
    pool: Option<&ModelPool>,
) -> Result<(String, Vec<VoiceProfileRow>), AppError> {
    if model.task_type != "tts" {
        return Ok(("none".to_string(), Vec::new()));
    }

    let existing_rows = db
        .list_voice_profiles(Some("preset"), Some(&model.id))
        .await?;
    let (source, discovered) = discover_model_voices(model, settings, pool).await;
    if discovered.is_empty() {
        return Ok((source, existing_rows));
    }

    let mut existing_by_vid: HashMap<String, VoiceProfileRow> = existing_rows
        .into_iter()
        .filter_map(|r| r.preset_voice_id.clone().map(|vid| (vid, r)))
        .collect();

    let mut ordered = Vec::with_capacity(discovered.len());
    let mut seen = HashSet::new();
    for item in discovered {
        if item.id.is_empty() || !seen.insert(item.id.clone()) {
            continue;
        }
        if let Some(existing) = existing_by_vid.remove(&item.id) {
            let patch = if existing.is_customized {
                VoiceProfilePatch {
                    default_model_id: Some(model.id.clone()),
                    is_default: Some(item.is_default),
                    is_customized: Some(true),
                    ..Default::default()
                }
            } else {
                VoiceProfilePatch {
                    name: Some(item.name),
                    language: Some(item.language),
                    description: Some(item.description),
                    default_model_id: Some(model.id.clone()),
                    gender: Some(item.gender),
                    age: Some(item.age),
                    accent: Some(item.accent),
                    style: Some(item.style),
                    is_default: Some(item.is_default),
                    is_customized: Some(false),
                    ..Default::default()
                }
            };
            let updated = db
                .update_voice_profile(&existing.id, patch)
                .await?
                .unwrap_or(existing);
            ordered.push(updated);
        } else {
            let created = db
                .create_voice_profile(NewVoiceProfile {
                    voice_type: "preset",
                    source_model_id: Some(&model.id),
                    preset_voice_id: Some(&item.id),
                    name: &item.name,
                    language: &item.language,
                    description: &item.description,
                    default_model_id: Some(&model.id),
                    design_prompt: None,
                    tags_json: "[]",
                    gender: &item.gender,
                    age: &item.age,
                    accent: &item.accent,
                    style: &item.style,
                    favorite: false,
                    is_default: item.is_default,
                })
                .await?;
            ordered.push(created);
        }
    }
    Ok((source, ordered))
}

/// Serialize a preset `voice_profiles` row into the `ModelPresetVoice` API schema.
#[must_use]
pub fn serialize_model_preset_item(
    row: &VoiceProfileRow,
    model: &ModelRow,
    settings: &Settings,
) -> Value {
    let raw_vid = row
        .preset_voice_id
        .as_deref()
        .unwrap_or(row.id.as_str())
        .trim();
    let (preview_audio_url, preview_cached) = compute_preset_preview_info(model, settings, raw_vid);
    json!({
        "id": raw_vid,
        "profile_id": row.id,
        "name": row.name,
        "description": row.description,
        "language": row.language,
        "gender": row.gender,
        "age": row.age,
        "accent": row.accent,
        "style": row.style,
        "is_default": row.is_default,
        "preview_audio_url": preview_audio_url,
        "preview_cached": preview_cached,
        "favorite": row.favorite,
        "is_customized": row.is_customized,
        "pitch_semitones": row.pitch_semitones,
        "warmth_db": row.warmth_db,
        "brightness_db": row.brightness_db,
    })
}

/// Remove disk-cached preview WAV files for a deleted model if no other row shares its repo ID.
pub async fn cleanup_model_preview_cache(
    db: &Database,
    model: &ModelRow,
    settings: &Settings,
    preset_vids: &[String],
) {
    let target_repo = model.hf_repo_id.trim().to_ascii_lowercase();
    if let Ok(all_models) = db.list_models().await
        && all_models
            .iter()
            .any(|m| m.id != model.id && m.hf_repo_id.trim().to_ascii_lowercase() == target_repo)
    {
        return;
    }

    let cache_dir = voice_preview_cache_dir(settings);
    let mut ids: HashSet<String> = preset_vids
        .iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    ids.insert("__default__".to_string());
    for vid in ids {
        let key = voice_preview_cache_key(&model.hf_repo_id, Some(&vid));
        let path = cache_dir.join(format!("{key}.wav"));
        if path.is_file() {
            let _ = fs::remove_file(path);
        }
    }
}

fn non_empty<T>(items: Vec<T>) -> Option<Vec<T>> {
    (!items.is_empty()).then_some(items)
}

fn json_str(obj: &serde_json::Map<String, Value>, key: &str) -> String {
    obj.get(key)
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string()
}

fn clean_voice_description(raw_label: &str, name: &str) -> String {
    let cleaned = raw_label.trim().trim_start_matches('⭐').trim();
    let prefix = format!("{name} —");
    let stripped = cleaned.strip_prefix(&prefix).map_or(cleaned, str::trim);
    if stripped.is_empty() {
        name.to_string()
    } else {
        stripped.to_string()
    }
}

fn strip_meta_prefix(text: &str) -> String {
    text.trim()
        .trim_start_matches('⭐')
        .trim()
        .trim_start_matches(|c: char| matches!(c, '—' | '-' | '–' | ':' | '·') || c.is_whitespace())
        .trim()
        .to_string()
}

fn normalize_language_code(raw: &str) -> String {
    let val = raw.trim().to_ascii_lowercase().replace('_', "-");
    if val.is_empty() {
        return String::new();
    }
    let primary = val.split('-').next().unwrap_or("");
    match primary {
        "jp" => "ja",
        "cn" => "zh",
        "vn" | "vie" => "vi",
        "kr" => "ko",
        "eng" => "en",
        other => other,
    }
    .to_string()
}

fn parse_kokoro_prefix(vid: &str) -> Option<(char, char, &str)> {
    let bytes = vid.as_bytes();
    if bytes.len() < 4 || bytes[2] != b'_' {
        return None;
    }
    let lang_ch = (bytes[0] as char).to_ascii_lowercase();
    let gender_ch = (bytes[1] as char).to_ascii_lowercase();
    if !"abefhijpz".contains(lang_ch) || !matches!(gender_ch, 'f' | 'm') {
        return None;
    }
    let stem = &vid[3..];
    (!stem.is_empty()).then_some((lang_ch, gender_ch, stem))
}

fn kokoro_lang_accent(lang_ch: char) -> (&'static str, &'static str) {
    match lang_ch {
        'a' => ("en", "us"),
        'b' => ("en", "uk"),
        'e' => ("es", "es"),
        'f' => ("fr", "fr"),
        'h' => ("hi", "in"),
        'i' => ("it", "it"),
        'j' => ("ja", "jp"),
        'p' => ("pt", "br"),
        'z' => ("zh", "cn"),
        _ => ("en", ""),
    }
}

fn title_case_token(tok: &str) -> String {
    let mut chars = tok.chars();
    let Some(first) = chars.next() else {
        return String::new();
    };
    let mut out: String = first.to_uppercase().collect();
    out.push_str(&chars.as_str().to_lowercase());
    out
}

fn split_trailing_parens(input: &str) -> (&str, &str) {
    let trimmed = input.trim();
    if let Some(without_end) = trimmed.strip_suffix(')')
        && let Some(open_idx) = without_end.rfind('(')
    {
        let inside = without_end[open_idx + 1..].trim();
        let base = without_end[..open_idx].trim();
        if !base.is_empty() && !inside.is_empty() && !inside.contains('(') {
            return (base, inside);
        }
    }
    (trimmed, "")
}

fn normalize_display_name(raw_name: &str, vid: &str) -> (String, String) {
    let stripped = strip_meta_prefix(if raw_name.is_empty() { vid } else { raw_name });
    let (base, paren_meta) = split_trailing_parens(&stripped);
    if !base.is_ascii() {
        return (base.to_string(), paren_meta.to_string());
    }
    let slug_key: String = base
        .chars()
        .filter(|c| !c.is_whitespace() && !matches!(c, '_' | '-'))
        .flat_map(char::to_lowercase)
        .collect();
    if let Some((_, vn)) = VIETNAMESE_NAMES.iter().find(|(k, _)| *k == slug_key) {
        return ((*vn).to_string(), paren_meta.to_string());
    }
    let tokens: Vec<&str> = base
        .split(|c: char| c.is_whitespace() || matches!(c, '_' | '-'))
        .filter(|t| !t.is_empty())
        .collect();
    if tokens.is_empty() {
        return (vid.to_string(), paren_meta.to_string());
    }
    if raw_name.contains('_') || raw_name.contains('-') || base.chars().all(|c| !c.is_ascii_uppercase()) {
        let mapped: Vec<String> = tokens
            .iter()
            .map(|tok| {
                let low = tok.to_ascii_lowercase();
                VIETNAMESE_NAMES
                    .iter()
                    .find(|(k, _)| *k == low)
                    .map_or_else(|| title_case_token(tok), |(_, vn)| (*vn).to_string())
            })
            .collect();
        return (mapped.join(" "), paren_meta.to_string());
    }
    (tokens.join(" "), paren_meta.to_string())
}

fn contains_word(haystack: &str, needle: &str) -> bool {
    let mut start = 0;
    while let Some(rel) = haystack[start..].find(needle) {
        let idx = start + rel;
        let end = idx + needle.len();
        let before_ok = haystack[..idx]
            .chars()
            .next_back()
            .is_none_or(|c| !c.is_alphanumeric());
        let after_ok = haystack[end..]
            .chars()
            .next()
            .is_none_or(|c| !c.is_alphanumeric());
        if before_ok && after_ok {
            return true;
        }
        start = end;
    }
    false
}

fn extract_accent(text: &str) -> (String, String) {
    let mut scrubbed = text.to_lowercase();
    let mut accent = "";
    let phrases: &[(&str, &[&str])] = &[
        ("north", &["miền bắc", "mien bac", "bắc bộ", "bac bo", "hà nội", "ha noi", "northern"]),
        ("central", &["miền trung", "mien trung", "trung bộ", "trung bo", "huế", "hue", "đà nẵng", "da nang", "central"]),
        ("south", &["miền nam", "mien nam", "nam bộ", "nam bo", "sài gòn", "sai gon", "tp.hcm", "southern"]),
        ("us", &["female us", "male us", "american english", "us english", "(us)"]),
        ("uk", &["female uk", "male uk", "british english", "uk english", "(uk)"]),
    ];
    for (code, list) in phrases {
        for phrase in *list {
            if scrubbed.contains(phrase) {
                if accent.is_empty() {
                    accent = code;
                }
                scrubbed = scrubbed.replace(phrase, " ");
            }
        }
    }
    let words: &[(&str, &[&str])] = &[
        ("north", &["bắc", "bac", "north"]),
        ("central", &["trung", "central"]),
        ("south", &["south"]),
        ("us", &["us"]),
        ("uk", &["uk"]),
    ];
    for (code, list) in words {
        for w in *list {
            if contains_word(&scrubbed, w) {
                if accent.is_empty() {
                    accent = code;
                }
                scrubbed = scrubbed.replace(w, " ");
            }
        }
    }
    (accent.to_string(), scrubbed)
}

fn extract_gender(text: &str, raw_gender: &str) -> String {
    match raw_gender.trim().to_lowercase().as_str() {
        "male" | "nam" | "m" | "man" | "boy" => return "male".to_string(),
        "female" | "nữ" | "nu" | "f" | "woman" | "girl" => return "female".to_string(),
        _ => {}
    }
    let (_, scrubbed) = extract_accent(text);
    for kw in ["female", "nữ", "nu", "woman", "girl", "cô gái", "giọng nữ"] {
        if contains_word(&scrubbed, kw) {
            return "female".to_string();
        }
    }
    for kw in ["male", "nam", "man", "boy", "chàng trai", "giọng nam"] {
        if contains_word(&scrubbed, kw) {
            return "male".to_string();
        }
    }
    String::new()
}

fn extract_age(text: &str, raw_age: &str) -> String {
    let hay = format!("{} {}", raw_age, text).to_lowercase();
    let rules: &[(&str, &[&str])] = &[
        ("child", &["child", "kid", "trẻ em", "thiếu nhi", "bé "]),
        ("teen", &["teen", "teenager", "thiếu niên", "học sinh"]),
        ("young", &["young", "20s", "youth", "trẻ trung", "thanh niên"]),
        ("senior", &["senior", "elderly", "60s", "70s", "cao tuổi", "lớn tuổi", "ông lão", "bà lão"]),
        ("mature", &["mature", "middle-aged", "40s", "50s", "trung niên", "chững chạc"]),
        ("adult", &["adult", "30s", "trưởng thành"]),
    ];
    for (code, kws) in rules {
        if kws.iter().any(|kw| hay.contains(kw)) {
            return (*code).to_string();
        }
    }
    String::new()
}

fn extract_style(text: &str, raw_style: &str) -> String {
    let hay = format!("{} {}", raw_style, text).to_lowercase();
    let rules: &[(&str, &[&str])] = &[
        ("story", &["story", "truyện", "truyền cảm", "kể chuyện", "narrat"]),
        ("news", &["news", "tin tức", "phát thanh", "broadcast", "lưu loát"]),
        ("promo", &["promo", "energetic", "quảng cáo", "năng động", "sôi nổi", "nhanh"]),
        ("documentary", &["documentary", "tài liệu", "thuyết minh"]),
        ("podcast", &["podcast", "review"]),
        ("educational", &["educational", "guide", "giáo dục", "hướng dẫn", "giảng"]),
        ("dramatic", &["dramatic", "trailer", "kịch tính", "nhấn nhá"]),
        ("playful", &["playful", "animated", "vui nhộn", "hoạt hình"]),
        ("calm", &["calm", "nhẹ nhàng", "điềm đạm", "chậm", "asmr", "soothing", "warm", "ấm áp", "soft"]),
        ("conversational", &["conversational", "tự nhiên", "đời thường", "trò chuyện"]),
    ];
    for (code, kws) in rules {
        if kws.iter().any(|kw| hay.contains(kw)) {
            return (*code).to_string();
        }
    }
    String::new()
}

fn normalize_model_voice(raw: &Value, model: &ModelRow) -> Option<DiscoveredVoice> {
    let obj = raw.as_object()?;
    let vid = {
        let a = json_str(obj, "id");
        if a.is_empty() { json_str(obj, "name") } else { a }
    };
    if vid.is_empty() {
        return None;
    }
    let raw_name = {
        let n = json_str(obj, "name");
        if n.is_empty() { vid.clone() } else { n }
    };
    let raw_desc = {
        let d = json_str(obj, "description");
        let chosen = if d.is_empty() { json_str(obj, "label") } else { d };
        strip_meta_prefix(&chosen)
    };
    let mut lang = normalize_language_code(&json_str(obj, "language"));
    let mut gender = String::new();
    let mut age = String::new();
    let mut accent = String::new();
    let mut style = String::new();
    let mut paren_meta = String::new();

    let repo_lower = model.hf_repo_id.to_ascii_lowercase();
    let driver_lower = model.driver_id.to_ascii_lowercase();
    let is_kokoro = driver_lower.contains("kokoro")
        || repo_lower.contains("kokoro")
        || repo_lower.contains("paradee");
    let is_coqui_xtts = repo_lower.contains("xtts-v2")
        || (driver_lower.contains("coqui") && !repo_lower.contains("vixtts"));

    let display_name = if is_kokoro && let Some((lc, gc, stem)) = parse_kokoro_prefix(&vid) {
        let (l, acc) = kokoro_lang_accent(lc);
        lang = l.to_string();
        accent = acc.to_string();
        gender = if gc == 'f' { "female" } else { "male" }.to_string();
        stem.split(['_', '-'])
            .filter(|p| !p.is_empty())
            .map(title_case_token)
            .collect::<Vec<_>>()
            .join(" ")
    } else if let Some((_, name, g, s, l)) = VIXTTS_PRESETS
        .iter()
        .find(|(id, _, _, _, _)| id.eq_ignore_ascii_case(&vid))
    {
        gender = (*g).to_string();
        style = (*s).to_string();
        if lang.is_empty() {
            lang = (*l).to_string();
        }
        (*name).to_string()
    } else {
        let (name, meta) = normalize_display_name(&raw_name, &vid);
        paren_meta = meta;
        name
    };

    if is_coqui_xtts && XTTS_V2_SPEAKERS.contains(&vid.as_str()) {
        gender = if XTTS_V2_FEMALE_SPEAKERS.contains(&vid.as_str()) {
            "female"
        } else {
            "male"
        }
        .to_string();
        age = "adult".to_string();
    }

    let combined = format!("{paren_meta} {raw_desc}");
    if gender.is_empty() {
        gender = extract_gender(&combined, &json_str(obj, "gender"));
    }
    if accent.is_empty() {
        accent = extract_accent(&format!("{} {combined}", json_str(obj, "accent"))).0;
    }
    if age.is_empty() {
        age = extract_age(&combined, &json_str(obj, "age"));
    }
    if style.is_empty() {
        style = extract_style(&combined, &json_str(obj, "style"));
    }
    if lang.is_empty() {
        lang = if is_vietnamese_model_hint(model) { "vi" } else { "en" }.to_string();
    }

    let mut clean_desc = if raw_desc.is_empty() {
        String::new()
    } else {
        clean_voice_description(&raw_desc, &display_name)
    };
    if clean_desc == display_name {
        clean_desc.clear();
    }

    let is_default = obj.get("is_default").and_then(Value::as_bool).unwrap_or(false);
    Some(DiscoveredVoice {
        id: vid,
        name: display_name,
        description: clean_desc,
        language: lang,
        gender,
        age,
        accent,
        style,
        is_default,
    })
}

fn parse_voice_list(raw_list: &[Value], default_voice: &str) -> Vec<Value> {
    let mut voices = Vec::new();
    for (idx, item) in raw_list.iter().enumerate() {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let vid = {
            let a = json_str(obj, "id");
            if a.is_empty() { json_str(obj, "name") } else { a }
        };
        if vid.is_empty() {
            continue;
        }
        let name = {
            let n = json_str(obj, "name");
            if n.is_empty() { vid.clone() } else { n }
        };
        let raw_desc = {
            let d = json_str(obj, "description");
            if d.is_empty() { json_str(obj, "label") } else { d }
        };
        let is_default = if default_voice.is_empty() {
            obj.get("is_default").and_then(Value::as_bool).unwrap_or(idx == 0)
        } else {
            vid == default_voice
        };
        let language = {
            let l = json_str(obj, "language");
            if l.is_empty() { "vi".to_string() } else { l }
        };
        let mut entry = json!({
            "id": vid,
            "name": name,
            "description": clean_voice_description(&raw_desc, &name),
            "language": language,
            "is_default": is_default,
        });
        for key in ["gender", "age", "accent", "style"] {
            let val = json_str(obj, key);
            if !val.is_empty()
                && let Some(m) = entry.as_object_mut()
            {
                m.insert(key.to_string(), json!(val));
            }
        }
        voices.push(entry);
    }
    voices
}

fn parse_voices_json_file(path: &Path) -> Vec<Value> {
    let Ok(raw_text) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let Ok(val) = serde_json::from_str::<Value>(&raw_text) else {
        return Vec::new();
    };
    if let Some(arr) = val.as_array() {
        return parse_voice_list(arr, "");
    }
    let Some(obj) = val.as_object() else {
        return Vec::new();
    };
    let default_voice = {
        let a = json_str(obj, "default_voice");
        if a.is_empty() { json_str(obj, "default") } else { a }
    };
    if let Some(arr) = obj.get("voices").and_then(Value::as_array) {
        return parse_voice_list(arr, &default_voice);
    }
    let presets_obj = obj.get("presets").and_then(Value::as_object).unwrap_or(obj);
    let mut voices = Vec::new();
    for (idx, (vid, info)) in presets_obj.iter().enumerate() {
        if matches!(vid.as_str(), "default_voice" | "default" | "meta") {
            continue;
        }
        let Some(info_obj) = info.as_object() else {
            continue;
        };
        let name = {
            let n = json_str(info_obj, "name");
            if n.is_empty() { vid.clone() } else { n }
        };
        let raw_desc = {
            let d = json_str(info_obj, "description");
            if d.is_empty() { json_str(info_obj, "label") } else { d }
        };
        let is_default = if default_voice.is_empty() {
            idx == 0
        } else {
            vid == &default_voice
        };
        let language = {
            let l = json_str(info_obj, "language");
            if l.is_empty() { "vi".to_string() } else { l }
        };
        let mut entry = json!({
            "id": vid,
            "name": name,
            "description": clean_voice_description(&raw_desc, &name),
            "language": language,
            "is_default": is_default,
        });
        for key in ["gender", "age", "accent", "style"] {
            let v = json_str(info_obj, key);
            if !v.is_empty()
                && let Some(m) = entry.as_object_mut()
            {
                m.insert(key.to_string(), json!(v));
            }
        }
        voices.push(entry);
    }
    voices
}

fn read_presets_mapping(path: &Path) -> (String, BTreeMap<String, serde_json::Map<String, Value>>) {
    let Ok(raw_text) = fs::read_to_string(path) else {
        return (String::new(), BTreeMap::new());
    };
    let Ok(val) = serde_json::from_str::<Value>(&raw_text) else {
        return (String::new(), BTreeMap::new());
    };
    let Some(obj) = val.as_object() else {
        return (String::new(), BTreeMap::new());
    };
    let default_voice = {
        let a = json_str(obj, "default_voice");
        if a.is_empty() { json_str(obj, "default") } else { a }
    };
    let mut map = BTreeMap::new();
    if let Some(presets) = obj.get("presets").and_then(Value::as_object) {
        for (k, v) in presets {
            if let Some(inner) = v.as_object() {
                map.insert(k.clone(), inner.clone());
            }
        }
    }
    (default_voice, map)
}

fn find_vieneu_sdk_asset(settings: &Settings, filename: &str) -> Option<PathBuf> {
    let env_root = settings.envs_dir().join("vieneu-tts");
    if !env_root.is_dir() {
        return None;
    }
    let win_cand = env_root.join("Lib/site-packages/vieneu/assets").join(filename);
    if win_cand.is_file() {
        return Some(win_cand);
    }
    let lib_dir = env_root.join("lib");
    let Ok(entries) = fs::read_dir(lib_dir) else {
        return None;
    };
    let mut matches: Vec<PathBuf> = entries
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name().to_string_lossy().into_owned();
            if !name.starts_with("python") {
                return None;
            }
            let cand = entry.path().join("site-packages/vieneu/assets").join(filename);
            cand.is_file().then_some(cand)
        })
        .collect();
    matches.sort();
    matches.into_iter().next()
}

/// Return `true` when a compiled worker, not the Python SDK, runs this VieNeu model.
fn runs_on_native_vieneu_worker(model: &ModelRow, settings: &Settings) -> bool {
    let registry = load_driver_registry(settings);
    registry.get(&model.driver_id).is_some_and(|driver| {
        driver.manifest.id == "vieneu-tts"
            && resolve_native_binary_for_driver(driver, Some(Path::new(&model.local_path)), settings)
                .is_some()
    })
}

/// Read the voices a VieNeu v3 model ships in `gguf/voices/manifest.json`.
fn find_vieneu_manifest_voices(model: &ModelRow, settings: &Settings) -> Vec<Value> {
    for folder in candidate_model_dirs(model, settings) {
        let manifest_path = folder.join("gguf").join("voices").join("manifest.json");
        let Ok(raw) = fs::read_to_string(&manifest_path) else {
            continue;
        };
        let Ok(parsed) = serde_json::from_str::<Value>(&raw) else {
            continue;
        };
        let def_id = parsed
            .get("default")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let Some(arr) = parsed.get("voices").and_then(Value::as_array) else {
            continue;
        };
        let mut voices = Vec::with_capacity(arr.len());
        for (idx, item) in arr.iter().enumerate() {
            let Some(vid) = item.get("id").and_then(Value::as_str).filter(|s| !s.is_empty())
            else {
                continue;
            };
            let name = item
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(vid);
            let raw_desc = item.get("label").and_then(Value::as_str).unwrap_or("");
            let is_default = if def_id.is_empty() {
                idx == 0
            } else {
                vid == def_id
            };
            voices.push(json!({
                "id": vid,
                "name": name,
                "description": clean_voice_description(raw_desc, name),
                "language": "vi",
                "is_default": is_default,
            }));
        }
        if !voices.is_empty() {
            return voices;
        }
    }
    Vec::new()
}

/// Voices a native VieNeu worker reads: the v3 manifest, or `voices.json` for the older GGUF models.
fn find_native_vieneu_voices(model: &ModelRow, settings: &Settings) -> Vec<Value> {
    let v3 = find_vieneu_manifest_voices(model, settings);
    if !v3.is_empty() {
        return v3;
    }
    candidate_model_dirs(model, settings)
        .iter()
        .map(|folder| parse_voices_json_file(&folder.join("voices.json")))
        .find(|voices| !voices.is_empty())
        .unwrap_or_default()
}

fn find_vieneu_voices(model: &ModelRow, settings: &Settings) -> Vec<Value> {
    let repo_low = model.hf_repo_id.to_ascii_lowercase();
    let filename = if repo_low.contains("turbo") {
        "voices_v3_turbo.json"
    } else if repo_low.contains("nano") {
        "voices_v3_nano.json"
    } else {
        "voices.json"
    };
    let sdk_asset = find_vieneu_sdk_asset(settings, filename);
    let repo_override = candidate_model_dirs(model, settings)
        .into_iter()
        .map(|folder| folder.join(filename))
        .find(|p| p.is_file());

    let mut merged: BTreeMap<String, serde_json::Map<String, Value>> = BTreeMap::new();
    let mut default_voice = String::new();
    for src in [sdk_asset, repo_override].into_iter().flatten() {
        let (src_def, src_presets) = read_presets_mapping(&src);
        for (k, v) in src_presets {
            merged.insert(k, v);
        }
        if !src_def.is_empty() {
            default_voice = src_def;
        }
    }
    if merged.is_empty() {
        return find_vieneu_manifest_voices(model, settings);
    }
    let mut voices = Vec::with_capacity(merged.len());
    for (idx, (vid, info)) in merged.into_iter().enumerate() {
        let name = {
            let n = json_str(&info, "name");
            if n.is_empty() { vid.clone() } else { n }
        };
        let raw_desc = {
            let d = json_str(&info, "description");
            if d.is_empty() { json_str(&info, "label") } else { d }
        };
        let is_default = if default_voice.is_empty() {
            idx == 0
        } else {
            vid == default_voice
        };
        let language = {
            let l = json_str(&info, "language");
            if l.is_empty() { "vi".to_string() } else { l }
        };
        let mut entry = json!({
            "id": vid,
            "name": name,
            "description": clean_voice_description(&raw_desc, &name),
            "language": language,
            "is_default": is_default,
        });
        for key in ["gender", "age", "accent", "style"] {
            let v = json_str(&info, key);
            if !v.is_empty()
                && let Some(m) = entry.as_object_mut()
            {
                m.insert(key.to_string(), json!(v));
            }
        }
        voices.push(entry);
    }
    voices
}

fn find_manifest_voices(model: &ModelRow, settings: &Settings) -> Vec<Value> {
    const RELATIVES: &[&str] = &[
        "voices_v3_turbo.json",
        "voices_v3_nano.json",
        "voices.json",
        "voices/manifest.json",
        "gguf/voices/manifest.json",
        "onnx/voices/manifest.json",
    ];
    for folder in candidate_model_dirs(model, settings) {
        for rel in RELATIVES {
            let cand = folder.join(rel);
            if cand.is_file() {
                let parsed = parse_voices_json_file(&cand);
                if !parsed.is_empty() {
                    return parsed;
                }
            }
        }
        if let Ok(entries) = fs::read_dir(&folder) {
            let mut extras: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.is_file()
                        && p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| n.starts_with("voices") && n.ends_with(".json"))
                })
                .collect();
            extras.sort();
            for cand in extras {
                let parsed = parse_voices_json_file(&cand);
                if !parsed.is_empty() {
                    return parsed;
                }
            }
        }
    }
    Vec::new()
}

fn find_orpheus_voices() -> Vec<Value> {
    ORPHEUS_PRESETS
        .iter()
        .map(|(id, name, gender, desc, is_def)| {
            json!({
                "id": id,
                "name": name,
                "gender": gender,
                "language": "en",
                "description": desc,
                "is_default": is_def,
            })
        })
        .collect()
}

fn find_vibevoice_voices() -> Vec<Value> {
    VIBEVOICE_REALTIME_PRESETS
        .iter()
        .map(|(id, name, gender, lang, is_def)| {
            json!({
                "id": id,
                "name": name,
                "gender": gender,
                "language": lang,
                "description": "VibeVoice Realtime built-in preset voice",
                "is_default": is_def,
            })
        })
        .collect()
}

fn find_libra_voices(model: &ModelRow) -> Vec<Value> {
    let config_path = Path::new(&model.local_path).join("config.json");
    if let Ok(raw) = fs::read_to_string(config_path)
        && let Ok(parsed) = serde_json::from_str::<Value>(&raw)
        && let Some(voice_arr) = parsed.get("voices").and_then(Value::as_array)
    {
        let default_voice = parsed
            .get("default_voice")
            .and_then(Value::as_str)
            .unwrap_or("nina")
            .trim()
            .to_ascii_lowercase();
        let mut voices = Vec::new();
        for (idx, item) in voice_arr.iter().enumerate() {
            let Some(id) = item
                .get("name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            let display = item
                .get("display")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(id);
            let gender = item
                .get("gender")
                .and_then(Value::as_str)
                .unwrap_or("");
            let is_default = id.eq_ignore_ascii_case(&default_voice)
                || (default_voice.is_empty() && idx == 0);
            voices.push(json!({
                "id": id,
                "name": display,
                "gender": gender,
                "language": "en",
                "description": "Libra-TTS multilingual built-in voice (16 languages)",
                "is_default": is_default,
            }));
        }
        if !voices.is_empty() {
            return voices;
        }
    }

    LIBRA_PRESETS
        .iter()
        .map(|(id, name, gender, is_def)| {
            json!({
                "id": id,
                "name": name,
                "gender": gender,
                "language": "en",
                "description": "Libra-TTS multilingual built-in voice (16 languages)",
                "is_default": is_def,
            })
        })
        .collect()
}

fn find_supertonic_voices(model: &ModelRow, settings: &Settings) -> Vec<Value> {
    for folder in candidate_model_dirs(model, settings) {
        let style_dir = folder.join("voice_styles");
        if style_dir.is_dir()
            && let Ok(entries) = fs::read_dir(&style_dir)
        {
            let mut files: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.is_file()
                        && p.extension()
                            .and_then(|e| e.to_str())
                            .is_some_and(|e| e.eq_ignore_ascii_case("json"))
                })
                .collect();
            files.sort();
            if !files.is_empty() {
                let has_f1 = files
                    .iter()
                    .any(|p| p.file_stem().and_then(|s| s.to_str()) == Some("F1"));
                return files
                    .into_iter()
                    .enumerate()
                    .filter_map(|(idx, p)| {
                        let stem = p.file_stem()?.to_str()?.to_string();
                        let upper = stem.to_ascii_uppercase();
                        let (gender, g_label) = if upper.starts_with('F') {
                            ("female", "Female")
                        } else if upper.starts_with('M') {
                            ("male", "Male")
                        } else {
                            ("", "Neutral")
                        };
                        Some(json!({
                            "id": stem,
                            "name": format!("{stem} ({g_label})"),
                            "gender": gender,
                            "language": "multi",
                            "description": format!("Supertonic 3 preset style ({g_label}, 31 languages)"),
                            "is_default": if has_f1 { stem == "F1" } else { idx == 0 },
                        }))
                    })
                    .collect();
            }
        }
    }
    SUPERTONIC_PRESETS
        .iter()
        .map(|(id, name, gender, desc, is_def)| {
            json!({
                "id": id,
                "name": name,
                "gender": gender,
                "language": "multi",
                "description": desc,
                "is_default": is_def,
            })
        })
        .collect()
}

fn find_kittentts_voices(model: &ModelRow) -> Vec<Value> {
    const DEFAULTS: &[(&str, &str, &str)] = &[
        ("Bella", "female", "Warm, expressive US English female voice."),
        ("Jasper", "male", "Casual, confident US English male voice."),
        ("Luna", "female", "Clear, bright US English female voice."),
        ("Bruno", "male", "Deep, steady US English male voice."),
        ("Rosie", "female", "Gentle, friendly US English female voice."),
        ("Hugo", "male", "Balanced, articulate US English male voice."),
        ("Kiki", "female", "Lively, youthful US English female voice."),
        ("Leo", "male", "Natural, conversational US English male voice."),
    ];
    let config_path = Path::new(&model.local_path).join("config.json");
    if let Ok(raw) = fs::read_to_string(config_path)
        && let Ok(parsed) = serde_json::from_str::<Value>(&raw)
        && let Some(aliases) = parsed.get("voice_aliases").and_then(Value::as_object)
        && !aliases.is_empty()
    {
        let mut names: Vec<String> = Vec::new();
        for &(def_name, _, _) in DEFAULTS {
            if aliases.contains_key(def_name) {
                names.push(def_name.to_string());
            }
        }
        for k in aliases.keys() {
            if !names.iter().any(|n| n.eq_ignore_ascii_case(k)) {
                names.push(k.clone());
            }
        }
        let has_bella = names.iter().any(|n| n == "Bella");
        return names
            .into_iter()
            .enumerate()
            .map(|(idx, name)| {
                let meta = DEFAULTS
                    .iter()
                    .find(|(d, _, _)| d.eq_ignore_ascii_case(&name));
                json!({
                    "id": name,
                    "name": name,
                    "gender": meta.map_or("", |m| m.1),
                    "language": "en",
                    "description": meta.map_or("KittenTTS English voice.", |m| m.2),
                    "is_default": if has_bella { name == "Bella" } else { idx == 0 },
                })
            })
            .collect();
    }
    DEFAULTS
        .iter()
        .enumerate()
        .map(|(idx, (name, gender, desc))| {
            json!({
                "id": name,
                "name": name,
                "gender": gender,
                "language": "en",
                "description": desc,
                "is_default": idx == 0,
            })
        })
        .collect()
}

fn find_pocket_tts_voices() -> Vec<Value> {
    const PRESETS: &[(&str, &str, &str, &str, &str, bool)] = &[
        ("alba", "Alba", "female", "en", "Casual, natural English female voice.", true),
        ("marius", "Marius", "male", "en", "Expressive English male voice.", false),
        ("javert", "Javert", "male", "en", "Rich, articulate English male voice.", false),
        ("jean", "Jean", "male", "en", "Relaxed English male voice.", false),
        ("fantine", "Fantine", "female", "en", "Gentle English female voice.", false),
        ("cosette", "Cosette", "female", "en", "Warm, expressive English female voice.", false),
        ("eponine", "Eponine", "female", "en", "Clear English female voice.", false),
        ("azelma", "Azelma", "female", "en", "Bright English female voice.", false),
        ("estelle", "Estelle", "female", "fr", "Natural French female voice.", false),
        ("juergen", "Juergen", "male", "de", "Natural German male voice.", false),
        ("lola", "Lola", "female", "es", "Natural Spanish female voice.", false),
        ("giovanni", "Giovanni", "male", "it", "Natural Italian male voice.", false),
        ("rafael", "Rafael", "male", "pt", "Natural Portuguese male voice.", false),
        ("daan", "Daan", "male", "nl", "Natural Dutch male voice.", false),
    ];
    PRESETS
        .iter()
        .map(|(id, name, gender, lang, desc, is_def)| {
            json!({
                "id": id,
                "name": name,
                "gender": gender,
                "language": lang,
                "description": desc,
                "is_default": is_def,
            })
        })
        .collect()
}

fn find_kokoro_voices(model: &ModelRow) -> Vec<Value> {
    let voices_dir = Path::new(&model.local_path).join("voices");
    if voices_dir.is_dir()
        && let Ok(entries) = fs::read_dir(voices_dir)
    {
        let mut files: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && matches!(
                        p.extension().and_then(|e| e.to_str()),
                        Some("pt" | "safetensors" | "bin" | "npy")
                    )
            })
            .collect();
        files.sort();
        if !files.is_empty() {
            return files
                .into_iter()
                .enumerate()
                .filter_map(|(idx, p)| {
                    let stem = p.file_stem()?.to_str()?.to_string();
                    Some(json!({
                        "id": stem,
                        "name": stem,
                        "description": format!("Kokoro speaker ({stem})"),
                        "language": "en",
                        "is_default": stem == "af_heart" || idx == 0,
                    }))
                })
                .collect();
        }
    }
    let config_path = Path::new(&model.local_path).join("config.json");
    if let Ok(raw) = fs::read_to_string(config_path)
        && let Ok(parsed) = serde_json::from_str::<Value>(&raw)
        && let Some(voice_arr) = parsed.get("voices").and_then(Value::as_array)
    {
        let model_type = parsed
            .get("model_type")
            .and_then(Value::as_str)
            .unwrap_or("");
        let desc_prefix = if model_type.eq_ignore_ascii_case("paradee") {
            "Paradee speaker"
        } else {
            "Kokoro speaker"
        };
        let voice_ids: Vec<String> = voice_arr
            .iter()
            .filter_map(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect();
        if !voice_ids.is_empty() {
            let has_heart = voice_ids.iter().any(|v| v == "af_heart");
            return voice_ids
                .into_iter()
                .enumerate()
                .map(|(idx, vid)| {
                    let lang = parse_kokoro_prefix(&vid)
                        .map(|(lc, _, _)| kokoro_lang_accent(lc).0)
                        .unwrap_or("en");
                    json!({
                        "id": vid,
                        "name": vid,
                        "description": format!("{desc_prefix} ({vid})"),
                        "language": lang,
                        "is_default": if has_heart { vid == "af_heart" } else { idx == 0 },
                    })
                })
                .collect();
        }
    }
    KOKORO_FALLBACK_PRESETS
        .iter()
        .map(|(id, name, desc, is_def)| {
            json!({
                "id": id,
                "name": name,
                "description": desc,
                "language": "en",
                "is_default": is_def,
            })
        })
        .collect()
}

fn zerotts_user_voices_dir() -> PathBuf {
    if let Ok(explicit) = env::var("ZEROTTS_VOICES_HOME") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return crate::config::expand_tilde(trimmed);
        }
    }
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".zerotts")
        .join("voices")
}

fn zerotts_voice_entry(vid: &str, meta_path: Option<&Path>) -> Value {
    let meta = meta_path
        .filter(|p| p.is_file())
        .and_then(|p| fs::read_to_string(p).ok())
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default();
    let name = {
        let n = json_str(&meta, "name");
        if n.is_empty() { vid.to_string() } else { n }
    };
    let language = {
        let l = json_str(&meta, "language");
        if l.is_empty() { "vi".to_string() } else { l }
    };
    let desc = {
        let d = json_str(&meta, "description");
        let d = if d.is_empty() { json_str(&meta, "label") } else { d };
        if d.is_empty() {
            let parts: Vec<String> = ["gender", "accent", "style", "register"]
                .iter()
                .map(|k| json_str(&meta, k))
                .filter(|s| !s.is_empty())
                .collect();
            if parts.is_empty() {
                format!("ZeroTTS voice ({vid})")
            } else {
                parts.join(", ")
            }
        } else {
            d
        }
    };
    let mut entry = json!({
        "id": vid,
        "name": name,
        "description": desc,
        "language": language,
        "is_default": false,
    });
    for key in ["gender", "age", "accent", "style"] {
        let v = json_str(&meta, key);
        if !v.is_empty()
            && let Some(m) = entry.as_object_mut()
        {
            m.insert(key.to_string(), json!(v));
        }
    }
    entry
}

fn find_zerotts_voices(model: &ModelRow, settings: &Settings) -> Vec<Value> {
    let mut roots: Vec<PathBuf> = candidate_model_dirs(model, settings)
        .into_iter()
        .map(|d| d.join("voices"))
        .collect();
    roots.push(zerotts_user_voices_dir());

    let mut by_id: BTreeMap<String, Value> = BTreeMap::new();
    for root in roots {
        let Ok(entries) = fs::read_dir(root) else {
            continue;
        };
        let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        paths.sort();
        for item in paths {
            if item.is_dir() {
                let has_pack = item.join("voice.npz").is_file()
                    || item.join("meta.json").is_file()
                    || fs::read_dir(&item)
                        .ok()
                        .into_iter()
                        .flatten()
                        .flatten()
                        .any(|e| {
                            e.path()
                                .extension()
                                .and_then(|ext| ext.to_str())
                                .is_some_and(|ext| ext.eq_ignore_ascii_case("npz"))
                        });
                if has_pack
                    && let Some(name) = item.file_name().and_then(|n| n.to_str())
                {
                    by_id.insert(
                        name.to_string(),
                        zerotts_voice_entry(name, Some(&item.join("meta.json"))),
                    );
                }
            } else if item.is_file()
                && item
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("npz"))
                && let Some(stem) = item.file_stem().and_then(|s| s.to_str())
            {
                by_id.insert(stem.to_string(), zerotts_voice_entry(stem, None));
            }
        }
    }
    let mut voices: Vec<Value> = by_id.into_values().collect();
    if voices.is_empty() {
        return Vec::new();
    }
    let has_maichi = voices
        .iter()
        .any(|v| v.get("id").and_then(Value::as_str) == Some("maichi"));
    for (idx, v) in voices.iter_mut().enumerate() {
        let is_def = if has_maichi {
            v.get("id").and_then(Value::as_str) == Some("maichi")
        } else {
            idx == 0
        };
        if let Some(m) = v.as_object_mut() {
            m.insert("is_default".to_string(), json!(is_def));
        }
    }
    voices
}

fn xtts_v2_speaker_entries() -> Vec<Value> {
    XTTS_V2_SPEAKERS
        .iter()
        .map(|sid| {
            json!({
                "id": sid,
                "name": sid,
                "description": "XTTS-v2 built-in speaker",
                "language": "en",
                "is_default": *sid == "Claribel Dervla",
            })
        })
        .collect()
}

fn find_coqui_xtts_voices(model: &ModelRow, settings: &Settings) -> Vec<Value> {
    let repo_low = model.hf_repo_id.to_ascii_lowercase();
    let is_vixtts = repo_low.contains("vixtts");
    for folder in candidate_model_dirs(model, settings) {
        if !is_vixtts && folder.join("speakers_xtts.pth").is_file() {
            return xtts_v2_speaker_entries();
        }
        let mut candidates = Vec::new();
        let vi_root = folder.join("vi_sample.wav");
        if vi_root.is_file() {
            candidates.push(vi_root);
        }
        let samples_dir = folder.join("samples");
        if samples_dir.is_dir()
            && let Ok(entries) = fs::read_dir(samples_dir)
        {
            let mut wavs: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.is_file()
                        && p.extension()
                            .and_then(|e| e.to_str())
                            .is_some_and(|e| e.eq_ignore_ascii_case("wav"))
                })
                .collect();
            wavs.sort();
            candidates.extend(wavs);
        }
        if !candidates.is_empty() {
            let mut seen = HashSet::new();
            let has_vi_default = candidates
                .iter()
                .any(|p| p.file_stem().and_then(|s| s.to_str()) == Some("vi_sample"));
            let mut voices = Vec::new();
            for (idx, wav) in candidates.iter().enumerate() {
                let Some(vid) = wav.file_stem().and_then(|s| s.to_str()) else {
                    continue;
                };
                if !seen.insert(vid.to_string()) {
                    continue;
                }
                let filename = wav.file_name().and_then(|n| n.to_str()).unwrap_or("");
                let (label, lang) = VIXTTS_PRESETS
                    .iter()
                    .find(|(id, _, _, _, _)| id.eq_ignore_ascii_case(vid))
                    .map_or_else(
                        || {
                            (
                                vid.split(['-', '_'])
                                    .filter(|t| !t.is_empty())
                                    .map(title_case_token)
                                    .collect::<Vec<_>>()
                                    .join(" "),
                                if is_vixtts { "vi" } else { "en" },
                            )
                        },
                        |(_, name, _, _, l)| ((*name).to_string(), *l),
                    );
                voices.push(json!({
                    "id": vid,
                    "name": label,
                    "description": format!("Built-in reference voice ({filename})"),
                    "language": lang,
                    "is_default": if has_vi_default { vid == "vi_sample" } else { idx == 0 },
                }));
            }
            return voices;
        }
    }
    if repo_low.contains("xtts-v2") {
        return xtts_v2_speaker_entries();
    }
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn extracts_paradee_voices_from_config_json_without_voices_dir() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("vs_paradee_voices_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("config.json"),
            r#"{
                "model_type": "paradee",
                "voices": ["af_heart", "bf_isabella", "am_puck", "bm_fable", "hf_alpha", "hm_omega", "ff_siwis", "em_alex"]
            }"#,
        )
        .unwrap();

        let model = ModelRow {
            id: "m-paradee".to_string(),
            hf_repo_id: "sahilmahendrakar/Paradee-8M-v1.3".to_string(),
            revision_sha: "rev1".to_string(),
            task_type: "tts".to_string(),
            driver_id: "kokoro".to_string(),
            local_path: dir.to_string_lossy().into_owned(),
            size_bytes: 8_500_000,
            trust_remote_code_approved: false,
            status: "ready".to_string(),
            metadata_json: "{}".to_string(),
            created_at: String::new(),
            default_voice: None,
        };

        let voices = find_kokoro_voices(&model);
        assert_eq!(voices.len(), 8);
        assert_eq!(voices[0]["id"], "af_heart");
        assert_eq!(voices[0]["is_default"], true);
        assert_eq!(voices[0]["language"], "en");
        assert_eq!(voices[4]["id"], "hf_alpha");
        assert_eq!(voices[4]["language"], "hi");
        assert_eq!(voices[6]["id"], "ff_siwis");
        assert_eq!(voices[6]["language"], "fr");
        assert_eq!(voices[7]["id"], "em_alex");
        assert_eq!(voices[7]["language"], "es");
        assert!(
            voices[0]["description"]
                .as_str()
                .unwrap()
                .contains("Paradee speaker")
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn finds_libra_voices_from_config_json_and_fallback() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("vs_libra_voices_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("config.json"),
            r#"{
                "model_type": "libra-tts",
                "default_voice": "sofia",
                "voices": [
                    {"name": "nina", "display": "Nina", "gender": "female"},
                    {"name": "sofia", "display": "Sofia", "gender": "female"},
                    {"name": "omar", "display": "Omar", "gender": "male"}
                ]
            }"#,
        )
        .unwrap();

        let model = ModelRow {
            id: "m-libra".to_string(),
            hf_repo_id: "Ekam/Libra-TTS".to_string(),
            revision_sha: "rev1".to_string(),
            task_type: "tts".to_string(),
            driver_id: "libra-tts".to_string(),
            local_path: dir.to_string_lossy().into_owned(),
            size_bytes: 0,
            trust_remote_code_approved: false,
            status: "ready".to_string(),
            metadata_json: "{}".to_string(),
            created_at: String::new(),
            default_voice: None,
        };

        let parsed = find_libra_voices(&model);
        assert_eq!(parsed.len(), 3);
        assert_eq!(parsed[1]["id"], "sofia");
        assert_eq!(parsed[1]["is_default"], true);
        assert_eq!(parsed[2]["gender"], "male");

        let _ = fs::remove_dir_all(&dir);

        let fallback = find_libra_voices(&model);
        assert_eq!(fallback.len(), 8);
        assert_eq!(fallback[0]["id"], "nina");
        assert_eq!(fallback[0]["is_default"], true);
    }

    #[test]
    fn discovers_kittentts_and_pocket_tts_preset_voices() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(
            dir.path().join("config.json"),
            r#"{"type":"ONNX2","voice_aliases":{"Jasper":"expr-voice-2-m","Bella":"expr-voice-2-f"}}"#,
        )
        .unwrap();
        let kitten_model = ModelRow {
            id: "m-kitten".to_string(),
            hf_repo_id: "KittenML/kitten-tts-nano-0.8-int8".to_string(),
            revision_sha: "rev1".to_string(),
            task_type: "tts".to_string(),
            driver_id: "kokoro".to_string(),
            local_path: dir.path().to_string_lossy().into_owned(),
            size_bytes: 25_000_000,
            trust_remote_code_approved: false,
            status: "ready".to_string(),
            metadata_json: "{}".to_string(),
            created_at: String::new(),
            default_voice: None,
        };
        let kitten_voices = find_kittentts_voices(&kitten_model);
        assert_eq!(kitten_voices.len(), 2);
        assert_eq!(kitten_voices[0]["id"], "Bella");
        assert_eq!(kitten_voices[0]["is_default"], true);
        assert_eq!(kitten_voices[1]["id"], "Jasper");
        assert_eq!(kitten_voices[1]["gender"], "male");

        let pocket_voices = find_pocket_tts_voices();
        assert_eq!(pocket_voices.len(), 14);
        assert_eq!(pocket_voices[0]["id"], "alba");
        assert_eq!(pocket_voices[0]["is_default"], true);
        assert!(pocket_voices.iter().any(|v| v["id"] == "estelle" && v["language"] == "fr"));
    }
}
