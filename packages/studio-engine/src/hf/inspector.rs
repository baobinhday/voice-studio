// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
//! Hugging Face Hub Inspector: task detection, driver routing, size estimation, and security.

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::RwLock;

use crate::error::AppError;
use crate::hardware::HardwareProfile;
use crate::hf::catalog::{
    MIB, ModelCompatibility, catalog_gated_requirement, estimate_ram_from_metadata,
    evaluate_compatibility, hf_source_repo, resolve_catalog_allow_patterns,
};
use crate::hf::downloader::is_allowed_file;

pub const WEIGHT_EXTENSIONS: &[&str] = &[
    ".safetensors", ".onnx", ".onnx_data", ".gguf", ".bin", ".pt", ".ckpt", ".pth", ".tzf",
    ".tzf.gz",
];
pub const CACHE_WEIGHT_EXTENSIONS: &[&str] = &[
    ".safetensors", ".onnx", ".gguf", ".bin", ".pt", ".ckpt", ".pth", ".th", ".tzf", ".tzf.gz",
];
const PICKLE_EXTENSIONS: &[&str] = &[".bin", ".pt", ".ckpt", ".pth"];
pub const NON_WEIGHT_AUX_FILENAMES: &[&str] = &[
    "training_args.bin", "optimizer.pt", "scheduler.pt", "scaler.pt",
];
const AUXILIARY_REPO_KEYWORDS: &[&str] = &[
    "tokenizer",
    "vocoder",
    "vocos",
    "feature-extractor",
    "feature_extractor",
    "embedding",
    "embed",
    "diariz",
    "aligner",
    "punctuation",
    "silero",
    "blink-code",
    "codec",
    "heartmulagen",
    "wavtokenizer",
    "bigvgan",
    "hifigan",
    "encodec",
    "dac_44khz",
    "dac-44khz",
];
const SUPPORTED_TRANSFORMERS_TTS_MODEL_TYPES: &[&str] = &[
    "bark",
    "vits",
    "speecht5",
    "seamless_m4t",
    "seamless_m4t_v2",
    "fastspeech2_conformer",
    "csm",
    "mms",
];
const SUPPORTED_TRANSFORMERS_STT_MODEL_TYPES: &[&str] = &[
    "whisper",
    "wav2vec2",
    "wav2vec2-bert",
    "wav2vec2_bert",
    "wav2vec2-conformer",
    "hubert",
    "sew",
    "sew-d",
    "unispeech",
    "unispeech-sat",
    "speech_to_text",
    "seamless_m4t",
    "seamless_m4t_v2",
    "moonshine",
    "granite_speech",
    "cohere_asr_v2",
    "cohere_asr",
    "mms",
];
const SUPPORTED_TRANSFORMERS_MUSIC_MODEL_TYPES: &[&str] = &["musicgen", "musicgen_melody"];
const NON_AUDIO_MODEL_TYPES: &[&str] = &[
    "llama", "mistral", "mixtral", "qwen2", "qwen3", "qwen2_vl", "qwen2_5_vl", "gemma",
    "gemma2", "gemma3", "phi", "phi3", "deepseek_v2", "deepseek_v3", "gpt2", "gpt_neox",
    "bert", "roberta", "xlm-roberta", "deberta", "electra", "t5", "mt5", "clip", "siglip",
    "vit", "llava", "internvl", "blip", "florence2",
];

fn curated_recipe(repo_id: &str) -> Option<(&'static str, &'static str, bool)> {
    match repo_id.to_ascii_lowercase().as_str() {
        "pnnbao-ump/vieneu-tts"
        | "pnnbao-ump/vieneu-tts-v3-turbo"
        | "pnnbao-ump/vieneu-tts-v3-turbo-q8-gguf"
        | "pnnbao-ump/vieneu-tts-0.3b-q4-gguf"
        | "pnnbao-ump/vieneu-tts-0.3b" => Some(("tts", "vieneu-tts", true)),
        "zeroweight-ai/zerotts" => Some(("tts", "zerotts", false)),
        "supertone/supertonic-3" | "supertone/supertonic-2" => Some(("tts", "supertonic", false)),
        "onnx-community/kokoro-82m-v1.0-onnx"
        | "hexgrad/kokoro-82m"
        | "sahilmahendrakar/paradee-8m-v1.3"
        | "sahilmahendrakar/paradee-8m-v1.2"
        | "sahilmahendrakar/paradee-8m-v1.1"
        | "sahilmahendrakar/paradee-8m-v1.0"
        | "kittenml/kitten-tts-nano-0.8-int8"
        | "kittenml/kitten-tts-nano-0.8-fp32"
        | "kittenml/kitten-tts-micro-0.8"
        | "kittenml/kitten-tts-mini-0.8" => Some(("tts", "kokoro", false)),
        "kyutai/pocket-tts-without-voice-cloning" => Some(("tts", "pocket-tts", false)),
        "kyutai/pocket-tts" => Some(("tts", "pocket-tts", true)),
        "mlx-community/pocket-tts"
        | "mlx-community/pocket-tts-8bit"
        | "mlx-community/pocket-tts-4bit" => Some(("tts", "mlx-audio", true)),
        "g-group-ai-lab/gwen-tts-0.6b" => Some(("tts", "qwen3-tts", true)),
        "splendor1811/omnivoice-vietnamese" | "g-group-ai-lab/g-omnivoice" => {
            Some(("tts", "omnivoice", true))
        }
        "ekam/libra-tts" => Some(("tts", "libra-tts", false)),
        "resembleai/chatterbox" | "resembleai/chatterbox-turbo" => {
            Some(("tts", "chatterbox", true))
        }
        "resembleai/chatterbox-turbo-onnx" => Some(("tts", "chatterbox-onnx", true)),
        "resembleai/chatterbox-flash" => Some(("tts", "chatterbox-flash", true)),
        "qwen/qwen3-tts-12hz-1.7b-customvoice"
        | "qwen/qwen3-tts-12hz-1.7b-voicedesign"
        | "qwen/qwen3-tts-12hz-1.7b-base"
        | "qwen/qwen3-tts-12hz-0.6b-base" => Some(("tts", "qwen3-tts", true)),
        "qwen/qwen3-tts-12hz-0.6b-customvoice" => Some(("tts", "qwen3-tts", false)),
        "yatharths/luxtts" => Some(("tts", "luxtts", true)),
        "openbmb/voxcpm2" => Some(("tts", "voxcpm", true)),
        "mlx-community/voxcpm2-4bit" | "mlx-community/voxcpm2-bf16" => {
            Some(("tts", "mlx-audio", true))
        }
        "k2-fsa/omnivoice" => Some(("tts", "omnivoice", true)),
        "mlx-community/omnivoice-8bit" | "mlx-community/omnivoice-bf16" => {
            Some(("tts", "mlx-audio", true))
        }
        "systran/faster-whisper-large-v3"
        | "ggerganov/whisper.cpp"
        | "ggml-org/whisper.cpp" => Some(("stt", "faster-whisper", false)),
        "telegrammessenger/tinyasr" | "telegrammessenger/tinyasr#full" => {
            Some(("stt", "tinyasr", false))
        }
        "mlx-community/cohere-transcribe-2.0-nano-8bit"
        | "mlx-community/cohere-transcribe-2.0-8bit" => Some(("stt", "mlx-audio", false)),
        "coherelabs/cohere-transcribe-2.0-nano" | "coherelabs/cohere-transcribe-2.0" => {
            Some(("stt", "transformers", false))
        }
        "swivid/f5-tts" | "hynt/f5-tts-vietnamese-vivoice" => Some(("tts", "f5-tts", true)),
        "mlx-community/f5-tts-mlx" => Some(("tts", "mlx-audio", true)),
        "mlx-community/orpheus-3b-0.1-ft-4bit" => Some(("tts", "mlx-audio", false)),
        "unsloth/orpheus-3b-0.1-ft-gguf" | "canopylabs/orpheus-3b-0.1-ft" => {
            Some(("tts", "orpheus-tts", false))
        }
        "mlx-community/dia-1.6b" => Some(("tts", "mlx-audio", true)),
        "nari-labs/dia-1.6b" | "nari-labs/dia-1.6b-0626" => Some(("tts", "dia", true)),
        "nari-labs/dia2-1b" | "nari-labs/dia2-2b" => Some(("tts", "dia2", true)),
        "edge0/audio8-tts-realistic-air" => Some(("tts", "audio8-tts", true)),
        "fishaudio/s2-pro" | "fishaudio/openaudio-s1-mini" | "fishaudio/fish-speech-1.5" => {
            Some(("tts", "fish-speech", true))
        }
        "mlx-community/fish-audio-s2-pro-8bit" | "mlx-community/fish-audio-s2-pro-bf16" => {
            Some(("tts", "mlx-audio", true))
        }
        "mlx-community/fish-audio-drama-3-4bit"
        | "mlx-community/fish-audio-drama-3-3bit"
        | "mlx-community/fish-audio-drama-3-8bit" => Some(("tts", "mlx-audio", true)),
        "funaudiollm/cosyvoice2-0.5b" => Some(("tts", "cosyvoice", true)),
        "openmoss-team/moss-tts-nano" | "openmoss-team/moss-tts-nano-100m" => {
            Some(("tts", "moss-tts-nano", true))
        }
        "openmoss-team/moss-tts-local-transformer-v1.5" => Some(("tts", "moss-tts", true)),
        "mlx-community/moss-tts-local-transformer-v1.5-4bit" => {
            Some(("tts", "mlx-audio", false))
        }
        "microsoft/vibevoice-realtime-0.5b" => Some(("tts", "vibevoice-tts", false)),
        "mlx-community/vibevoice-realtime-0.5b-4bit" => Some(("tts", "mlx-audio", false)),
        "microsoft/vibevoice-asr-hf" | "microsoft/vibevoice-asr" => {
            Some(("stt", "vibevoice-asr", false))
        }
        "mlx-community/vibevoice-asr-4bit" => Some(("stt", "mlx-audio", false)),
        "coqui/xtts-v2" | "capleaf/vixtts" => Some(("tts", "coqui-tts", true)),
        "openai/whisper-large-v3-turbo" => Some(("stt", "transformers", false)),
        "ace-step/ace-step1.5" | "ace-music/ace-step1.5" => Some(("music", "ace-step", false)),
        "heartmula/heartmula-oss-3b" => Some(("music", "heartmula", false)),
        "facebook/musicgen-small" | "facebook/musicgen-medium" => {
            Some(("music", "transformers", false))
        }
        "lainlives/audio-separator-models" => Some(("stem", "audio-separator", false)),
        "amphion/vevo1.5" => Some(("svc", "amphion-vevo", true)),
        _ => None,
    }
}

/// Security report for a Hugging Face repository.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HFSecurityReport {
    pub badge: String,
    pub requires_trust_remote_code: bool,
    pub has_pickle_weights: bool,
    pub python_files: Vec<String>,
    pub summary: String,
}

/// File entry from the Hugging Face Hub API `siblings` array.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HFSibling {
    pub rfilename: String,
    pub size: u64,
    #[serde(default)]
    pub blob_id: Option<String>,
    #[serde(default)]
    pub lfs_sha256: Option<String>,
}

/// Return the strongest available Hugging Face content fingerprint for a sibling file.
#[must_use]
pub fn sibling_fingerprint(s: &HFSibling) -> Option<&str> {
    s.lfs_sha256.as_deref().or(s.blob_id.as_deref())
}

/// Structured inspection output returned before downloading a repository.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HFInspectResult {
    pub repo_id: String,
    pub revision_sha: String,
    #[serde(default)]
    pub last_modified: Option<String>,
    pub pipeline_tag: Option<String>,
    pub task_type: String,
    pub recommended_driver: String,
    pub supported_drivers: Vec<String>,
    pub capabilities: Value,
    pub estimated_disk_bytes: u64,
    pub estimated_ram_bytes: u64,
    pub files_count: usize,
    pub security: HFSecurityReport,
    pub compatibility: Option<ModelCompatibility>,
    #[serde(default)]
    pub gated_repo_id: Option<String>,
    #[serde(default)]
    pub recommended_ungated_repo_id: Option<String>,
    pub tags: Vec<String>,
    #[serde(skip_serializing)]
    pub siblings: Vec<HFSibling>,
}

/// Resolve the Hugging Face endpoint (`VOICE_STUDIO_HF_ENDPOINT` override or default).
#[must_use]
pub fn resolve_hf_endpoint(configured: Option<&str>) -> String {
    configured
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.trim_end_matches('/').to_string())
        .unwrap_or_else(|| "https://huggingface.co".to_string())
}

/// Return the upstream Hugging Face `owner/repo` ID with any local `#variant` suffix stripped.
#[must_use]
pub fn upstream_hf_repo_id(repo_id: &str) -> &str {
    repo_id.split('#').next().unwrap_or(repo_id)
}

/// Extract canonical `owner/repo` (optionally preserving `#variant`) from a Hugging Face repo ID or URL.
pub fn normalize_repo_id(raw: &str) -> Result<String, AppError> {
    let text = raw.trim();
    if text.is_empty() {
        return Err(AppError::BadRequest(
            "Repository ID or URL cannot be empty".into(),
        ));
    }
    let valid_part = |s: &str| {
        !s.is_empty()
            && s.chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
    };
    let (candidate_base, variant) = if text.starts_with("http://") || text.starts_with("https://") {
        let without_frag = text.split('#').next().unwrap_or(text);
        let without_scheme = without_frag.split_once("://").map(|(_, r)| r).unwrap_or("");
        let (host, path) = without_scheme
            .split_once('/')
            .unwrap_or((without_scheme, ""));
        if !host.to_ascii_lowercase().contains("huggingface.co") {
            return Err(AppError::BadRequest(
                "URL must point to huggingface.co".into(),
            ));
        }
        let parts: Vec<&str> = path.split('/').filter(|p| !p.is_empty()).collect();
        if parts.len() < 2 {
            return Err(AppError::BadRequest(format!(
                "Invalid Hugging Face URL: {raw}"
            )));
        }
        (format!("{}/{}", parts[0], parts[1]), None)
    } else {
        let trimmed = text.trim_matches('/');
        if let Some((base, var)) = trimmed.split_once('#') {
            if !valid_part(var) {
                return Err(AppError::BadRequest(format!(
                    "Invalid Hugging Face variant suffix: {raw}"
                )));
            }
            (base.to_string(), Some(var.to_string()))
        } else {
            (trimmed.to_string(), None)
        }
    };

    let Some((owner, repo)) = candidate_base.split_once('/') else {
        return Err(AppError::BadRequest(format!(
            "Expected 'owner/repo' format, got: {raw}"
        )));
    };
    if repo.contains('/') || !valid_part(owner) || !valid_part(repo) {
        return Err(AppError::BadRequest(format!(
            "Expected 'owner/repo' format, got: {raw}"
        )));
    }
    Ok(match variant {
        Some(v) => format!("{owner}/{repo}#{v}"),
        None => format!("{owner}/{repo}"),
    })
}

/// Classify a Hugging Face repo into `tts`, `stt`, `music`, `stem`, `svc`, or `unknown`.
#[must_use]
pub fn classify_task(
    repo_id: &str,
    pipeline_tag: Option<&str>,
    tags: &[String],
    config_data: &Value,
) -> String {
    if let Some((task, _, _)) = curated_recipe(repo_id) {
        return task.to_string();
    }
    let lowered_repo = repo_id.to_ascii_lowercase();
    let lowered_tags: HashSet<String> = tags.iter().map(|t| t.to_ascii_lowercase()).collect();
    if lowered_repo.contains("audio-separator")
        || lowered_repo.contains("roformer")
        || lowered_repo.contains("demucs")
        || lowered_tags.contains("demucs")
        || pipeline_tag == Some("source-separation")
        || lowered_tags.contains("source-separation")
    {
        return "stem".to_string();
    }
    if lowered_repo.contains("vevo")
        || lowered_tags.contains("vevo")
        || pipeline_tag == Some("voice-conversion")
        || lowered_tags.contains("voice-conversion")
    {
        return "svc".to_string();
    }
    if lowered_repo.contains("ace-step")
        || lowered_tags.contains("ace-step")
        || lowered_repo.contains("heartmula")
        || lowered_tags.contains("heartmula")
        || lowered_repo.contains("musicgen")
        || matches!(pipeline_tag, Some("text-to-music" | "music-generation"))
        || lowered_tags.contains("text-to-music")
        || lowered_tags.contains("music-generation")
    {
        return "music".to_string();
    }
    if matches!(pipeline_tag, Some("text-to-speech" | "text-to-audio"))
        || lowered_tags.contains("text-to-speech")
    {
        return "tts".to_string();
    }
    if pipeline_tag == Some("automatic-speech-recognition")
        || lowered_tags.contains("automatic-speech-recognition")
    {
        return "stt".to_string();
    }
    let model_type = config_data
        .get("model_type")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    let model_arch = config_data
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    if ["whisper", "wav2vec2", "hubert", "parakeet", "sensevoice", "cohere_asr"]
        .iter()
        .any(|k| model_type.contains(k))
    {
        return "stt".to_string();
    }
    if ["acestep", "ace_step", "musicgen"]
        .iter()
        .any(|k| model_type.contains(k))
    {
        return "music".to_string();
    }
    if model_arch == "xtts"
        || [
            "bark", "vits", "speecht5", "kokoro", "paradee", "libra-tts", "qwen3_tts", "tts",
            "xtts", "voxcpm", "omnivoice", "f5-tts", "fish-speech", "fish_drama3", "fish_omni",
            "openaudio", "cosyvoice", "arktts",
        ]
        .iter()
        .any(|k| model_type.contains(k))
    {
        return "tts".to_string();
    }
    if [
        "tts", "xtts", "voice", "kokoro", "paradee", "kitten-tts", "kittentts", "pocket-tts",
        "gwen-tts", "libra-tts", "chatterbox", "speech", "voxcpm", "omnivoice",
        "f5-tts", "fish-speech", "openaudio", "cosyvoice", "luxtts", "supertonic", "audio8",
        "s2-pro", "drama-3", "orpheus", "dia-1.6b", "dia2-", "moss-tts", "vibevoice-realtime",
    ]
    .iter()
    .any(|k| lowered_repo.contains(k))
    {
        return "tts".to_string();
    }
    if ["whisper", "asr", "stt", "transcrib", "vibevoice-asr"]
        .iter()
        .any(|k| lowered_repo.contains(k))
    {
        return "stt".to_string();
    }
    "unknown".to_string()
}

fn push_front(candidates: &mut Vec<String>, driver: &str) {
    candidates.retain(|c| c != driver);
    candidates.insert(0, driver.to_string());
}

/// Select preferred and supported drivers for a Hugging Face repository.
#[must_use]
pub fn select_driver(
    repo_id: &str,
    siblings: &[String],
    tags: &[String],
    config_data: &Value,
    hw: &HardwareProfile,
) -> (String, Vec<String>) {
    let lowered_files: Vec<String> = siblings.iter().map(|f| f.to_ascii_lowercase()).collect();
    let lowered_tags: HashSet<String> = tags.iter().map(|t| t.to_ascii_lowercase()).collect();
    let lowered_repo = repo_id.to_ascii_lowercase();
    let model_type = config_data
        .get("model_type")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    let model_arch = config_data
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();

    let has_gguf = lowered_files.iter().any(|f| f.ends_with(".gguf"));
    let has_onnx = lowered_files.iter().any(|f| f.ends_with(".onnx"));
    let has_pytorch_weights = lowered_files.iter().any(|f| {
        let leaf = f.rsplit('/').next().unwrap_or(f);
        !NON_WEIGHT_AUX_FILENAMES.contains(&leaf)
            && !(leaf.starts_with("ggml-") && leaf.ends_with(".bin"))
            && (f.ends_with(".safetensors")
                || f.ends_with(".pt")
                || f.ends_with(".pth")
                || f.ends_with(".ckpt")
                || f.ends_with(".bin"))
    });
    let is_gguf_only = if !lowered_files.is_empty() {
        has_gguf && !has_pytorch_weights && !has_onnx
    } else {
        (lowered_tags.contains("gguf") || lowered_repo.contains("gguf"))
            && !lowered_tags.contains("safetensors")
            && !lowered_tags.contains("onnx")
    };
    let is_onnx_only = if !lowered_files.is_empty() {
        has_onnx && !has_pytorch_weights && !has_gguf
    } else {
        (lowered_tags.contains("onnx") || lowered_repo.contains("onnx"))
            && !lowered_tags.contains("safetensors")
            && !lowered_tags.contains("gguf")
    };
    let has_tinyasr = lowered_files
        .iter()
        .any(|f| f.ends_with(".tzf") || f.ends_with(".tzf.gz"));
    let has_ggml_whisper = lowered_files.iter().any(|f| {
        let leaf = f.rsplit('/').next().unwrap_or(f);
        leaf.starts_with("ggml-") && leaf.ends_with(".bin")
    });
    let has_mlx = hw.accelerators.iter().any(|a| a.eq_ignore_ascii_case("mlx"));
    let is_mlx = lowered_tags.contains("mlx")
        || lowered_repo.starts_with("mlx-community/")
        || lowered_repo.contains("mlx");

    let mut candidates = Vec::new();
    if is_mlx && has_mlx {
        candidates.push("mlx-audio".to_string());
    }
    if has_onnx || has_gguf || is_gguf_only || is_onnx_only {
        candidates.push("onnx-gguf".to_string());
    }
    if lowered_files.iter().any(|f| f == "config.json")
        || config_data.as_object().is_some_and(|o| !o.is_empty())
        || lowered_tags.contains("transformers")
    {
        candidates.push("transformers".to_string());
    }

    if let Some((_, curated_driver, _)) = curated_recipe(repo_id) {
        if !(is_mlx && has_mlx) || matches!(curated_driver, "mlx-audio" | "libra-tts") {
            push_front(&mut candidates, curated_driver);
        } else if !candidates.iter().any(|c| c == curated_driver) {
            candidates.push(curated_driver.to_string());
        }
    } else if (lowered_repo.contains("vieneu-tts")
        || lowered_tags.contains("vieneu-tts")
        || lowered_tags.contains("vieneu")
        || (lowered_files.iter().any(|f| f == "voices.json")
            && matches!(model_type.as_str(), "qwen2" | "qwen3")
            && (has_pytorch_weights || has_gguf)))
        && !is_mlx
    {
        push_front(&mut candidates, "vieneu-tts");
    } else if lowered_repo.contains("zerotts")
        && !has_gguf
        && !lowered_repo.contains("gguf")
        && !is_mlx
    {
        push_front(&mut candidates, "zerotts");
    } else if lowered_repo.contains("supertonic") && !is_mlx && !is_gguf_only {
        push_front(&mut candidates, "supertonic");
    } else if lowered_repo.contains("tinyasr") || has_tinyasr {
        push_front(&mut candidates, "tinyasr");
    } else if lowered_repo.contains("faster-whisper")
        || lowered_repo.contains("whisper.cpp")
        || has_ggml_whisper
    {
        push_front(&mut candidates, "faster-whisper");
    } else if model_type.starts_with("cohere_asr") || lowered_repo.contains("cohere-transcribe") {
        if is_mlx && has_mlx {
            push_front(&mut candidates, "mlx-audio");
        } else if !is_mlx && !is_gguf_only && !is_onnx_only {
            push_front(&mut candidates, "transformers");
        }
    } else if (lowered_repo.contains("qwen3-tts")
        || lowered_repo.contains("gwen-tts")
        || model_type == "qwen3_tts")
        && !is_mlx
        && !is_gguf_only
        && !is_onnx_only
    {
        push_front(&mut candidates, "qwen3-tts");
    } else if lowered_repo.contains("chatterbox") && lowered_repo.contains("onnx") && !is_gguf_only {
        push_front(&mut candidates, "chatterbox-onnx");
    } else if lowered_repo.contains("chatterbox")
        && lowered_repo.contains("flash")
        && !is_gguf_only
        && !is_onnx_only
    {
        push_front(&mut candidates, "chatterbox-flash");
    } else if lowered_repo.contains("chatterbox") && !is_mlx && !is_gguf_only && !is_onnx_only {
        push_front(&mut candidates, "chatterbox");
    } else if lowered_repo.contains("luxtts") && !is_mlx && !is_gguf_only && !is_onnx_only {
        push_front(&mut candidates, "luxtts");
    } else if (lowered_repo.contains("voxcpm") || model_type == "voxcpm")
        && !is_mlx
        && !is_gguf_only
        && !is_onnx_only
    {
        push_front(&mut candidates, "voxcpm");
    } else if (lowered_repo.contains("omnivoice") || model_type == "omnivoice")
        && !is_mlx
        && !is_gguf_only
        && !is_onnx_only
    {
        push_front(&mut candidates, "omnivoice");
    } else if (lowered_repo.contains("libra-tts") || model_type == "libra-tts") && !is_gguf_only {
        push_front(&mut candidates, "libra-tts");
    } else if (lowered_repo.contains("kokoro")
        || lowered_repo.contains("paradee")
        || lowered_repo.contains("kitten-tts")
        || lowered_repo.contains("kittentts")
        || model_type == "paradee")
        && !is_mlx
        && !is_gguf_only
    {
        push_front(&mut candidates, "kokoro");
    } else if lowered_repo.contains("pocket-tts") && !is_mlx && !is_gguf_only && !is_onnx_only {
        push_front(&mut candidates, "pocket-tts");
    } else if lowered_repo.contains("f5-tts") && !is_mlx && !is_gguf_only && !is_onnx_only {
        push_front(&mut candidates, "f5-tts");
    } else if (lowered_repo.contains("audio8") || model_type == "arktts")
        && !is_mlx
        && !is_gguf_only
        && !is_onnx_only
    {
        push_front(&mut candidates, "audio8-tts");
    } else if lowered_repo.contains("orpheus") && !is_mlx && !is_onnx_only {
        push_front(&mut candidates, "orpheus-tts");
    } else if (lowered_repo.contains("nari-labs/dia2") || lowered_repo.contains("/dia2-"))
        && !is_mlx
        && !is_gguf_only
        && !is_onnx_only
    {
        push_front(&mut candidates, "dia2");
    } else if (lowered_repo.contains("nari-labs/dia") || lowered_repo.contains("/dia-"))
        && !is_mlx
        && !is_gguf_only
        && !is_onnx_only
    {
        push_front(&mut candidates, "dia");
    } else if (lowered_repo.contains("fish-speech")
        || lowered_repo.contains("openaudio")
        || lowered_repo.contains("s2-pro")
        || lowered_repo.contains("fish-audio-s2")
        || model_type == "fish_qwen3_omni")
        && !is_mlx
        && !is_gguf_only
        && !is_onnx_only
    {
        push_front(&mut candidates, "fish-speech");
    } else if (lowered_repo.contains("cosyvoice") || model_type.contains("cosyvoice"))
        && !is_mlx
        && !is_gguf_only
        && !is_onnx_only
    {
        push_front(&mut candidates, "cosyvoice");
    } else if (model_type == "moss_tts_nano" || lowered_repo.contains("moss-tts-nano"))
        && !is_mlx
        && !is_gguf_only
        && !is_onnx_only
    {
        push_front(&mut candidates, "moss-tts-nano");
    } else if (model_type == "moss_tts_local" || lowered_repo.contains("moss-tts"))
        && !is_mlx
        && !is_gguf_only
        && !is_onnx_only
    {
        push_front(&mut candidates, "moss-tts");
    } else if (model_type == "vibevoice_streaming" || lowered_repo.contains("vibevoice-realtime"))
        && !is_mlx
        && !is_gguf_only
        && !is_onnx_only
    {
        push_front(&mut candidates, "vibevoice-tts");
    } else if (model_type == "vibevoice_asr" || lowered_repo.contains("vibevoice-asr"))
        && !is_mlx
        && !is_gguf_only
        && !is_onnx_only
    {
        push_front(&mut candidates, "vibevoice-asr");
    } else if lowered_repo.contains("ace-step") && !is_gguf_only && !is_onnx_only {
        push_front(&mut candidates, "ace-step");
    } else if lowered_repo.contains("heartmula") && !is_gguf_only && !is_onnx_only {
        push_front(&mut candidates, "heartmula");
    } else if lowered_repo.contains("musicgen") && !is_gguf_only && !is_onnx_only {
        push_front(&mut candidates, "transformers");
    } else if (lowered_repo.contains("audio-separator")
        || lowered_repo.contains("roformer")
        || lowered_repo.contains("demucs"))
        && !is_gguf_only
        && !is_onnx_only
    {
        push_front(&mut candidates, "audio-separator");
    } else if (lowered_repo.contains("amphion/vevo") || lowered_repo.contains("vevosing"))
        && !is_gguf_only
        && !is_onnx_only
    {
        push_front(&mut candidates, "amphion-vevo");
    } else if (lowered_repo.contains("xtts") || model_type == "xtts" || model_arch == "xtts")
        && !is_mlx
        && !is_gguf_only
        && !is_onnx_only
    {
        push_front(&mut candidates, "coqui-tts");
    }

    if candidates.is_empty() {
        candidates.push("transformers".to_string());
    }
    let recommended = candidates[0].clone();
    (recommended, candidates)
}

/// Evaluate repository security posture based on executable Python files & pickle weights.
#[must_use]
pub fn build_security_report(siblings: &[String], config_data: &Value) -> HFSecurityReport {
    let py_files: Vec<String> = siblings
        .iter()
        .filter(|f| f.to_ascii_lowercase().ends_with(".py"))
        .cloned()
        .collect();
    let has_auto_map = config_data
        .get("auto_map")
        .and_then(Value::as_object)
        .is_some_and(|m| !m.is_empty());
    let requires_remote = !py_files.is_empty() || has_auto_map;
    let has_safetensors = siblings
        .iter()
        .any(|f| f.to_ascii_lowercase().ends_with(".safetensors"));
    let has_pickle = !has_safetensors
        && siblings.iter().any(|f| {
            let lower = f.to_ascii_lowercase();
            let leaf = lower.rsplit('/').next().unwrap_or(&lower);
            PICKLE_EXTENSIONS.iter().any(|ext| lower.ends_with(ext))
                && !(leaf.starts_with("ggml-") && leaf.ends_with(".bin"))
        });

    if requires_remote {
        HFSecurityReport {
            badge: "requires_remote_code".to_string(),
            requires_trust_remote_code: true,
            has_pickle_weights: has_pickle,
            python_files: py_files,
            summary: "Repo contains Python code / auto_map requiring explicit user approval."
                .to_string(),
        }
    } else if has_pickle {
        HFSecurityReport {
            badge: "pickle_warning".to_string(),
            requires_trust_remote_code: false,
            has_pickle_weights: true,
            python_files: Vec::new(),
            summary: "Repo uses legacy pickle weights (.bin/.pt) instead of safetensors/onnx/gguf."
                .to_string(),
        }
    } else {
        HFSecurityReport {
            badge: "verified_safe".to_string(),
            requires_trust_remote_code: false,
            has_pickle_weights: false,
            python_files: Vec::new(),
            summary: "Weights-only repository (safetensors/onnx/gguf); no executable Python code."
                .to_string(),
        }
    }
}

const INSPECT_CACHE_TTL: Duration = Duration::from_secs(300);
const INSPECT_CACHE_MAX_ENTRIES: usize = 128;

type InspectCacheKey = (String, String, bool);
type InspectCacheMap = HashMap<InspectCacheKey, (Instant, HFInspectResult)>;

fn inspect_cache() -> &'static RwLock<InspectCacheMap> {
    static CACHE: OnceLock<RwLock<InspectCacheMap>> = OnceLock::new();
    CACHE.get_or_init(|| RwLock::new(HashMap::new()))
}

fn parse_retry_after_secs(headers: &reqwest::header::HeaderMap) -> Option<u64> {
    headers
        .get(reqwest::header::RETRY_AFTER)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<u64>().ok())
        .map(|secs| secs.clamp(1, 5))
}

/// Inspect a Hugging Face repo over HTTPS (`GET /api/models/{repo_id}?blobs=true`).
pub async fn inspect_repo(
    client: &reqwest::Client,
    endpoint: &str,
    raw_repo: &str,
    hw: &HardwareProfile,
    hf_token: Option<&str>,
) -> Result<HFInspectResult, AppError> {
    let repo_id = normalize_repo_id(raw_repo)?;
    let base = resolve_hf_endpoint(Some(endpoint));
    let clean_token = hf_token.map(str::trim).filter(|s| !s.is_empty());
    let cache_key = (
        base.clone(),
        repo_id.to_ascii_lowercase(),
        clean_token.is_some(),
    );

    if let Some((cached_at, cached_res)) = inspect_cache().read().await.get(&cache_key)
        && cached_at.elapsed() < INSPECT_CACHE_TTL
    {
        return Ok(cached_res.clone());
    }

    let source_repo = hf_source_repo(&repo_id);
    let variant = repo_id.split_once('#').map(|(_, v)| v);
    let url = format!("{base}/api/models/{source_repo}?blobs=true");
    let backoff_ms = [1000_u64, 2500_u64];
    let mut attempt = 0_usize;
    let resp = loop {
        let mut req = client.get(&url);
        if let Some(tok) = clean_token {
            req = req.bearer_auth(tok);
        }
        let res = match req.send().await {
            Ok(r) => r,
            Err(e) => {
                if attempt < backoff_ms.len() {
                    let wait = Duration::from_millis(backoff_ms[attempt]);
                    attempt += 1;
                    tokio::time::sleep(wait).await;
                    continue;
                }
                return Err(AppError::Internal(format!(
                    "Unable to reach Hugging Face ({base}) after {} attempts. Check your internet connection, firewall, or proxy settings. Details: {e}",
                    attempt + 1
                )));
            }
        };
        if res.status() == reqwest::StatusCode::TOO_MANY_REQUESTS {
            if attempt < backoff_ms.len() {
                let wait = parse_retry_after_secs(res.headers())
                    .map(Duration::from_secs)
                    .unwrap_or_else(|| Duration::from_millis(backoff_ms[attempt]));
                attempt += 1;
                tokio::time::sleep(wait).await;
                continue;
            }
            return Err(AppError::TooManyRequests(format!(
                "Hugging Face rate-limited requests (429 Too Many Requests) for '{repo_id}'. Please wait a minute and retry, or add a free Hugging Face Token in Settings to increase API limits."
            )));
        }
        break res;
    };
    if resp.status() == reqwest::StatusCode::NOT_FOUND {
        return Err(AppError::NotFound(format!(
            "Hugging Face repository '{repo_id}' not found"
        )));
    }
    if !resp.status().is_success() {
        return Err(AppError::Internal(format!(
            "HF API returned {} for '{repo_id}'",
            resp.status()
        )));
    }
    let info: Value = resp
        .json()
        .await
        .map_err(|e| AppError::Internal(format!("Invalid HF model JSON: {e}")))?;

    let upstream_id = info
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or(source_repo);
    // Variants and studio-only ids keep their own id, or they would install as the base model.
    let resolved_id = match variant {
        Some(v) => format!("{upstream_id}#{v}"),
        None if source_repo != repo_id => repo_id.clone(),
        None => upstream_id.to_string(),
    };
    let revision_sha = info
        .get("sha")
        .and_then(Value::as_str)
        .unwrap_or("main")
        .to_string();
    let last_modified = info
        .get("lastModified")
        .and_then(Value::as_str)
        .map(str::to_string);
    let pipeline_tag = info
        .get("pipeline_tag")
        .and_then(Value::as_str)
        .map(str::to_string);
    let tags: Vec<String> = info
        .get("tags")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_string)
        .collect();

    let allow_patterns: &[&str] = {
        let primary = resolve_catalog_allow_patterns(&resolved_id, hw);
        if !primary.is_empty() {
            primary
        } else {
            resolve_catalog_allow_patterns(&repo_id, hw)
        }
    };
    let mut siblings = Vec::new();
    let mut filenames = Vec::new();
    let mut weight_bytes = 0_u64;
    let mut total_bytes = 0_u64;
    if let Some(arr) = info.get("siblings").and_then(Value::as_array) {
        for s in arr {
            let Some(name) = s.get("rfilename").and_then(Value::as_str) else {
                continue;
            };
            let size = s.get("size").and_then(Value::as_u64).unwrap_or(0);
            if is_allowed_file(name, allow_patterns) {
                total_bytes = total_bytes.saturating_add(size);
                let lower = name.to_ascii_lowercase();
                if WEIGHT_EXTENSIONS.iter().any(|ext| lower.ends_with(ext)) {
                    weight_bytes = weight_bytes.saturating_add(size);
                }
            }
            let blob_id = s
                .get("blobId")
                .and_then(Value::as_str)
                .map(str::to_string);
            let lfs_sha256 = s
                .pointer("/lfs/oid")
                .and_then(Value::as_str)
                .map(str::to_string);
            filenames.push(name.to_string());
            siblings.push(HFSibling {
                rfilename: name.to_string(),
                size,
                blob_id,
                lfs_sha256,
            });
        }
    }

    let mut config_data = json!({});
    if filenames.iter().any(|f| f == "config.json") {
        let cfg_url = format!(
            "{base}/{}/resolve/{revision_sha}/config.json",
            hf_source_repo(&resolved_id)
        );
        let mut cfg_req = client.get(&cfg_url);
        if let Some(tok) = hf_token.map(str::trim).filter(|s| !s.is_empty()) {
            cfg_req = cfg_req.bearer_auth(tok);
        }
        if let Ok(cfg_resp) = cfg_req.send().await
            && cfg_resp.status().is_success()
            && let Ok(parsed) = cfg_resp.json::<Value>().await
        {
            config_data = parsed;
        }
    }

    let estimated_disk = if total_bytes > 0 {
        total_bytes
    } else {
        weight_bytes
    };
    let estimated_ram = (((if weight_bytes > 0 {
        weight_bytes
    } else {
        estimated_disk
    }) as f64)
        * 1.35) as u64
        + 512 * MIB;

    let task_type = classify_task(&repo_id, pipeline_tag.as_deref(), &tags, &config_data);
    let (recommended_driver, supported_drivers) =
        select_driver(&repo_id, &filenames, &tags, &config_data, hw);
    let security = build_security_report(&filenames, &config_data);
    let compatibility = evaluate_compatibility(
        &resolved_id,
        &task_type,
        pipeline_tag.as_deref(),
        &tags,
        &recommended_driver,
        estimated_ram,
        hw,
        &[],
        &[],
    );
    let cloning = curated_recipe(&repo_id).is_some_and(|(_, _, c)| c);
    let hf_api_gated = match info.get("gated") {
        Some(Value::Bool(true)) => true,
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("false")
        }
        _ => false,
    };
    let catalog_gated =
        catalog_gated_requirement(&resolved_id).or_else(|| catalog_gated_requirement(&repo_id));
    let (gated_repo_id, recommended_ungated_repo_id) = if let Some((g_repo, alt)) = catalog_gated {
        (Some(g_repo.to_string()), alt.map(str::to_string))
    } else if hf_api_gated {
        (Some(resolved_id.clone()), None)
    } else {
        (None, None)
    };

    let result = HFInspectResult {
        repo_id: resolved_id,
        revision_sha,
        last_modified,
        pipeline_tag,
        task_type,
        recommended_driver,
        supported_drivers,
        capabilities: json!({
            "voice_cloning": cloning,
            "multilingual": !tags.is_empty(),
        }),
        estimated_disk_bytes: estimated_disk,
        estimated_ram_bytes: estimated_ram,
        files_count: filenames.len(),
        security,
        compatibility: Some(compatibility),
        gated_repo_id,
        recommended_ungated_repo_id,
        tags: tags.into_iter().take(15).collect(),
        siblings,
    };
    {
        let mut cache = inspect_cache().write().await;
        if cache.len() >= INSPECT_CACHE_MAX_ENTRIES {
            cache.retain(|_, (ts, _)| ts.elapsed() < INSPECT_CACHE_TTL);
            if cache.len() >= INSPECT_CACHE_MAX_ENTRIES {
                cache.clear();
            }
        }
        cache.insert(cache_key, (Instant::now(), result.clone()));
    }
    Ok(result)
}

/// Search Hugging Face Hub models filtered by task and host compatibility.
#[allow(clippy::too_many_arguments)]
pub async fn search_hf_models(
    client: &reqwest::Client,
    endpoint: &str,
    query: &str,
    task: Option<&str>,
    limit: usize,
    hf_token: Option<&str>,
    hw: &HardwareProfile,
    compatible_only: bool,
    smooth_only: bool,
) -> Result<Value, AppError> {
    let base = resolve_hf_endpoint(Some(endpoint));
    let pipeline_filters: &[&str] = match task {
        Some("tts") => &["text-to-speech"],
        Some("stt") => &["automatic-speech-recognition"],
        Some("music") => &["text-to-audio"],
        Some("stem" | "svc") => &["audio-to-audio"],
        Some("music_suite") => &["text-to-audio", "audio-to-audio"],
        _ => &[
            "text-to-speech",
            "automatic-speech-recognition",
            "text-to-audio",
            "audio-to-audio",
        ],
    };
    let fetch_limit = (limit * 3).clamp(24, 60);
    let per_filter = (fetch_limit / pipeline_filters.len()).max(12);
    let q_trimmed = query.trim();

    let mut seen = HashSet::new();
    let mut raw_models = Vec::new();
    let encode_q = |s: &str| -> String {
        let mut out = String::with_capacity(s.len());
        for b in s.bytes() {
            if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
                out.push(b as char);
            } else {
                out.push_str(&format!("%{b:02X}"));
            }
        }
        out
    };
    let mut fetch_list = async |filter: Option<&str>| -> Result<(), AppError> {
        let mut qs = format!("sort=downloads&direction=-1&limit={per_filter}");
        if !q_trimmed.is_empty() {
            qs.push_str("&search=");
            qs.push_str(&encode_q(q_trimmed));
        }
        if let Some(f) = filter {
            qs.push_str("&filter=");
            qs.push_str(&encode_q(f));
        }
        let mut req = client.get(format!("{base}/api/models?{qs}"));
        if let Some(tok) = hf_token.map(str::trim).filter(|s| !s.is_empty()) {
            req = req.bearer_auth(tok);
        }
        let resp = req
            .send()
            .await
            .map_err(|e| AppError::Internal(format!("HF search request failed: {e}")))?;
        if !resp.status().is_success() {
            return Err(AppError::Internal(format!(
                "HF search API returned {}",
                resp.status()
            )));
        }
        let list: Vec<Value> = resp
            .json()
            .await
            .map_err(|e| AppError::Internal(format!("Invalid HF search JSON: {e}")))?;
        for m in list {
            if let Some(id) = m.get("id").and_then(Value::as_str)
                && seen.insert(id.to_string())
            {
                raw_models.push(m);
            }
        }
        Ok(())
    };

    for pf in pipeline_filters {
        fetch_list(Some(pf)).await?;
    }
    if !q_trimmed.is_empty() {
        let _ = fetch_list(None).await;
    }

    let mut scored: Vec<(u8, u64, Value)> = Vec::new();
    let mut filtered_out_count = 0_usize;
    let empty_cfg = json!({});

    for model in raw_models {
        let Some(repo_id) = model.get("id").and_then(Value::as_str) else {
            continue;
        };
        let pipeline_tag = model.get("pipeline_tag").and_then(Value::as_str);
        let downloads = model.get("downloads").and_then(Value::as_u64).unwrap_or(0);
        let likes = model.get("likes").and_then(Value::as_u64).unwrap_or(0);
        let tags: Vec<String> = model
            .get("tags")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect();
        let task_type = classify_task(repo_id, pipeline_tag, &tags, &empty_cfg);
        match task {
            Some("music_suite") if !matches!(task_type.as_str(), "music" | "stem" | "svc") => {
                filtered_out_count += 1;
                continue;
            }
            Some(t @ ("tts" | "stt" | "music" | "stem" | "svc")) if task_type != t => {
                filtered_out_count += 1;
                continue;
            }
            _ => {}
        }
        let est_ram = estimate_ram_from_metadata(repo_id, &tags, None);
        let (driver, _) = select_driver(repo_id, &[], &tags, &empty_cfg, hw);
        let compat = evaluate_compatibility(
            repo_id,
            &task_type,
            pipeline_tag,
            &tags,
            &driver,
            est_ram,
            hw,
            &[],
            &[],
        );
        if (compatible_only && !compat.compatible) || (smooth_only && !compat.smooth) {
            filtered_out_count += 1;
            continue;
        }
        let rank = match compat.tier.as_str() {
            "optimal" => 0,
            "compatible" => 1,
            "heavy" => 2,
            _ => 3,
        };
        let trimmed_tags: Vec<String> = tags.into_iter().take(8).collect();
        scored.push((
            rank,
            downloads,
            json!({
                "repo_id": repo_id,
                "pipeline_tag": pipeline_tag,
                "task_type": task_type,
                "recommended_driver": driver,
                "estimated_ram_bytes": est_ram,
                "downloads": downloads,
                "likes": likes,
                "tags": trimmed_tags,
                "compatibility": compat,
            }),
        ));
    }

    scored.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
    let items: Vec<Value> = scored.into_iter().take(limit).map(|(_, _, v)| v).collect();
    Ok(json!({ "items": items, "filtered_out_count": filtered_out_count }))
}

/// Return `true` if repo looks like a non-standalone auxiliary component.
#[must_use]
pub fn is_auxiliary_audio_repo(repo_id: &str) -> bool {
    let lowered = repo_id.trim().to_ascii_lowercase();
    if curated_recipe(&lowered).is_some() {
        return false;
    }
    if AUXILIARY_REPO_KEYWORDS.iter().any(|kw| lowered.contains(kw)) {
        return true;
    }
    lowered
        .split(['-', '_', '/'])
        .any(|seg| matches!(seg, "vad" | "mimi" | "snac" | "dac"))
}

/// Check if local `config.json` matches a runnable `transformers` audio architecture.
#[must_use]
pub fn is_supported_transformers_config(task_type: &str, config_data: &Value) -> bool {
    let model_type = config_data
        .get("model_type")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let archs: Vec<&str> = config_data
        .get("architectures")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    match task_type {
        "tts" => {
            SUPPORTED_TRANSFORMERS_TTS_MODEL_TYPES.contains(&model_type.as_str())
                || archs.iter().any(|a| {
                    a.contains("TextToAudio")
                        || a.contains("VitsModel")
                        || a.contains("BarkModel")
                        || a.contains("SpeechT5ForTextToSpeech")
                })
        }
        "stt" => {
            SUPPORTED_TRANSFORMERS_STT_MODEL_TYPES.contains(&model_type.as_str())
                || archs
                    .iter()
                    .any(|a| a.contains("ForCTC") || a.contains("ForSpeechSeq2Seq"))
        }
        "music" => {
            SUPPORTED_TRANSFORMERS_MUSIC_MODEL_TYPES.contains(&model_type.as_str())
                || archs.iter().any(|a| a.contains("Musicgen"))
        }
        _ => false,
    }
}

/// Reject known non-audio LLMs/vision models when scanning local MLX snapshots.
#[must_use]
pub fn is_supported_mlx_audio_config(config_data: &Value) -> bool {
    let model_type = config_data
        .get("model_type")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    model_type.is_empty() || !NON_AUDIO_MODEL_TYPES.contains(&model_type.as_str())
}

#[cfg(test)]
mod tests {
    use super::is_auxiliary_audio_repo;

    #[test]
    fn auxiliary_repo_filter_blocks_companion_codecs_and_keeps_curated_models() {
        for aux in [
            "HeartMuLa/HeartCodec-oss",
            "HeartMuLa/HeartMuLaGen",
            "hubertsiuzdak/snac_24khz",
            "neuphonic/neucodec-onnx-decoder-int8",
            "kyutai/mimi",
            "descript/dac_44khz",
        ] {
            assert!(is_auxiliary_audio_repo(aux), "expected auxiliary repo: {aux}");
        }

        for model in [
            "HeartMuLa/HeartMuLa-oss-3B",
            "canopylabs/orpheus-3b-0.1-ft",
            "nari-labs/Dia-1.6B-0626",
            "nari-labs/Dia2-2B",
            "pnnbao-ump/VieNeu-TTS-v3-Turbo",
        ] {
            assert!(
                !is_auxiliary_audio_repo(model),
                "expected standalone model to remain allowed: {model}"
            );
        }
    }

    #[test]
    fn select_driver_routes_libra_tts_to_dedicated_driver_even_on_apple_silicon() {
        let hw = crate::hardware::HardwareProfile {
            os: "macos".to_string(),
            arch: "arm64".to_string(),
            accelerators: vec!["mps".to_string(), "mlx".to_string(), "cpu".to_string()],
            preferred_device: "mps".to_string(),
            preferred_drivers: vec!["mlx-audio".to_string()],
            total_ram_bytes: 16 * 1024 * 1024 * 1024,
            available_ram_bytes: 10 * 1024 * 1024 * 1024,
            vram_bytes: None,
            cuda_compute_cap: None,
            recommended_slot_mode: "dual".to_string(),
        };
        let files = vec![
            "config.json".to_string(),
            "model.safetensors".to_string(),
            "codec.safetensors".to_string(),
            "onnx/talker.onnx".to_string(),
        ];
        let tags = vec!["mlx".to_string(), "onnx".to_string(), "text-to-speech".to_string()];
        let cfg = serde_json::json!({"model_type": "libra-tts"});
        let (preferred, _) = super::select_driver("Ekam/Libra-TTS", &files, &tags, &cfg, &hw);
        assert_eq!(preferred, "libra-tts");
    }

    #[test]
    fn select_driver_routes_gguf_only_qwen3_to_onnx_gguf_and_preserves_supported_drivers() {
        let hw = crate::hardware::HardwareProfile {
            os: "windows".to_string(),
            arch: "x86_64".to_string(),
            accelerators: vec!["cuda".to_string(), "cpu".to_string()],
            preferred_device: "cuda".to_string(),
            preferred_drivers: vec![],
            total_ram_bytes: 32 * 1024 * 1024 * 1024,
            available_ram_bytes: 24 * 1024 * 1024 * 1024,
            vram_bytes: Some(12 * 1024 * 1024 * 1024),
            cuda_compute_cap: None,
            recommended_slot_mode: "dual".to_string(),
        };

        let gguf_files = vec!["qwen3-tts-12hz-1.7b-voicedesign-q8_0.gguf".to_string()];
        let gguf_tags = vec!["gguf".to_string(), "qwen3-tts".to_string(), "tts".to_string()];
        let empty_cfg = serde_json::json!({});

        let (pref_with_files, _) = super::select_driver(
            "cstr/qwen3-tts-1.7b-voicedesign-GGUF",
            &gguf_files,
            &gguf_tags,
            &empty_cfg,
            &hw,
        );
        assert_eq!(pref_with_files, "onnx-gguf");

        let (pref_search_mode, _) = super::select_driver(
            "cstr/qwen3-tts-1.7b-voicedesign-GGUF",
            &[],
            &gguf_tags,
            &empty_cfg,
            &hw,
        );
        assert_eq!(pref_search_mode, "onnx-gguf");

        let (pref_official, _) = super::select_driver(
            "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
            &["config.json".to_string(), "model.safetensors".to_string()],
            &["safetensors".to_string()],
            &empty_cfg,
            &hw,
        );
        assert_eq!(pref_official, "qwen3-tts");

        let (pref_orpheus, _) = super::select_driver(
            "unsloth/orpheus-3b-0.1-ft-gguf",
            &["orpheus-3b-0.1-ft-Q4_K_M.gguf".to_string()],
            &["gguf".to_string()],
            &empty_cfg,
            &hw,
        );
        assert_eq!(pref_orpheus, "orpheus-tts");
    }

    #[test]
    fn parse_retry_after_secs_clamps_valid_values_and_ignores_invalid() {
        let mut headers = reqwest::header::HeaderMap::new();
        assert_eq!(super::parse_retry_after_secs(&headers), None);

        headers.insert(
            reqwest::header::RETRY_AFTER,
            reqwest::header::HeaderValue::from_static("0"),
        );
        assert_eq!(super::parse_retry_after_secs(&headers), Some(1));

        headers.insert(
            reqwest::header::RETRY_AFTER,
            reqwest::header::HeaderValue::from_static("3"),
        );
        assert_eq!(super::parse_retry_after_secs(&headers), Some(3));

        headers.insert(
            reqwest::header::RETRY_AFTER,
            reqwest::header::HeaderValue::from_static("120"),
        );
        assert_eq!(super::parse_retry_after_secs(&headers), Some(5));

        headers.insert(
            reqwest::header::RETRY_AFTER,
            reqwest::header::HeaderValue::from_static("Wed, 21 Oct 2015 07:28:00 GMT"),
        );
        assert_eq!(super::parse_retry_after_secs(&headers), None);
    }

    #[test]
    fn select_driver_routes_new_tts_families_accurately() {
        let hw = crate::hardware::HardwareProfile {
            os: "windows".to_string(),
            arch: "x86_64".to_string(),
            accelerators: vec!["cpu".to_string()],
            preferred_device: "cpu".to_string(),
            preferred_drivers: vec![],
            total_ram_bytes: 16 * 1024 * 1024 * 1024,
            available_ram_bytes: 12 * 1024 * 1024 * 1024,
            vram_bytes: None,
            cuda_compute_cap: None,
            recommended_slot_mode: "dual".to_string(),
        };
        let empty_cfg = serde_json::json!({});

        let (d_kitten, _) = super::select_driver(
            "KittenML/kitten-tts-nano-0.8-int8",
            &["kitten_tts_nano_v0_8.onnx".to_string(), "voices.npz".to_string()],
            &["onnx".to_string()],
            &empty_cfg,
            &hw,
        );
        assert_eq!(d_kitten, "kokoro");

        let (d_gwen, _) = super::select_driver(
            "g-group-ai-lab/gwen-tts-0.6B",
            &["config.json".to_string(), "model.safetensors".to_string()],
            &["safetensors".to_string()],
            &empty_cfg,
            &hw,
        );
        assert_eq!(d_gwen, "qwen3-tts");

        let (d_omni_vi, _) = super::select_driver(
            "splendor1811/omnivoice-vietnamese",
            &["config.json".to_string(), "model.safetensors".to_string()],
            &["safetensors".to_string()],
            &empty_cfg,
            &hw,
        );
        assert_eq!(d_omni_vi, "omnivoice");

        let (d_pocket, _) = super::select_driver(
            "kyutai/pocket-tts-without-voice-cloning",
            &["languages/english/model.safetensors".to_string()],
            &["safetensors".to_string()],
            &empty_cfg,
            &hw,
        );
        assert_eq!(d_pocket, "pocket-tts");

        let (d_g_omni, _) = super::select_driver(
            "g-group-ai-lab/g-omnivoice",
            &["config.json".to_string(), "model.safetensors".to_string()],
            &["safetensors".to_string()],
            &empty_cfg,
            &hw,
        );
        assert_eq!(d_g_omni, "omnivoice");

        let mac_hw = crate::hardware::HardwareProfile {
            os: "macos".to_string(),
            arch: "arm64".to_string(),
            accelerators: vec!["mps".to_string(), "mlx".to_string(), "cpu".to_string()],
            preferred_device: "mps".to_string(),
            preferred_drivers: vec!["mlx-audio".to_string()],
            total_ram_bytes: 16 * 1024 * 1024 * 1024,
            available_ram_bytes: 12 * 1024 * 1024 * 1024,
            vram_bytes: None,
            cuda_compute_cap: None,
            recommended_slot_mode: "dual".to_string(),
        };
        let (d_pocket_mlx, _) = super::select_driver(
            "mlx-community/pocket-tts",
            &["config.json".to_string(), "model.safetensors".to_string()],
            &["mlx".to_string(), "safetensors".to_string()],
            &empty_cfg,
            &mac_hw,
        );
        assert_eq!(d_pocket_mlx, "mlx-audio");
    }

    #[test]
    fn select_driver_routes_community_vieneu_finetunes_to_vieneu_tts() {
        let hw = crate::hardware::HardwareProfile {
            os: "windows".to_string(),
            arch: "x86_64".to_string(),
            accelerators: vec!["cpu".to_string()],
            preferred_device: "cpu".to_string(),
            preferred_drivers: vec![],
            total_ram_bytes: 16 * 1024 * 1024 * 1024,
            available_ram_bytes: 12 * 1024 * 1024 * 1024,
            vram_bytes: None,
            cuda_compute_cap: None,
            recommended_slot_mode: "dual".to_string(),
        };
        let cfg = serde_json::json!({ "model_type": "qwen2" });
        let (driver, _) = super::select_driver(
            "NCQ30M/ngoc-huyen-vbee",
            &[
                "config.json".to_string(),
                "model.safetensors".to_string(),
                "tokenizer.json".to_string(),
                "voices.json".to_string(),
            ],
            &["safetensors".to_string()],
            &cfg,
            &hw,
        );
        assert_eq!(driver, "vieneu-tts");
    }

    #[test]
    fn normalize_and_route_tinyasr_variant_repo_ids() {
        assert_eq!(
            super::normalize_repo_id("TelegramMessenger/TinyASR#full").unwrap(),
            "TelegramMessenger/TinyASR#full"
        );
        assert_eq!(
            super::upstream_hf_repo_id("TelegramMessenger/TinyASR#full"),
            "TelegramMessenger/TinyASR"
        );
        assert!(super::normalize_repo_id("TelegramMessenger/TinyASR#bad/var").is_err());

        let hw = crate::hardware::HardwareProfile {
            os: "macos".to_string(),
            arch: "aarch64".to_string(),
            accelerators: vec!["mlx".to_string(), "cpu".to_string()],
            preferred_device: "mlx".to_string(),
            preferred_drivers: vec![],
            total_ram_bytes: 16 * 1024 * 1024 * 1024,
            available_ram_bytes: 12 * 1024 * 1024 * 1024,
            vram_bytes: None,
            cuda_compute_cap: None,
            recommended_slot_mode: "dual".to_string(),
        };
        let (driver, _) = super::select_driver(
            "TelegramMessenger/TinyASR#full",
            &["models/vi.tzf.gz".to_string(), "models/silero_vad.onnx.gz".to_string()],
            &[],
            &serde_json::json!({}),
            &hw,
        );
        assert_eq!(driver, "tinyasr");
        assert_eq!(
            super::classify_task("TelegramMessenger/TinyASR#full", None, &[], &serde_json::json!({})),
            "stt"
        );
    }

    #[test]
    fn routes_cohere_transcribe_v2_curated_and_community_repos() {
        let mlx_hw = crate::hardware::HardwareProfile {
            os: "darwin".to_string(),
            arch: "arm64".to_string(),
            accelerators: vec!["mlx".to_string(), "mps".to_string(), "cpu".to_string()],
            preferred_device: "mps".to_string(),
            preferred_drivers: vec![],
            total_ram_bytes: 16 * 1024 * 1024 * 1024,
            available_ram_bytes: 12 * 1024 * 1024 * 1024,
            vram_bytes: None,
            cuda_compute_cap: None,
            recommended_slot_mode: "dual".to_string(),
        };
        let cuda_hw = crate::hardware::HardwareProfile {
            os: "windows".to_string(),
            arch: "x86_64".to_string(),
            accelerators: vec!["cuda".to_string(), "cpu".to_string()],
            preferred_device: "cuda".to_string(),
            preferred_drivers: vec![],
            total_ram_bytes: 32 * 1024 * 1024 * 1024,
            available_ram_bytes: 24 * 1024 * 1024 * 1024,
            vram_bytes: Some(8 * 1024 * 1024 * 1024),
            cuda_compute_cap: Some((8, 6)),
            recommended_slot_mode: "dual".to_string(),
        };
        let cfg = serde_json::json!({ "model_type": "cohere_asr_v2" });
        let files = vec!["config.json".to_string(), "model.safetensors".to_string()];

        for repo in [
            "mlx-community/cohere-transcribe-2.0-nano-8bit",
            "mlx-community/cohere-transcribe-2.0-8bit",
        ] {
            assert_eq!(super::classify_task(repo, None, &[], &cfg), "stt");
            let (driver, _) = super::select_driver(repo, &files, &["mlx".to_string()], &cfg, &mlx_hw);
            assert_eq!(driver, "mlx-audio", "expected mlx-audio for {repo}");
        }

        for repo in [
            "CohereLabs/cohere-transcribe-2.0-nano",
            "CohereLabs/cohere-transcribe-2.0",
        ] {
            assert_eq!(super::classify_task(repo, None, &[], &cfg), "stt");
            let (driver, _) = super::select_driver(repo, &files, &[], &cfg, &cuda_hw);
            assert_eq!(driver, "transformers", "expected transformers for {repo}");
        }

        let (community_mlx, _) = super::select_driver(
            "someone/my-cohere-transcribe-2.0-mlx",
            &files,
            &["mlx".to_string()],
            &cfg,
            &mlx_hw,
        );
        assert_eq!(community_mlx, "mlx-audio");

        let (community_pt, _) = super::select_driver(
            "someone/my-cohere-transcribe-2.0-finetune",
            &files,
            &[],
            &cfg,
            &cuda_hw,
        );
        assert_eq!(community_pt, "transformers");

        assert!(super::SUPPORTED_TRANSFORMERS_STT_MODEL_TYPES.contains(&"cohere_asr_v2"));
        assert!(super::SUPPORTED_TRANSFORMERS_STT_MODEL_TYPES.contains(&"cohere_asr"));
    }
}
