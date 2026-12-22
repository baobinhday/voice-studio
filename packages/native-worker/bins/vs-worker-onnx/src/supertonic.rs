//! Native Rust Supertonic 3 ONNX inference engine (`Supertone/supertonic-3`).

use std::collections::{BTreeMap, HashMap};
use std::f32::consts::TAU;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use native_worker_rpc::audio::write_wav_mono_pcm16;
use native_worker_rpc::{
    NotificationSender, ProgressNotification, SynthesisRequest, SynthesisResult, VoiceInfo,
    WorkerError,
};
use ort::session::Session;
use ort::value::Tensor;
use serde::Deserialize;
use serde_json::Value;
use unicode_normalization::UnicodeNormalization;

use crate::ort_util::{build_session, ensure_ort_env};

const DEFAULT_SAMPLE_RATE: u32 = 44_100;
const DEFAULT_BASE_CHUNK_SIZE: usize = 512;
const DEFAULT_CHUNK_COMPRESS_FACTOR: usize = 6;
const DEFAULT_LATENT_DIM: usize = 24;
const DEFAULT_TOTAL_STEPS: usize = 8;
const DEFAULT_SPEED: f32 = 1.05;
const CHUNK_SILENCE_SEC: f32 = 0.25;
const MAX_CHUNK_CHARS_LATIN: usize = 300;
const MAX_CHUNK_CHARS_CJK: usize = 120;

const AVAILABLE_LANGS: &[&str] = &[
    "en", "ko", "ja", "ar", "bg", "cs", "da", "de", "el", "es", "et", "fi", "fr", "hi", "hr",
    "hu", "id", "it", "lt", "lv", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "tr", "uk",
    "vi", "na",
];

#[derive(Debug, Deserialize)]
struct SupertonicAeConfig {
    #[serde(default = "default_sample_rate")]
    sample_rate: u32,
    #[serde(default = "default_base_chunk_size")]
    base_chunk_size: usize,
}

impl Default for SupertonicAeConfig {
    fn default() -> Self {
        Self {
            sample_rate: DEFAULT_SAMPLE_RATE,
            base_chunk_size: DEFAULT_BASE_CHUNK_SIZE,
        }
    }
}

#[derive(Debug, Deserialize)]
struct SupertonicTtlConfig {
    #[serde(default = "default_latent_dim")]
    latent_dim: usize,
    #[serde(default = "default_chunk_compress_factor")]
    chunk_compress_factor: usize,
}

impl Default for SupertonicTtlConfig {
    fn default() -> Self {
        Self {
            latent_dim: DEFAULT_LATENT_DIM,
            chunk_compress_factor: DEFAULT_CHUNK_COMPRESS_FACTOR,
        }
    }
}

#[derive(Debug, Deserialize)]
struct SupertonicConfig {
    #[serde(default)]
    ae: SupertonicAeConfig,
    #[serde(default)]
    ttl: SupertonicTtlConfig,
}

const fn default_sample_rate() -> u32 {
    DEFAULT_SAMPLE_RATE
}

const fn default_base_chunk_size() -> usize {
    DEFAULT_BASE_CHUNK_SIZE
}

const fn default_chunk_compress_factor() -> usize {
    DEFAULT_CHUNK_COMPRESS_FACTOR
}

const fn default_latent_dim() -> usize {
    DEFAULT_LATENT_DIM
}

#[derive(Debug, Clone)]
struct StyleTensor {
    dims: [usize; 3],
    data: Vec<f32>,
}

#[derive(Debug, Clone)]
struct LoadedStyle {
    ttl: StyleTensor,
    dp: StyleTensor,
}

struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    fn new(seed: Option<u64>) -> Self {
        let initial = seed.unwrap_or_else(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0x9E37_79B9_7F4A_7C15)
        });
        Self {
            state: if initial == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                initial
            },
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    fn next_f32_open(&mut self) -> f32 {
        // Uniform draw in (0.0, 1.0) safe for Box-Muller log().
        let top24 = (self.next_u64() >> 40) as u32;
        ((top24 as f32) + 0.5) / ((1u32 << 24) as f32)
    }

    fn next_normal_pair(&mut self) -> (f32, f32) {
        let u1 = self.next_f32_open().max(1e-7);
        let u2 = self.next_f32_open();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = TAU * u2;
        (r * theta.cos(), r * theta.sin())
    }
}

fn find_onnx_dir(model_dir: &Path) -> Option<PathBuf> {
    let required = [
        "duration_predictor.onnx",
        "text_encoder.onnx",
        "vector_estimator.onnx",
        "vocoder.onnx",
    ];
    for cand in [model_dir.join("onnx"), model_dir.to_path_buf()] {
        if required.iter().all(|name| cand.join(name).is_file()) {
            return Some(cand);
        }
    }
    None
}

/// Return `true` when `model_dir` contains the 4 Supertonic ONNX graphs.
#[must_use]
pub fn is_supertonic_model_dir(model_dir: &Path) -> bool {
    find_onnx_dir(model_dir).is_some()
}

fn load_unicode_indexer(onnx_dir: &Path, model_dir: &Path) -> Result<Vec<i64>, WorkerError> {
    let candidates = [
        onnx_dir.join("unicode_indexer.json"),
        model_dir.join("unicode_indexer.json"),
    ];
    let path = candidates
        .iter()
        .find(|p| p.is_file())
        .ok_or_else(|| WorkerError::Runtime("missing Supertonic unicode_indexer.json".into()))?;
    let raw = fs::read_to_string(path)
        .map_err(|e| WorkerError::Runtime(format!("failed to read unicode_indexer.json: {e}")))?;
    let values: Vec<Value> = serde_json::from_str(&raw)
        .map_err(|e| WorkerError::Runtime(format!("invalid unicode_indexer.json: {e}")))?;
    Ok(values
        .into_iter()
        .map(|v| v.as_i64().unwrap_or(-1))
        .collect())
}

fn flatten_f32_array(value: &Value, out: &mut Vec<f32>) -> Result<(), WorkerError> {
    match value {
        Value::Number(n) => {
            let f = n
                .as_f64()
                .ok_or_else(|| WorkerError::Runtime("invalid numeric value in voice style".into()))?;
            out.push(f as f32);
            Ok(())
        }
        Value::Array(items) => {
            for item in items {
                flatten_f32_array(item, out)?;
            }
            Ok(())
        }
        _ => Err(WorkerError::Runtime(
            "unexpected non-numeric entry in Supertonic voice style JSON".into(),
        )),
    }
}

fn parse_style_tensor(section: &Value, name: &str) -> Result<StyleTensor, WorkerError> {
    let dims_val = section
        .get("dims")
        .and_then(Value::as_array)
        .ok_or_else(|| WorkerError::Runtime(format!("Supertonic style '{name}' missing dims")))?;
    if dims_val.len() != 3 {
        return Err(WorkerError::Runtime(format!(
            "Supertonic style '{name}' expected 3D dims, got {}",
            dims_val.len()
        )));
    }
    let d0 = dims_val[0].as_u64().unwrap_or(0) as usize;
    let d1 = dims_val[1].as_u64().unwrap_or(0) as usize;
    let d2 = dims_val[2].as_u64().unwrap_or(0) as usize;
    let expected = d0
        .checked_mul(d1)
        .and_then(|v| v.checked_mul(d2))
        .ok_or_else(|| WorkerError::Runtime(format!("Supertonic style '{name}' dims overflow")))?;
    let data_val = section
        .get("data")
        .ok_or_else(|| WorkerError::Runtime(format!("Supertonic style '{name}' missing data")))?;
    let mut data = Vec::with_capacity(expected);
    flatten_f32_array(data_val, &mut data)?;
    if data.len() != expected {
        return Err(WorkerError::Runtime(format!(
            "Supertonic style '{name}' length mismatch: got {}, expected {expected}",
            data.len()
        )));
    }
    Ok(StyleTensor {
        dims: [d0, d1, d2],
        data,
    })
}

fn load_voice_style_file(path: &Path) -> Result<LoadedStyle, WorkerError> {
    let raw = fs::read_to_string(path).map_err(|e| {
        WorkerError::Runtime(format!(
            "failed to read Supertonic voice style {}: {e}",
            path.display()
        ))
    })?;
    let parsed: Value = serde_json::from_str(&raw).map_err(|e| {
        WorkerError::Runtime(format!(
            "invalid Supertonic voice style JSON {}: {e}",
            path.display()
        ))
    })?;
    let ttl = parse_style_tensor(
        parsed
            .get("style_ttl")
            .ok_or_else(|| WorkerError::Runtime("voice style missing style_ttl".into()))?,
        "style_ttl",
    )?;
    let dp = parse_style_tensor(
        parsed
            .get("style_dp")
            .ok_or_else(|| WorkerError::Runtime("voice style missing style_dp".into()))?,
        "style_dp",
    )?;
    Ok(LoadedStyle { ttl, dp })
}

fn discover_voice_styles(model_dir: &Path) -> (Vec<VoiceInfo>, HashMap<String, PathBuf>) {
    let mut by_id: BTreeMap<String, PathBuf> = BTreeMap::new();
    let style_dir = model_dir.join("voice_styles");
    if let Ok(entries) = fs::read_dir(&style_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            if !path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("json"))
            {
                continue;
            }
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            by_id.insert(stem.to_string(), path);
        }
    }

    let has_f1 = by_id.contains_key("F1");
    let mut voices = Vec::with_capacity(by_id.len());
    let mut paths = HashMap::with_capacity(by_id.len());
    for (idx, (id, path)) in by_id.into_iter().enumerate() {
        let upper = id.to_ascii_uppercase();
        let (gender_label, num) = if let Some(rest) = upper.strip_prefix('F') {
            ("Female", rest)
        } else if let Some(rest) = upper.strip_prefix('M') {
            ("Male", rest)
        } else {
            ("Neutral", "")
        };
        let display_name = if !num.is_empty() && num.chars().all(|c| c.is_ascii_digit()) {
            format!("{id} ({gender_label} {num})")
        } else {
            id.clone()
        };
        voices.push(VoiceInfo {
            id: id.clone(),
            name: display_name,
            language: "multi".into(),
            description: format!("Supertonic 3 preset style ({gender_label}, 31 languages)"),
            is_default: if has_f1 { id == "F1" } else { idx == 0 },
        });
        paths.insert(id, path);
    }
    (voices, paths)
}

fn is_emoji_codepoint(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        0x1F600..=0x1F64F
            | 0x1F300..=0x1F5FF
            | 0x1F680..=0x1F6FF
            | 0x1F700..=0x1F77F
            | 0x1F780..=0x1F7FF
            | 0x1F800..=0x1F8FF
            | 0x1F900..=0x1F9FF
            | 0x1FA00..=0x1FA6F
            | 0x1FA70..=0x1FAFF
            | 0x2600..=0x26FF
            | 0x2700..=0x27BF
            | 0x1F1E6..=0x1F1FF
    )
}

/// Normalize language code into one of Supertonic 3's 31 supported codes or `"na"`.
#[must_use]
pub fn normalize_supertonic_lang(raw: Option<&str>) -> &'static str {
    let Some(lang) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return "na";
    };
    let low = lang.to_ascii_lowercase();
    if low == "auto" {
        return "na";
    }
    let primary = low.split(['-', '_']).next().unwrap_or("na");
    AVAILABLE_LANGS
        .iter()
        .copied()
        .find(|code| *code == primary)
        .unwrap_or("na")
}

/// Normalize and wrap text identically to `supertone-inc/supertonic` `UnicodeProcessor._preprocess_text`.
#[must_use]
pub fn preprocess_supertonic_text(text: &str, lang: &str) -> String {
    let nfkd: String = text.nfkd().collect();
    let mut cleaned = String::with_capacity(nfkd.len() + 16);
    for ch in nfkd.chars() {
        if is_emoji_codepoint(ch) || matches!(ch, '♥' | '☆' | '♡' | '©' | '\\') {
            continue;
        }
        match ch {
            '–' | '‑' | '—' => cleaned.push('-'),
            '_' | '[' | ']' | '|' | '/' | '#' | '→' | '←' => cleaned.push(' '),
            '\u{201c}' | '\u{201d}' => cleaned.push('"'),
            '\u{2018}' | '\u{2019}' | '´' | '`' => cleaned.push('\''),
            '@' => cleaned.push_str(" at "),
            _ => cleaned.push(ch),
        }
    }

    let cleaned = cleaned
        .replace("e.g.,", "for example, ")
        .replace("i.e.,", "that is, ")
        .replace(" ,", ",")
        .replace(" .", ".")
        .replace(" !", "!")
        .replace(" ?", "?")
        .replace(" ;", ";")
        .replace(" :", ":")
        .replace(" '", "'");

    let mut dedup = cleaned;
    while dedup.contains("\"\"") {
        dedup = dedup.replace("\"\"", "\"");
    }
    while dedup.contains("''") {
        dedup = dedup.replace("''", "'");
    }
    while dedup.contains("``") {
        dedup = dedup.replace("``", "`");
    }

    let mut final_text = dedup.split_whitespace().collect::<Vec<_>>().join(" ");
    if final_text.is_empty() {
        return String::new();
    }
    let has_end_punct = final_text.chars().last().is_some_and(|c| {
        matches!(
            c,
            '.' | '!'
                | '?'
                | ';'
                | ':'
                | ','
                | '\''
                | '"'
                | ')'
                | ']'
                | '}'
                | '…'
                | '。'
                | '」'
                | '』'
                | '】'
                | '〉'
                | '》'
                | '›'
                | '»'
                | '>'
        )
    });
    if !has_end_punct {
        final_text.push('.');
    }

    let safe_lang = if AVAILABLE_LANGS.contains(&lang) {
        lang
    } else {
        "na"
    };
    format!("<{safe_lang}>{final_text}</{safe_lang}>")
}

fn encode_text_ids(preprocessed: &str, indexer: &[i64]) -> Vec<i64> {
    let mut ids = Vec::with_capacity(preprocessed.len());
    for ch in preprocessed.chars() {
        let cp = ch as usize;
        if cp < indexer.len() {
            let mapped = indexer[cp];
            if mapped >= 0 {
                ids.push(mapped);
            }
        }
    }
    ids
}

fn split_supertonic_chunks(text: &str, lang: &str) -> Vec<String> {
    let max_len = if matches!(lang, "ko" | "ja") {
        MAX_CHUNK_CHARS_CJK
    } else {
        MAX_CHUNK_CHARS_LATIN
    };
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if trimmed.chars().count() <= max_len {
        return vec![trimmed.to_string()];
    }

    let mut chunks = Vec::new();
    let mut current = String::new();
    for word in trimmed.split_whitespace() {
        let cur_len = current.chars().count();
        let word_len = word.chars().count();
        if !current.is_empty() && cur_len + 1 + word_len > max_len {
            chunks.push(std::mem::take(&mut current));
        }
        if !current.is_empty() {
            current.push(' ');
        }
        current.push_str(word);
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

/// Supertonic 3 native Rust ONNX engine.
pub struct SupertonicEngine {
    dp_session: Session,
    text_enc_session: Session,
    vector_est_session: Session,
    vocoder_session: Session,
    indexer: Vec<i64>,
    sample_rate: u32,
    base_chunk_size: usize,
    chunk_compress_factor: usize,
    latent_dim: usize,
    voices: Vec<VoiceInfo>,
    voice_paths: HashMap<String, PathBuf>,
    style_cache: HashMap<String, LoadedStyle>,
    default_voice_id: Option<String>,
}

impl SupertonicEngine {
    /// Load Supertonic 3 ONNX graphs, config, unicode indexer, and style presets.
    pub fn load(model_dir: &Path) -> Result<Self, WorkerError> {
        let onnx_dir = find_onnx_dir(model_dir).ok_or_else(|| {
            WorkerError::Runtime(format!(
                "missing Supertonic ONNX graphs in {}",
                model_dir.display()
            ))
        })?;
        let cfg_path = [onnx_dir.join("tts.json"), model_dir.join("tts.json")]
            .into_iter()
            .find(|p| p.is_file())
            .ok_or_else(|| WorkerError::Runtime("missing Supertonic tts.json".into()))?;
        let cfg_raw = fs::read_to_string(&cfg_path)
            .map_err(|e| WorkerError::Runtime(format!("failed to read tts.json: {e}")))?;
        let cfg: SupertonicConfig = serde_json::from_str(&cfg_raw)
            .map_err(|e| WorkerError::Runtime(format!("invalid Supertonic tts.json: {e}")))?;
        let indexer = load_unicode_indexer(&onnx_dir, model_dir)?;

        let env = ensure_ort_env()?;
        let threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 6))
            .unwrap_or(4);

        let dp_session = build_session(env, &onnx_dir.join("duration_predictor.onnx"), threads)?;
        let text_enc_session = build_session(env, &onnx_dir.join("text_encoder.onnx"), threads)?;
        let vector_est_session =
            build_session(env, &onnx_dir.join("vector_estimator.onnx"), threads)?;
        let vocoder_session = build_session(env, &onnx_dir.join("vocoder.onnx"), threads)?;

        let (voices, voice_paths) = discover_voice_styles(model_dir);
        let default_voice_id = voices
            .iter()
            .find(|v| v.is_default)
            .or_else(|| voices.first())
            .map(|v| v.id.clone());

        Ok(Self {
            dp_session,
            text_enc_session,
            vector_est_session,
            vocoder_session,
            indexer,
            sample_rate: cfg.ae.sample_rate.max(8_000),
            base_chunk_size: cfg.ae.base_chunk_size.max(1),
            chunk_compress_factor: cfg.ttl.chunk_compress_factor.max(1),
            latent_dim: cfg.ttl.latent_dim.max(1),
            voices,
            voice_paths,
            style_cache: HashMap::new(),
            default_voice_id,
        })
    }

    /// Return discovered Supertonic 3 style preset voices (`F1..F5`, `M1..M5`).
    pub fn list_voices(&self) -> Vec<VoiceInfo> {
        self.voices.clone()
    }

    fn resolve_style(&mut self, requested: Option<&str>) -> Result<LoadedStyle, WorkerError> {
        let req_id = requested
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("default") && *s != "__default__");
        let matched_key = req_id
            .and_then(|rid| {
                self.voice_paths
                    .keys()
                    .find(|k| k.eq_ignore_ascii_case(rid))
                    .cloned()
            })
            .or_else(|| self.default_voice_id.clone())
            .ok_or_else(|| {
                WorkerError::Runtime(
                    "no Supertonic voice_styles/*.json files found in model directory".into(),
                )
            })?;

        if let Some(cached) = self.style_cache.get(&matched_key) {
            return Ok(cached.clone());
        }
        let path = self.voice_paths.get(&matched_key).ok_or_else(|| {
            WorkerError::InvalidParams(format!("unknown Supertonic voice '{matched_key}'"))
        })?;
        let loaded = load_voice_style_file(path)?;
        self.style_cache.insert(matched_key, loaded.clone());
        Ok(loaded)
    }

    fn synthesize_chunk(
        &mut self,
        text: &str,
        lang: &str,
        style: &LoadedStyle,
        total_steps: usize,
        speed: f32,
        rng: &mut XorShift64,
    ) -> Result<Vec<f32>, WorkerError> {
        let processed = preprocess_supertonic_text(text, lang);
        if processed.is_empty() {
            return Ok(Vec::new());
        }
        let text_ids = encode_text_ids(&processed, &self.indexer);
        if text_ids.is_empty() {
            return Ok(Vec::new());
        }
        let seq_len = text_ids.len();
        let text_mask_vec = vec![1.0_f32; seq_len];

        let dp_ids = Tensor::from_array(([1usize, seq_len], text_ids.clone()))
            .map_err(|e| WorkerError::Runtime(format!("Supertonic dp text_ids error: {e}")))?;
        let dp_style = Tensor::from_array((style.dp.dims, style.dp.data.clone()))
            .map_err(|e| WorkerError::Runtime(format!("Supertonic style_dp error: {e}")))?;
        let dp_mask = Tensor::from_array(([1usize, 1usize, seq_len], text_mask_vec.clone()))
            .map_err(|e| WorkerError::Runtime(format!("Supertonic dp text_mask error: {e}")))?;
        let dp_out = self
            .dp_session
            .run(ort::inputs![
                "text_ids" => dp_ids,
                "style_dp" => dp_style,
                "text_mask" => dp_mask,
            ])
            .map_err(|e| {
                WorkerError::Runtime(format!("Supertonic duration_predictor failed: {e}"))
            })?;
        let (_, dur_slice) = dp_out[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| WorkerError::Runtime(format!("Supertonic duration extract failed: {e}")))?;
        let raw_dur = dur_slice.first().copied().unwrap_or(1.0).max(0.1);
        let dur_sec = (raw_dur / speed).max(0.1);
        drop(dp_out);

        let enc_ids = Tensor::from_array(([1usize, seq_len], text_ids))
            .map_err(|e| WorkerError::Runtime(format!("Supertonic enc text_ids error: {e}")))?;
        let enc_style = Tensor::from_array((style.ttl.dims, style.ttl.data.clone()))
            .map_err(|e| WorkerError::Runtime(format!("Supertonic enc style_ttl error: {e}")))?;
        let enc_mask = Tensor::from_array(([1usize, 1usize, seq_len], text_mask_vec.clone()))
            .map_err(|e| WorkerError::Runtime(format!("Supertonic enc text_mask error: {e}")))?;
        let enc_out = self
            .text_enc_session
            .run(ort::inputs![
                "text_ids" => enc_ids,
                "style_ttl" => enc_style,
                "text_mask" => enc_mask,
            ])
            .map_err(|e| WorkerError::Runtime(format!("Supertonic text_encoder failed: {e}")))?;
        let (emb_shape, emb_slice) = enc_out[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| WorkerError::Runtime(format!("Supertonic text_emb extract failed: {e}")))?;
        let emb_dims: Vec<usize> = emb_shape.iter().map(|&d| d.max(0) as usize).collect();
        let text_emb_data = emb_slice.to_vec();
        drop(enc_out);

        let wav_len = (dur_sec * self.sample_rate as f32).round().max(1.0) as usize;
        let chunk_size = self.base_chunk_size * self.chunk_compress_factor;
        let latent_len = wav_len.div_ceil(chunk_size).max(1);
        let full_latent_dim = self.latent_dim * self.chunk_compress_factor;
        let latent_total = full_latent_dim * latent_len;

        let mut xt = vec![0.0_f32; latent_total];
        let mut i = 0;
        while i < latent_total {
            let (z0, z1) = rng.next_normal_pair();
            xt[i] = z0;
            if i + 1 < latent_total {
                xt[i + 1] = z1;
            }
            i += 2;
        }
        let latent_mask_vec = vec![1.0_f32; latent_len];
        let total_step_vec = vec![total_steps as f32];

        for step in 0..total_steps {
            let t_xt = Tensor::from_array(([1usize, full_latent_dim, latent_len], xt))
                .map_err(|e| WorkerError::Runtime(format!("Supertonic noisy_latent error: {e}")))?;
            let t_emb = Tensor::from_array((emb_dims.as_slice(), text_emb_data.clone()))
                .map_err(|e| WorkerError::Runtime(format!("Supertonic text_emb error: {e}")))?;
            let t_style = Tensor::from_array((style.ttl.dims, style.ttl.data.clone()))
                .map_err(|e| WorkerError::Runtime(format!("Supertonic ve style_ttl error: {e}")))?;
            let t_text_mask = Tensor::from_array(([1usize, 1usize, seq_len], text_mask_vec.clone()))
                .map_err(|e| WorkerError::Runtime(format!("Supertonic ve text_mask error: {e}")))?;
            let t_latent_mask =
                Tensor::from_array(([1usize, 1usize, latent_len], latent_mask_vec.clone()))
                    .map_err(|e| WorkerError::Runtime(format!("Supertonic latent_mask error: {e}")))?;
            let t_cur = Tensor::from_array(([1usize], vec![step as f32]))
                .map_err(|e| WorkerError::Runtime(format!("Supertonic current_step error: {e}")))?;
            let t_tot = Tensor::from_array(([1usize], total_step_vec.clone()))
                .map_err(|e| WorkerError::Runtime(format!("Supertonic total_step error: {e}")))?;

            let ve_out = self
                .vector_est_session
                .run(ort::inputs![
                    "noisy_latent" => t_xt,
                    "text_emb" => t_emb,
                    "style_ttl" => t_style,
                    "text_mask" => t_text_mask,
                    "latent_mask" => t_latent_mask,
                    "current_step" => t_cur,
                    "total_step" => t_tot,
                ])
                .map_err(|e| {
                    WorkerError::Runtime(format!("Supertonic vector_estimator failed: {e}"))
                })?;
            let (_, next_slice) = ve_out[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| WorkerError::Runtime(format!("Supertonic latent extract failed: {e}")))?;
            xt = next_slice.to_vec();
        }

        let voc_latent = Tensor::from_array(([1usize, full_latent_dim, latent_len], xt))
            .map_err(|e| WorkerError::Runtime(format!("Supertonic vocoder latent error: {e}")))?;
        let voc_out = self
            .vocoder_session
            .run(ort::inputs!["latent" => voc_latent])
            .map_err(|e| WorkerError::Runtime(format!("Supertonic vocoder failed: {e}")))?;
        let (_, audio_slice) = voc_out[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| WorkerError::Runtime(format!("Supertonic audio extract failed: {e}")))?;
        let keep = wav_len.min(audio_slice.len());
        Ok(audio_slice[..keep].to_vec())
    }

    /// Synthesize speech audio to `req.output_path` at 44.1 kHz mono PCM16.
    pub fn synthesize(
        &mut self,
        req: &SynthesisRequest,
        notifier: &mut NotificationSender<'_>,
    ) -> Result<SynthesisResult, WorkerError> {
        let requested_voice = req
            .extra_params
            .get("preset_voice_id")
            .or_else(|| req.extra_params.get("voice"))
            .and_then(Value::as_str);
        let style = self.resolve_style(requested_voice)?;
        let lang = normalize_supertonic_lang(req.language.as_deref());
        let speed = if req.speed > 0.0 {
            req.speed.clamp(0.5, 2.0)
        } else {
            DEFAULT_SPEED
        };
        let total_steps = req
            .extra_params
            .get("steps")
            .or_else(|| req.extra_params.get("total_step"))
            .and_then(Value::as_u64)
            .map_or(DEFAULT_TOTAL_STEPS, |v| (v as usize).clamp(2, 20));
        let seed = req.extra_params.get("seed").and_then(Value::as_u64);
        let mut rng = XorShift64::new(seed);

        let chunks = split_supertonic_chunks(&req.text, lang);
        if chunks.is_empty() {
            return Err(WorkerError::InvalidParams("input text is empty".into()));
        }

        let silence_samples = (CHUNK_SILENCE_SEC * self.sample_rate as f32).round() as usize;
        let mut merged = Vec::new();
        let total = chunks.len();
        for (idx, chunk) in chunks.iter().enumerate() {
            let audio = self.synthesize_chunk(chunk, lang, &style, total_steps, speed, &mut rng)?;
            if !audio.is_empty() {
                if !merged.is_empty() {
                    merged.resize(merged.len() + silence_samples, 0.0);
                }
                merged.extend_from_slice(&audio);
            }
            let progress = ((idx + 1) as f32 / total as f32).clamp(0.1, 0.95);
            let _ = notifier.progress(&ProgressNotification {
                job_id: None,
                stage: "generating".into(),
                progress,
                message: Some(format!("chunk {}/{}", idx + 1, total)),
            });
        }

        if merged.is_empty() {
            return Err(WorkerError::Runtime(
                "Supertonic generated empty audio".into(),
            ));
        }

        let duration_sec =
            write_wav_mono_pcm16(Path::new(&req.output_path), &merged, self.sample_rate)?;
        Ok(SynthesisResult {
            audio_path: req.output_path.clone(),
            sample_rate: self.sample_rate,
            duration_sec,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_supertonic_model_dir_in_onnx_subdir_or_root() {
        let root = std::env::temp_dir().join(format!(
            "vs_supertonic_detect_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let onnx = root.join("onnx");
        fs::create_dir_all(&onnx).unwrap();
        assert!(!is_supertonic_model_dir(&root));
        for f in [
            "duration_predictor.onnx",
            "text_encoder.onnx",
            "vector_estimator.onnx",
            "vocoder.onnx",
        ] {
            fs::write(onnx.join(f), b"onnx").unwrap();
        }
        assert!(is_supertonic_model_dir(&root));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn preprocess_preserves_vietnamese_and_inline_tags() {
        let out = preprocess_supertonic_text("Xin chào <laugh> thế giới", "vi");
        assert!(out.starts_with("<vi>") && out.ends_with("</vi>"));
        assert!(out.contains("<laugh>"));
        assert!(out.ends_with(".</vi>"));
        assert_eq!(normalize_supertonic_lang(Some("vi-VN")), "vi");
        assert_eq!(normalize_supertonic_lang(Some("auto")), "na");
        assert_eq!(normalize_supertonic_lang(Some("xx")), "na");
    }

    #[test]
    fn parses_voice_style_json_tensor_shapes() {
        let json_val = serde_json::json!({
            "style_ttl": { "dims": [1, 2, 2], "data": [[[1.0, 2.0], [3.0, 4.0]]] },
            "style_dp": { "dims": [1, 1, 2], "data": [[[0.5, -0.5]]] }
        });
        let ttl = parse_style_tensor(&json_val["style_ttl"], "style_ttl").unwrap();
        let dp = parse_style_tensor(&json_val["style_dp"], "style_dp").unwrap();
        assert_eq!(ttl.dims, [1, 2, 2]);
        assert_eq!(ttl.data, vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(dp.dims, [1, 1, 2]);
        assert_eq!(dp.data, vec![0.5, -0.5]);
    }
}
