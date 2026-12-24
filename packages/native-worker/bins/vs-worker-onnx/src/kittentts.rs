//! Native Rust KittenTTS v0.8 ONNX inference engine (`KittenML/kitten-tts-nano-0.8-int8`, `mini-0.8`).

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

use native_worker_g2p::{split_text_chunks, text_to_ipa};
use native_worker_rpc::audio::write_wav_mono_pcm16;
use native_worker_rpc::{
    NotificationSender, ProgressNotification, SynthesisRequest, SynthesisResult, VoiceInfo,
    WorkerError,
};
use ort::session::Session;
use ort::value::Tensor;
use serde::Deserialize;
use serde_json::Value;

use crate::npy::{parse_npy_f32_or_f16, read_npz};
use crate::ort_util::{build_session, ensure_ort_env};

const KITTENTTS_SAMPLE_RATE: u32 = 24_000;
const KITTENTTS_STYLE_DIM: usize = 256;
const KITTENTTS_MAX_TOKENS: usize = 510;
const KITTENTTS_CHUNK_MAX_CHARS: usize = 380;
const KITTENTTS_TAIL_TRIM_SAMPLES: usize = 5_000;
const CHUNK_PAUSE_SAMPLES: usize = (KITTENTTS_SAMPLE_RATE as usize * 60) / 1000; // 60ms

// Exact 178-symbol table from upstream KittenML/KittenTTS (`kittenml/kittentts_legacy/onnx_model.py`).
// Preserves duplicate ASCII quote entries (`"` at indices 11/14/15 and `'` around U+0329) so the
// last-write-wins `HashMap` matches Python's `dicts = {symbols[i]: i ...}` byte-for-byte.
const KITTENTTS_PAD: &str = "$";
const KITTENTTS_PUNCTUATION: &str = ";:,.!?¡¿—…\"«»\"\" ";
const KITTENTTS_LETTERS: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
const KITTENTTS_LETTERS_IPA: &str = "ɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘'\u{0329}'ᵻ";

const DEFAULT_VOICE_ALIASES: &[(&str, &str, &str)] = &[
    ("Bella", "expr-voice-2-f", "Warm, expressive US English female voice."),
    ("Jasper", "expr-voice-2-m", "Casual, confident US English male voice."),
    ("Luna", "expr-voice-3-f", "Clear, bright US English female voice."),
    ("Bruno", "expr-voice-3-m", "Deep, steady US English male voice."),
    ("Rosie", "expr-voice-4-f", "Gentle, friendly US English female voice."),
    ("Hugo", "expr-voice-4-m", "Balanced, articulate US English male voice."),
    ("Kiki", "expr-voice-5-f", "Lively, youthful US English female voice."),
    ("Leo", "expr-voice-5-m", "Natural, conversational US English male voice."),
];

#[derive(Debug, Default, Deserialize)]
struct KittenTtsConfigFile {
    #[serde(rename = "type", default)]
    model_type: Option<String>,
    #[serde(default)]
    model_file: Option<String>,
    #[serde(default)]
    voices: Option<String>,
    #[serde(default)]
    voice_aliases: BTreeMap<String, String>,
    #[serde(default)]
    speed_priors: HashMap<String, f32>,
}

/// Build the exact upstream KittenTTS `TextCleaner` character-to-ID map (last occurrence wins).
#[must_use]
pub fn kittentts_symbol_map() -> HashMap<char, i64> {
    let mut map = HashMap::with_capacity(178);
    let mut idx = 0_i64;
    for part in [
        KITTENTTS_PAD,
        KITTENTTS_PUNCTUATION,
        KITTENTTS_LETTERS,
        KITTENTTS_LETTERS_IPA,
    ] {
        for ch in part.chars() {
            map.insert(ch, idx);
            idx += 1;
        }
    }
    map
}

/// Rust equivalent of upstream `re.findall(r"\w+|[^\w\s]", text)` joined by single ASCII spaces.
#[must_use]
pub fn basic_english_tokenize(text: &str) -> String {
    let mut tokens: Vec<String> = Vec::new();
    let mut word_buf = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            word_buf.push(ch);
        } else {
            if !word_buf.is_empty() {
                tokens.push(std::mem::take(&mut word_buf));
            }
            if !ch.is_whitespace() {
                tokens.push(ch.to_string());
            }
        }
    }
    if !word_buf.is_empty() {
        tokens.push(word_buf);
    }
    tokens.join(" ")
}

/// Convert raw eSpeak IPA phonemes into KittenTTS token IDs (`[0, *tokens, 10, 0]`).
#[must_use]
pub fn encode_kittentts_ipa(ipa: &str, sym_map: &HashMap<char, i64>) -> Vec<i64> {
    let spaced = basic_english_tokenize(ipa);
    let mut out = Vec::with_capacity(spaced.len().min(KITTENTTS_MAX_TOKENS) + 3);
    out.push(0_i64);
    for ch in spaced.chars() {
        if out.len() - 1 >= KITTENTTS_MAX_TOKENS {
            break;
        }
        if let Some(&id) = sym_map.get(&ch) {
            out.push(id);
        }
    }
    out.push(10_i64);
    out.push(0_i64);
    out
}

fn has_kittentts_onnx_file(model_dir: &Path) -> bool {
    let Ok(entries) = fs::read_dir(model_dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let p = entry.path();
        if !p.is_file() {
            return false;
        }
        let name = p
            .file_name()
            .and_then(|n| n.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        name.starts_with("kitten_tts") && name.ends_with(".onnx")
    })
}

/// Return `true` when `model_dir` contains a KittenTTS v0.8 ONNX model layout.
#[must_use]
pub fn is_kittentts_model_dir(model_dir: &Path) -> bool {
    if find_kittentts_onnx_file(model_dir, None).is_none() {
        return false;
    }
    if let Ok(raw) = fs::read_to_string(model_dir.join("config.json"))
        && let Ok(cfg) = serde_json::from_str::<KittenTtsConfigFile>(&raw)
    {
        if cfg
            .model_type
            .as_deref()
            .is_some_and(|t| t.eq_ignore_ascii_case("ONNX2"))
        {
            return true;
        }
        if !cfg.voice_aliases.is_empty() {
            return true;
        }
        if cfg
            .model_file
            .as_deref()
            .is_some_and(|f| f.to_ascii_lowercase().starts_with("kitten_tts"))
        {
            return true;
        }
    }
    model_dir.join("voices.npz").is_file() && has_kittentts_onnx_file(model_dir)
}

/// Locate the KittenTTS ONNX graph file inside `model_dir`.
#[must_use]
pub fn find_kittentts_onnx_file(model_dir: &Path, configured: Option<&str>) -> Option<PathBuf> {
    if let Some(name) = configured.map(str::trim).filter(|s| !s.is_empty()) {
        let cand = model_dir.join(name);
        if cand.is_file() {
            return Some(cand);
        }
    }
    for rel in [
        "kitten_tts_nano_v0_8.onnx",
        "kitten_tts_mini_v0_8.onnx",
        "kitten_tts_micro_v0_8.onnx",
        "model.onnx",
    ] {
        let cand = model_dir.join(rel);
        if cand.is_file() {
            return Some(cand);
        }
    }
    let Ok(entries) = fs::read_dir(model_dir) else {
        return None;
    };
    let mut files: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("onnx"))
        })
        .collect();
    files.sort();
    files.into_iter().next()
}

fn build_voice_catalog(
    cfg: &KittenTtsConfigFile,
    loaded_keys: &HashMap<String, (usize, Vec<f32>)>,
) -> (Vec<VoiceInfo>, HashMap<String, String>, String) {
    let mut ordered_aliases: Vec<(String, String, String)> = Vec::new();
    let mut seen_names: HashMap<String, usize> = HashMap::new();
    let mut alias_lookup: HashMap<String, String> = HashMap::new();

    for &(name, internal, desc) in DEFAULT_VOICE_ALIASES {
        let mapped = cfg
            .voice_aliases
            .get(name)
            .map(String::as_str)
            .unwrap_or(internal);
        if loaded_keys.contains_key(mapped) {
            seen_names.insert(name.to_ascii_lowercase(), ordered_aliases.len());
            ordered_aliases.push((name.to_string(), mapped.to_string(), desc.to_string()));
        }
    }
    for (alias, internal) in &cfg.voice_aliases {
        let key_low = alias.to_ascii_lowercase();
        if !seen_names.contains_key(&key_low) && loaded_keys.contains_key(internal) {
            seen_names.insert(key_low, ordered_aliases.len());
            ordered_aliases.push((
                alias.clone(),
                internal.clone(),
                format!("KittenTTS voice ({internal})"),
            ));
        }
    }
    if ordered_aliases.is_empty() {
        let mut keys: Vec<String> = loaded_keys.keys().cloned().collect();
        keys.sort();
        for k in keys {
            ordered_aliases.push((k.clone(), k.clone(), format!("KittenTTS voice ({k})")));
        }
    }

    for (alias, internal, _) in &ordered_aliases {
        alias_lookup.insert(alias.to_ascii_lowercase(), internal.clone());
        alias_lookup.insert(internal.to_ascii_lowercase(), internal.clone());
    }
    for internal in loaded_keys.keys() {
        alias_lookup
            .entry(internal.to_ascii_lowercase())
            .or_insert_with(|| internal.clone());
    }

    let has_bella = ordered_aliases.iter().any(|(a, _, _)| a == "Bella");
    let mut infos = Vec::with_capacity(ordered_aliases.len());
    let mut default_voice_id = ordered_aliases
        .first()
        .map(|(_, internal, _)| internal.clone())
        .unwrap_or_default();

    for (idx, (alias, internal, desc)) in ordered_aliases.into_iter().enumerate() {
        let is_default = if has_bella {
            alias == "Bella"
        } else {
            idx == 0
        };
        if is_default {
            default_voice_id = internal;
        }
        infos.push(VoiceInfo {
            id: alias,
            name: String::new(),
            description: desc,
            language: "en".to_string(),
            is_default,
        });
    }
    for info in &mut infos {
        info.name = info.id.clone();
    }

    (infos, alias_lookup, default_voice_id)
}

fn load_voices_npz(path: &Path) -> Result<HashMap<String, (usize, Vec<f32>)>, WorkerError> {
    let entries = read_npz(path)?;
    let mut out = HashMap::with_capacity(entries.len());
    for (entry_name, bytes) in entries {
        let key = entry_name
            .strip_suffix(".npy")
            .unwrap_or(&entry_name)
            .to_string();
        let (shape, data) = parse_npy_f32_or_f16(&bytes, Path::new(&entry_name))?;
        let (rows, dim) = match shape.as_slice() {
            [d] => (1usize, *d),
            [r, d] => (*r, *d),
            other => {
                return Err(WorkerError::Runtime(format!(
                    "unexpected KittenTTS voice shape {other:?} for '{key}'"
                )));
            }
        };
        if dim != KITTENTTS_STYLE_DIM || rows == 0 {
            return Err(WorkerError::Runtime(format!(
                "invalid KittenTTS voice embedding shape [{rows}, {dim}] for '{key}'"
            )));
        }
        out.insert(key, (rows, data));
    }
    if out.is_empty() {
        return Err(WorkerError::Runtime(format!(
            "no voice embeddings found in {}",
            path.display()
        )));
    }
    Ok(out)
}

/// Owned state for a loaded KittenTTS v0.8 ONNX model.
pub struct KittenTtsEngine {
    session: Session,
    sym_map: HashMap<char, i64>,
    voices: Vec<VoiceInfo>,
    voice_embeddings: HashMap<String, (usize, Vec<f32>)>,
    alias_lookup: HashMap<String, String>,
    speed_priors: HashMap<String, f32>,
    default_voice_key: String,
}

impl KittenTtsEngine {
    /// Load KittenTTS v0.8 ONNX graph, `config.json`, and `voices.npz` from `model_dir`.
    pub fn load(model_dir: &Path) -> Result<Self, WorkerError> {
        let env = ensure_ort_env()?;
        let cfg = fs::read_to_string(model_dir.join("config.json"))
            .ok()
            .and_then(|raw| serde_json::from_str::<KittenTtsConfigFile>(&raw).ok())
            .unwrap_or_default();

        let onnx_path = find_kittentts_onnx_file(model_dir, cfg.model_file.as_deref())
            .ok_or_else(|| {
                WorkerError::Runtime(format!(
                    "no KittenTTS ONNX model file found in {}",
                    model_dir.display()
                ))
            })?;
        let voices_rel = cfg
            .voices
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("voices.npz");
        let voices_path = model_dir.join(voices_rel);
        let voice_embeddings = load_voices_npz(&voices_path)?;
        let (voices, alias_lookup, default_voice_key) =
            build_voice_catalog(&cfg, &voice_embeddings);

        let intra_threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 4))
            .unwrap_or(2);
        let session = build_session(env, &onnx_path, intra_threads)?;

        Ok(Self {
            session,
            sym_map: kittentts_symbol_map(),
            voices,
            voice_embeddings,
            alias_lookup,
            speed_priors: cfg.speed_priors,
            default_voice_key,
        })
    }

    /// List discovered built-in KittenTTS voices.
    pub fn list_voices(&self) -> Vec<VoiceInfo> {
        self.voices.clone()
    }

    fn resolve_voice_key(&self, requested: Option<&str>) -> Result<String, WorkerError> {
        let Some(raw) = requested.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(self.default_voice_key.clone());
        };
        if let Some(key) = self.alias_lookup.get(&raw.to_ascii_lowercase()) {
            return Ok(key.clone());
        }
        Err(WorkerError::InvalidParams(format!(
            "unknown KittenTTS voice '{raw}'"
        )))
    }

    fn resolve_speed(&self, voice_key: &str, requested_speed: f32) -> f32 {
        let base = requested_speed.clamp(0.5, 2.0);
        let prior = self.speed_priors.get(voice_key).copied().unwrap_or(1.0);
        (base * prior).clamp(0.25, 3.0)
    }

    /// Synthesize speech audio to `req.output_path` at 24 kHz mono PCM16.
    pub fn synthesize(
        &mut self,
        req: &SynthesisRequest,
        notifier: &mut NotificationSender<'_>,
    ) -> Result<SynthesisResult, WorkerError> {
        let requested_voice = req
            .extra_params
            .get("preset_voice_id")
            .or_else(|| req.extra_params.get("kittentts_voice"))
            .and_then(Value::as_str);
        let voice_key = self.resolve_voice_key(requested_voice)?;
        let (rows, emb_data) = self
            .voice_embeddings
            .get(&voice_key)
            .ok_or_else(|| WorkerError::Runtime(format!("missing voice embedding '{voice_key}'")))?;
        let effective_speed = self.resolve_speed(&voice_key, req.speed);

        let chunks = split_text_chunks(&req.text, KITTENTTS_CHUNK_MAX_CHARS);
        if chunks.is_empty() {
            return Err(WorkerError::InvalidParams("input text is empty".into()));
        }

        let mut merged_audio: Vec<f32> = Vec::new();
        let total = chunks.len();
        for (idx, chunk) in chunks.iter().enumerate() {
            let raw_ipa = text_to_ipa(chunk, "en-us")
                .map_err(|e| WorkerError::Runtime(format!("G2P failed for KittenTTS: {e}")))?;
            let input_ids = encode_kittentts_ipa(&raw_ipa, &self.sym_map);
            if input_ids.len() <= 3 {
                continue;
            }

            let ref_id = chunk.chars().count().min(rows.saturating_sub(1));
            let offset = ref_id * KITTENTTS_STYLE_DIM;
            let style = emb_data[offset..offset + KITTENTTS_STYLE_DIM].to_vec();

            let token_tensor = Tensor::from_array(([1usize, input_ids.len()], input_ids))
                .map_err(|e| WorkerError::Runtime(format!("KittenTTS input_ids tensor error: {e}")))?;
            let style_tensor = Tensor::from_array(([1usize, KITTENTTS_STYLE_DIM], style))
                .map_err(|e| WorkerError::Runtime(format!("KittenTTS style tensor error: {e}")))?;
            let speed_tensor = Tensor::from_array(([1usize], vec![effective_speed]))
                .map_err(|e| WorkerError::Runtime(format!("KittenTTS speed tensor error: {e}")))?;

            let outputs = self
                .session
                .run(ort::inputs![
                    "input_ids" => token_tensor,
                    "style" => style_tensor,
                    "speed" => speed_tensor,
                ])
                .map_err(|e| WorkerError::Runtime(format!("KittenTTS ONNX inference failed: {e}")))?;

            let (_, audio_slice) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| WorkerError::Runtime(format!("KittenTTS extract audio failed: {e}")))?;

            let trimmed = if audio_slice.len() > KITTENTTS_TAIL_TRIM_SAMPLES {
                &audio_slice[..audio_slice.len() - KITTENTTS_TAIL_TRIM_SAMPLES]
            } else {
                audio_slice
            };

            if !merged_audio.is_empty() {
                merged_audio.resize(merged_audio.len() + CHUNK_PAUSE_SAMPLES, 0.0);
            }
            merged_audio.extend_from_slice(trimmed);

            let progress = ((idx + 1) as f32 / total as f32).clamp(0.1, 0.95);
            let _ = notifier.progress(&ProgressNotification {
                job_id: None,
                stage: "generating".into(),
                progress,
                message: Some(format!("chunk {}/{}", idx + 1, total)),
            });
        }

        if merged_audio.is_empty() {
            return Err(WorkerError::Runtime("KittenTTS generated empty audio".into()));
        }

        let duration_sec =
            write_wav_mono_pcm16(Path::new(&req.output_path), &merged_audio, KITTENTTS_SAMPLE_RATE)?;
        Ok(SynthesisResult {
            audio_path: req.output_path.clone(),
            sample_rate: KITTENTTS_SAMPLE_RATE,
            duration_sec,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("vs_kittentts_{label}_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn symbol_map_and_tokenizer_match_upstream_178_table() {
        let map = kittentts_symbol_map();
        let total_chars: usize = [
            KITTENTTS_PAD,
            KITTENTTS_PUNCTUATION,
            KITTENTTS_LETTERS,
            KITTENTTS_LETTERS_IPA,
        ]
        .iter()
        .map(|s| s.chars().count())
        .sum();
        assert_eq!(total_chars, 178);
        assert_eq!(map.get(&'$'), Some(&0));
        assert_eq!(map.get(&'"'), Some(&15)); // last duplicate '"' wins
        assert_eq!(map.get(&'\''), Some(&176)); // last duplicate '\'' wins
        assert_eq!(map.get(&'ᵻ'), Some(&177));

        assert_eq!(basic_english_tokenize("həˈloʊ, wɜːld!"), "həˈloʊ , wɜːld !");
        let ids = encode_kittentts_ipa("hə", &map);
        assert_eq!(ids.first(), Some(&0));
        assert_eq!(ids[ids.len() - 2..], [10, 0]);
    }

    #[test]
    fn detects_kittentts_model_dir_by_config_and_filename() {
        let dir = make_temp_dir("detect");
        fs::write(dir.join("kitten_tts_nano_v0_8.onnx"), b"onnx").unwrap();
        fs::write(dir.join("voices.npz"), b"npz").unwrap();
        assert!(is_kittentts_model_dir(&dir));

        fs::write(
            dir.join("config.json"),
            r#"{"type":"ONNX2","model_file":"kitten_tts_nano_v0_8.onnx","voice_aliases":{"Bella":"expr-voice-2-f"}}"#,
        )
        .unwrap();
        assert!(is_kittentts_model_dir(&dir));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn builds_voice_catalog_and_resolves_aliases_case_insensitively() {
        let cfg: KittenTtsConfigFile = serde_json::from_str(
            r#"{
                "type": "ONNX2",
                "voice_aliases": {"Bella": "expr-voice-2-f", "Jasper": "expr-voice-2-m"},
                "speed_priors": {"expr-voice-2-f": 0.9}
            }"#,
        )
        .unwrap();
        let mut embs = HashMap::new();
        embs.insert("expr-voice-2-f".to_string(), (1, vec![0.0; KITTENTTS_STYLE_DIM]));
        embs.insert("expr-voice-2-m".to_string(), (1, vec![0.0; KITTENTTS_STYLE_DIM]));

        let (infos, lookup, default_key) = build_voice_catalog(&cfg, &embs);
        assert_eq!(infos.len(), 2);
        assert_eq!(infos[0].id, "Bella");
        assert!(infos[0].is_default);
        assert_eq!(default_key, "expr-voice-2-f");
        assert_eq!(lookup.get("jasper").map(String::as_str), Some("expr-voice-2-m"));
        assert_eq!(lookup.get("expr-voice-2-f").map(String::as_str), Some("expr-voice-2-f"));
    }
}
