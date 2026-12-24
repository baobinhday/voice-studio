//! Native Rust Kokoro-82M ONNX inference engine (`onnx-community/Kokoro-82M-v1.0-ONNX`).

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

use native_worker_g2p::{
    espeak_ipa_to_kokoro, ipa_to_kokoro_ids, kokoro_default_vocab, split_text_chunks, text_to_ipa,
};
use native_worker_rpc::audio::write_wav_mono_pcm16;
use native_worker_rpc::{
    NotificationSender, ProgressNotification, SynthesisRequest, SynthesisResult, VoiceInfo,
    WorkerError,
};
use ort::session::Session;
use ort::value::Tensor;
use serde::Deserialize;
use serde_json::Value;

use crate::ort_util::{build_session, ensure_ort_env};

const KOKORO_SAMPLE_RATE: u32 = 24_000;
const KOKORO_STYLE_DIM: usize = 256;
const KOKORO_MAX_TOKENS: usize = 510;
const KOKORO_CHUNK_MAX_CHARS: usize = 380;
const CHUNK_PAUSE_SAMPLES: usize = (KOKORO_SAMPLE_RATE as usize * 60) / 1000; // 60ms

#[derive(Debug, Deserialize)]
struct KokoroConfigFile {
    #[serde(default)]
    model_type: Option<String>,
    #[serde(default)]
    vocab: Option<HashMap<String, i64>>,
    #[serde(default)]
    istftnet: Option<Value>,
}

/// Return `true` when `model_dir` appears to contain a Kokoro ONNX model (and not ZeroTTS, KittenTTS, or Paradee).
#[must_use]
pub fn is_kokoro_model_dir(model_dir: &Path) -> bool {
    if model_dir.join("onnx").join("text_encoder.onnx").is_file() {
        return false;
    }
    if crate::kittentts::is_kittentts_model_dir(model_dir) {
        return false;
    }
    if find_kokoro_onnx_file(model_dir).is_none() {
        return false;
    }
    let config_path = model_dir.join("config.json");
    let parsed_cfg = fs::read_to_string(config_path)
        .ok()
        .and_then(|raw| serde_json::from_str::<KokoroConfigFile>(&raw).ok());
    if parsed_cfg
        .as_ref()
        .and_then(|cfg| cfg.model_type.as_deref())
        .is_some_and(|t| t.eq_ignore_ascii_case("paradee"))
    {
        return false;
    }
    if model_dir.join("voices").is_dir() {
        return true;
    }
    parsed_cfg.is_some_and(|parsed| parsed.vocab.is_some() || parsed.istftnet.is_some())
}

/// Locate the preferred Kokoro ONNX graph file inside `model_dir`.
#[must_use]
pub fn find_kokoro_onnx_file(model_dir: &Path) -> Option<PathBuf> {
    let preferred = [
        "onnx/model_quantized.onnx",
        "onnx/model_q8f16.onnx",
        "onnx/model_fp16.onnx",
        "onnx/model.onnx",
        "kokoro-v1.0.onnx",
        "model_quantized.onnx",
        "model.onnx",
    ];
    for rel in preferred {
        let candidate = model_dir.join(rel);
        if candidate.is_file() {
            return Some(candidate);
        }
    }

    for dir in [model_dir.join("onnx"), model_dir.to_path_buf()] {
        let Ok(entries) = fs::read_dir(dir) else {
            continue;
        };
        let mut onnx_files: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|ext| ext.to_str())
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("onnx"))
            })
            .collect();
        onnx_files.sort();
        if let Some(first) = onnx_files.into_iter().next() {
            return Some(first);
        }
    }
    None
}

/// Load a `[1, 256]` style embedding row from a Kokoro raw little-endian `f32` `.bin` voice pack.
pub fn load_kokoro_voice_style(voice_path: &Path, token_len: usize) -> Result<Vec<f32>, WorkerError> {
    let bytes = fs::read(voice_path).map_err(|e| {
        WorkerError::Runtime(format!(
            "failed to read Kokoro voice {}: {e}",
            voice_path.display()
        ))
    })?;
    let row_bytes = KOKORO_STYLE_DIM * 4;
    if bytes.len() < row_bytes || !bytes.len().is_multiple_of(row_bytes) {
        return Err(WorkerError::Runtime(format!(
            "invalid Kokoro voice pack byte length {} in {}",
            bytes.len(),
            voice_path.display()
        )));
    }
    let num_rows = bytes.len() / row_bytes;
    let row_idx = token_len.min(num_rows - 1);
    let offset = row_idx * row_bytes;
    let slice = &bytes[offset..offset + row_bytes];

    let mut style = Vec::with_capacity(KOKORO_STYLE_DIM);
    for chunk in slice.chunks_exact(4) {
        style.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(style)
}

/// Map a Kokoro speaker ID prefix (e.g. `af_heart`, `bf_emma`, `jf_alpha`) to `(language, espeak_voice, label)`.
#[must_use]
pub fn voice_metadata_for_id(voice_id: &str) -> (&'static str, &'static str, String) {
    let lowered = voice_id.to_ascii_lowercase();
    let (lang, espeak_voice, region) = if lowered.starts_with("af_") {
        ("en", "en-us", "Female US")
    } else if lowered.starts_with("am_") {
        ("en", "en-us", "Male US")
    } else if lowered.starts_with("bf_") {
        ("en", "en-gb", "Female UK")
    } else if lowered.starts_with("bm_") {
        ("en", "en-gb", "Male UK")
    } else if lowered.starts_with("jf_") || lowered.starts_with("jm_") {
        ("ja", "ja", "Japanese")
    } else if lowered.starts_with("zf_") || lowered.starts_with("zm_") {
        ("zh", "cmn", "Mandarin")
    } else if lowered.starts_with("ef_") || lowered.starts_with("em_") {
        ("es", "es", "Spanish")
    } else if lowered.starts_with("ff_") || lowered.starts_with("fm_") {
        ("fr", "fr-fr", "French")
    } else if lowered.starts_with("hf_") || lowered.starts_with("hm_") {
        ("hi", "hi", "Hindi")
    } else if lowered.starts_with("if_") || lowered.starts_with("im_") {
        ("it", "it", "Italian")
    } else if lowered.starts_with("pf_") || lowered.starts_with("pm_") {
        ("pt", "pt-br", "Portuguese")
    } else {
        ("en", "en-us", "Multilingual")
    };

    let raw_name = voice_id
        .split_once('_')
        .map_or(voice_id, |(_, rest)| rest)
        .replace('_', " ");
    let mut chars = raw_name.chars();
    let title = match chars.next() {
        Some(first) => format!("{}{}", first.to_uppercase(), chars.as_str()),
        None => voice_id.to_string(),
    };
    let display_name = format!("{title} ({region})");
    (lang, espeak_voice, display_name)
}

fn discover_kokoro_voices(model_dir: &Path) -> (Vec<VoiceInfo>, HashMap<String, PathBuf>) {
    let voices_dir = model_dir.join("voices");
    let mut entries: BTreeMap<String, PathBuf> = BTreeMap::new();
    if let Ok(read_dir) = fs::read_dir(&voices_dir) {
        for entry in read_dir.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let is_bin = path
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("bin"));
            if !is_bin {
                continue;
            }
            if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                entries.insert(stem.to_string(), path);
            }
        }
    }

    let has_heart = entries.contains_key("af_heart");
    let mut infos = Vec::with_capacity(entries.len());
    let mut lookup = HashMap::with_capacity(entries.len());
    for (idx, (id, path)) in entries.into_iter().enumerate() {
        let (lang, espeak_voice, display_name) = voice_metadata_for_id(&id);
        let is_default = if has_heart { id == "af_heart" } else { idx == 0 };
        infos.push(VoiceInfo {
            id: id.clone(),
            name: display_name,
            description: format!("Kokoro-82M ONNX ({espeak_voice})"),
            language: lang.to_string(),
            is_default,
        });
        lookup.insert(id, path);
    }
    (infos, lookup)
}

fn detect_token_input_name(session: &Session) -> String {
    for input in session.inputs() {
        let name = input.name();
        if name == "tokens" || name == "input_ids" {
            return name.to_string();
        }
    }
    "input_ids".to_string()
}

/// Owned state for a loaded Kokoro-82M ONNX model.
pub struct KokoroEngine {
    session: Session,
    token_input_name: String,
    vocab: HashMap<String, i64>,
    voices: Vec<VoiceInfo>,
    voice_paths: HashMap<String, PathBuf>,
    default_voice_id: Option<String>,
}

impl KokoroEngine {
    /// Load Kokoro-82M ONNX graph, IPA vocab, and speaker voice packs from `model_dir`.
    pub fn load(model_dir: &Path) -> Result<Self, WorkerError> {
        let env = ensure_ort_env()?;
        let onnx_path = find_kokoro_onnx_file(model_dir).ok_or_else(|| {
            WorkerError::Runtime(format!(
                "no Kokoro ONNX model file found in {}",
                model_dir.display()
            ))
        })?;

        let vocab = fs::read_to_string(model_dir.join("config.json"))
            .ok()
            .and_then(|raw| serde_json::from_str::<KokoroConfigFile>(&raw).ok())
            .and_then(|cfg| cfg.vocab)
            .filter(|v| !v.is_empty())
            .unwrap_or_else(kokoro_default_vocab);

        let intra_threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 8))
            .unwrap_or(4);
        let session = build_session(env, &onnx_path, intra_threads)?;
        let token_input_name = detect_token_input_name(&session);
        let (voices, voice_paths) = discover_kokoro_voices(model_dir);
        let default_voice_id = voices
            .iter()
            .find(|v| v.is_default)
            .or_else(|| voices.first())
            .map(|v| v.id.clone());

        Ok(Self {
            session,
            token_input_name,
            vocab,
            voices,
            voice_paths,
            default_voice_id,
        })
    }

    /// List discovered built-in Kokoro voices.
    pub fn list_voices(&self) -> Vec<VoiceInfo> {
        self.voices.clone()
    }

    fn resolve_voice(&self, requested: Option<&str>) -> Result<(String, PathBuf), WorkerError> {
        let selected = requested
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or(self.default_voice_id.as_deref())
            .ok_or_else(|| {
                WorkerError::Runtime("no Kokoro voice packs (.bin) found in model directory".into())
            })?;

        let path = self.voice_paths.get(selected).cloned().ok_or_else(|| {
            WorkerError::InvalidParams(format!("unknown Kokoro voice '{selected}'"))
        })?;
        Ok((selected.to_string(), path))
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
            .or_else(|| req.extra_params.get("kokoro_voice"))
            .and_then(Value::as_str);
        let (voice_id, voice_path) = self.resolve_voice(requested_voice)?;
        let (_, espeak_voice, _) = voice_metadata_for_id(&voice_id);
        let speed = req.speed.clamp(0.5, 2.0);

        let pre_phonemized = req
            .extra_params
            .get("phonemes")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());

        let chunks: Vec<String> = if let Some(ipa) = pre_phonemized {
            vec![ipa.to_string()]
        } else {
            split_text_chunks(&req.text, KOKORO_CHUNK_MAX_CHARS)
        };

        if chunks.is_empty() {
            return Err(WorkerError::InvalidParams("input text is empty".into()));
        }

        let mut merged_audio: Vec<f32> = Vec::new();
        let total = chunks.len();

        for (idx, chunk) in chunks.iter().enumerate() {
            let ipa = if pre_phonemized.is_some() {
                chunk.clone()
            } else {
                let raw_ipa = text_to_ipa(chunk, espeak_voice)
                    .map_err(|e| WorkerError::Runtime(format!("G2P failed for Kokoro: {e}")))?;
                espeak_ipa_to_kokoro(&raw_ipa, espeak_voice)
            };

            let ids = ipa_to_kokoro_ids(&ipa, &self.vocab, KOKORO_MAX_TOKENS);
            if ids.is_empty() {
                continue;
            }

            let style = load_kokoro_voice_style(&voice_path, ids.len())?;
            let mut padded = Vec::with_capacity(ids.len() + 2);
            padded.push(0_i64);
            padded.extend_from_slice(&ids);
            padded.push(0_i64);

            let token_tensor = Tensor::from_array(([1usize, padded.len()], padded))
                .map_err(|e| WorkerError::Runtime(format!("Kokoro tokens tensor error: {e}")))?;
            let style_tensor = Tensor::from_array(([1usize, KOKORO_STYLE_DIM], style))
                .map_err(|e| WorkerError::Runtime(format!("Kokoro style tensor error: {e}")))?;
            let speed_tensor = Tensor::from_array(([1usize], vec![speed]))
                .map_err(|e| WorkerError::Runtime(format!("Kokoro speed tensor error: {e}")))?;

            let outputs = self
                .session
                .run(ort::inputs![
                    self.token_input_name.as_str() => token_tensor,
                    "style" => style_tensor,
                    "speed" => speed_tensor,
                ])
                .map_err(|e| WorkerError::Runtime(format!("Kokoro ONNX inference failed: {e}")))?;

            let (_, audio_slice) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| WorkerError::Runtime(format!("Kokoro extract audio failed: {e}")))?;

            if !merged_audio.is_empty() {
                merged_audio.resize(merged_audio.len() + CHUNK_PAUSE_SAMPLES, 0.0);
            }
            merged_audio.extend_from_slice(audio_slice);

            let progress = ((idx + 1) as f32 / total as f32).clamp(0.1, 0.95);
            let _ = notifier.progress(&ProgressNotification {
                job_id: None,
                stage: "generating".into(),
                progress,
                message: Some(format!("chunk {}/{}", idx + 1, total)),
            });
        }

        if merged_audio.is_empty() {
            return Err(WorkerError::Runtime("Kokoro generated empty audio".into()));
        }

        let duration_sec =
            write_wav_mono_pcm16(Path::new(&req.output_path), &merged_audio, KOKORO_SAMPLE_RATE)?;
        Ok(SynthesisResult {
            audio_path: req.output_path.clone(),
            sample_rate: KOKORO_SAMPLE_RATE,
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
        let dir = std::env::temp_dir().join(format!("vs_kokoro_{label}_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn loads_valid_voice_style_and_clamps_index() {
        let dir = make_temp_dir("style");
        let path = dir.join("af_heart.bin");
        let mut bytes = Vec::with_capacity(KOKORO_STYLE_DIM * 4 * 2);
        for _ in 0..KOKORO_STYLE_DIM {
            bytes.extend_from_slice(&0.25_f32.to_le_bytes());
        }
        for _ in 0..KOKORO_STYLE_DIM {
            bytes.extend_from_slice(&0.75_f32.to_le_bytes());
        }
        fs::write(&path, &bytes).unwrap();

        let row0 = load_kokoro_voice_style(&path, 0).unwrap();
        assert_eq!(row0.len(), KOKORO_STYLE_DIM);
        assert!((row0[0] - 0.25).abs() < f32::EPSILON);

        let clamped = load_kokoro_voice_style(&path, 99).unwrap();
        assert!((clamped[0] - 0.75).abs() < f32::EPSILON);

        let bad_path = dir.join("bad.bin");
        fs::write(&bad_path, b"short").unwrap();
        assert!(load_kokoro_voice_style(&bad_path, 0).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn detects_kokoro_vs_zerotts_layout() {
        let dir = make_temp_dir("detect");
        fs::create_dir_all(dir.join("onnx")).unwrap();
        fs::create_dir_all(dir.join("voices")).unwrap();
        fs::write(dir.join("onnx/model_quantized.onnx"), b"onnx").unwrap();
        assert!(is_kokoro_model_dir(&dir));

        fs::write(dir.join("onnx/text_encoder.onnx"), b"zero").unwrap();
        assert!(!is_kokoro_model_dir(&dir));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn maps_voice_id_to_language_and_espeak_voice() {
        let (lang, espeak, label) = voice_metadata_for_id("af_heart");
        assert_eq!(lang, "en");
        assert_eq!(espeak, "en-us");
        assert_eq!(label, "Heart (Female US)");

        let (lang_uk, espeak_uk, label_uk) = voice_metadata_for_id("bm_george");
        assert_eq!(lang_uk, "en");
        assert_eq!(espeak_uk, "en-gb");
        assert_eq!(label_uk, "George (Male UK)");
    }
}
