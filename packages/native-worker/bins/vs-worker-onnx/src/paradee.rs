//! Native Rust Paradee-8M ONNX inference engine (`sahilmahendrakar/Paradee-8M-v1.3`).

use std::collections::HashMap;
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

use crate::kokoro::voice_metadata_for_id;
use crate::ort_util::{build_session, ensure_ort_env};

const PARADEE_DEFAULT_SAMPLE_RATE: u32 = 24_000;
const PARADEE_MAX_TOKENS: usize = 510;
const PARADEE_CHUNK_MAX_CHARS: usize = 380;
const CHUNK_PAUSE_MS: usize = 60;

#[derive(Debug, Default, Deserialize)]
struct ParadeeConfigFile {
    #[serde(default)]
    model_type: Option<String>,
    #[serde(default)]
    sample_rate: Option<u32>,
    #[serde(default)]
    voices: Vec<String>,
    #[serde(default)]
    languages: HashMap<String, String>,
    #[serde(default)]
    vocab: Option<HashMap<String, i64>>,
}

/// Return `true` when `model_dir` appears to contain a Paradee ONNX model.
#[must_use]
pub fn is_paradee_model_dir(model_dir: &Path) -> bool {
    if find_paradee_onnx_file(model_dir).is_none() {
        return false;
    }
    let config_path = model_dir.join("config.json");
    let Ok(raw) = fs::read_to_string(config_path) else {
        return false;
    };
    let Ok(parsed) = serde_json::from_str::<ParadeeConfigFile>(&raw) else {
        return false;
    };
    parsed
        .model_type
        .as_deref()
        .is_some_and(|t| t.eq_ignore_ascii_case("paradee"))
}

/// Locate the preferred Paradee ONNX graph file inside `model_dir` (INT8 preferred over FP32).
#[must_use]
pub fn find_paradee_onnx_file(model_dir: &Path) -> Option<PathBuf> {
    let preferred = [
        "onnx/paradee_int8.onnx",
        "paradee_int8.onnx",
        "onnx/paradee.onnx",
        "paradee.onnx",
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

fn build_voice_catalog(
    cfg: &ParadeeConfigFile,
) -> (Vec<VoiceInfo>, HashMap<String, i64>, HashMap<String, String>, String) {
    let raw_voices: Vec<String> = if cfg.voices.is_empty() {
        vec!["af_heart".to_string()]
    } else {
        cfg.voices.clone()
    };

    let has_heart = raw_voices.iter().any(|v| v == "af_heart");
    let mut infos = Vec::with_capacity(raw_voices.len());
    let mut indices = HashMap::with_capacity(raw_voices.len());
    let mut espeak_langs = HashMap::with_capacity(raw_voices.len());
    let mut default_voice_id = raw_voices[0].clone();

    for (idx, id) in raw_voices.into_iter().enumerate() {
        let (lang, fallback_espeak, display_name) = voice_metadata_for_id(&id);
        let espeak_voice = cfg
            .languages
            .get(&id)
            .map(String::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(fallback_espeak)
            .to_string();
        let is_default = if has_heart {
            id == "af_heart"
        } else {
            idx == 0
        };
        if is_default {
            default_voice_id = id.clone();
        }

        infos.push(VoiceInfo {
            id: id.clone(),
            name: display_name,
            description: format!("Paradee-8M ONNX ({espeak_voice})"),
            language: lang.to_string(),
            is_default,
        });
        indices.insert(id.clone(), idx as i64);
        espeak_langs.insert(id, espeak_voice);
    }

    (infos, indices, espeak_langs, default_voice_id)
}

/// Owned state for a loaded Paradee-8M ONNX model.
pub struct ParadeeEngine {
    session: Session,
    sample_rate: u32,
    vocab: HashMap<String, i64>,
    voices: Vec<VoiceInfo>,
    voice_indices: HashMap<String, i64>,
    voice_espeak_langs: HashMap<String, String>,
    default_voice_id: String,
    has_voice_input: bool,
}

impl ParadeeEngine {
    /// Load Paradee-8M ONNX graph, IPA vocab, and voice index table from `model_dir`.
    pub fn load(model_dir: &Path) -> Result<Self, WorkerError> {
        let env = ensure_ort_env()?;
        let onnx_path = find_paradee_onnx_file(model_dir).ok_or_else(|| {
            WorkerError::Runtime(format!(
                "no Paradee ONNX model file found in {}",
                model_dir.display()
            ))
        })?;

        let cfg = fs::read_to_string(model_dir.join("config.json"))
            .ok()
            .and_then(|raw| serde_json::from_str::<ParadeeConfigFile>(&raw).ok())
            .unwrap_or_default();

        let sample_rate = cfg
            .sample_rate
            .filter(|&sr| sr > 0)
            .unwrap_or(PARADEE_DEFAULT_SAMPLE_RATE);
        let vocab = cfg
            .vocab
            .clone()
            .filter(|v| !v.is_empty())
            .unwrap_or_else(kokoro_default_vocab);

        let (voices, voice_indices, voice_espeak_langs, default_voice_id) =
            build_voice_catalog(&cfg);

        let intra_threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 4))
            .unwrap_or(2);
        let session = build_session(env, &onnx_path, intra_threads)?;
        let has_voice_input = session.inputs().iter().any(|inp| inp.name() == "voice");

        Ok(Self {
            session,
            sample_rate,
            vocab,
            voices,
            voice_indices,
            voice_espeak_langs,
            default_voice_id,
            has_voice_input,
        })
    }

    /// List discovered built-in Paradee voices.
    pub fn list_voices(&self) -> Vec<VoiceInfo> {
        self.voices.clone()
    }

    fn resolve_voice(&self, requested: Option<&str>) -> Result<(String, i64, String), WorkerError> {
        let selected = requested
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.default_voice_id);

        let &voice_idx = self.voice_indices.get(selected).ok_or_else(|| {
            WorkerError::InvalidParams(format!("unknown Paradee voice '{selected}'"))
        })?;
        let espeak_voice = self
            .voice_espeak_langs
            .get(selected)
            .cloned()
            .unwrap_or_else(|| voice_metadata_for_id(selected).1.to_string());
        Ok((selected.to_string(), voice_idx, espeak_voice))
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
            .or_else(|| req.extra_params.get("paradee_voice"))
            .and_then(Value::as_str);
        let (_voice_id, voice_idx, espeak_voice) = self.resolve_voice(requested_voice)?;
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
            split_text_chunks(&req.text, PARADEE_CHUNK_MAX_CHARS)
        };

        if chunks.is_empty() {
            return Err(WorkerError::InvalidParams("input text is empty".into()));
        }

        let chunk_pause_samples = (self.sample_rate as usize * CHUNK_PAUSE_MS) / 1000;
        let mut merged_audio: Vec<f32> = Vec::new();
        let total = chunks.len();

        for (idx, chunk) in chunks.iter().enumerate() {
            let ipa = if pre_phonemized.is_some() {
                chunk.clone()
            } else {
                let raw_ipa = text_to_ipa(chunk, &espeak_voice)
                    .map_err(|e| WorkerError::Runtime(format!("G2P failed for Paradee: {e}")))?;
                espeak_ipa_to_kokoro(&raw_ipa, &espeak_voice)
            };

            let ids = ipa_to_kokoro_ids(&ipa, &self.vocab, PARADEE_MAX_TOKENS);
            if ids.is_empty() {
                continue;
            }

            let mut padded = Vec::with_capacity(ids.len() + 2);
            padded.push(0_i64);
            padded.extend_from_slice(&ids);
            padded.push(0_i64);

            let token_tensor = Tensor::from_array(([1usize, padded.len()], padded))
                .map_err(|e| WorkerError::Runtime(format!("Paradee input_ids tensor error: {e}")))?;
            let speed_tensor = Tensor::from_array(([1usize], vec![speed]))
                .map_err(|e| WorkerError::Runtime(format!("Paradee speed tensor error: {e}")))?;

            let outputs = if self.has_voice_input {
                let voice_tensor = Tensor::from_array(([1usize], vec![voice_idx])).map_err(|e| {
                    WorkerError::Runtime(format!("Paradee voice tensor error: {e}"))
                })?;
                self.session.run(ort::inputs![
                    "input_ids" => token_tensor,
                    "speed" => speed_tensor,
                    "voice" => voice_tensor,
                ])
            } else {
                self.session.run(ort::inputs![
                    "input_ids" => token_tensor,
                    "speed" => speed_tensor,
                ])
            }
            .map_err(|e| WorkerError::Runtime(format!("Paradee ONNX inference failed: {e}")))?;

            let (_, audio_slice) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| WorkerError::Runtime(format!("Paradee extract audio failed: {e}")))?;

            if !merged_audio.is_empty() {
                merged_audio.resize(merged_audio.len() + chunk_pause_samples, 0.0);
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
            return Err(WorkerError::Runtime("Paradee generated empty audio".into()));
        }

        let duration_sec =
            write_wav_mono_pcm16(Path::new(&req.output_path), &merged_audio, self.sample_rate)?;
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
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("vs_paradee_{label}_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn detects_paradee_layout_and_prefers_int8_onnx() {
        let dir = make_temp_dir("detect");
        fs::create_dir_all(dir.join("onnx")).unwrap();
        fs::write(dir.join("onnx/paradee.onnx"), b"fp32").unwrap();
        fs::write(dir.join("onnx/paradee_int8.onnx"), b"int8").unwrap();
        assert!(!is_paradee_model_dir(&dir));

        fs::write(
            dir.join("config.json"),
            r#"{"model_type":"paradee","voices":["af_heart","hf_alpha"]}"#,
        )
        .unwrap();
        assert!(is_paradee_model_dir(&dir));
        assert_eq!(
            find_paradee_onnx_file(&dir).unwrap(),
            dir.join("onnx/paradee_int8.onnx")
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn builds_voice_catalog_preserving_model_index_order_and_languages() {
        let cfg: ParadeeConfigFile = serde_json::from_str(
            r#"{
                "model_type": "paradee",
                "sample_rate": 24000,
                "voices": ["af_heart", "bf_isabella", "am_puck", "bm_fable", "hf_alpha", "hm_omega", "ff_siwis", "em_alex"],
                "languages": {
                    "af_heart": "en-us",
                    "bf_isabella": "en-gb",
                    "am_puck": "en-us",
                    "bm_fable": "en-gb",
                    "hf_alpha": "hi",
                    "hm_omega": "hi",
                    "ff_siwis": "fr-fr",
                    "em_alex": "es"
                }
            }"#,
        )
        .unwrap();

        let (infos, indices, espeak_langs, default_id) = build_voice_catalog(&cfg);
        assert_eq!(infos.len(), 8);
        assert_eq!(default_id, "af_heart");
        assert!(infos[0].is_default);
        assert_eq!(indices.get("hf_alpha"), Some(&4));
        assert_eq!(indices.get("em_alex"), Some(&7));
        assert_eq!(espeak_langs.get("ff_siwis").map(String::as_str), Some("fr-fr"));
        assert_eq!(espeak_langs.get("hm_omega").map(String::as_str), Some("hi"));
        assert_eq!(infos[4].language, "hi");
        assert_eq!(infos[6].language, "fr");
        assert_eq!(infos[7].language, "es");
    }
}
