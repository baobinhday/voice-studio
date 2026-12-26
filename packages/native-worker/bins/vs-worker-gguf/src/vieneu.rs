//! Native Rust VieNeu-TTS GGUF engine (`llama-cpp-2` backbone + dynamic `ort` NeuCodec decoder).

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::Read;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::sampling::LlamaSampler;
use native_worker_g2p::{normalize_vietnamese_text, split_text_chunks, text_to_ipa};
use native_worker_rpc::audio::{time_stretch_wsola, write_wav_mono_pcm16};
use native_worker_rpc::{
    NotificationSender, ProgressNotification, SynthesisRequest, SynthesisResult, VoiceInfo,
    WorkerError,
};
use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::{Outlet, Tensor, TensorElementType, ValueType};
use serde::Deserialize;
use serde_json::Value;
use unicode_normalization::UnicodeNormalization;

const VIENEU_SAMPLE_RATE: u32 = 24_000;
const GGUF_MAGIC: [u8; 4] = *b"GGUF";
const MAX_SCAN_DEPTH: usize = 3;
const DEFAULT_MAX_TOKENS: usize = 2048;
const DEFAULT_N_CTX: u32 = 2048;
const CHUNK_MAX_CHARS: usize = 360;
const CHUNK_PAUSE_SAMPLES: usize = (VIENEU_SAMPLE_RATE as usize * 80) / 1000; // 80ms

static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

fn ensure_ort_env() -> Result<&'static Environment, WorkerError> {
    let result = ORT_ENV.get_or_init(|| {
        if let Ok(explicit) = std::env::var("ORT_DYLIB_PATH") {
            let trimmed = explicit.trim();
            if !trimmed.is_empty() {
                let path = Path::new(trimmed);
                let builder = ort::init_from(path).map_err(|e| {
                    format!("failed to load onnxruntime from {}: {e}", path.display())
                })?;
                return builder
                    .with_name("vs-worker-gguf")
                    .build()
                    .map_err(|e| format!("failed to build ort environment: {e}"));
            }
        }
        ort::init()
            .with_name("vs-worker-gguf")
            .build()
            .map_err(|e| format!("failed to build ort environment: {e}"))
    });
    match result {
        Ok(env) => Ok(env),
        Err(msg) => Err(WorkerError::Runtime(msg.clone())),
    }
}

fn effective_worker_threads(default_threads: usize) -> usize {
    let fallback = default_threads.clamp(1, 32);
    if let Ok(raw) = std::env::var("VOICE_STUDIO_INTRA_THREADS")
        && let Ok(parsed) = raw.trim().parse::<usize>()
        && parsed >= 1
    {
        return parsed.clamp(1, 32);
    }
    fallback
}

fn build_codec_session(
    env: &Environment,
    model_path: &Path,
    intra_threads: usize,
) -> Result<Session, WorkerError> {
    let threads = effective_worker_threads(intra_threads);
    let mut builder = Session::builder(env)
        .map_err(|e| WorkerError::Runtime(format!("failed to create ort session builder: {e}")))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| WorkerError::Runtime(format!("failed to set ort optimization level: {e}")))?
        .with_intra_threads(threads)
        .map_err(|e| WorkerError::Runtime(format!("failed to set ort intra threads: {e}")))?
        .with_inter_threads(1)
        .map_err(|e| WorkerError::Runtime(format!("failed to set ort inter threads: {e}")))?;

    builder.commit_from_file(model_path).map_err(|e| {
        WorkerError::Runtime(format!(
            "failed to load NeuCodec ONNX decoder {}: {e}",
            model_path.display()
        ))
    })
}

fn has_gguf_magic(path: &Path) -> bool {
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    let mut header = [0_u8; 4];
    file.read_exact(&mut header).is_ok() && header == GGUF_MAGIC
}

fn collect_files_by_ext(dir: &Path, ext: &str, depth: usize, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if depth < MAX_SCAN_DEPTH {
                collect_files_by_ext(&path, ext, depth + 1, out);
            }
            continue;
        }
        if path.is_file()
            && path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case(ext))
        {
            out.push(path);
        }
    }
}

/// Locate a valid `.gguf` file with `GGUF` magic header from a path or model directory.
pub fn find_gguf_model_file(model_dir: &Path) -> Result<PathBuf, WorkerError> {
    if model_dir.is_file() {
        if has_gguf_magic(model_dir) {
            return Ok(model_dir.to_path_buf());
        }
        return Err(WorkerError::Runtime(format!(
            "file is not a valid GGUF model: {}",
            model_dir.display()
        )));
    }
    if !model_dir.is_dir() {
        return Err(WorkerError::Runtime(format!(
            "model path does not exist: {}",
            model_dir.display()
        )));
    }

    let mut candidates = Vec::new();
    collect_files_by_ext(model_dir, "gguf", 0, &mut candidates);
    candidates.retain(|p| has_gguf_magic(p));
    candidates.sort();

    candidates.into_iter().next().ok_or_else(|| {
        WorkerError::Runtime(format!(
            "no valid GGUF model file found in {}",
            model_dir.display()
        ))
    })
}

fn find_neucodec_in_dir(dir: &Path) -> Option<PathBuf> {
    if !dir.is_dir() {
        return None;
    }
    let preferred = [
        "neucodec_decoder.onnx",
        "vieneu_decoder.onnx",
        "vieneu_decoder_int8.onnx",
        "decoder.onnx",
        "model.onnx",
        "onnx/neucodec_decoder.onnx",
        "onnx/vieneu_decoder.onnx",
        "onnx/vieneu_decoder_int8.onnx",
        "onnx/decoder.onnx",
        "onnx/model.onnx",
    ];
    for rel in preferred {
        let p = dir.join(rel);
        if p.is_file() {
            return Some(p);
        }
    }
    let mut onnx_files = Vec::new();
    collect_files_by_ext(dir, "onnx", 0, &mut onnx_files);
    onnx_files.sort_by(|a, b| {
        let a_hit = a
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| {
                let low = n.to_ascii_lowercase();
                low.contains("codec") || low.contains("decoder")
            });
        let b_hit = b
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| {
                let low = n.to_ascii_lowercase();
                low.contains("codec") || low.contains("decoder")
            });
        b_hit.cmp(&a_hit).then_with(|| a.cmp(b))
    });
    onnx_files.into_iter().next()
}

fn find_neucodec_in_hf_home(hf_home: &Path) -> Option<PathBuf> {
    let hub_dir = hf_home.join("hub");
    for repo_dir in [
        "models--neuphonic--neucodec-onnx-decoder-int8",
        "models--neuphonic--neucodec-onnx-decoder",
    ] {
        let snaps = hub_dir.join(repo_dir).join("snapshots");
        if let Ok(entries) = fs::read_dir(snaps) {
            for entry in entries.flatten() {
                if let Some(found) = find_neucodec_in_dir(&entry.path()) {
                    return Some(found);
                }
            }
        }
    }
    None
}

/// Locate the NeuCodec ONNX decoder required to turn discrete speech codes into 24 kHz audio.
#[must_use]
pub fn find_neucodec_onnx_file(
    model_dir: &Path,
    config: &BTreeMap<String, Value>,
) -> Option<PathBuf> {
    if let Some(explicit) = config.get("codec_onnx_path").and_then(Value::as_str) {
        let p = PathBuf::from(explicit.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    if let Some(found) = find_neucodec_in_dir(model_dir) {
        return Some(found);
    }
    if let Ok(runtimes_dir) = std::env::var("VOICE_STUDIO_RUNTIMES_DIR") {
        let codec_dir = PathBuf::from(runtimes_dir.trim()).join("neucodec");
        if let Some(found) = find_neucodec_in_dir(&codec_dir) {
            return Some(found);
        }
    }
    if let Ok(hf_home) = std::env::var("HF_HOME")
        && let Some(found) = find_neucodec_in_hf_home(Path::new(hf_home.trim()))
    {
        return Some(found);
    }
    None
}

#[derive(Debug, Clone)]
struct PresetVoiceData {
    codes: Vec<i32>,
    text: String,
    espeak_voice: String,
}

#[derive(Debug, Deserialize)]
struct RawPresetEntry {
    #[serde(default)]
    codes: Vec<i32>,
    #[serde(default)]
    text: String,
    #[serde(default)]
    description: String,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    aliases: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct NestedVoicesFile {
    #[serde(default)]
    default_voice: Option<String>,
    #[serde(default)]
    presets: BTreeMap<String, RawPresetEntry>,
}

fn slugify_voice_key(text: &str) -> String {
    let replaced = text.replace(['đ', 'Đ'], "d");
    let mut out = String::with_capacity(replaced.len());
    let mut prev_sep = false;
    for ch in replaced.nfd() {
        let code = ch as u32;
        if (0x0300..=0x036F).contains(&code) {
            continue;
        }
        let lower = ch.to_ascii_lowercase();
        if lower.is_ascii_alphanumeric() {
            out.push(lower);
            prev_sep = false;
        } else if !prev_sep && !out.is_empty() {
            out.push('_');
            prev_sep = true;
        }
    }
    out.trim_matches('_').to_string()
}

struct LoadedVoices {
    infos: Vec<VoiceInfo>,
    presets: HashMap<String, PresetVoiceData>,
    alias_to_id: HashMap<String, String>,
    default_id: Option<String>,
}

fn parse_voices_json(raw: &str) -> LoadedVoices {
    let (default_name, entries): (Option<String>, BTreeMap<String, RawPresetEntry>) =
        if let Ok(nested) = serde_json::from_str::<NestedVoicesFile>(raw)
            && !nested.presets.is_empty()
        {
            (nested.default_voice, nested.presets)
        } else if let Ok(flat) = serde_json::from_str::<BTreeMap<String, RawPresetEntry>>(raw) {
            (None, flat)
        } else {
            return LoadedVoices {
                infos: Vec::new(),
                presets: HashMap::new(),
                alias_to_id: HashMap::new(),
                default_id: None,
            };
        };

    let mut infos = Vec::with_capacity(entries.len());
    let mut presets = HashMap::with_capacity(entries.len());
    let mut alias_to_id = HashMap::new();

    for (idx, (id, entry)) in entries.into_iter().enumerate() {
        if entry.codes.is_empty() {
            continue;
        }
        let lang = entry
            .language
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("vi")
            .to_string();
        let espeak_voice = if lang.to_ascii_lowercase().starts_with("en") {
            "en-us".to_string()
        } else {
            "vi".to_string()
        };
        let is_default = default_name
            .as_deref()
            .map_or(idx == 0, |def| def == id);
        let desc = if entry.description.trim().is_empty() {
            format!("VieNeu-TTS preset ({id})")
        } else {
            entry.description.trim().to_string()
        };

        alias_to_id.insert(slugify_voice_key(&id), id.clone());
        for alias in entry.aliases {
            alias_to_id.insert(slugify_voice_key(&alias), id.clone());
        }
        infos.push(VoiceInfo {
            id: id.clone(),
            name: id.clone(),
            description: desc,
            language: lang,
            is_default,
        });
        presets.insert(
            id,
            PresetVoiceData {
                codes: entry.codes,
                text: entry.text,
                espeak_voice,
            },
        );
    }

    let resolved_default = infos
        .iter()
        .find(|v| v.is_default)
        .or_else(|| infos.first())
        .map(|v| v.id.clone());
    LoadedVoices {
        infos,
        presets,
        alias_to_id,
        default_id: resolved_default,
    }
}

fn discover_vieneu_voices(model_dir: &Path) -> LoadedVoices {
    let voices_path = model_dir.join("voices.json");
    let Ok(raw) = fs::read_to_string(voices_path) else {
        return LoadedVoices {
            infos: Vec::new(),
            presets: HashMap::new(),
            alias_to_id: HashMap::new(),
            default_id: None,
        };
    };
    parse_voices_json(&raw)
}

/// Format the VieNeu-TTS GGUF prompt template with phoneme strings and reference speech codes.
#[must_use]
pub fn build_vieneu_prompt(ref_phonemes: &str, chunk_phonemes: &str, ref_codes: &[i32]) -> String {
    let combined_phonemes = if ref_phonemes.trim().is_empty() {
        chunk_phonemes.trim().to_string()
    } else {
        format!("{} {}", ref_phonemes.trim(), chunk_phonemes.trim())
    };
    let mut codes_str = String::with_capacity(ref_codes.len() * 16);
    for &code in ref_codes {
        codes_str.push_str("<|speech_");
        codes_str.push_str(&code.to_string());
        codes_str.push_str("|>");
    }
    format!(
        "user: Convert the text to speech:<|TEXT_PROMPT_START|>{combined_phonemes}<|TEXT_PROMPT_END|>\nassistant:<|SPEECH_GENERATION_START|>{codes_str}"
    )
}

/// Parse `<|speech_N|>` discrete codec tokens emitted by the GGUF backbone.
#[must_use]
pub fn parse_speech_codes(generated: &str) -> Vec<i32> {
    let clipped = generated
        .split("<|SPEECH_GENERATION_END|>")
        .next()
        .unwrap_or(generated);
    let prefix = "<|speech_";
    let suffix = "|>";
    let mut codes = Vec::new();
    let mut cursor = clipped;

    while let Some(start) = cursor.find(prefix) {
        let after_prefix = &cursor[start + prefix.len()..];
        let Some(end) = after_prefix.find(suffix) else {
            break;
        };
        let digits = &after_prefix[..end];
        if !digits.is_empty()
            && digits.bytes().all(|b| b.is_ascii_digit())
            && let Ok(code) = digits.parse::<i32>()
        {
            codes.push(code);
        }
        cursor = &after_prefix[end + suffix.len()..];
    }
    codes
}

fn inspect_codec_input(inputs: &[Outlet]) -> (String, bool) {
    let Some(first) = inputs.first() else {
        return ("codes".to_string(), false);
    };
    let name = first.name().to_string();
    let expects_i32 = matches!(
        first.dtype(),
        ValueType::Tensor {
            ty: TensorElementType::Int32,
            ..
        }
    );
    (name, expects_i32)
}

/// Loaded VieNeu-TTS GGUF backbone + NeuCodec ONNX decoder.
pub struct VieNeuEngine {
    backend: LlamaBackend,
    model: LlamaModel,
    codec_session: Session,
    codec_input_name: String,
    codec_expects_i32: bool,
    voices: Vec<VoiceInfo>,
    presets: HashMap<String, PresetVoiceData>,
    alias_to_id: HashMap<String, String>,
    default_voice_id: Option<String>,
}

impl VieNeuEngine {
    /// Load GGUF backbone via `llama-cpp-2` and NeuCodec ONNX decoder via dynamic `ort`.
    pub fn load(
        model_dir: &Path,
        device: &str,
        config: &BTreeMap<String, Value>,
    ) -> Result<Self, WorkerError> {
        let gguf_path = find_gguf_model_file(model_dir)?;
        let codec_path = find_neucodec_onnx_file(model_dir, config).ok_or_else(|| {
            WorkerError::Runtime(
                "missing NeuCodec ONNX decoder (neucodec-onnx-decoder/model.onnx); falling back to Python driver"
                    .into(),
            )
        })?;

        let mut backend = LlamaBackend::init()
            .map_err(|e| WorkerError::Runtime(format!("llama backend init failed: {e}")))?;
        backend.void_logs();

        let n_gpu_layers = if device.eq_ignore_ascii_case("cpu") {
            0
        } else {
            99
        };
        let model_params = LlamaModelParams::default().with_n_gpu_layers(n_gpu_layers);
        let model = LlamaModel::load_from_file(&backend, &gguf_path, &model_params)
            .map_err(|e| WorkerError::Runtime(format!("failed to load GGUF model: {e}")))?;

        let env = ensure_ort_env()?;
        let intra_threads = thread::available_parallelism()
            .map(|n| n.get().clamp(1, 8))
            .unwrap_or(4);
        let codec_session = build_codec_session(env, &codec_path, intra_threads)?;
        let (codec_input_name, codec_expects_i32) = inspect_codec_input(codec_session.inputs());
        let loaded_voices = discover_vieneu_voices(model_dir);

        Ok(Self {
            backend,
            model,
            codec_session,
            codec_input_name,
            codec_expects_i32,
            voices: loaded_voices.infos,
            presets: loaded_voices.presets,
            alias_to_id: loaded_voices.alias_to_id,
            default_voice_id: loaded_voices.default_id,
        })
    }

    /// List preset voices loaded from `voices.json`.
    pub fn list_voices(&self) -> Vec<VoiceInfo> {
        self.voices.clone()
    }

    fn resolve_preset(&self, requested: Option<&str>) -> Option<&PresetVoiceData> {
        let key = requested
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or(self.default_voice_id.as_deref())?;
        if let Some(p) = self.presets.get(key) {
            return Some(p);
        }
        let slug = slugify_voice_key(key);
        self.alias_to_id
            .get(&slug)
            .and_then(|canon| self.presets.get(canon))
    }

    fn decode_codes_to_audio(&mut self, codes: &[i32]) -> Result<Vec<f32>, WorkerError> {
        let seq_len = codes.len();
        let outputs = if self.codec_expects_i32 {
            let tensor = Tensor::from_array(([1usize, 1usize, seq_len], codes.to_vec()))
                .map_err(|e| WorkerError::Runtime(format!("NeuCodec i32 tensor error: {e}")))?;
            self.codec_session
                .run(ort::inputs![self.codec_input_name.as_str() => tensor])
        } else {
            let codes_i64: Vec<i64> = codes.iter().map(|&c| i64::from(c)).collect();
            let tensor = Tensor::from_array(([1usize, 1usize, seq_len], codes_i64))
                .map_err(|e| WorkerError::Runtime(format!("NeuCodec i64 tensor error: {e}")))?;
            self.codec_session
                .run(ort::inputs![self.codec_input_name.as_str() => tensor])
        }
        .map_err(|e| WorkerError::Runtime(format!("NeuCodec ONNX decode failed: {e}")))?;

        let (_, audio_slice) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| WorkerError::Runtime(format!("NeuCodec extract audio failed: {e}")))?;
        Ok(audio_slice.to_vec())
    }

    fn generate_chunk_codes(
        &self,
        prompt: &str,
        max_tokens: usize,
        temperature: f32,
        seed: u32,
    ) -> Result<Vec<i32>, WorkerError> {
        let vocab = self.model.vocab();
        let tokens = vocab.tokenize(prompt.as_bytes(), true, true);
        if tokens.is_empty() {
            return Ok(Vec::new());
        }

        let default_threads = thread::available_parallelism()
            .map(|n| n.get().clamp(1, 8))
            .unwrap_or(4);
        let n_threads = effective_worker_threads(default_threads) as i32;
        let n_ctx = NonZeroU32::new(DEFAULT_N_CTX).unwrap_or(NonZeroU32::MIN);
        let ctx_params = LlamaContextParams::default()
            .with_n_ctx(Some(n_ctx))
            .with_n_threads(n_threads)
            .with_n_threads_batch(n_threads);
        let mut ctx = self
            .model
            .new_context(&self.backend, ctx_params)
            .map_err(|e| WorkerError::Runtime(format!("GGUF create context failed: {e}")))?;

        let mut batch = LlamaBatch::new(tokens.len().max(512), 1);
        let last_idx = tokens.len() - 1;
        for (i, &tok) in tokens.iter().enumerate() {
            batch
                .add(tok, i as i32, &[0], i == last_idx)
                .map_err(|e| WorkerError::Runtime(format!("GGUF batch add failed: {e}")))?;
        }
        ctx.decode(&mut batch)
            .map_err(|e| WorkerError::Runtime(format!("GGUF prefill failed: {e}")))?;

        let mut sampler = LlamaSampler::chain_simple([
            LlamaSampler::top_k(50),
            LlamaSampler::top_p(0.95, 1),
            LlamaSampler::temp(temperature),
            LlamaSampler::dist(seed),
        ]);

        let mut n_cur = tokens.len() as i32;
        let mut generated = String::new();
        let budget = max_tokens.min(DEFAULT_N_CTX.saturating_sub(tokens.len() as u32) as usize);

        for _ in 0..budget {
            let new_token = sampler.sample(&ctx, batch.n_tokens() - 1);
            if vocab.is_eog(new_token) {
                break;
            }
            let bytes = vocab.token_to_piece(new_token, true, None);
            if !bytes.is_empty() {
                generated.push_str(&String::from_utf8_lossy(&bytes));
                if generated.contains("<|SPEECH_GENERATION_END|>") {
                    break;
                }
            }

            batch.clear();
            batch
                .add(new_token, n_cur, &[0], true)
                .map_err(|e| WorkerError::Runtime(format!("GGUF step batch add failed: {e}")))?;
            n_cur += 1;
            ctx.decode(&mut batch)
                .map_err(|e| WorkerError::Runtime(format!("GGUF decode step failed: {e}")))?;
        }

        Ok(parse_speech_codes(&generated))
    }

    /// Synthesize Vietnamese/English speech via GGUF backbone + NeuCodec ONNX decoder.
    pub fn synthesize(
        &mut self,
        req: &SynthesisRequest,
        notifier: &mut NotificationSender<'_>,
    ) -> Result<SynthesisResult, WorkerError> {
        if req.voice_sample_path.as_deref().is_some_and(|p| !p.trim().is_empty()) {
            return Err(WorkerError::Unsupported(
                "native GGUF worker does not yet encode raw reference WAVs; falling back to Python"
                    .into(),
            ));
        }

        let requested_voice = req
            .extra_params
            .get("preset_voice_id")
            .and_then(Value::as_str);
        let (ref_codes, ref_text, espeak_voice) = match self.resolve_preset(requested_voice) {
            Some(p) => (p.codes.clone(), p.text.clone(), p.espeak_voice.clone()),
            None => (Vec::new(), String::new(), "vi".to_string()),
        };

        let pre_phonemized = req
            .extra_params
            .get("phonemes")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());

        let chunks: Vec<String> = if let Some(ipa) = pre_phonemized {
            vec![ipa.to_string()]
        } else {
            let normalized = normalize_vietnamese_text(&req.text);
            split_text_chunks(&normalized, CHUNK_MAX_CHARS)
        };
        if chunks.is_empty() {
            return Err(WorkerError::InvalidParams("input text is empty".into()));
        }

        let ref_phonemes = if pre_phonemized.is_some() || ref_text.trim().is_empty() {
            String::new()
        } else {
            let norm_ref = normalize_vietnamese_text(&ref_text);
            text_to_ipa(&norm_ref, &espeak_voice)
                .map_err(|e| WorkerError::Runtime(format!("G2P failed for reference text: {e}")))?
        };

        let temperature = req
            .extra_params
            .get("temperature")
            .and_then(Value::as_f64)
            .map(|v| (v as f32).clamp(0.1, 2.0))
            .unwrap_or(1.0);
        let max_tokens = req
            .extra_params
            .get("max_tokens")
            .and_then(Value::as_u64)
            .map(|v| (v as usize).clamp(32, DEFAULT_MAX_TOKENS))
            .unwrap_or(DEFAULT_MAX_TOKENS);
        let seed = req.seed.map_or_else(
            || {
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.subsec_nanos())
                    .unwrap_or(42)
            },
            |s| s as u32,
        );

        let mut merged_audio = Vec::new();
        let total = chunks.len();
        for (idx, chunk) in chunks.iter().enumerate() {
            let chunk_phonemes = if pre_phonemized.is_some() {
                chunk.clone()
            } else {
                text_to_ipa(chunk, &espeak_voice)
                    .map_err(|e| WorkerError::Runtime(format!("G2P failed for VieNeu-TTS: {e}")))?
            };

            let prompt = build_vieneu_prompt(&ref_phonemes, &chunk_phonemes, &ref_codes);
            let codes = self.generate_chunk_codes(&prompt, max_tokens, temperature, seed.wrapping_add(idx as u32))?;
            if codes.is_empty() {
                continue;
            }
            let pcm = self.decode_codes_to_audio(&codes)?;
            if !merged_audio.is_empty() {
                merged_audio.resize(merged_audio.len() + CHUNK_PAUSE_SAMPLES, 0.0);
            }
            merged_audio.extend_from_slice(&pcm);

            let progress = ((idx + 1) as f32 / total as f32).clamp(0.1, 0.95);
            let _ = notifier.progress(&ProgressNotification {
                job_id: None,
                stage: "generating".into(),
                progress,
                message: Some(format!("chunk {}/{}", idx + 1, total)),
            });
        }

        if merged_audio.is_empty() {
            return Err(WorkerError::Runtime(
                "VieNeu-TTS GGUF generated no speech codes".into(),
            ));
        }

        let final_audio = if (req.speed - 1.0).abs() > 0.01 {
            time_stretch_wsola(&merged_audio, VIENEU_SAMPLE_RATE, req.speed)
        } else {
            merged_audio
        };

        let duration_sec =
            write_wav_mono_pcm16(Path::new(&req.output_path), &final_audio, VIENEU_SAMPLE_RATE)?;
        Ok(SynthesisResult {
            audio_path: req.output_path.clone(),
            sample_rate: VIENEU_SAMPLE_RATE,
            duration_sec,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("vs_gguf_{label}_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn find_gguf_model_file_validates_magic() {
        let dir = make_temp_dir("magic");
        let fake = dir.join("bad.gguf");
        fs::write(&fake, b"NOTG\x00\x00").unwrap();
        assert!(find_gguf_model_file(&dir).is_err());

        let valid = dir.join("model-q4.gguf");
        fs::write(&valid, b"GGUF\x03\x00\x00\x00").unwrap();
        assert_eq!(find_gguf_model_file(&dir).unwrap(), valid);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_speech_codes_extracts_all_valid_tokens() {
        let raw = "prefix <|speech_12|><|speech_345|><|speech_bad|><|speech_7|><|SPEECH_GENERATION_END|><|speech_99|>";
        assert_eq!(parse_speech_codes(raw), vec![12, 345, 7]);
    }

    #[test]
    fn parse_voices_json_supports_flat_and_nested_formats() {
        let flat = r#"{"Binh":{"codes":[1,2,3],"text":"Xin chào","description":"Nam miền Bắc"}}"#;
        let parsed1 = parse_voices_json(flat);
        assert_eq!(parsed1.infos.len(), 1);
        assert_eq!(parsed1.default_id.as_deref(), Some("Binh"));
        assert_eq!(parsed1.presets["Binh"].codes, vec![1, 2, 3]);
        assert_eq!(parsed1.alias_to_id.get("binh").map(String::as_str), Some("Binh"));

        let nested = r#"{"default_voice":"Ngọc","presets":{"Binh":{"codes":[1],"text":"a"},"Ngọc":{"codes":[2,4],"text":"b","aliases":["ngoc_nu"]}}}"#;
        let parsed2 = parse_voices_json(nested);
        assert_eq!(parsed2.infos.len(), 2);
        assert_eq!(parsed2.default_id.as_deref(), Some("Ngọc"));
        assert_eq!(parsed2.presets["Ngọc"].codes, vec![2, 4]);
        assert_eq!(parsed2.alias_to_id.get("ngoc_nu").map(String::as_str), Some("Ngọc"));
    }

    #[test]
    fn build_vieneu_prompt_matches_expected_template() {
        let p = build_vieneu_prompt("sɪn tʃaːw", "viɛt nam", &[10, 20]);
        assert_eq!(
            p,
            "user: Convert the text to speech:<|TEXT_PROMPT_START|>sɪn tʃaːw viɛt nam<|TEXT_PROMPT_END|>\nassistant:<|SPEECH_GENERATION_START|><|speech_10|><|speech_20|>"
        );
    }

    #[test]
    fn finds_int8_and_fp32_neucodec_in_hf_home_cache() {
        let hf_home = make_temp_dir("neucodec_cache");
        let fp32_dir = hf_home
            .join("hub")
            .join("models--neuphonic--neucodec-onnx-decoder")
            .join("snapshots")
            .join("abc123");
        fs::create_dir_all(&fp32_dir).unwrap();
        let fp32_file = fp32_dir.join("model.onnx");
        fs::write(&fp32_file, b"fp32").unwrap();
        assert_eq!(find_neucodec_in_hf_home(&hf_home), Some(fp32_file));

        let int8_dir = hf_home
            .join("hub")
            .join("models--neuphonic--neucodec-onnx-decoder-int8")
            .join("snapshots")
            .join("main");
        fs::create_dir_all(&int8_dir).unwrap();
        let int8_file = int8_dir.join("model.onnx");
        fs::write(&int8_file, b"int8").unwrap();
        // Int8 cache takes priority over FP32 cache.
        assert_eq!(find_neucodec_in_hf_home(&hf_home), Some(int8_file));

        let _ = fs::remove_dir_all(&hf_home);
    }
}
