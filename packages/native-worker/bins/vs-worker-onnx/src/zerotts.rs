//! Native Rust ZeroTTS ONNX inference engine matching `zeroweight-ai/ZeroTTS`.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

use native_worker_rpc::audio::{time_stretch_wsola, write_wav_mono_pcm16};
use native_worker_rpc::{
    NotificationSender, ProgressNotification, SynthesisRequest, SynthesisResult, VoiceInfo,
    WorkerError,
};
use ort::environment::Environment;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;
use serde::Deserialize;
use serde_json::Value;
use tokenizers::Tokenizer;
use unicode_normalization::UnicodeNormalization;

use crate::npy::{load_voice_bin, read_npy_f32};

const DEFAULT_MAX_FRAMES: usize = 1500;
const DEFAULT_MIN_FRAMES: usize = 4;
const MAX_TEXT_TOKENS: usize = 512;
const BOS_TOKEN_ID: i64 = 1;
const EOT_TOKEN_ID: i64 = 2;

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
                    .with_name("vs-worker-onnx")
                    .build()
                    .map_err(|e| format!("failed to build ort environment: {e}"));
            }
        }
        ort::init()
            .with_name("vs-worker-onnx")
            .build()
            .map_err(|e| format!("failed to build ort environment: {e}"))
    });
    match result {
        Ok(env) => Ok(env),
        Err(msg) => Err(WorkerError::Runtime(msg.clone())),
    }
}

#[derive(Debug, Deserialize)]
struct ZeroTtsConfig {
    num_codebooks: usize,
    codebook_size: usize,
    d_model: usize,
    n_heads: usize,
    n_layers: usize,
    #[serde(default)]
    n_voice_queries: usize,
    #[serde(default = "default_sample_rate")]
    sample_rate: u32,
    #[serde(default)]
    bpe_tokenizer: Option<String>,
    #[serde(default = "default_text_format")]
    text_format: String,
}

const fn default_sample_rate() -> u32 {
    48_000
}

fn default_text_format() -> String {
    "bpe".to_string()
}

#[derive(Debug, Deserialize)]
struct VoiceIndexFile {
    #[serde(default)]
    voices: Vec<VoiceIndexEntry>,
}

#[derive(Debug, Deserialize)]
struct VoiceIndexEntry {
    name: String,
    #[serde(default)]
    display_name: Option<String>,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    language: Option<String>,
}

#[derive(Debug, Deserialize)]
struct VoiceMetaFile {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    display_name: Option<String>,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    label: Option<String>,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    gender: Option<String>,
    #[serde(default)]
    accent: Option<String>,
    #[serde(default)]
    style: Option<String>,
    #[serde(default)]
    register: Option<String>,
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

    fn next_f32(&mut self) -> f32 {
        // Uniform draw in [0.0, 1.0) matching numpy.random.random float32 usage.
        let top24 = (self.next_u64() >> 40) as u32;
        top24 as f32 / (1u32 << 24) as f32
    }
}

/// Normalize input text identically to `zerotts.tokenizer.normalize_text` (NFC + whitespace collapse).
pub fn normalize_zerotts_text(text: &str) -> String {
    let nfc: String = text.nfc().collect();
    let mut out = String::with_capacity(nfc.len());
    let mut in_ws = false;
    for ch in nfc.chars() {
        if ch.is_whitespace() {
            if !in_ws {
                out.push(' ');
                in_ws = true;
            }
        } else {
            out.push(ch);
            in_ws = false;
        }
    }
    out
}

fn user_voices_dir() -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("ZEROTTS_VOICES_HOME") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    std::env::var("HOME")
        .ok()
        .map(|h| PathBuf::from(h).join(".zerotts").join("voices"))
}

fn discover_voices(model_dir: &Path) -> (Vec<VoiceInfo>, HashMap<String, PathBuf>) {
    let mut roots = vec![model_dir.join("voices")];
    if let Some(user_dir) = user_voices_dir() {
        roots.push(user_dir);
    }

    let mut index_map: HashMap<String, VoiceIndexEntry> = HashMap::new();
    let bundled_index = model_dir.join("voices").join("index.json");
    if let Ok(text) = std::fs::read_to_string(&bundled_index)
        && let Ok(parsed) = serde_json::from_str::<VoiceIndexFile>(&text)
    {
        for entry in parsed.voices {
            index_map.insert(entry.name.clone(), entry);
        }
    }

    let mut voice_dirs: BTreeMap<String, PathBuf> = BTreeMap::new();
    for root in &roots {
        let Ok(entries) = std::fs::read_dir(root) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            if !path.join("voice.bin").is_file() {
                continue;
            }
            let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            // User voices shadow bundled voices of the same name.
            voice_dirs.insert(name.to_string(), path);
        }
    }

    let has_maichi = voice_dirs.contains_key("maichi");
    let mut infos = Vec::with_capacity(voice_dirs.len());
    let mut lookup = HashMap::with_capacity(voice_dirs.len());

    for (idx, (id, dir)) in voice_dirs.into_iter().enumerate() {
        let meta = std::fs::read_to_string(dir.join("meta.json"))
            .ok()
            .and_then(|raw| serde_json::from_str::<VoiceMetaFile>(&raw).ok());
        let idx_entry = index_map.get(&id);

        let display_name = meta
            .as_ref()
            .and_then(|m| m.display_name.as_deref().or(m.name.as_deref()))
            .or_else(|| idx_entry.and_then(|e| e.display_name.as_deref()))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&id)
            .to_string();

        let language = meta
            .as_ref()
            .and_then(|m| m.language.as_deref())
            .or_else(|| idx_entry.and_then(|e| e.language.as_deref()))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("vi")
            .to_string();

        let mut description = meta
            .as_ref()
            .and_then(|m| m.description.as_deref().or(m.label.as_deref()))
            .or_else(|| idx_entry.and_then(|e| e.description.as_deref()))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_default();

        if description.is_empty()
            && let Some(m) = &meta
        {
            let parts: Vec<&str> = [
                m.gender.as_deref(),
                m.accent.as_deref(),
                m.style.as_deref(),
                m.register.as_deref(),
            ]
            .into_iter()
            .flatten()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
            if !parts.is_empty() {
                description = parts.join(", ");
            }
        }
        if description.is_empty() {
            description = format!("ZeroTTS voice ({id})");
        }

        let is_default = if has_maichi { id == "maichi" } else { idx == 0 };
        infos.push(VoiceInfo {
            id: id.clone(),
            name: display_name,
            description,
            language,
            is_default,
        });
        lookup.insert(id, dir);
    }

    (infos, lookup)
}

fn build_session(
    env: &Environment,
    model_path: &Path,
    intra_threads: usize,
) -> Result<Session, WorkerError> {
    let mut builder = Session::builder(env)
        .map_err(|e| WorkerError::Runtime(format!("failed to create ort session builder: {e}")))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| WorkerError::Runtime(format!("failed to set ort optimization level: {e}")))?
        .with_intra_threads(intra_threads)
        .map_err(|e| WorkerError::Runtime(format!("failed to set ort intra threads: {e}")))?
        .with_inter_threads(1)
        .map_err(|e| WorkerError::Runtime(format!("failed to set ort inter threads: {e}")))?;

    builder.commit_from_file(model_path).map_err(|e| {
        WorkerError::Runtime(format!(
            "failed to load onnx model {}: {e}",
            model_path.display()
        ))
    })
}

fn param_f32(extra: &BTreeMap<String, Value>, key: &str, default: f32, lo: f32, hi: f32) -> f32 {
    extra
        .get(key)
        .and_then(|v| v.as_f64())
        .map(|v| (v as f32).clamp(lo, hi))
        .unwrap_or(default)
}

fn param_usize(
    extra: &BTreeMap<String, Value>,
    key: &str,
    default: usize,
    lo: usize,
    hi: usize,
) -> usize {
    extra
        .get(key)
        .and_then(|v| v.as_u64())
        .map(|v| (v as usize).clamp(lo, hi))
        .unwrap_or(default)
}

/// Owned state for a loaded ZeroTTS ONNX model.
pub struct ZeroTtsEngine {
    text_encoder: Session,
    prefix_step: Session,
    local_frame_decode: Session,
    codec_decode_full: Session,
    tokenizer: Tokenizer,
    null_voice_emb: Vec<f32>,
    num_codebooks: usize,
    codebook_size: usize,
    d_model: usize,
    n_heads: usize,
    n_layers: usize,
    d_head: usize,
    n_voice_queries: usize,
    sample_rate: u32,
    voices: Vec<VoiceInfo>,
    voice_dirs: HashMap<String, PathBuf>,
    default_voice_id: Option<String>,
}

impl ZeroTtsEngine {
    /// Load all ZeroTTS ONNX graphs, tokenizer, voice index, and `null_voice_emb.npy` from disk.
    pub fn load(model_dir: &Path) -> Result<Self, WorkerError> {
        let env = ensure_ort_env()?;

        let config_path = model_dir.join("config.json");
        let config_raw = std::fs::read_to_string(&config_path).map_err(|e| {
            WorkerError::Runtime(format!(
                "missing ZeroTTS config {}: {e}",
                config_path.display()
            ))
        })?;
        let cfg: ZeroTtsConfig = serde_json::from_str(&config_raw)
            .map_err(|e| WorkerError::Runtime(format!("invalid ZeroTTS config.json: {e}")))?;

        if cfg.text_format != "bpe" {
            return Err(WorkerError::Runtime(format!(
                "unsupported ZeroTTS text_format '{}': expected 'bpe'",
                cfg.text_format
            )));
        }
        if cfg.n_heads == 0 || !cfg.d_model.is_multiple_of(cfg.n_heads) {
            return Err(WorkerError::Runtime(
                "invalid ZeroTTS d_model / n_heads configuration".into(),
            ));
        }

        let tokenizer = if let Some(inline_json) = &cfg.bpe_tokenizer {
            Tokenizer::from_bytes(inline_json.as_bytes()).map_err(|e| {
                WorkerError::Runtime(format!("failed to load inline bpe tokenizer: {e}"))
            })?
        } else {
            let tok_path = model_dir.join("tokenizer.json");
            Tokenizer::from_file(&tok_path).map_err(|e| {
                WorkerError::Runtime(format!(
                    "failed to load tokenizer {}: {e}",
                    tok_path.display()
                ))
            })?
        };

        let null_emb_path = model_dir.join("null_voice_emb.npy");
        let (null_shape, null_voice_emb) = read_npy_f32(&null_emb_path)?;
        let expected_queries = if cfg.n_voice_queries > 0 {
            cfg.n_voice_queries
        } else {
            *null_shape.get(1).unwrap_or(&0)
        };
        if null_voice_emb.len() != expected_queries * cfg.d_model {
            return Err(WorkerError::Runtime(format!(
                "unexpected null_voice_emb.npy shape {null_shape:?}"
            )));
        }

        let intra_threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 8))
            .unwrap_or(4);

        let onnx_dir = model_dir.join("onnx");
        let codec_dir = onnx_dir.join("codec");

        let text_encoder = build_session(env, &onnx_dir.join("text_encoder.onnx"), intra_threads)?;
        let prefix_step = build_session(env, &onnx_dir.join("prefix_step.onnx"), intra_threads)?;
        let local_frame_decode =
            build_session(env, &onnx_dir.join("local_frame_decode.onnx"), intra_threads)?;
        let codec_decode_full = build_session(
            env,
            &codec_dir.join("moss_audio_tokenizer_decode_full.onnx"),
            intra_threads,
        )?;

        let (voices, voice_dirs) = discover_voices(model_dir);
        let default_voice_id = voices
            .iter()
            .find(|v| v.is_default)
            .or_else(|| voices.first())
            .map(|v| v.id.clone());

        Ok(Self {
            text_encoder,
            prefix_step,
            local_frame_decode,
            codec_decode_full,
            tokenizer,
            null_voice_emb,
            num_codebooks: cfg.num_codebooks,
            codebook_size: cfg.codebook_size,
            d_model: cfg.d_model,
            n_heads: cfg.n_heads,
            n_layers: cfg.n_layers,
            d_head: cfg.d_model / cfg.n_heads,
            n_voice_queries: expected_queries,
            sample_rate: cfg.sample_rate,
            voices,
            voice_dirs,
            default_voice_id,
        })
    }

    /// List discovered preset voices.
    pub fn list_voices(&self) -> Vec<VoiceInfo> {
        self.voices.clone()
    }

    fn resolve_voice_embedding(&self, voice_id: Option<&str>) -> Result<Vec<f32>, WorkerError> {
        let candidate = voice_id
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or(self.default_voice_id.as_deref());

        let Some(name) = candidate else {
            return Ok(self.null_voice_emb.clone());
        };
        let Some(dir) = self.voice_dirs.get(name) else {
            return Err(WorkerError::InvalidParams(format!(
                "unknown ZeroTTS voice '{name}'"
            )));
        };
        load_voice_bin(&dir.join("voice.bin"), self.n_voice_queries, self.d_model)
    }

    fn encode_text_ids(&self, text: &str) -> Result<Vec<i64>, WorkerError> {
        let normalized = normalize_zerotts_text(text);
        let encoding = self
            .tokenizer
            .encode(normalized, false)
            .map_err(|e| WorkerError::Runtime(format!("tokenizer encode failed: {e}")))?;

        let raw_ids = encoding.get_ids();
        let take_len = raw_ids.len().min(MAX_TEXT_TOKENS);
        let mut ids = Vec::with_capacity(take_len + 2);
        ids.push(BOS_TOKEN_ID);
        for &tok in &raw_ids[..take_len] {
            ids.push(i64::from(tok));
        }
        ids.push(EOT_TOKEN_ID);
        Ok(ids)
    }

    /// Synthesize speech audio to `req.output_path` and emit periodic progress notifications.
    pub fn synthesize(
        &mut self,
        req: &SynthesisRequest,
        notifier: &mut NotificationSender<'_>,
    ) -> Result<SynthesisResult, WorkerError> {
        let requested_voice = req
            .extra_params
            .get("preset_voice_id")
            .or_else(|| req.extra_params.get("zerotts_voice"))
            .and_then(|v| v.as_str());

        let cfg_scale = param_f32(&req.extra_params, "cfg_scale", 1.0, 0.5, 5.0);
        let text_temp = param_f32(&req.extra_params, "text_temperature", 1.0, 0.0, 2.0);
        let text_topk = param_usize(
            &req.extra_params,
            "text_topk",
            50,
            1,
            self.codebook_size,
        ) as i64;
        let audio_temp = param_f32(&req.extra_params, "audio_temperature", 0.8, 0.0, 2.0);
        let audio_topk = param_usize(
            &req.extra_params,
            "audio_topk",
            25,
            1,
            self.codebook_size,
        ) as i64;
        let audio_topp = param_f32(&req.extra_params, "audio_topp", 0.95, 0.05, 1.0);
        let audio_rep_penalty =
            param_f32(&req.extra_params, "audio_repetition_penalty", 1.2, 1.0, 3.0);
        let eoa_extra_frames =
            param_usize(&req.extra_params, "eoa_extra_frames", 1, 0, 50);
        let max_frames = param_usize(
            &req.extra_params,
            "max_frames",
            DEFAULT_MAX_FRAMES,
            DEFAULT_MIN_FRAMES,
            3000,
        );
        let min_frames = DEFAULT_MIN_FRAMES.min(max_frames);

        let cond_voice = self.resolve_voice_embedding(requested_voice)?;
        let use_cfg = cfg_scale > 1.0;
        let batch = if use_cfg { 2usize } else { 1usize };
        let v_len = self.n_voice_queries;
        let k_cb = self.num_codebooks;

        // 1. Encode text once per utterance via `text_encoder.onnx`.
        let single_ids = self.encode_text_ids(&req.text)?;
        let text_len = single_ids.len();
        let mut text_ids = Vec::with_capacity(batch * text_len);
        for _ in 0..batch {
            text_ids.extend_from_slice(&single_ids);
        }
        let txt_lengths = vec![text_len as i64; batch];

        let text_ids_t = Tensor::from_array(([batch, text_len], text_ids))
            .map_err(|e| WorkerError::Runtime(format!("text_ids tensor error: {e}")))?;
        let txt_len_t = Tensor::from_array(([batch], txt_lengths))
            .map_err(|e| WorkerError::Runtime(format!("txt_lengths tensor error: {e}")))?;

        let enc_outputs = self
            .text_encoder
            .run(ort::inputs![
                "text_ids" => text_ids_t,
                "txt_lengths" => txt_len_t,
            ])
            .map_err(|e| WorkerError::Runtime(format!("text_encoder run failed: {e}")))?;

        let (_, text_valid_slice) = enc_outputs["text_valid"]
            .try_extract_tensor::<bool>()
            .map_err(|e| WorkerError::Runtime(format!("extract text_valid failed: {e}")))?;
        let text_valid_data = text_valid_slice.to_vec();

        let (_, soa_slice) = enc_outputs["soa_embed"]
            .try_extract_tensor::<f32>()
            .map_err(|e| WorkerError::Runtime(format!("extract soa_embed failed: {e}")))?;
        let soa_data = soa_slice.to_vec();

        let (cross_shape, cross_slice) = enc_outputs["cross_kv"]
            .try_extract_tensor::<f32>()
            .map_err(|e| WorkerError::Runtime(format!("extract cross_kv failed: {e}")))?;
        let cross_shape_vec: Vec<usize> = cross_shape.iter().map(|&d| d as usize).collect();
        let cross_kv_data = cross_slice.to_vec();
        drop(enc_outputs);

        // 2. Cold start `prefix_step.onnx` with `[voice | soa]`.
        let t_prefix = v_len + 1;
        let mut external_embed = Vec::with_capacity(batch * t_prefix * self.d_model);
        let soa_per_batch = self.d_model;
        for b in 0..batch {
            let voice_src = if b == 0 {
                &cond_voice
            } else {
                &self.null_voice_emb
            };
            external_embed.extend_from_slice(voice_src);
            let soa_off = b * soa_per_batch;
            external_embed.extend_from_slice(&soa_data[soa_off..soa_off + soa_per_batch]);
        }

        let mut new_pos_init = Vec::with_capacity(batch * t_prefix);
        let mut new_bidir_init = Vec::with_capacity(batch * t_prefix);
        for _ in 0..batch {
            for p in 0..t_prefix {
                new_pos_init.push(p as i64);
                new_bidir_init.push(p < v_len);
            }
        }

        let init_outputs = self
            .prefix_step
            .run(ort::inputs![
                "external_embed" => Tensor::from_array(([batch, t_prefix, self.d_model], external_embed))
                    .map_err(|e| WorkerError::Runtime(format!("external_embed error: {e}")))?,
                "use_external_embed" => Tensor::from_array(([batch, t_prefix], vec![true; batch * t_prefix]))
                    .map_err(|e| WorkerError::Runtime(format!("use_external_embed error: {e}")))?,
                "frame_codes" => Tensor::from_array(([batch, t_prefix, k_cb], vec![0_i64; batch * t_prefix * k_cb]))
                    .map_err(|e| WorkerError::Runtime(format!("frame_codes error: {e}")))?,
                "new_pos" => Tensor::from_array(([batch, t_prefix], new_pos_init))
                    .map_err(|e| WorkerError::Runtime(format!("new_pos error: {e}")))?,
                "new_valid" => Tensor::from_array(([batch, t_prefix], vec![true; batch * t_prefix]))
                    .map_err(|e| WorkerError::Runtime(format!("new_valid error: {e}")))?,
                "new_bidirectional" => Tensor::from_array(([batch, t_prefix], new_bidir_init))
                    .map_err(|e| WorkerError::Runtime(format!("new_bidirectional error: {e}")))?,
                "packed_kv" => Tensor::from_array(([self.n_layers, 2, batch, self.n_heads, 0, self.d_head], Vec::<f32>::new()))
                    .map_err(|e| WorkerError::Runtime(format!("packed_kv error: {e}")))?,
                "past_valid" => Tensor::from_array(([batch, 0], Vec::<bool>::new()))
                    .map_err(|e| WorkerError::Runtime(format!("past_valid error: {e}")))?,
                "cross_kv" => Tensor::from_array((cross_shape_vec.clone(), cross_kv_data.clone()))
                    .map_err(|e| WorkerError::Runtime(format!("cross_kv error: {e}")))?,
                "text_valid" => Tensor::from_array(([batch, text_len], text_valid_data.clone()))
                    .map_err(|e| WorkerError::Runtime(format!("text_valid error: {e}")))?,
            ])
            .map_err(|e| WorkerError::Runtime(format!("prefix_step init failed: {e}")))?;

        let mut hidden = extract_last_hidden(&init_outputs["hidden"], batch, t_prefix, self.d_model)?;
        let (kv_shape_i64, kv_slice) = init_outputs["new_packed_kv"]
            .try_extract_tensor::<f32>()
            .map_err(|e| WorkerError::Runtime(format!("extract new_packed_kv failed: {e}")))?;
        let mut packed_kv_shape: Vec<usize> = kv_shape_i64.iter().map(|&d| d as usize).collect();
        let mut packed_kv_data = kv_slice.to_vec();

        let (valid_shape_i64, valid_slice) = init_outputs["full_valid"]
            .try_extract_tensor::<bool>()
            .map_err(|e| WorkerError::Runtime(format!("extract full_valid failed: {e}")))?;
        let mut full_valid_shape: Vec<usize> = valid_shape_i64.iter().map(|&d| d as usize).collect();
        let mut full_valid_data = valid_slice.to_vec();
        drop(init_outputs);

        // 3. Autoregressive frame decode loop (`local_frame_decode` + `prefix_step`).
        let mut rng = XorShift64::new(req.seed);
        let mut seen_mask = vec![false; k_cb * self.codebook_size];
        let mut generated_codes: Vec<i32> = Vec::with_capacity(64 * k_cb);
        let mut tail_left: Option<usize> = None;
        let mut step_idx: usize = 0;

        loop {
            let forbid_eoa = step_idx < min_frames || tail_left.is_some();
            let ctrl_u = vec![rng.next_f32()];
            let audio_u: Vec<f32> = (0..k_cb).map(|_| rng.next_f32()).collect();

            let dec_out = self
                .local_frame_decode
                .run(ort::inputs![
                    "global_hidden" => Tensor::from_array(([batch, self.d_model], hidden.clone()))
                        .map_err(|e| WorkerError::Runtime(format!("global_hidden error: {e}")))?,
                    "forbid_eoa" => Tensor::from_array(([1usize], vec![forbid_eoa]))
                        .map_err(|e| WorkerError::Runtime(format!("forbid_eoa error: {e}")))?,
                    "text_temperature" => Tensor::from_array(([1usize], vec![text_temp]))
                        .map_err(|e| WorkerError::Runtime(format!("text_temperature error: {e}")))?,
                    "text_topk" => Tensor::from_array(([1usize], vec![text_topk]))
                        .map_err(|e| WorkerError::Runtime(format!("text_topk error: {e}")))?,
                    "audio_temperature" => Tensor::from_array(([1usize], vec![audio_temp]))
                        .map_err(|e| WorkerError::Runtime(format!("audio_temperature error: {e}")))?,
                    "audio_topk" => Tensor::from_array(([1usize], vec![audio_topk]))
                        .map_err(|e| WorkerError::Runtime(format!("audio_topk error: {e}")))?,
                    "audio_topp" => Tensor::from_array(([1usize], vec![audio_topp]))
                        .map_err(|e| WorkerError::Runtime(format!("audio_topp error: {e}")))?,
                    "audio_repetition_penalty" => Tensor::from_array(([1usize], vec![audio_rep_penalty]))
                        .map_err(|e| WorkerError::Runtime(format!("audio_rep_penalty error: {e}")))?,
                    "seen_mask" => Tensor::from_array(([1usize, k_cb, self.codebook_size], seen_mask.clone()))
                        .map_err(|e| WorkerError::Runtime(format!("seen_mask error: {e}")))?,
                    "ctrl_random_u" => Tensor::from_array(([1usize], ctrl_u))
                        .map_err(|e| WorkerError::Runtime(format!("ctrl_random_u error: {e}")))?,
                    "audio_random_u" => Tensor::from_array(([1usize, k_cb], audio_u))
                        .map_err(|e| WorkerError::Runtime(format!("audio_random_u error: {e}")))?,
                    "cfg_scale" => Tensor::from_array(([1usize], vec![cfg_scale]))
                        .map_err(|e| WorkerError::Runtime(format!("cfg_scale error: {e}")))?,
                ])
                .map_err(|e| WorkerError::Runtime(format!("local_frame_decode failed: {e}")))?;

            let (_, is_eoa_slice) = dec_out["is_eoa"]
                .try_extract_tensor::<i32>()
                .map_err(|e| WorkerError::Runtime(format!("extract is_eoa failed: {e}")))?;
            let is_eoa = is_eoa_slice.first().copied().unwrap_or(0) != 0;

            let (_, codes_slice) = dec_out["codes"]
                .try_extract_tensor::<i32>()
                .map_err(|e| WorkerError::Runtime(format!("extract codes failed: {e}")))?;
            let frame_codes_i32 = codes_slice[..k_cb].to_vec();
            drop(dec_out);

            for (c, &code) in frame_codes_i32.iter().enumerate() {
                if code >= 0 && (code as usize) < self.codebook_size {
                    seen_mask[c * self.codebook_size + code as usize] = true;
                }
            }

            if tail_left.is_none() && is_eoa {
                tail_left = Some(eoa_extra_frames);
            }
            if matches!(tail_left, Some(0)) || step_idx >= max_frames {
                break;
            }

            generated_codes.extend_from_slice(&frame_codes_i32);
            let n_frames = generated_codes.len() / k_cb;
            if n_frames == 1 || n_frames.is_multiple_of(16) {
                let est_prog = (n_frames as f32 / (max_frames.min(180) as f32)).clamp(0.05, 0.85);
                let _ = notifier.progress(&ProgressNotification {
                    job_id: None,
                    stage: "generating".into(),
                    progress: est_prog,
                    message: None,
                });
            }

            if let Some(left) = &mut tail_left {
                *left = left.saturating_sub(1);
                if *left == 0 {
                    break;
                }
            }

            let mut tiled_codes = Vec::with_capacity(batch * k_cb);
            for _ in 0..batch {
                for &code in &frame_codes_i32 {
                    tiled_codes.push(i64::from(code));
                }
            }
            let pos_val = (v_len + 1 + step_idx) as i64;
            let step_out = self
                .prefix_step
                .run(ort::inputs![
                    "external_embed" => Tensor::from_array(([batch, 1usize, self.d_model], vec![0.0_f32; batch * self.d_model]))
                        .map_err(|e| WorkerError::Runtime(format!("step external_embed error: {e}")))?,
                    "use_external_embed" => Tensor::from_array(([batch, 1usize], vec![false; batch]))
                        .map_err(|e| WorkerError::Runtime(format!("step use_external_embed error: {e}")))?,
                    "frame_codes" => Tensor::from_array(([batch, 1usize, k_cb], tiled_codes))
                        .map_err(|e| WorkerError::Runtime(format!("step frame_codes error: {e}")))?,
                    "new_pos" => Tensor::from_array(([batch, 1usize], vec![pos_val; batch]))
                        .map_err(|e| WorkerError::Runtime(format!("step new_pos error: {e}")))?,
                    "new_valid" => Tensor::from_array(([batch, 1usize], vec![true; batch]))
                        .map_err(|e| WorkerError::Runtime(format!("step new_valid error: {e}")))?,
                    "new_bidirectional" => Tensor::from_array(([batch, 1usize], vec![false; batch]))
                        .map_err(|e| WorkerError::Runtime(format!("step new_bidirectional error: {e}")))?,
                    "packed_kv" => Tensor::from_array((packed_kv_shape.clone(), packed_kv_data))
                        .map_err(|e| WorkerError::Runtime(format!("step packed_kv error: {e}")))?,
                    "past_valid" => Tensor::from_array((full_valid_shape.clone(), full_valid_data))
                        .map_err(|e| WorkerError::Runtime(format!("step past_valid error: {e}")))?,
                    "cross_kv" => Tensor::from_array((cross_shape_vec.clone(), cross_kv_data.clone()))
                        .map_err(|e| WorkerError::Runtime(format!("step cross_kv error: {e}")))?,
                    "text_valid" => Tensor::from_array(([batch, text_len], text_valid_data.clone()))
                        .map_err(|e| WorkerError::Runtime(format!("step text_valid error: {e}")))?,
                ])
                .map_err(|e| WorkerError::Runtime(format!("prefix_step frame {step_idx} failed: {e}")))?;

            hidden = extract_last_hidden(&step_out["hidden"], batch, 1, self.d_model)?;
            let (next_kv_shape, next_kv_slice) = step_out["new_packed_kv"]
                .try_extract_tensor::<f32>()
                .map_err(|e| WorkerError::Runtime(format!("extract step new_packed_kv failed: {e}")))?;
            packed_kv_shape = next_kv_shape.iter().map(|&d| d as usize).collect();
            packed_kv_data = next_kv_slice.to_vec();

            let (next_valid_shape, next_valid_slice) = step_out["full_valid"]
                .try_extract_tensor::<bool>()
                .map_err(|e| WorkerError::Runtime(format!("extract step full_valid failed: {e}")))?;
            full_valid_shape = next_valid_shape.iter().map(|&d| d as usize).collect();
            full_valid_data = next_valid_slice.to_vec();

            step_idx += 1;
        }

        let n_frames = generated_codes.len() / k_cb;
        let mono_audio = if n_frames == 0 {
            Vec::new()
        } else {
            let _ = notifier.progress(&ProgressNotification {
                job_id: None,
                stage: "decoding_audio".into(),
                progress: 0.9,
                message: None,
            });
            let codec_out = self
                .codec_decode_full
                .run(ort::inputs![
                    "audio_codes" => Tensor::from_array(([1usize, n_frames, k_cb], generated_codes))
                        .map_err(|e| WorkerError::Runtime(format!("codec audio_codes error: {e}")))?,
                    "audio_code_lengths" => Tensor::from_array(([1usize], vec![n_frames as i32]))
                        .map_err(|e| WorkerError::Runtime(format!("codec lengths error: {e}")))?,
                ])
                .map_err(|e| WorkerError::Runtime(format!("codec decode_full failed: {e}")))?;

            let (audio_shape, audio_slice) = codec_out["audio"]
                .try_extract_tensor::<f32>()
                .map_err(|e| WorkerError::Runtime(format!("extract codec audio failed: {e}")))?;
            let (_, len_slice) = codec_out["audio_lengths"]
                .try_extract_tensor::<i32>()
                .map_err(|e| WorkerError::Runtime(format!("extract audio_lengths failed: {e}")))?;

            let channels = *audio_shape.get(1).unwrap_or(&1) as usize;
            let total_t = *audio_shape.get(2).unwrap_or(&0) as usize;
            let valid_n = (len_slice.first().copied().unwrap_or(0).max(0) as usize).min(total_t);

            let mut mono = vec![0.0_f32; valid_n];
            if channels > 0 && valid_n > 0 {
                let inv_ch = 1.0 / channels as f32;
                for ch in 0..channels {
                    let ch_off = ch * total_t;
                    for (dst, &src) in mono.iter_mut().zip(&audio_slice[ch_off..ch_off + valid_n]) {
                        *dst += src * inv_ch;
                    }
                }
            }
            mono
        };

        // 4. In-process WSOLA pitch-preserving time-stretch (no ffmpeg subprocess).
        let final_audio = if (req.speed - 1.0).abs() > 1e-3 {
            time_stretch_wsola(&mono_audio, self.sample_rate, req.speed)
        } else {
            mono_audio
        };

        let out_path = Path::new(&req.output_path);
        let duration_sec = write_wav_mono_pcm16(out_path, &final_audio, self.sample_rate)?;
        Ok(SynthesisResult {
            audio_path: req.output_path.clone(),
            sample_rate: self.sample_rate,
            duration_sec,
        })
    }
}

fn extract_last_hidden(
    value: &ort::value::DynValue,
    batch: usize,
    seq_len: usize,
    d_model: usize,
) -> Result<Vec<f32>, WorkerError> {
    let (_, slice) = value
        .try_extract_tensor::<f32>()
        .map_err(|e| WorkerError::Runtime(format!("extract hidden failed: {e}")))?;
    let mut out = Vec::with_capacity(batch * d_model);
    let last_offset = seq_len.saturating_sub(1) * d_model;
    for b in 0..batch {
        let start = b * seq_len * d_model + last_offset;
        out.extend_from_slice(&slice[start..start + d_model]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_vietnamese_nfc_and_whitespace() {
        // Decomposed 'e' + combining circumflex + combining dot below -> precomposed 'ệ'
        let decomposed = "Vie\u{0302}\u{0323}t\t\n  Nam";
        assert_eq!(normalize_zerotts_text(decomposed), "Việt Nam");
    }

    #[test]
    fn xorshift_produces_unit_interval_floats() {
        let mut rng = XorShift64::new(Some(42));
        for _ in 0..64 {
            let v = rng.next_f32();
            assert!((0.0..1.0).contains(&v));
        }
    }
}
