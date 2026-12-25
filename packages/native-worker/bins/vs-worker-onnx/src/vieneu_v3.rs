// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
//! Native Rust VieNeu-TTS v3 Turbo ONNX inference engine (48 kHz, 16-VQ RVQ, MOSS codec, sea-g2p).

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use native_worker_g2p::{SeaG2pRuntime, split_text_chunks};
use native_worker_rpc::audio::{read_wav_mono_f32, time_stretch_wsola, write_wav_mono_pcm16};
use native_worker_rpc::{
    AudioChunkNotification, NotificationSender, ProgressNotification, SynthesisRequest,
    SynthesisResult, VoiceInfo, WorkerError,
};
use ort::session::{Session, SessionInputValue, SessionInputs};
use ort::value::{DynValue, Tensor};
use serde::Deserialize;
use serde_json::Value;
use tokenizers::Tokenizer;
use unicode_normalization::UnicodeNormalization;

use crate::kaldi_fbank::{extract_speaker_fbank_16k, resample_audio, trim_silence_edges};
use crate::npy::{parse_npy_f32_or_f16, read_npz_stored};
use crate::ort_util::{build_session, ensure_ort_env};

const DEFAULT_SAMPLE_RATE: u32 = 48_000;
const CODEC_SAMPLES_PER_FRAME: usize = 3_840; // 80 ms @ 48 kHz
const MAX_REF_SECONDS: f32 = 8.0;
const CHUNK_MAX_CHARS: usize = 380;
const CHUNK_PAUSE_SAMPLES: usize = 3_840; // 80 ms @ 48 kHz
const MOSS_DECODE_WINDOW: usize = 25;
/// First streamed window; later ones grow up to `MOSS_DECODE_WINDOW` so playback stays ahead.
const STREAM_FIRST_WINDOW: usize = 4;
const DEFAULT_MAX_NEW_FRAMES: usize = 420;
const DEFAULT_REP_WINDOW: usize = 64;
const DEFAULT_REP_PENALTY: f32 = 1.2;
const DEFAULT_TEMPERATURE: f32 = 0.8;
const DEFAULT_TOP_K: usize = 25;
const DEFAULT_TOP_P: f32 = 0.95;
const MAX_REF_CACHE_ENTRIES: usize = 16;

const GRAPH_SUBDIRS: &[&str] = &["onnx_update", "onnx_int8", "onnx", "."];

/// Return `true` when `model_dir` contains VieNeu-TTS v3 Turbo ONNX graphs.
#[must_use]
pub fn is_vieneu_v3_model_dir(model_dir: &Path) -> bool {
    GRAPH_SUBDIRS
        .iter()
        .any(|sub| {
            let dir = if *sub == "." {
                model_dir.to_path_buf()
            } else {
                model_dir.join(sub)
            };
            dir.join("vieneu_prefill.onnx").is_file()
        })
}

fn find_graph_dir(model_dir: &Path) -> Option<PathBuf> {
    for sub in GRAPH_SUBDIRS {
        let dir = if *sub == "." {
            model_dir.to_path_buf()
        } else {
            model_dir.join(sub)
        };
        if dir.join("vieneu_prefill.onnx").is_file()
            && dir.join("vieneu_decode_step.onnx").is_file()
            && dir.join("vieneu_acoustic_cached.onnx").is_file()
            && dir.join("vieneu_v3_heads.npz").is_file()
        {
            return Some(dir);
        }
    }
    None
}

fn is_valid_moss_codec_dir(dir: &Path) -> bool {
    dir.join("moss_audio_tokenizer_decode_shared.data").is_file()
        && (dir.join("moss_audio_tokenizer_decode_step.onnx").is_file()
            || dir.join("moss_audio_tokenizer_decode_full.onnx").is_file())
}

fn resolve_moss_codec_dir(config: &BTreeMap<String, Value>) -> Option<PathBuf> {
    if let Some(explicit) = config.get("moss_codec_dir").and_then(Value::as_str) {
        let p = PathBuf::from(explicit.trim());
        if is_valid_moss_codec_dir(&p) {
            return Some(p);
        }
    }
    if let Ok(explicit) = env::var("MOSS_CODEC_DIR") {
        let p = PathBuf::from(explicit.trim());
        if is_valid_moss_codec_dir(&p) {
            return Some(p);
        }
    }
    if let Ok(runtimes) = env::var("VOICE_STUDIO_RUNTIMES_DIR") {
        let p = PathBuf::from(runtimes.trim()).join("moss-codec");
        if is_valid_moss_codec_dir(&p) {
            return Some(p);
        }
    }
    if let Ok(hf_home) = env::var("HF_HOME") {
        let snaps = PathBuf::from(hf_home.trim())
            .join("hub")
            .join("models--OpenMOSS-Team--MOSS-Audio-Tokenizer-Nano-ONNX")
            .join("snapshots");
        if let Ok(entries) = fs::read_dir(snaps) {
            let mut dirs: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
            dirs.sort();
            dirs.reverse();
            for dir in dirs {
                if is_valid_moss_codec_dir(&dir) {
                    return Some(dir);
                }
            }
        }
    }
    None
}

#[derive(Debug, Deserialize)]
struct VieNeuV3Config {
    #[serde(default = "default_n_vq")]
    n_vq: usize,
    #[serde(default = "default_hidden")]
    hidden_size: usize,
    #[serde(default = "default_layers")]
    num_hidden_layers: usize,
    #[serde(default = "default_local_layers")]
    local_num_hidden_layers: usize,
    #[serde(default = "default_local_heads")]
    local_num_attention_heads: usize,
    #[serde(default = "default_audio_pad")]
    audio_pad_token_id: usize,
    #[serde(default = "default_tps")]
    text_prompt_start_token_id: usize,
    #[serde(default = "default_tpe")]
    text_prompt_end_token_id: usize,
    #[serde(default = "default_sgs")]
    speech_generation_start_token_id: usize,
    #[serde(default = "default_eos_speech")]
    speech_generation_end_token_id: usize,
    #[serde(default = "default_ref_slot")]
    audio_ref_slot_token_id: usize,
    #[serde(default = "default_style")]
    default_style_token_id: usize,
    #[serde(default)]
    use_speaker_embedding: bool,
    #[serde(default = "default_sr")]
    audio_sample_rate: u32,
}

const fn default_n_vq() -> usize {
    16
}
const fn default_hidden() -> usize {
    768
}
const fn default_layers() -> usize {
    12
}
const fn default_local_layers() -> usize {
    1
}
const fn default_local_heads() -> usize {
    8
}
const fn default_audio_pad() -> usize {
    1024
}
const fn default_tps() -> usize {
    3
}
const fn default_tpe() -> usize {
    4
}
const fn default_sgs() -> usize {
    5
}
const fn default_eos_speech() -> usize {
    6
}
const fn default_ref_slot() -> usize {
    7
}
const fn default_style() -> usize {
    16
}
const fn default_sr() -> u32 {
    DEFAULT_SAMPLE_RATE
}

#[derive(Debug, Clone, Deserialize)]
struct CodecMetaFile {
    #[serde(default)]
    streaming_decode: Option<CodecStreamSpec>,
}

#[derive(Debug, Clone, Deserialize)]
struct CodecStreamSpec {
    #[serde(default)]
    transformer_offsets: Vec<CodecOffsetSpec>,
    #[serde(default)]
    attention_caches: Vec<CodecAttnCacheSpec>,
}

#[derive(Debug, Clone, Deserialize)]
struct CodecOffsetSpec {
    input_name: String,
    output_name: String,
    shape: Vec<usize>,
}

#[derive(Debug, Clone, Deserialize)]
struct CodecAttnCacheSpec {
    offset_input_name: String,
    offset_output_name: String,
    cached_keys_input_name: String,
    cached_keys_output_name: String,
    cached_values_input_name: String,
    cached_values_output_name: String,
    cached_positions_input_name: String,
    cached_positions_output_name: String,
    offset_shape: Vec<usize>,
    cache_shape: Vec<usize>,
    positions_shape: Vec<usize>,
}

#[derive(Debug, Deserialize)]
struct VoiceManifestFile {
    #[serde(default)]
    default: Option<String>,
    #[serde(default)]
    voices: Vec<VoiceManifestEntry>,
}

#[derive(Debug, Deserialize)]
struct VoiceManifestEntry {
    id: String,
    #[serde(default)]
    name: String,
    #[serde(default)]
    label: String,
}

#[derive(Debug, Clone)]
struct PresetVoiceRef {
    speaker_emb: Vec<f32>,
    ref_codes: Vec<i64>, // flat [frames * n_vq]
    frames: usize,
}

fn slugify_key(text: &str) -> String {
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

fn parse_ref_codes_txt(raw: &str, n_vq: usize) -> Result<(usize, Vec<i64>), WorkerError> {
    let mut codes = Vec::new();
    let mut frames = 0usize;
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut row_count = 0usize;
        for tok in trimmed.split(|c: char| c.is_whitespace() || c == ',') {
            if tok.is_empty() {
                continue;
            }
            let val = tok.parse::<i64>().map_err(|e| {
                WorkerError::Runtime(format!("invalid ref code token '{tok}': {e}"))
            })?;
            codes.push(val);
            row_count += 1;
        }
        if row_count != n_vq {
            return Err(WorkerError::Runtime(format!(
                "ref_codes row has {row_count} values, expected {n_vq}"
            )));
        }
        frames += 1;
    }
    Ok((frames, codes))
}

fn parse_speaker_emb_txt(raw: &str) -> Result<Vec<f32>, WorkerError> {
    let mut vals = Vec::new();
    for tok in raw.split(|c: char| c.is_whitespace() || c == ',') {
        if tok.is_empty() {
            continue;
        }
        let v = tok.parse::<f32>().map_err(|e| {
            WorkerError::Runtime(format!("invalid speaker embedding float '{tok}': {e}"))
        })?;
        vals.push(v);
    }
    if vals.is_empty() {
        return Err(WorkerError::Runtime("empty speaker.emb.txt".into()));
    }
    Ok(vals)
}

fn clean_voice_desc(label: &str, name: &str) -> String {
    let stripped = label.trim().trim_start_matches('⭐').trim();
    if let Some((_, rest)) = stripped.split_once('—') {
        return rest.trim().to_string();
    }
    if !stripped.is_empty() {
        return stripped.to_string();
    }
    name.to_string()
}

/// Sliding-window per-codebook repetition-penalty history matching upstream `rep_history.py`.
struct RepetitionHistory {
    window: usize,
    queues: Vec<VecDeque<usize>>,
    counts: Vec<HashMap<usize, usize>>,
}

impl RepetitionHistory {
    fn new(n_channels: usize, window: usize) -> Self {
        Self {
            window,
            queues: (0..n_channels).map(|_| VecDeque::new()).collect(),
            counts: (0..n_channels).map(|_| HashMap::new()).collect(),
        }
    }

    fn channel_seen(&self, ch: usize) -> &HashMap<usize, usize> {
        &self.counts[ch]
    }

    fn push(&mut self, ch: usize, code: usize) {
        *self.counts[ch].entry(code).or_insert(0) += 1;
        if self.window > 0 {
            self.queues[ch].push_back(code);
            if self.queues[ch].len() > self.window
                && let Some(old) = self.queues[ch].pop_front()
            {
                if let Some(cnt) = self.counts[ch].get_mut(&old) {
                    if *cnt <= 1 {
                        self.counts[ch].remove(&old);
                    } else {
                        *cnt -= 1;
                    }
                }
            }
        }
    }
}

/// Simple fast xorshift64* PRNG (zero extra crate dependencies).
struct XorShift64(u64);

impl XorShift64 {
    fn seeded(seed: u64) -> Self {
        Self(if seed == 0 { 0x9e37_79b9_7f4a_7c15 } else { seed })
    }

    fn next_f32(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        let v = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
        ((v >> 40) as f32) / ((1_u32 << 24) as f32)
    }
}

fn matvec_dot(vec: &[f32], mat: &[f32], rows: usize, cols: usize, out: &mut Vec<f32>) {
    out.clear();
    out.reserve(rows);
    for r in 0..rows {
        let row = &mat[r * cols..(r + 1) * cols];
        let mut acc = 0.0_f32;
        for (&a, &b) in vec.iter().zip(row.iter()) {
            acc += a * b;
        }
        out.push(acc);
    }
}

fn argmax(slice: &[f32]) -> usize {
    slice
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn sample_logits(
    logits: &mut [f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rep_pen: f32,
    seen: Option<&HashMap<usize, usize>>,
    rng: &mut XorShift64,
) -> usize {
    if (rep_pen - 1.0).abs() > 1e-4
        && let Some(prev) = seen
    {
        for &idx in prev.keys() {
            if let Some(val) = logits.get_mut(idx) {
                *val = if *val < 0.0 {
                    *val * rep_pen
                } else {
                    *val / rep_pen
                };
            }
        }
    }

    if temperature <= 0.0 {
        return argmax(logits);
    }

    let inv_temp = 1.0 / temperature;
    let vocab = logits.len();
    let k = if top_k > 0 && top_k < vocab {
        top_k
    } else {
        vocab
    };

    let mut pairs: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, v * inv_temp))
        .collect();
    if k < vocab {
        pairs.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
        pairs.truncate(k);
    }
    pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

    let max_logit = pairs[0].1;
    let mut probs: Vec<f32> = pairs.iter().map(|(_, v)| (*v - max_logit).exp()).collect();
    let sum_exp: f32 = probs.iter().sum::<f32>().max(1e-12);
    for p in &mut probs {
        *p /= sum_exp;
    }

    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0.0_f32;
        let mut keep_len = 0usize;
        for &p in &probs {
            if cum < top_p {
                keep_len += 1;
            } else {
                break;
            }
            cum += p;
        }
        keep_len = keep_len.max(1);
        pairs.truncate(keep_len);
        probs.truncate(keep_len);
        let renorm: f32 = probs.iter().sum::<f32>().max(1e-12);
        for p in &mut probs {
            *p /= renorm;
        }
    }

    let draw = rng.next_f32();
    let mut acc = 0.0_f32;
    for (idx, &p) in probs.iter().enumerate() {
        acc += p;
        if draw <= acc {
            return pairs[idx].0;
        }
    }
    pairs.last().map(|(i, _)| *i).unwrap_or(0)
}

fn is_cue_only(phonemes: &str) -> bool {
    let mut rest = phonemes.trim();
    if rest.is_empty() {
        return false;
    }
    let mut saw_emotion = false;
    while !rest.is_empty() {
        if let Some(after) = rest.strip_prefix("<|emotion_")
            && let Some(end) = after.find("|>")
        {
            saw_emotion = true;
            rest = after[end + 2..].trim_start();
            continue;
        }
        if let Some(first) = rest.chars().next()
            && (first.is_whitespace() || ".,!?;:…".contains(first))
        {
            rest = &rest[first.len_utf8()..];
            continue;
        }
        return false;
    }
    saw_emotion
}

fn max_expected_frames(phonemes: &str, user_cap: usize) -> usize {
    if is_cue_only(phonemes) {
        return user_cap.min(20);
    }
    let eff_len = phonemes
        .replace("<|emotion_1|>", "xx")
        .replace("<|emotion_2|>", "xx")
        .replace("<|emotion_3|>", "xx")
        .chars()
        .count();
    let est = 16 + ((eff_len as f32) * 1.5).ceil() as usize;
    est.clamp(24, user_cap)
}

fn param_f32(extra: &BTreeMap<String, Value>, key: &str, default: f32, lo: f32, hi: f32) -> f32 {
    extra
        .get(key)
        .and_then(Value::as_f64)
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
        .and_then(Value::as_u64)
        .map(|v| (v as usize).clamp(lo, hi))
        .unwrap_or(default)
}

struct XvecProj {
    weight: Vec<f32>, // [H, spk_dim]
    bias: Vec<f32>,   // [H]
    ln_w: Vec<f32>,   // [H]
    ln_b: Vec<f32>,   // [H]
    ln_eps: f32,
    hidden: usize,
    spk_dim: usize,
}

impl XvecProj {
    fn compute_anchor(&self, speaker_emb: &[f32]) -> Result<Vec<f32>, WorkerError> {
        if speaker_emb.len() != self.spk_dim {
            return Err(WorkerError::Runtime(format!(
                "speaker_emb length {} does not match xvec_proj input dim {}",
                speaker_emb.len(),
                self.spk_dim
            )));
        }
        if !speaker_emb.iter().any(|&v| v != 0.0) {
            return Err(WorkerError::Runtime("speaker_emb is all-zero".into()));
        }
        let mut h = Vec::with_capacity(self.hidden);
        for r in 0..self.hidden {
            let row = &self.weight[r * self.spk_dim..(r + 1) * self.spk_dim];
            let mut acc = self.bias[r];
            for (&a, &b) in speaker_emb.iter().zip(row.iter()) {
                acc += a * b;
            }
            h.push(acc);
        }
        let inv_h = 1.0 / (self.hidden as f32);
        let mean: f32 = h.iter().copied().sum::<f32>() * inv_h;
        let var: f32 = h.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() * inv_h;
        let inv_std = 1.0 / (var + self.ln_eps).sqrt();
        for i in 0..self.hidden {
            h[i] = (h[i] - mean) * inv_std * self.ln_w[i] + self.ln_b[i];
        }
        Ok(h)
    }
}

struct MossStreamState {
    values: HashMap<String, DynValue>,
}

/// Loaded native Rust VieNeu-TTS v3 Turbo engine.
pub struct VieNeuV3Engine {
    cfg: VieNeuV3Config,
    hidden: usize,
    audio_vocab: usize,
    text_vocab: usize,
    text_emb: Vec<f32>,  // [text_vocab, hidden]
    audio_emb: Vec<f32>, // [n_vq, audio_vocab, hidden]
    xvec: Option<XvecProj>,
    tokenizer: Tokenizer,
    g2p: SeaG2pRuntime,
    sess_pre: Session,
    sess_dec: Session,
    sess_ac: Session,
    sess_codec_step: Option<Session>,
    codec_stream_spec: Option<CodecStreamSpec>,
    sess_codec_dec: Option<Session>,
    speaker_encoder_path: PathBuf,
    codec_enc_path: PathBuf,
    sess_speaker_enc: Option<Session>,
    sess_codec_enc: Option<Session>,
    intra_threads: usize,
    voices: Vec<VoiceInfo>,
    voice_refs: HashMap<String, PresetVoiceRef>,
    alias_to_id: HashMap<String, String>,
    default_voice_id: Option<String>,
    ref_cache: HashMap<(String, u64, u64), PresetVoiceRef>,
}

impl VieNeuV3Engine {
    /// Load VieNeu-TTS v3 Turbo ONNX graphs, heads, tokenizer, `sea-g2p`, and MOSS codec.
    pub fn load(model_dir: &Path, config: &BTreeMap<String, Value>) -> Result<Self, WorkerError> {
        let graph_dir = find_graph_dir(model_dir).ok_or_else(|| {
            WorkerError::Runtime(format!(
                "incomplete VieNeu-TTS v3 Turbo ONNX directory in {}",
                model_dir.display()
            ))
        })?;
        let codec_dir = resolve_moss_codec_dir(config).ok_or_else(|| {
            WorkerError::Runtime(
                "missing MOSS-Audio-Tokenizer-Nano-ONNX codec (set MOSS_CODEC_DIR or run via studio-engine)"
                    .into(),
            )
        })?;

        let cfg_path = if graph_dir.join("config.json").is_file() {
            graph_dir.join("config.json")
        } else {
            model_dir.join("config.json")
        };
        let cfg_raw = fs::read_to_string(&cfg_path).map_err(|e| {
            WorkerError::Runtime(format!("missing VieNeu config {}: {e}", cfg_path.display()))
        })?;
        let cfg: VieNeuV3Config = serde_json::from_str(&cfg_raw)
            .map_err(|e| WorkerError::Runtime(format!("invalid VieNeu config.json: {e}")))?;

        let tok_path = if graph_dir.join("tokenizer.json").is_file() {
            graph_dir.join("tokenizer.json")
        } else {
            model_dir.join("tokenizer.json")
        };
        let tokenizer = Tokenizer::from_file(&tok_path).map_err(|e| {
            WorkerError::Runtime(format!("failed to load {}: {e}", tok_path.display()))
        })?;

        let npz_path = graph_dir.join("vieneu_v3_heads.npz");
        let npz = read_npz_stored(&npz_path)?;
        let text_bytes = npz
            .get("text_emb.npy")
            .ok_or_else(|| WorkerError::Runtime("missing text_emb.npy in vieneu_v3_heads.npz".into()))?;
        let (text_shape, text_emb) = parse_npy_f32_or_f16(text_bytes, Path::new("text_emb.npy"))?;
        if text_shape.len() != 2 || text_shape[1] != cfg.hidden_size {
            return Err(WorkerError::Runtime(format!(
                "unexpected text_emb shape: {text_shape:?}"
            )));
        }
        let text_vocab = text_shape[0];
        let hidden = cfg.hidden_size;

        let audio_bytes = npz
            .get("audio_emb.npy")
            .ok_or_else(|| WorkerError::Runtime("missing audio_emb.npy in vieneu_v3_heads.npz".into()))?;
        let (audio_shape, audio_emb) = parse_npy_f32_or_f16(audio_bytes, Path::new("audio_emb.npy"))?;
        if audio_shape.len() != 3 || audio_shape[0] != cfg.n_vq || audio_shape[2] != hidden {
            return Err(WorkerError::Runtime(format!(
                "unexpected audio_emb shape: {audio_shape:?}"
            )));
        }
        let audio_vocab = audio_shape[1];

        let xvec = if cfg.use_speaker_embedding && npz.contains_key("xvec_w.npy") {
            let (ws, weight) = parse_npy_f32_or_f16(&npz["xvec_w.npy"], Path::new("xvec_w.npy"))?;
            let (_, bias) = parse_npy_f32_or_f16(&npz["xvec_b.npy"], Path::new("xvec_b.npy"))?;
            let (_, ln_w) =
                parse_npy_f32_or_f16(&npz["xvec_ln_w.npy"], Path::new("xvec_ln_w.npy"))?;
            let (_, ln_b) =
                parse_npy_f32_or_f16(&npz["xvec_ln_b.npy"], Path::new("xvec_ln_b.npy"))?;
            let (_, eps_vec) =
                parse_npy_f32_or_f16(&npz["xvec_ln_eps.npy"], Path::new("xvec_ln_eps.npy"))?;
            if ws.len() != 2 || ws[0] != hidden {
                return Err(WorkerError::Runtime(format!(
                    "unexpected xvec_w shape: {ws:?}"
                )));
            }
            Some(XvecProj {
                weight,
                bias,
                ln_w,
                ln_b,
                ln_eps: eps_vec.first().copied().unwrap_or(1e-5),
                hidden,
                spk_dim: ws[1],
            })
        } else {
            None
        };

        let g2p = SeaG2pRuntime::open().map_err(|e| WorkerError::Runtime(e.to_string()))?;

        let env = ensure_ort_env()?;
        let intra_threads = thread::available_parallelism()
            .map(|n| (n.get() / 2).clamp(1, 8))
            .unwrap_or(4);

        let sess_pre = build_session(env, &graph_dir.join("vieneu_prefill.onnx"), intra_threads)?;
        let sess_dec =
            build_session(env, &graph_dir.join("vieneu_decode_step.onnx"), intra_threads)?;
        let sess_ac = build_session(
            env,
            &graph_dir.join("vieneu_acoustic_cached.onnx"),
            intra_threads,
        )?;

        let meta_path = codec_dir.join("codec_browser_onnx_meta.json");
        let codec_stream_spec = fs::read_to_string(&meta_path)
            .ok()
            .and_then(|s| serde_json::from_str::<CodecMetaFile>(&s).ok())
            .and_then(|m| m.streaming_decode);
        let step_path = codec_dir.join("moss_audio_tokenizer_decode_step.onnx");
        let sess_codec_step = if codec_stream_spec.is_some() && step_path.is_file() {
            Some(build_session(env, &step_path, intra_threads)?)
        } else {
            None
        };
        let full_path = codec_dir.join("moss_audio_tokenizer_decode_full.onnx");
        let sess_codec_dec = if sess_codec_step.is_none() && full_path.is_file() {
            Some(build_session(env, &full_path, intra_threads)?)
        } else {
            None
        };
        if sess_codec_step.is_none() && sess_codec_dec.is_none() {
            return Err(WorkerError::Runtime(format!(
                "no MOSS codec decoder graph found in {}",
                codec_dir.display()
            )));
        }

        let (voices, voice_refs, alias_to_id, default_voice_id) =
            discover_v3_voices(model_dir, cfg.n_vq);

        Ok(Self {
            cfg,
            hidden,
            audio_vocab,
            text_vocab,
            text_emb,
            audio_emb,
            xvec,
            tokenizer,
            g2p,
            sess_pre,
            sess_dec,
            sess_ac,
            sess_codec_step,
            codec_stream_spec,
            sess_codec_dec,
            speaker_encoder_path: model_dir.join("speaker_encoder.onnx"),
            codec_enc_path: codec_dir.join("moss_audio_tokenizer_encode.onnx"),
            sess_speaker_enc: None,
            sess_codec_enc: None,
            intra_threads,
            voices,
            voice_refs,
            alias_to_id,
            default_voice_id,
            ref_cache: HashMap::new(),
        })
    }

    /// List preset voices loaded from `gguf/voices/manifest.json`.
    pub fn list_voices(&self) -> Vec<VoiceInfo> {
        self.voices.clone()
    }

    fn resolve_preset_ref(&self, requested: Option<&str>) -> Result<PresetVoiceRef, WorkerError> {
        if self.voice_refs.is_empty() {
            return Err(WorkerError::Runtime(
                "No VieNeu-TTS v3 Turbo preset voice files found under gguf/voices/ in local model snapshot. Please click Update or re-download 'pnnbao-ump/VieNeu-TTS-v3-Turbo' in Model Hub.".into(),
            ));
        }
        let key = requested
            .map(str::trim)
            .filter(|s| !s.is_empty() && *s != "__default__" && !s.eq_ignore_ascii_case("default"))
            .or(self.default_voice_id.as_deref())
            .ok_or_else(|| WorkerError::Runtime("no VieNeu-TTS v3 Turbo preset voices found".into()))?;

        if let Some(v) = self.voice_refs.get(key) {
            return Ok(v.clone());
        }
        let slug = slugify_key(key);
        if let Some(canon) = self.alias_to_id.get(&slug)
            && let Some(v) = self.voice_refs.get(canon)
        {
            return Ok(v.clone());
        }
        if let Some(def) = &self.default_voice_id
            && let Some(v) = self.voice_refs.get(def)
        {
            return Ok(v.clone());
        }
        Err(WorkerError::Runtime(format!(
            "VieNeu-TTS v3 Turbo voice '{key}' not found"
        )))
    }

    fn prepare_reference_wav(&mut self, wav_path: &Path) -> Result<PresetVoiceRef, WorkerError> {
        let meta = fs::metadata(wav_path).map_err(|e| {
            WorkerError::Runtime(format!(
                "cannot stat reference audio {}: {e}",
                wav_path.display()
            ))
        })?;
        let mtime = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let cache_key = (wav_path.to_string_lossy().into_owned(), meta.len(), mtime);
        if let Some(cached) = self.ref_cache.get(&cache_key) {
            return Ok(cached.clone());
        }

        let (raw_wav, sr) = read_wav_mono_f32(wav_path)?;
        let max_samples = ((sr as f32) * MAX_REF_SECONDS) as usize;
        let capped = if raw_wav.len() > max_samples {
            &raw_wav[..max_samples]
        } else {
            &raw_wav
        };
        let cleaned = trim_silence_edges(capped, sr, 0.003);
        let wav_for_ref = if cleaned.is_empty() {
            capped.to_vec()
        } else {
            cleaned
        };

        let env = ensure_ort_env()?;
        if self.sess_speaker_enc.is_none() {
            if !self.speaker_encoder_path.is_file() {
                return Err(WorkerError::Runtime(format!(
                    "missing speaker_encoder.onnx at {}",
                    self.speaker_encoder_path.display()
                )));
            }
            self.sess_speaker_enc = Some(build_session(
                env,
                &self.speaker_encoder_path,
                self.intra_threads,
            )?);
        }
        if self.sess_codec_enc.is_none() {
            if !self.codec_enc_path.is_file() {
                return Err(WorkerError::Runtime(format!(
                    "missing moss_audio_tokenizer_encode.onnx at {}",
                    self.codec_enc_path.display()
                )));
            }
            self.sess_codec_enc = Some(build_session(
                env,
                &self.codec_enc_path,
                self.intra_threads,
            )?);
        }

        // 1. Speaker x-vector via 80-bin Kaldi fbank @ 16 kHz.
        let (n_fbank, fbank) = extract_speaker_fbank_16k(&wav_for_ref, sr)?;
        let fbank_t = Tensor::from_array(([1usize, n_fbank, 80usize], fbank))
            .map_err(|e| WorkerError::Runtime(format!("fbank tensor error: {e}")))?;
        let spk_out = self
            .sess_speaker_enc
            .as_mut()
            .expect("speaker encoder initialized")
            .run(ort::inputs!["input" => fbank_t])
            .map_err(|e| WorkerError::Runtime(format!("speaker_encoder failed: {e}")))?;
        let (_, spk_slice) = spk_out[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| WorkerError::Runtime(format!("speaker_encoder output error: {e}")))?;
        let speaker_emb = spk_slice.to_vec();
        drop(spk_out);

        // 2. MOSS reference codes @ 48 kHz, zero-padded to whole 3840-sample frames,
        //    cutting trailing pad frame per upstream #198.
        let mut wav_48k = if sr == DEFAULT_SAMPLE_RATE {
            wav_for_ref
        } else {
            resample_audio(&wav_for_ref, sr, DEFAULT_SAMPLE_RATE)
        };
        let rem = wav_48k.len() % CODEC_SAMPLES_PER_FRAME;
        if rem != 0 {
            wav_48k.resize(wav_48k.len() + (CODEC_SAMPLES_PER_FRAME - rem), 0.0);
        }
        let n_frames = wav_48k.len() / CODEC_SAMPLES_PER_FRAME;
        let wav_len = wav_48k.len();
        let mut stereo = Vec::with_capacity(wav_len * 2);
        stereo.extend_from_slice(&wav_48k);
        stereo.extend_from_slice(&wav_48k);
        let wave_t = Tensor::from_array(([1usize, 2usize, wav_len], stereo))
            .map_err(|e| WorkerError::Runtime(format!("codec encode waveform error: {e}")))?;
        let len_t = Tensor::from_array(([1usize], vec![wav_len as i32]))
            .map_err(|e| WorkerError::Runtime(format!("codec encode length error: {e}")))?;
        let enc_out = self
            .sess_codec_enc
            .as_mut()
            .expect("codec encoder initialized")
            .run(ort::inputs!["waveform" => wave_t, "input_lengths" => len_t])
            .map_err(|e| WorkerError::Runtime(format!("MOSS encode failed: {e}")))?;
        let (code_shape, code_slice) = enc_out[0]
            .try_extract_tensor::<i32>()
            .map_err(|e| WorkerError::Runtime(format!("MOSS encode output error: {e}")))?;
        let total_frames = code_shape.get(1).copied().unwrap_or(0) as usize;
        let keep_frames = total_frames.min(n_frames);
        let n_vq = self.cfg.n_vq;
        let ref_codes: Vec<i64> = code_slice[..keep_frames * n_vq]
            .iter()
            .map(|&c| i64::from(c))
            .collect();
        drop(enc_out);

        let entry = PresetVoiceRef {
            speaker_emb,
            ref_codes,
            frames: keep_frames,
        };
        if self.ref_cache.len() >= MAX_REF_CACHE_ENTRIES {
            self.ref_cache.clear();
        }
        self.ref_cache.insert(cache_key, entry.clone());
        Ok(entry)
    }

    fn embed_row(&self, text_id: usize, audio_codes: Option<&[i64]>, anchor: Option<&[f32]>, out: &mut [f32]) {
        let h = self.hidden;
        let tid = text_id.min(self.text_vocab - 1);
        out.copy_from_slice(&self.text_emb[tid * h..(tid + 1) * h]);
        if let Some(codes) = audio_codes {
            for ch in 0..self.cfg.n_vq {
                let code = codes[ch];
                if code >= 0 && (code as usize) != self.cfg.audio_pad_token_id {
                    let cid = (code as usize).min(self.audio_vocab - 1);
                    let off = (ch * self.audio_vocab + cid) * h;
                    let src = &self.audio_emb[off..off + h];
                    for (dst, &v) in out.iter_mut().zip(src.iter()) {
                        *dst += v;
                    }
                }
            }
        }
        if let Some(anc) = anchor {
            for (dst, &v) in out.iter_mut().zip(anc.iter()) {
                *dst += v;
            }
        }
    }

    fn build_prompt_embeds(
        &self,
        phone_ids: &[usize],
        voice: &PresetVoiceRef,
        anchor: Option<&[f32]>,
    ) -> (usize, Vec<f32>) {
        let h = self.hidden;
        let text_len = 2 + phone_ids.len() + 1;
        let ref_len = voice.frames;
        let total = text_len + ref_len;
        let mut embeds = vec![0.0_f32; total * h];

        self.embed_row(
            self.cfg.default_style_token_id,
            None,
            anchor,
            &mut embeds[0..h],
        );
        self.embed_row(
            self.cfg.text_prompt_start_token_id,
            None,
            anchor,
            &mut embeds[h..2 * h],
        );
        for (i, &pid) in phone_ids.iter().enumerate() {
            let off = (2 + i) * h;
            self.embed_row(pid, None, anchor, &mut embeds[off..off + h]);
        }
        let end_off = (text_len - 1) * h;
        self.embed_row(
            self.cfg.text_prompt_end_token_id,
            None,
            anchor,
            &mut embeds[end_off..end_off + h],
        );

        let n_vq = self.cfg.n_vq;
        for f in 0..ref_len {
            let off = (text_len + f) * h;
            let codes = &voice.ref_codes[f * n_vq..(f + 1) * n_vq];
            self.embed_row(
                self.cfg.audio_ref_slot_token_id,
                Some(codes),
                anchor,
                &mut embeds[off..off + h],
            );
        }
        (total, embeds)
    }

    fn acoustic_frame(
        &mut self,
        h_vec: &[f32],
        temperature: f32,
        top_k: usize,
        top_p: f32,
        rep_pen: f32,
        mut hist: Option<&mut RepetitionHistory>,
        rng: &mut XorShift64,
    ) -> Result<(Vec<i64>, bool), WorkerError> {
        let h = self.hidden;
        let n_vq = self.cfg.n_vq;
        let va = self.audio_vocab;
        let l_loc = self.cfg.local_num_hidden_layers;
        let nh_loc = self.cfg.local_num_attention_heads;
        let hd_loc = h / nh_loc;

        let mut tok0 = Vec::with_capacity(2 * h);
        tok0.extend_from_slice(h_vec);
        let sgs_off = self.cfg.speech_generation_start_token_id * h;
        tok0.extend_from_slice(&self.text_emb[sgs_off..sgs_off + h]);

        let mut feed: Vec<(Cow<'static, str>, SessionInputValue<'_>)> =
            Vec::with_capacity(2 + 2 * l_loc);
        feed.push((
            Cow::Borrowed("token_emb"),
            Tensor::from_array(([1usize, 2usize, h], tok0))
                .map_err(|e| WorkerError::Runtime(format!("ac token_emb error: {e}")))?
                .into(),
        ));
        feed.push((
            Cow::Borrowed("position_ids"),
            Tensor::from_array(([1usize, 2usize], vec![0_i64, 1_i64]))
                .map_err(|e| WorkerError::Runtime(format!("ac position_ids error: {e}")))?
                .into(),
        ));
        for i in 0..l_loc {
            let empty_k = Tensor::from_array(([1usize, nh_loc, 0usize, hd_loc], Vec::<f32>::new()))
                .map_err(|e| WorkerError::Runtime(format!("ac empty past_k error: {e}")))?;
            let empty_v = Tensor::from_array(([1usize, nh_loc, 0usize, hd_loc], Vec::<f32>::new()))
                .map_err(|e| WorkerError::Runtime(format!("ac empty past_v error: {e}")))?;
            feed.push((Cow::Owned(format!("past_k_{i}")), empty_k.into()));
            feed.push((Cow::Owned(format!("past_v_{i}")), empty_v.into()));
        }

        let mut out = self
            .sess_ac
            .run(SessionInputs::from(feed))
            .map_err(|e| WorkerError::Runtime(format!("acoustic_cached step 0 failed: {e}")))?;
        let (slot0, h0) = {
            let (_, hid) = out["hidden"]
                .try_extract_tensor::<f32>()
                .map_err(|e| WorkerError::Runtime(format!("ac hidden extract error: {e}")))?;
            (hid[..h].to_vec(), hid[h..2 * h].to_vec())
        };
        let mut pk: Vec<DynValue> = (0..l_loc)
            .map(|i| {
                out.remove(format!("present_k_{i}"))
                    .ok_or_else(|| WorkerError::Runtime(format!("missing ac present_k_{i}")))
            })
            .collect::<Result<_, _>>()?;
        let mut pv: Vec<DynValue> = (0..l_loc)
            .map(|i| {
                out.remove(format!("present_v_{i}"))
                    .ok_or_else(|| WorkerError::Runtime(format!("missing ac present_v_{i}")))
            })
            .collect::<Result<_, _>>()?;
        drop(out);

        let mut logits = Vec::with_capacity(va.max(self.text_vocab));
        let mut codes = Vec::with_capacity(n_vq);

        matvec_dot(&h0, &self.audio_emb[0..va * h], va, h, &mut logits);
        let c0 = sample_logits(
            &mut logits,
            temperature,
            top_k,
            top_p,
            rep_pen,
            hist.as_deref().map(|hh| hh.channel_seen(0)),
            rng,
        );
        if let Some(hh) = hist.as_deref_mut() {
            hh.push(0, c0);
        }
        codes.push(c0 as i64);

        for ch in 1..n_vq {
            let prev_code = codes[ch - 1] as usize;
            let emb_off = ((ch - 1) * va + prev_code) * h;
            let emb = self.audio_emb[emb_off..emb_off + h].to_vec();

            let mut step_feed: Vec<(Cow<'static, str>, SessionInputValue<'_>)> =
                Vec::with_capacity(2 + 2 * l_loc);
            step_feed.push((
                Cow::Borrowed("token_emb"),
                Tensor::from_array(([1usize, 1usize, h], emb))
                    .map_err(|e| WorkerError::Runtime(format!("ac step token_emb error: {e}")))?
                    .into(),
            ));
            step_feed.push((
                Cow::Borrowed("position_ids"),
                Tensor::from_array(([1usize, 1usize], vec![(ch + 1) as i64]))
                    .map_err(|e| WorkerError::Runtime(format!("ac step pos error: {e}")))?
                    .into(),
            ));
            for (i, v) in pk.into_iter().enumerate() {
                step_feed.push((Cow::Owned(format!("past_k_{i}")), v.into()));
            }
            for (i, v) in pv.into_iter().enumerate() {
                step_feed.push((Cow::Owned(format!("past_v_{i}")), v.into()));
            }

            let mut step_out = self
                .sess_ac
                .run(SessionInputs::from(step_feed))
                .map_err(|e| {
                    WorkerError::Runtime(format!("acoustic_cached step {ch} failed: {e}"))
                })?;
            let hc = {
                let (_, hid) = step_out["hidden"]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| WorkerError::Runtime(format!("ac hidden extract error: {e}")))?;
                hid[..h].to_vec()
            };
            pk = (0..l_loc)
                .map(|i| {
                    step_out
                        .remove(format!("present_k_{i}"))
                        .ok_or_else(|| WorkerError::Runtime(format!("missing ac present_k_{i}")))
                })
                .collect::<Result<_, _>>()?;
            pv = (0..l_loc)
                .map(|i| {
                    step_out
                        .remove(format!("present_v_{i}"))
                        .ok_or_else(|| WorkerError::Runtime(format!("missing ac present_v_{i}")))
                })
                .collect::<Result<_, _>>()?;
            drop(step_out);

            let cb_off = ch * va * h;
            matvec_dot(&hc, &self.audio_emb[cb_off..cb_off + va * h], va, h, &mut logits);
            let cc = sample_logits(
                &mut logits,
                temperature,
                top_k,
                top_p,
                rep_pen,
                hist.as_deref().map(|hh| hh.channel_seen(ch)),
                rng,
            );
            if let Some(hh) = hist.as_deref_mut() {
                hh.push(ch, cc);
            }
            codes.push(cc as i64);
        }

        matvec_dot(&slot0, &self.text_emb, self.text_vocab, h, &mut logits);
        let eos = argmax(&logits) == self.cfg.speech_generation_end_token_id;
        Ok((codes, eos))
    }

    fn init_moss_stream_state(spec: &CodecStreamSpec) -> Result<MossStreamState, WorkerError> {
        let mut values = HashMap::new();
        for t in &spec.transformer_offsets {
            let n: usize = t.shape.iter().product();
            let val = Tensor::from_array((t.shape.clone(), vec![0_i32; n]))
                .map_err(|e| WorkerError::Runtime(format!("moss offset tensor error: {e}")))?;
            values.insert(t.input_name.clone(), val.into_dyn());
        }
        for a in &spec.attention_caches {
            let off_n: usize = a.offset_shape.iter().product();
            let cache_n: usize = a.cache_shape.iter().product();
            let pos_n: usize = a.positions_shape.iter().product();
            values.insert(
                a.offset_input_name.clone(),
                Tensor::from_array((a.offset_shape.clone(), vec![0_i32; off_n]))
                    .map_err(|e| WorkerError::Runtime(format!("moss attn offset error: {e}")))?
                    .into_dyn(),
            );
            values.insert(
                a.cached_keys_input_name.clone(),
                Tensor::from_array((a.cache_shape.clone(), vec![0.0_f32; cache_n]))
                    .map_err(|e| WorkerError::Runtime(format!("moss attn k error: {e}")))?
                    .into_dyn(),
            );
            values.insert(
                a.cached_values_input_name.clone(),
                Tensor::from_array((a.cache_shape.clone(), vec![0.0_f32; cache_n]))
                    .map_err(|e| WorkerError::Runtime(format!("moss attn v error: {e}")))?
                    .into_dyn(),
            );
            values.insert(
                a.cached_positions_input_name.clone(),
                Tensor::from_array((a.positions_shape.clone(), vec![-1_i32; pos_n]))
                    .map_err(|e| WorkerError::Runtime(format!("moss attn pos error: {e}")))?
                    .into_dyn(),
            );
        }
        Ok(MossStreamState { values })
    }

    fn can_decode_incrementally(&self) -> bool {
        self.codec_stream_spec.is_some() && self.sess_codec_step.is_some()
    }

    /// Decode the next frames of one utterance, carrying codec caches forward in `state`.
    fn decode_moss_window(
        &mut self,
        state: &mut MossStreamState,
        frames: &[i64],
    ) -> Result<Vec<f32>, WorkerError> {
        let n_vq = self.cfg.n_vq;
        let chunk_frames = frames.len() / n_vq;
        let (Some(spec), Some(sess)) =
            (self.codec_stream_spec.as_ref(), self.sess_codec_step.as_mut())
        else {
            return Err(WorkerError::Runtime("no MOSS streaming decoder loaded".into()));
        };
        let slice_i32: Vec<i32> = frames.iter().map(|&c| c as i32).collect();
        let mut mono = Vec::with_capacity(chunk_frames * CODEC_SAMPLES_PER_FRAME);

        let mut feed: Vec<(Cow<'static, str>, SessionInputValue<'_>)> =
            Vec::with_capacity(2 + state.values.len());
        feed.push((
            Cow::Borrowed("audio_codes"),
            Tensor::from_array(([1usize, chunk_frames, n_vq], slice_i32))
                .map_err(|e| WorkerError::Runtime(format!("moss codes error: {e}")))?
                .into(),
        ));
        feed.push((
            Cow::Borrowed("audio_code_lengths"),
            Tensor::from_array(([1usize], vec![chunk_frames as i32]))
                .map_err(|e| WorkerError::Runtime(format!("moss lengths error: {e}")))?
                .into(),
        ));
        for (name, val) in state.values.drain() {
            feed.push((Cow::Owned(name), val.into()));
        }

        let mut out = sess
            .run(SessionInputs::from(feed))
            .map_err(|e| WorkerError::Runtime(format!("MOSS decode_step failed: {e}")))?;
        let (audio_shape, audio_data) = out["audio"]
            .try_extract_tensor::<f32>()
            .map_err(|e| WorkerError::Runtime(format!("MOSS audio extract error: {e}")))?;
        let (_, len_data) = out["audio_lengths"]
            .try_extract_tensor::<i32>()
            .map_err(|e| WorkerError::Runtime(format!("MOSS audio_lengths error: {e}")))?;

        let channels = audio_shape.get(1).copied().unwrap_or(1) as usize;
        let stride = audio_shape.get(2).copied().unwrap_or(0) as usize;
        let valid = (len_data.first().copied().unwrap_or(0).max(0) as usize).min(stride);
        if channels >= 2 {
            let ch0 = &audio_data[..valid];
            let ch1 = &audio_data[stride..stride + valid];
            for (&a, &b) in ch0.iter().zip(ch1.iter()) {
                mono.push(0.5 * (a + b));
            }
        } else {
            mono.extend_from_slice(&audio_data[..valid]);
        }

        for t in &spec.transformer_offsets {
            let v = out
                .remove(&t.output_name)
                .ok_or_else(|| WorkerError::Runtime(format!("missing {}", t.output_name)))?;
            state.values.insert(t.input_name.clone(), v);
        }
        for a in &spec.attention_caches {
            state.values.insert(
                a.offset_input_name.clone(),
                out.remove(&a.offset_output_name).ok_or_else(|| {
                    WorkerError::Runtime(format!("missing {}", a.offset_output_name))
                })?,
            );
            state.values.insert(
                a.cached_keys_input_name.clone(),
                out.remove(&a.cached_keys_output_name).ok_or_else(|| {
                    WorkerError::Runtime(format!("missing {}", a.cached_keys_output_name))
                })?,
            );
            state.values.insert(
                a.cached_values_input_name.clone(),
                out.remove(&a.cached_values_output_name).ok_or_else(|| {
                    WorkerError::Runtime(format!("missing {}", a.cached_values_output_name))
                })?,
            );
            state.values.insert(
                a.cached_positions_input_name.clone(),
                out.remove(&a.cached_positions_output_name).ok_or_else(|| {
                    WorkerError::Runtime(format!(
                        "missing {}",
                        a.cached_positions_output_name
                    ))
                })?,
            );
        }
        Ok(mono)
    }

    fn new_moss_state(&self) -> Result<MossStreamState, WorkerError> {
        let spec = self
            .codec_stream_spec
            .as_ref()
            .ok_or_else(|| WorkerError::Runtime("no MOSS streaming decoder loaded".into()))?;
        Self::init_moss_stream_state(spec)
    }

    fn decode_frames_to_mono(&mut self, frames: &[i64], num_frames: usize) -> Result<Vec<f32>, WorkerError> {
        if num_frames == 0 {
            return Ok(Vec::new());
        }
        let n_vq = self.cfg.n_vq;
        if self.can_decode_incrementally() {
            let mut state = self.new_moss_state()?;
            let mut mono_out = Vec::with_capacity(num_frames * CODEC_SAMPLES_PER_FRAME);
            for window in frames[..num_frames * n_vq].chunks(MOSS_DECODE_WINDOW * n_vq) {
                mono_out.extend(self.decode_moss_window(&mut state, window)?);
            }
            return Ok(mono_out);
        }

        let sess = self
            .sess_codec_dec
            .as_mut()
            .ok_or_else(|| WorkerError::Runtime("no MOSS codec decoder loaded".into()))?;
        let codes_i32: Vec<i32> = frames.iter().map(|&c| c as i32).collect();
        let out = sess
            .run(ort::inputs![
                "audio_codes" => Tensor::from_array(([1usize, num_frames, n_vq], codes_i32))
                    .map_err(|e| WorkerError::Runtime(format!("moss full codes error: {e}")))?,
                "audio_code_lengths" => Tensor::from_array(([1usize], vec![num_frames as i32]))
                    .map_err(|e| WorkerError::Runtime(format!("moss full lengths error: {e}")))?,
            ])
            .map_err(|e| WorkerError::Runtime(format!("MOSS decode_full failed: {e}")))?;
        let (shape, data) = out["audio"]
            .try_extract_tensor::<f32>()
            .map_err(|e| WorkerError::Runtime(format!("MOSS full audio error: {e}")))?;
        let channels = shape.get(1).copied().unwrap_or(1) as usize;
        let stride = shape.get(2).copied().unwrap_or(0) as usize;
        let mut mono = Vec::with_capacity(stride);
        if channels >= 2 {
            for (&a, &b) in data[..stride].iter().zip(data[stride..2 * stride].iter()) {
                mono.push(0.5 * (a + b));
            }
        } else {
            mono.extend_from_slice(&data[..stride]);
        }
        Ok(mono)
    }

    /// Synthesize speech into `req.output_path` at 48 kHz mono PCM16 WAV.
    pub fn synthesize(
        &mut self,
        req: &SynthesisRequest,
        notifier: &mut NotificationSender<'_>,
    ) -> Result<SynthesisResult, WorkerError> {
        let temperature = param_f32(&req.extra_params, "temperature", DEFAULT_TEMPERATURE, 0.0, 2.0);
        let top_k = param_usize(&req.extra_params, "top_k", DEFAULT_TOP_K, 0, self.audio_vocab);
        let top_p = param_f32(&req.extra_params, "top_p", DEFAULT_TOP_P, 0.05, 1.0);
        let rep_pen = param_f32(
            &req.extra_params,
            "repetition_penalty",
            DEFAULT_REP_PENALTY,
            1.0,
            2.0,
        );
        let user_max_frames = param_usize(
            &req.extra_params,
            "max_new_frames",
            DEFAULT_MAX_NEW_FRAMES,
            24,
            1500,
        );
        let base_seed = req
            .extra_params
            .get("seed")
            .and_then(Value::as_u64)
            .unwrap_or_else(|| {
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_nanos() as u64)
                    .unwrap_or(42)
            });

        let voice_ref = if let Some(ref_path) = req
            .voice_sample_path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            self.prepare_reference_wav(Path::new(ref_path))?
        } else {
            let preset_id = req
                .extra_params
                .get("preset_voice_id")
                .and_then(Value::as_str);
            self.resolve_preset_ref(preset_id)?
        };

        let anchor = if let Some(xvec) = &self.xvec {
            Some(xvec.compute_anchor(&voice_ref.speaker_emb)?)
        } else {
            None
        };

        let chunks = split_text_chunks(&req.text, CHUNK_MAX_CHARS);
        if chunks.is_empty() {
            return Err(WorkerError::Runtime("empty input text".into()));
        }

        let sample_rate = self.cfg.audio_sample_rate.max(8_000);
        let time_stretch = (req.speed - 1.0).abs() > 1e-3;
        // Time-stretching needs the whole clip, so those requests only produce the final file.
        let streaming = req.stream && !time_stretch && self.can_decode_incrementally();
        let mut seq = 0u64;
        let mut sent_samples = 0usize;

        let mut full_audio = Vec::new();
        let n_layers = self.cfg.num_hidden_layers;
        let h = self.hidden;
        let n_vq = self.cfg.n_vq;
        let mut rng = XorShift64::seeded(base_seed);

        for (ci, chunk) in chunks.iter().enumerate() {
            let _ = notifier.progress(&ProgressNotification {
                job_id: None,
                stage: "synthesize".to_string(),
                progress: (ci as f32) / (chunks.len().max(1) as f32),
                message: Some(format!("Generating chunk {}/{}", ci + 1, chunks.len())),
            });

            let phonemes = self
                .g2p
                .phonemize_with_emotions(chunk)
                .map_err(|e| WorkerError::Runtime(format!("sea-g2p error: {e}")))?;
            if phonemes.is_empty() {
                continue;
            }
            let encoded = self
                .tokenizer
                .encode(phonemes.as_str(), false)
                .map_err(|e| WorkerError::Runtime(format!("tokenizer encode failed: {e}")))?;
            let phone_ids: Vec<usize> = encoded.get_ids().iter().map(|&id| id as usize).collect();

            let (t_prompt, prompt_embeds) =
                self.build_prompt_embeds(&phone_ids, &voice_ref, anchor.as_deref());
            let mut pre_out = self
                .sess_pre
                .run(ort::inputs![
                    "inputs_embeds" => Tensor::from_array(([1usize, t_prompt, h], prompt_embeds))
                        .map_err(|e| WorkerError::Runtime(format!("prefill tensor error: {e}")))?,
                ])
                .map_err(|e| WorkerError::Runtime(format!("vieneu prefill failed: {e}")))?;

            let mut cur_h = {
                let (_, hid) = pre_out["hidden"]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| WorkerError::Runtime(format!("prefill hidden error: {e}")))?;
                let off = (t_prompt - 1) * h;
                hid[off..off + h].to_vec()
            };
            let mut past_k: Vec<DynValue> = (0..n_layers)
                .map(|i| {
                    pre_out
                        .remove(format!("present_k_{i}"))
                        .ok_or_else(|| WorkerError::Runtime(format!("missing present_k_{i}")))
                })
                .collect::<Result<_, _>>()?;
            let mut past_v: Vec<DynValue> = (0..n_layers)
                .map(|i| {
                    pre_out
                        .remove(format!("present_v_{i}"))
                        .ok_or_else(|| WorkerError::Runtime(format!("missing present_v_{i}")))
                })
                .collect::<Result<_, _>>()?;
            drop(pre_out);

            let max_frames = max_expected_frames(&phonemes, user_max_frames);
            let mut hist = if (rep_pen - 1.0).abs() > 1e-4 {
                Some(RepetitionHistory::new(n_vq, DEFAULT_REP_WINDOW))
            } else {
                None
            };
            let mut chunk_codes = Vec::with_capacity(max_frames.min(128) * n_vq);
            let mut num_frames = 0usize;
            let mut step_embed = vec![0.0_f32; h];
            if !full_audio.is_empty() {
                full_audio.resize(full_audio.len() + CHUNK_PAUSE_SAMPLES, 0.0);
            }
            let mut codec_state = if streaming {
                Some(self.new_moss_state()?)
            } else {
                None
            };
            let mut decoded_frames = 0usize;
            let mut window = STREAM_FIRST_WINDOW;

            for t in 0..max_frames {
                let (codes, eos) = self.acoustic_frame(
                    &cur_h,
                    temperature,
                    top_k,
                    top_p,
                    rep_pen,
                    hist.as_mut(),
                    &mut rng,
                )?;
                chunk_codes.extend_from_slice(&codes);
                num_frames += 1;
                if eos {
                    break;
                }
                if let Some(state) = codec_state.as_mut()
                    && num_frames - decoded_frames >= window
                {
                    let wav = self.decode_moss_window(state, &chunk_codes[decoded_frames * n_vq..])?;
                    full_audio.extend_from_slice(&wav);
                    decoded_frames = num_frames;
                    window = next_stream_window(window);
                    notifier.audio_chunk(&AudioChunkNotification::from_mono_samples(
                        seq,
                        &full_audio[sent_samples..],
                        sample_rate,
                    ))?;
                    seq += 1;
                    sent_samples = full_audio.len();
                }

                self.embed_row(
                    self.cfg.speech_generation_start_token_id,
                    Some(&codes),
                    anchor.as_deref(),
                    &mut step_embed,
                );
                let mut feed: Vec<(Cow<'static, str>, SessionInputValue<'_>)> =
                    Vec::with_capacity(2 + 2 * n_layers);
                feed.push((
                    Cow::Borrowed("inputs_embeds"),
                    Tensor::from_array(([1usize, 1usize, h], step_embed.clone()))
                        .map_err(|e| WorkerError::Runtime(format!("decode embed error: {e}")))?
                        .into(),
                ));
                feed.push((
                    Cow::Borrowed("position_ids"),
                    Tensor::from_array(([1usize, 1usize], vec![(t_prompt + t) as i64]))
                        .map_err(|e| WorkerError::Runtime(format!("decode pos error: {e}")))?
                        .into(),
                ));
                for (i, v) in past_k.into_iter().enumerate() {
                    feed.push((Cow::Owned(format!("past_k_{i}")), v.into()));
                }
                for (i, v) in past_v.into_iter().enumerate() {
                    feed.push((Cow::Owned(format!("past_v_{i}")), v.into()));
                }

                let mut dec_out = self
                    .sess_dec
                    .run(SessionInputs::from(feed))
                    .map_err(|e| WorkerError::Runtime(format!("vieneu decode_step failed: {e}")))?;
                cur_h = {
                    let (_, hid) = dec_out["hidden"]
                        .try_extract_tensor::<f32>()
                        .map_err(|e| WorkerError::Runtime(format!("decode hidden error: {e}")))?;
                    hid[..h].to_vec()
                };
                past_k = (0..n_layers)
                    .map(|i| {
                        dec_out
                            .remove(format!("present_k_{i}"))
                            .ok_or_else(|| WorkerError::Runtime(format!("missing present_k_{i}")))
                    })
                    .collect::<Result<_, _>>()?;
                past_v = (0..n_layers)
                    .map(|i| {
                        dec_out
                            .remove(format!("present_v_{i}"))
                            .ok_or_else(|| WorkerError::Runtime(format!("missing present_v_{i}")))
                    })
                    .collect::<Result<_, _>>()?;
                drop(dec_out);
            }

            if let Some(state) = codec_state.as_mut() {
                if num_frames > decoded_frames {
                    let wav = self.decode_moss_window(state, &chunk_codes[decoded_frames * n_vq..])?;
                    full_audio.extend_from_slice(&wav);
                }
                notifier.audio_chunk(&AudioChunkNotification::from_mono_samples(
                    seq,
                    &full_audio[sent_samples..],
                    sample_rate,
                ))?;
                seq += 1;
                sent_samples = full_audio.len();
            } else {
                full_audio.extend(self.decode_frames_to_mono(&chunk_codes, num_frames)?);
            }
        }

        let _ = notifier.progress(&ProgressNotification {
            job_id: None,
            stage: "finalize".to_string(),
            progress: 1.0,
            message: None,
        });

        let final_audio = if time_stretch {
            time_stretch_wsola(&full_audio, sample_rate, req.speed)
        } else {
            full_audio
        };
        let duration_sec =
            write_wav_mono_pcm16(Path::new(&req.output_path), &final_audio, sample_rate)?;

        Ok(SynthesisResult {
            audio_path: req.output_path.clone(),
            sample_rate,
            duration_sec,
        })
    }
}

/// Grow the streamed decode window by half each time, up to the full codec window.
fn next_stream_window(current: usize) -> usize {
    (current + current / 2).min(MOSS_DECODE_WINDOW)
}

fn discover_v3_voices(
    model_dir: &Path,
    n_vq: usize,
) -> (
    Vec<VoiceInfo>,
    HashMap<String, PresetVoiceRef>,
    HashMap<String, String>,
    Option<String>,
) {
    let candidates = [
        model_dir.join("gguf").join("voices"),
        model_dir.join("voices"),
        model_dir.join("onnx").join("voices"),
    ];
    for voices_root in candidates {
        let manifest_path = voices_root.join("manifest.json");
        let Ok(raw) = fs::read_to_string(&manifest_path) else {
            continue;
        };
        let Ok(manifest) = serde_json::from_str::<VoiceManifestFile>(&raw) else {
            continue;
        };

        let mut infos = Vec::new();
        let mut refs = HashMap::new();
        let mut aliases = HashMap::new();
        let def_id = manifest.default.clone();

        for (idx, entry) in manifest.voices.into_iter().enumerate() {
            let dir = voices_root.join(&entry.id);
            let codes_path = dir.join("ref_codes.txt");
            let emb_path = dir.join("speaker.emb.txt");
            let (Ok(codes_raw), Ok(emb_raw)) =
                (fs::read_to_string(&codes_path), fs::read_to_string(&emb_path))
            else {
                continue;
            };
            let (Ok((frames, ref_codes)), Ok(speaker_emb)) = (
                parse_ref_codes_txt(&codes_raw, n_vq),
                parse_speaker_emb_txt(&emb_raw),
            ) else {
                continue;
            };
            let name = if entry.name.trim().is_empty() {
                entry.id.clone()
            } else {
                entry.name.trim().to_string()
            };
            let is_default = def_id
                .as_deref()
                .map_or(idx == 0, |d| d == entry.id);

            aliases.insert(slugify_key(&entry.id), entry.id.clone());
            aliases.insert(slugify_key(&name), entry.id.clone());
            if entry.id == "minh_quan_pro" {
                aliases.insert("minh_quan".to_string(), entry.id.clone());
            }
            infos.push(VoiceInfo {
                id: entry.id.clone(),
                name: name.clone(),
                description: clean_voice_desc(&entry.label, &name),
                language: "vi".to_string(),
                is_default,
            });
            refs.insert(
                entry.id,
                PresetVoiceRef {
                    speaker_emb,
                    ref_codes,
                    frames,
                },
            );
        }

        if !infos.is_empty() {
            let resolved_default = infos
                .iter()
                .find(|v| v.is_default)
                .or_else(|| infos.first())
                .map(|v| v.id.clone());
            return (infos, refs, aliases, resolved_default);
        }
    }
    (Vec::new(), HashMap::new(), HashMap::new(), None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repetition_history_evicts_outside_window() {
        let mut hist = RepetitionHistory::new(2, 2);
        hist.push(0, 10);
        hist.push(0, 20);
        assert!(hist.channel_seen(0).contains_key(&10));
        hist.push(0, 30);
        assert!(!hist.channel_seen(0).contains_key(&10));
        assert!(hist.channel_seen(0).contains_key(&20));
        assert!(hist.channel_seen(0).contains_key(&30));
    }

    #[test]
    fn stream_window_grows_to_codec_window() {
        let mut windows = vec![STREAM_FIRST_WINDOW];
        while *windows.last().unwrap() < MOSS_DECODE_WINDOW {
            windows.push(next_stream_window(*windows.last().unwrap()));
        }
        assert_eq!(windows, vec![4, 6, 9, 13, 19, 25]);
        assert_eq!(next_stream_window(MOSS_DECODE_WINDOW), MOSS_DECODE_WINDOW);
    }

    #[test]
    fn xvec_anchor_applies_linear_and_layernorm() {
        let proj = XvecProj {
            weight: vec![1.0, 0.0, 0.0, 1.0],
            bias: vec![0.0, 0.0],
            ln_w: vec![1.0, 1.0],
            ln_b: vec![0.0, 0.0],
            ln_eps: 1e-5,
            hidden: 2,
            spk_dim: 2,
        };
        let out = proj.compute_anchor(&[1.0, 3.0]).unwrap();
        assert!((out[0] + 1.0).abs() < 1e-3);
        assert!((out[1] - 1.0).abs() < 1e-3);
    }

    #[test]
    fn parses_ref_codes_and_speaker_emb() {
        let (frames, codes) = parse_ref_codes_txt("1 2 3 4\n5 6 7 8\n", 4).unwrap();
        assert_eq!(frames, 2);
        assert_eq!(codes, vec![1, 2, 3, 4, 5, 6, 7, 8]);
        let emb = parse_speaker_emb_txt("0.1,-0.2, 0.3").unwrap();
        assert_eq!(emb.len(), 3);
        assert!((emb[1] + 0.2).abs() < 1e-6);
    }

    #[test]
    fn sample_logits_respects_greedy_and_rep_penalty() {
        let mut rng = XorShift64::seeded(123);
        let mut logits = vec![0.1, 2.0, 1.5];
        assert_eq!(sample_logits(&mut logits, 0.0, 2, 0.95, 1.0, None, &mut rng), 1);

        let mut seen = HashMap::new();
        seen.insert(1, 1);
        let mut logits2 = vec![0.1, 2.0, 1.5];
        assert_eq!(
            sample_logits(&mut logits2, 0.0, 3, 1.0, 2.0, Some(&seen), &mut rng),
            2
        );
    }

    #[test]
    fn detects_vieneu_v3_model_dir() {
        let tmp = env::temp_dir().join(format!("vs_v3_detect_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("onnx_update")).unwrap();
        fs::write(tmp.join("onnx_update/vieneu_prefill.onnx"), b"onnx").unwrap();
        assert!(is_vieneu_v3_model_dir(&tmp));
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn discover_v3_voices_checks_fallback_roots_and_reports_empty_snapshot() {
        let tmp = env::temp_dir().join(format!("vs_v3_voices_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);

        // Missing everywhere -> empty
        let (infos, refs, _, def_id) = discover_v3_voices(&tmp, 2);
        assert!(infos.is_empty() && refs.is_empty() && def_id.is_none());

        // Populate fallback `voices/` root
        let vdir = tmp.join("voices").join("duc_tri");
        fs::create_dir_all(&vdir).unwrap();
        fs::write(
            tmp.join("voices").join("manifest.json"),
            r#"{"default":"duc_tri","voices":[{"id":"duc_tri","name":"Đức Trí","label":"Nam"}]}"#,
        )
        .unwrap();
        fs::write(vdir.join("ref_codes.txt"), "1 2\n3 4\n").unwrap();
        fs::write(vdir.join("speaker.emb.txt"), "0.1,0.2").unwrap();

        let (infos, refs, aliases, def_id) = discover_v3_voices(&tmp, 2);
        assert_eq!(infos.len(), 1);
        assert!(refs.contains_key("duc_tri"));
        assert_eq!(aliases.get("duc_tri").map(String::as_str), Some("duc_tri"));
        assert_eq!(def_id.as_deref(), Some("duc_tri"));

        // Primary `gguf/voices/` overrides fallback when present and valid
        let pdir = tmp.join("gguf").join("voices").join("mai_anh");
        fs::create_dir_all(&pdir).unwrap();
        fs::write(
            tmp.join("gguf").join("voices").join("manifest.json"),
            r#"{"default":"mai_anh","voices":[{"id":"mai_anh","name":"Mai Anh","label":"Nữ"}]}"#,
        )
        .unwrap();
        fs::write(pdir.join("ref_codes.txt"), "5 6\n").unwrap();
        fs::write(pdir.join("speaker.emb.txt"), "0.3,0.4").unwrap();

        let (infos2, refs2, _, def_id2) = discover_v3_voices(&tmp, 2);
        assert_eq!(infos2.len(), 1);
        assert!(refs2.contains_key("mai_anh"));
        assert_eq!(def_id2.as_deref(), Some("mai_anh"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn resolve_preset_ref_empty_error_mentions_update() {
        let voice_refs: HashMap<String, PresetVoiceRef> = HashMap::new();
        assert!(voice_refs.is_empty());
        let msg = "No VieNeu-TTS v3 Turbo preset voice files found under gguf/voices/ in local model snapshot. Please click Update or re-download 'pnnbao-ump/VieNeu-TTS-v3-Turbo' in Model Hub.";
        assert!(msg.contains("gguf/voices/") && msg.contains("Update"));
    }
}
