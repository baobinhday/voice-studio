// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
//! Pure-Rust WAV inspection/stitching, speech chunking, SRT/VTT formatting, and FFmpeg helpers.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;

use serde::{Deserialize, Serialize};
use tokio::process::Command;

use crate::error::AppError;

/// Allowed audio/video extensions accepted by STT transcription routes.
pub const STT_MEDIA_EXTENSIONS: &[&str] = &[
    "wav", "mp3", "m4a", "flac", "ogg", "opus", "aac", "webm", "mp4", "mov", "mkv", "avi",
];

/// Timed transcript segment.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptSegment {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

/// Text chunk prepared for sequential TTS generation.
#[derive(Debug, Clone)]
pub struct SpeechSegment {
    pub text: String,
    pub pause_after_sec: f64,
    pub delivery_tag: Option<String>,
}

/// Basic PCM WAV header metadata.
#[derive(Debug, Clone, Copy)]
pub struct WavHeader {
    pub audio_format: u16,
    pub channels: u16,
    pub sample_rate: u32,
    pub bits_per_sample: u16,
    pub data_offset: usize,
    pub data_len: usize,
}

/// Parse RIFF/WAVE header chunks cleanly without external crates.
pub fn parse_wav_header(bytes: &[u8]) -> Result<WavHeader, AppError> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(AppError::BadRequest("invalid RIFF/WAVE audio file".into()));
    }
    let mut pos = 12_usize;
    let mut audio_format = 0_u16;
    let mut channels = 0_u16;
    let mut sample_rate = 0_u32;
    let mut bits_per_sample = 0_u16;
    let mut found_fmt = false;

    while pos + 8 <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_len = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        let payload_start = pos + 8;
        let payload_end = payload_start.saturating_add(chunk_len).min(bytes.len());

        if chunk_id == b"fmt " && payload_end - payload_start >= 16 {
            audio_format = u16::from_le_bytes([bytes[payload_start], bytes[payload_start + 1]]);
            channels = u16::from_le_bytes([bytes[payload_start + 2], bytes[payload_start + 3]]);
            sample_rate = u32::from_le_bytes([
                bytes[payload_start + 4],
                bytes[payload_start + 5],
                bytes[payload_start + 6],
                bytes[payload_start + 7],
            ]);
            bits_per_sample =
                u16::from_le_bytes([bytes[payload_start + 14], bytes[payload_start + 15]]);
            found_fmt = true;
        } else if chunk_id == b"data" && found_fmt {
            return Ok(WavHeader {
                audio_format,
                channels,
                sample_rate,
                bits_per_sample,
                data_offset: payload_start,
                data_len: payload_end - payload_start,
            });
        }
        let step = 8_usize.saturating_add(chunk_len).saturating_add(chunk_len & 1);
        pos = pos.saturating_add(step);
    }
    Err(AppError::BadRequest("WAV file missing fmt or data chunk".into()))
}

/// Read `(sample_rate, duration_sec)` from a WAV file.
pub fn wav_meta(path: &Path) -> Result<(u32, f64), AppError> {
    let bytes = fs::read(path)?;
    let hdr = parse_wav_header(&bytes)?;
    let bytes_per_sample = (hdr.bits_per_sample as usize / 8).max(1);
    let frame_bytes = bytes_per_sample * (hdr.channels as usize).max(1);
    let frames = hdr.data_len / frame_bytes;
    let duration = frames as f64 / f64::from(hdr.sample_rate.max(1));
    Ok((hdr.sample_rate, duration))
}

/// Encode raw PCM16 little-endian interleaved bytes as a standard RIFF/WAVE file.
pub fn write_pcm16_wav(
    path: &Path,
    pcm_bytes: &[u8],
    sample_rate: u32,
    channels: u16,
) -> Result<f64, AppError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| {
            AppError::Internal(format!(
                "failed to create output directory for WAV '{}': {e}",
                path.file_name().and_then(|n| n.to_str()).unwrap_or("output.wav")
            ))
        })?;
    }
    let ch = channels.max(1);
    let byte_rate = sample_rate.saturating_mul(u32::from(ch) * 2);
    let block_align = ch.saturating_mul(2);
    let data_len = pcm_bytes.len() as u32;
    let riff_len = 36_u32.saturating_add(data_len);

    let mut buf = Vec::with_capacity(44 + pcm_bytes.len());
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_len.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16_u32.to_le_bytes());
    buf.extend_from_slice(&1_u16.to_le_bytes()); // PCM
    buf.extend_from_slice(&ch.to_le_bytes());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&block_align.to_le_bytes());
    buf.extend_from_slice(&16_u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_len.to_le_bytes());
    buf.extend_from_slice(pcm_bytes);
    fs::write(path, &buf).map_err(|e| {
        AppError::Internal(format!(
            "failed to write WAV '{}': {e}",
            path.file_name().and_then(|n| n.to_str()).unwrap_or("output.wav")
        ))
    })?;

    let frames = pcm_bytes.len() / (usize::from(ch) * 2);
    Ok(frames as f64 / f64::from(sample_rate.max(1)))
}

/// Read a WAV file as its header plus raw sample bytes.
pub fn read_wav_data(path: &Path) -> Result<(WavHeader, Vec<u8>), AppError> {
    let bytes = fs::read(path)?;
    let hdr = parse_wav_header(&bytes)?;
    let end = hdr.data_offset.saturating_add(hdr.data_len).min(bytes.len());
    let data = bytes[hdr.data_offset..end].to_vec();
    Ok((hdr, data))
}

/// Length in bytes of the crossfade between two PCM16 segments without a pause.
pub(crate) fn crossfade_bytes(sample_rate: u32, channels: u16) -> usize {
    let frames = u64::from(sample_rate) * u64::from(ZERO_PAUSE_CROSSFADE_MS) / 1000;
    frames as usize * usize::from(channels) * 2
}

/// Blend the end of one PCM16 segment (`tail`) into the equally long start of the next (`head`).
pub(crate) fn crossfade_pcm16(tail: &[u8], head: &mut [u8], channels: u16) {
    let frame_bytes = usize::from(channels) * 2;
    let frames = (head.len() / frame_bytes) as f32;
    for (i, (old, new)) in tail.chunks_exact(2).zip(head.chunks_exact_mut(2)).enumerate() {
        let t = ((i / usize::from(channels)) as f32 + 0.5) / frames;
        let a = f32::from(i16::from_le_bytes([old[0], old[1]]));
        let b = f32::from(i16::from_le_bytes([new[0], new[1]]));
        let mixed = (a * (1.0 - t) + b * t).round() as i16;
        new.copy_from_slice(&mixed.to_le_bytes());
    }
}

/// Concatenate compatible PCM16 WAV chunk files with optional silence padding or 12ms zero-pause crossfade.
pub fn stitch_wav_files(segments: &[(PathBuf, f64)], out_path: &Path) -> Result<(u32, f64), AppError> {
    if segments.is_empty() {
        return Err(AppError::BadRequest("no audio segments to stitch".into()));
    }
    let mut sample_rate = 24_000_u32;
    let mut channels = 1_u16;
    let mut merged = Vec::new();
    let mut prev_pause_sec = f64::NAN;

    for (idx, (seg_path, pause_sec)) in segments.iter().enumerate() {
        let bytes = fs::read(seg_path).map_err(|e| {
            AppError::Internal(format!(
                "failed to read synthesized WAV chunk '{}' ({}/{}): {e}",
                seg_path.file_name().and_then(|n| n.to_str()).unwrap_or("chunk.wav"),
                idx + 1,
                segments.len()
            ))
        })?;
        let hdr = parse_wav_header(&bytes)?;
        if idx == 0 {
            sample_rate = hdr.sample_rate;
            channels = hdr.channels.max(1);
        }
        let end = hdr.data_offset.saturating_add(hdr.data_len).min(bytes.len());
        let seg_pcm = &bytes[hdr.data_offset..end];

        let should_crossfade = idx > 0
            && prev_pause_sec == 0.0
            && hdr.sample_rate == sample_rate
            && hdr.channels.max(1) == channels
            && hdr.bits_per_sample == 16;

        let mut did_crossfade = false;
        if should_crossfade {
            let xfade = crossfade_bytes(sample_rate, channels);
            if merged.len() >= xfade * 2 && seg_pcm.len() >= xfade * 2 {
                let tail = merged.split_off(merged.len() - xfade);
                let joint = merged.len();
                merged.extend_from_slice(seg_pcm);
                crossfade_pcm16(&tail, &mut merged[joint..joint + xfade], channels);
                did_crossfade = true;
            }
        }
        if !did_crossfade {
            merged.extend_from_slice(seg_pcm);
        }

        if *pause_sec > 0.0 {
            let pause_frames = (f64::from(sample_rate) * pause_sec.clamp(0.0, 10.0)).round() as usize;
            let silence_bytes = pause_frames * usize::from(channels) * 2;
            merged.resize(merged.len() + silence_bytes, 0);
        }
        prev_pause_sec = *pause_sec;
    }

    let duration = write_pcm16_wav(out_path, &merged, sample_rate, channels)?;
    Ok((sample_rate, duration))
}

const DEFAULT_SINGLE_NEWLINE_PAUSE_SEC: f64 = 0.25;
const DEFAULT_PARAGRAPH_BREAK_PAUSE_SEC: f64 = 0.45;
const DEFAULT_OVERFLOW_PAUSE_SEC: f64 = 0.08;
const CLAUSE_OVERFLOW_PAUSE_SEC: f64 = 0.04;
const MID_CLAUSE_OVERFLOW_PAUSE_SEC: f64 = 0.0;
const ZERO_PAUSE_CROSSFADE_MS: u32 = 12;
const MIN_ORPHAN_WORDS: usize = 4;
const MIN_ORPHAN_CHARS: usize = 30;
pub(crate) const MAX_PAUSE_SEC: f64 = 10.0;

/// Per-model sentence-preserving chunking thresholds synchronized with worker safety ceilings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkLimits {
    pub target_chars: usize,
    pub soft_max_chars: usize,
    pub hard_max_chars: usize,
}

/// Resolve safe chunking limits for a given Hugging Face repo ID and driver ID.
#[must_use]
pub fn resolve_model_chunk_limits(repo_id: &str, driver_id: &str) -> ChunkLimits {
    let repo = repo_id.to_ascii_lowercase();
    let drv = driver_id.to_ascii_lowercase();

    if drv == "coqui-tts" || drv == "coqui_tts" || drv.contains("xtts") || repo.contains("xtts") {
        ChunkLimits {
            target_chars: 200,
            soft_max_chars: 240,
            hard_max_chars: 240,
        }
    } else if drv.contains("vieneu") || repo.contains("vieneu") {
        if repo.contains("v3") || repo.contains("turbo") || repo.contains("nano") {
            ChunkLimits {
                target_chars: 260,
                soft_max_chars: 350,
                hard_max_chars: 350,
            }
        } else {
            ChunkLimits {
                target_chars: 240,
                soft_max_chars: 320,
                hard_max_chars: 320,
            }
        }
    } else if drv.contains("supertonic") || repo.contains("supertonic") {
        ChunkLimits {
            target_chars: 240,
            soft_max_chars: 300,
            hard_max_chars: 300,
        }
    } else if drv.contains("orpheus") || repo.contains("orpheus") {
        ChunkLimits {
            target_chars: 240,
            soft_max_chars: 320,
            hard_max_chars: 320,
        }
    } else if drv.starts_with("moss-tts")
        || repo.contains("moss-tts")
        || drv == "vibevoice-tts"
        || repo.contains("vibevoice-realtime")
    {
        ChunkLimits {
            target_chars: 260,
            soft_max_chars: 380,
            hard_max_chars: 380,
        }
    } else if drv == "dia"
        || drv == "dia2"
        || repo.contains("nari-labs/dia")
        || repo.contains("/dia-")
        || repo.contains("/dia2-")
    {
        ChunkLimits {
            target_chars: 260,
            soft_max_chars: 380,
            hard_max_chars: 380,
        }
    } else if drv.contains("kokoro") || repo.contains("kokoro") {
        ChunkLimits {
            target_chars: 260,
            soft_max_chars: 360,
            hard_max_chars: 360,
        }
    } else if drv == "libra-tts" || repo.contains("libra-tts") {
        ChunkLimits {
            target_chars: 280,
            soft_max_chars: 400,
            hard_max_chars: 400,
        }
    } else if drv == "f5-tts" || drv == "f5_tts" || repo.contains("f5-tts") || repo.contains("f5_tts")
    {
        ChunkLimits {
            target_chars: 260,
            soft_max_chars: 340,
            hard_max_chars: 340,
        }
    } else {
        ChunkLimits {
            target_chars: 280,
            soft_max_chars: 400,
            hard_max_chars: 400,
        }
    }
}

/// Canonical inline paralinguistic sound tags supported across Voice Studio.
pub const CANONICAL_SOUND_TAGS: &[&str] = &[
    "[laugh]",
    "[chuckle]",
    "[gasp]",
    "[cough]",
    "[sigh]",
    "[groan]",
    "[sniff]",
    "[shush]",
    "[clear throat]",
];

/// Canonical delivery/emotion control tags supported across Voice Studio.
pub const CANONICAL_DELIVERY_TAGS: &[&str] = &[
    "[angry]",
    "[crying]",
    "[dramatic]",
    "[fear]",
    "[happy]",
    "[narration]",
    "[sarcastic]",
    "[surprised]",
    "[whispering]",
    "[advertisement]",
];

const FISH_SOUND_CANONICAL: &[&str] = &[
    "[laugh]",
    "[chuckle]",
    "[gasp]",
    "[cough]",
    "[sigh]",
    "[groan]",
];
const FISH_DELIVERY_CANONICAL: &[&str] = &[
    "[angry]",
    "[crying]",
    "[dramatic]",
    "[fear]",
    "[happy]",
    "[sarcastic]",
    "[surprised]",
    "[whispering]",
];
const FISH_NATIVE_TAGS: &[&str] = &[
    "(laughing)",
    "(chuckling)",
    "(gasping)",
    "(coughing)",
    "(sighing)",
    "(groaning)",
    "(angry)",
    "(crying loudly)",
    "(dramatic)",
    "(scared)",
    "(happy)",
    "(sarcastic)",
    "(surprised)",
    "(whispering)",
];

const COSYVOICE_SOUND_CANONICAL: &[&str] = &["[laugh]", "[gasp]", "[cough]", "[sigh]"];
const COSYVOICE_NATIVE_TAGS: &[&str] = &["<laughter>", "<gasp>", "<cough>", "<sigh>"];

const OMNIVOICE_SOUND_CANONICAL: &[&str] = &["[laugh]", "[sigh]"];
const OMNIVOICE_NATIVE_TAGS: &[&str] = &["[laughter]", "[sigh]"];
const OMNIVOICE_DELIVERY_CANONICAL: &[&str] = &["[whispering]"];

const VIENEU_SOUND_CANONICAL: &[&str] = &["[laugh]", "[sigh]", "[clear throat]"];
const VIENEU_NATIVE_TAGS: &[&str] = &["[cười]", "[thở dài]", "[hắng giọng]"];

const SUPERTONIC_SOUND_CANONICAL: &[&str] = &["[laugh]", "[sigh]"];
const SUPERTONIC_NATIVE_TAGS: &[&str] = &["<laugh>", "<sigh>", "<breath>"];

const ORPHEUS_SOUND_CANONICAL: &[&str] = &[
    "[laugh]",
    "[chuckle]",
    "[gasp]",
    "[cough]",
    "[sigh]",
    "[groan]",
    "[sniff]",
];
const ORPHEUS_NATIVE_TAGS: &[&str] = &[
    "<laugh>",
    "<chuckle>",
    "<sigh>",
    "<cough>",
    "<sniffle>",
    "<groan>",
    "<yawn>",
    "<gasp>",
];

const DIA_SOUND_CANONICAL: &[&str] = &[
    "[laugh]",
    "[chuckle]",
    "[gasp]",
    "[cough]",
    "[sigh]",
    "[groan]",
    "[clear throat]",
];
const DIA_NATIVE_TAGS: &[&str] = &[
    "(laughs)",
    "(chuckles)",
    "(coughs)",
    "(sighs)",
    "(gasps)",
    "(groans)",
    "(clears throat)",
    "[S1]",
    "[S2]",
];

const LIBRA_SOUND_CANONICAL: &[&str] = &[
    "[laugh]",
    "[chuckle]",
    "[gasp]",
    "[cough]",
    "[sigh]",
    "[groan]",
    "[clear throat]",
];
const LIBRA_DELIVERY_CANONICAL: &[&str] = &[
    "[crying]",
    "[dramatic]",
    "[fear]",
    "[happy]",
    "[narration]",
    "[sarcastic]",
    "[whispering]",
];
const LIBRA_NATIVE_TAGS: &[&str] = &[
    "<laugh>",
    "<chuckle>",
    "<giggle>",
    "<snicker>",
    "<sigh>",
    "<gasp>",
    "<breath>",
    "<heavy breath>",
    "<exhales>",
    "<phew>",
    "<short pause>",
    "<long pause>",
    "<cough>",
    "<throat-clearing>",
    "<sneeze>",
    "<yawn>",
    "<sob>",
    "<cry>",
    "<whimper>",
    "<groan>",
    "<tsk>",
    "<shout>",
];

/// Guidance string describing Libra-TTS's structured style/pace syntax.
pub const LIBRA_STRUCTURED_STYLE_HINT: &str = "Libra-TTS styles: warm, cheerful, excited, sad, frightened, calm, serious, wry, tender, whispering, dramatic, documentary (optional pace: slow, fast).";

/// Per-model canonical expression tag capabilities exposed via REST API and MCP.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelSupportedTags {
    pub sounds: Vec<String>,
    pub delivery: Vec<String>,
    pub pause: Option<String>,
    pub syntax: String,
}

fn vec_strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

/// Return `true` when the model belongs to the OmniVoice family (PyTorch or MLX).
#[must_use]
pub fn is_omnivoice_model(repo_id: &str, driver_id: &str) -> bool {
    let repo = repo_id.to_ascii_lowercase();
    let driver = driver_id.to_ascii_lowercase();
    driver == "omnivoice" || (driver == "mlx-audio" && repo.contains("omnivoice"))
}

/// Return `true` when the model supports natural-language delivery instructions via `instruct`.
#[must_use]
pub fn supports_delivery_instruct(repo_id: &str, driver_id: &str) -> bool {
    let repo = repo_id.to_ascii_lowercase();
    let driver = driver_id.to_ascii_lowercase();
    let is_qwen3_voicedesign = repo.contains("voicedesign") || repo.contains("voice-design");
    let is_qwen3_06b_non_design = repo.contains("0.6b") && !is_qwen3_voicedesign;
    let is_qwen3_instruct = (driver == "qwen3-tts" || repo.contains("qwen3-tts"))
        && !repo.contains("-base")
        && !repo.contains("/base")
        && !repo.ends_with("base")
        && !is_qwen3_06b_non_design;
    let is_cosyvoice = driver == "cosyvoice" || repo.contains("cosyvoice");
    is_qwen3_instruct || is_cosyvoice
}

fn is_orpheus_model(repo_id: &str, driver_id: &str) -> bool {
    let repo = repo_id.to_ascii_lowercase();
    let driver = driver_id.to_ascii_lowercase();
    driver == "orpheus-tts" || (driver == "mlx-audio" && repo.contains("orpheus"))
}

fn is_dia_model(repo_id: &str, driver_id: &str) -> bool {
    let repo = repo_id.to_ascii_lowercase();
    let driver = driver_id.to_ascii_lowercase();
    driver == "dia"
        || driver == "dia2"
        || (driver == "mlx-audio"
            && (repo.contains("/dia-") || repo.contains("/dia2-") || repo.contains("nari-labs/dia")))
}

fn is_fish_s2_pro(repo_id: &str, driver_id: &str) -> bool {
    let repo = repo_id.to_ascii_lowercase();
    let driver = driver_id.to_ascii_lowercase();
    (driver == "fish-speech" || driver == "mlx-audio")
        && (repo.contains("s2-pro") || repo.contains("s2_pro"))
}

fn is_fish_drama3(repo_id: &str, driver_id: &str) -> bool {
    let repo = repo_id.to_ascii_lowercase();
    let driver = driver_id.to_ascii_lowercase();
    (driver == "mlx-audio" || driver == "fish-speech")
        && (repo.contains("drama-3") || repo.contains("drama3"))
}

/// Return `true` when the model belongs to the Libra-TTS family.
#[must_use]
pub fn is_libra_tts_model(repo_id: &str, driver_id: &str) -> bool {
    let repo = repo_id.to_ascii_lowercase();
    let driver = driver_id.to_ascii_lowercase();
    driver == "libra-tts" || repo.contains("libra-tts")
}

/// Resolve the exact native inline tag strings accepted by the model's tokenizer/text processor.
#[must_use]
pub fn resolve_model_native_inline_tags(
    repo_id: &str,
    driver_id: &str,
    driver_emotions: &[String],
) -> Vec<String> {
    let repo = repo_id.to_ascii_lowercase();
    let driver = driver_id.to_ascii_lowercase();
    if matches!(driver.as_str(), "chatterbox" | "chatterbox-onnx" | "chatterbox-flash") {
        return if repo.contains("turbo") {
            vec_strings(CANONICAL_SOUND_TAGS)
        } else {
            Vec::new()
        };
    }
    if is_fish_s2_pro(repo_id, driver_id) || is_fish_drama3(repo_id, driver_id) {
        let mut tags = vec_strings(FISH_SOUND_CANONICAL);
        tags.extend(vec_strings(FISH_DELIVERY_CANONICAL));
        return tags;
    }
    if driver == "fish-speech" {
        return vec_strings(FISH_NATIVE_TAGS);
    }
    if driver == "cosyvoice" {
        return vec_strings(COSYVOICE_NATIVE_TAGS);
    }
    if driver == "omnivoice" || (driver == "mlx-audio" && repo.contains("omnivoice")) {
        return vec_strings(OMNIVOICE_NATIVE_TAGS);
    }
    if driver == "kokoro" || repo.contains("kokoro") {
        return Vec::new();
    }
    if driver == "vieneu-tts" {
        return vec_strings(VIENEU_NATIVE_TAGS);
    }
    if driver == "supertonic" || repo.contains("supertonic") {
        return vec_strings(SUPERTONIC_NATIVE_TAGS);
    }
    if is_orpheus_model(repo_id, driver_id) {
        return vec_strings(ORPHEUS_NATIVE_TAGS);
    }
    if is_dia_model(repo_id, driver_id) {
        return vec_strings(DIA_NATIVE_TAGS);
    }
    if is_libra_tts_model(repo_id, driver_id) {
        return vec_strings(LIBRA_NATIVE_TAGS);
    }
    driver_emotions.to_vec()
}

/// Resolve canonical `sounds`, `delivery`, and `pause` tags supported by an installed model.
#[must_use]
pub fn resolve_model_supported_tags(
    repo_id: &str,
    driver_id: &str,
    task_type: &str,
    driver_emotions: &[String],
) -> ModelSupportedTags {
    if !task_type.eq_ignore_ascii_case("tts") {
        return ModelSupportedTags {
            sounds: Vec::new(),
            delivery: Vec::new(),
            pause: None,
            syntax: "none".to_string(),
        };
    }

    let repo = repo_id.to_ascii_lowercase();
    let driver = driver_id.to_ascii_lowercase();
    let pause = Some("[pause Xs]".to_string());

    if matches!(driver.as_str(), "chatterbox" | "chatterbox-onnx" | "chatterbox-flash") {
        return if repo.contains("turbo") {
            ModelSupportedTags {
                sounds: vec_strings(CANONICAL_SOUND_TAGS),
                delivery: Vec::new(),
                pause,
                syntax: "brackets".to_string(),
            }
        } else {
            ModelSupportedTags {
                sounds: Vec::new(),
                delivery: Vec::new(),
                pause,
                syntax: "pause_only".to_string(),
            }
        };
    }
    if is_fish_s2_pro(repo_id, driver_id) || is_fish_drama3(repo_id, driver_id) {
        return ModelSupportedTags {
            sounds: vec_strings(FISH_SOUND_CANONICAL),
            delivery: vec_strings(FISH_DELIVERY_CANONICAL),
            pause,
            syntax: "brackets".to_string(),
        };
    }
    if driver == "fish-speech" {
        return ModelSupportedTags {
            sounds: vec_strings(FISH_SOUND_CANONICAL),
            delivery: vec_strings(FISH_DELIVERY_CANONICAL),
            pause,
            syntax: "parentheses".to_string(),
        };
    }
    if driver == "cosyvoice" {
        return ModelSupportedTags {
            sounds: vec_strings(COSYVOICE_SOUND_CANONICAL),
            delivery: vec_strings(CANONICAL_DELIVERY_TAGS),
            pause,
            syntax: "angle_and_instruct".to_string(),
        };
    }
    if driver == "qwen3-tts" || repo.contains("qwen3-tts") {
        return if supports_delivery_instruct(repo_id, driver_id) {
            ModelSupportedTags {
                sounds: Vec::new(),
                delivery: vec_strings(CANONICAL_DELIVERY_TAGS),
                pause,
                syntax: "instruct".to_string(),
            }
        } else {
            ModelSupportedTags {
                sounds: Vec::new(),
                delivery: Vec::new(),
                pause,
                syntax: "pause_only".to_string(),
            }
        };
    }
    if is_omnivoice_model(repo_id, driver_id) {
        return ModelSupportedTags {
            sounds: vec_strings(OMNIVOICE_SOUND_CANONICAL),
            delivery: vec_strings(OMNIVOICE_DELIVERY_CANONICAL),
            pause,
            syntax: "brackets_and_structured_instruct".to_string(),
        };
    }
    if driver == "kokoro" || repo.contains("kokoro") {
        return ModelSupportedTags {
            sounds: Vec::new(),
            delivery: Vec::new(),
            pause,
            syntax: "pause_only".to_string(),
        };
    }
    if driver == "vieneu-tts" {
        return ModelSupportedTags {
            sounds: vec_strings(VIENEU_SOUND_CANONICAL),
            delivery: Vec::new(),
            pause,
            syntax: "brackets_vi".to_string(),
        };
    }
    if driver == "supertonic" || repo.contains("supertonic") {
        return ModelSupportedTags {
            sounds: vec_strings(SUPERTONIC_SOUND_CANONICAL),
            delivery: Vec::new(),
            pause,
            syntax: "angle".to_string(),
        };
    }
    if is_orpheus_model(repo_id, driver_id) {
        return ModelSupportedTags {
            sounds: vec_strings(ORPHEUS_SOUND_CANONICAL),
            delivery: Vec::new(),
            pause,
            syntax: "angle".to_string(),
        };
    }
    if is_dia_model(repo_id, driver_id) {
        return ModelSupportedTags {
            sounds: vec_strings(DIA_SOUND_CANONICAL),
            delivery: Vec::new(),
            pause,
            syntax: "parentheses".to_string(),
        };
    }
    if is_libra_tts_model(repo_id, driver_id) {
        return ModelSupportedTags {
            sounds: vec_strings(LIBRA_SOUND_CANONICAL),
            delivery: vec_strings(LIBRA_DELIVERY_CANONICAL),
            pause,
            syntax: "angle_and_style".to_string(),
        };
    }

    let mut sounds = Vec::new();
    let mut delivery = Vec::new();
    for raw in driver_emotions {
        let low = raw.trim().to_ascii_lowercase();
        for group in EMOTION_GROUPS {
            if group.contains(&low.as_str()) {
                let canon = group[0];
                if CANONICAL_SOUND_TAGS.contains(&canon) && !sounds.iter().any(|s| s == canon) {
                    sounds.push(canon.to_string());
                } else if CANONICAL_DELIVERY_TAGS.contains(&canon)
                    && !delivery.iter().any(|d| d == canon)
                {
                    delivery.push(canon.to_string());
                }
                break;
            }
        }
    }
    let syntax = if sounds.is_empty() && delivery.is_empty() {
        "pause_only"
    } else {
        "brackets"
    }
    .to_string();
    ModelSupportedTags {
        sounds,
        delivery,
        pause,
        syntax,
    }
}

/// Canonical Emotion & Tone preset names supported by free-form instruct models.
pub const CANONICAL_EMOTION_PRESETS: &[&str] = &[
    "neutral",
    "happy",
    "warm",
    "serious",
    "story",
    "energetic",
];

/// Guidance string describing OmniVoice's structured-only `instruct` syntax.
pub const OMNIVOICE_STRUCTURED_STYLE_HINT: &str = "Comma-separated attributes: gender (male, female), age (child, teenager, young adult, middle-aged, elderly), pitch (very low pitch, low pitch, moderate pitch, high pitch, very high pitch), style (whisper), English accents (e.g. british accent), or Chinese dialects.";

/// Per-model emotion & style prompt capability metadata exposed via REST API and MCP.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct VoiceExpressionSupport {
    pub supports_emotion_tone: bool,
    pub emotion_presets: Vec<String>,
    pub supports_style_prompt: bool,
    pub style_prompt_mode: String,
    pub structured_style_hint: Option<String>,
}

/// Resolve emotion/tone and style-prompt capabilities for a TTS model and voice kind.
#[must_use]
pub fn resolve_model_expression_support(
    repo_id: &str,
    driver_id: &str,
    task_type: &str,
    is_cloned_voice: bool,
) -> VoiceExpressionSupport {
    if !task_type.eq_ignore_ascii_case("tts") {
        return VoiceExpressionSupport {
            supports_emotion_tone: false,
            emotion_presets: Vec::new(),
            supports_style_prompt: false,
            style_prompt_mode: "none".to_string(),
            structured_style_hint: None,
        };
    }

    let repo = repo_id.to_ascii_lowercase();
    let driver = driver_id.to_ascii_lowercase();
    let is_qwen3 = driver == "qwen3-tts" || repo.contains("qwen3-tts");
    let is_voxcpm = driver == "voxcpm" || (driver == "mlx-audio" && repo.contains("voxcpm"));
    let is_omni = is_omnivoice_model(repo_id, driver_id);
    let is_libra = is_libra_tts_model(repo_id, driver_id);
    let is_chatterbox_expressive =
        driver == "chatterbox" && !repo.contains("turbo") && !repo.contains("flash");
    let freeform_delivery =
        supports_delivery_instruct(repo_id, driver_id) && !(is_qwen3 && is_cloned_voice);
    let supports_emotion_tone = freeform_delivery || is_chatterbox_expressive || is_libra;

    let emotion_presets = if supports_emotion_tone {
        vec_strings(CANONICAL_EMOTION_PRESETS)
    } else {
        Vec::new()
    };

    let (supports_style_prompt, style_prompt_mode, structured_style_hint) =
        if freeform_delivery || is_voxcpm {
            (true, "freeform".to_string(), None)
        } else if is_omni && !is_cloned_voice {
            (
                true,
                "structured_omnivoice".to_string(),
                Some(OMNIVOICE_STRUCTURED_STYLE_HINT.to_string()),
            )
        } else if is_libra {
            (
                true,
                "structured_libra".to_string(),
                Some(LIBRA_STRUCTURED_STYLE_HINT.to_string()),
            )
        } else {
            (false, "none".to_string(), None)
        };

    VoiceExpressionSupport {
        supports_emotion_tone,
        emotion_presets,
        supports_style_prompt,
        style_prompt_mode,
        structured_style_hint,
    }
}

/// Map a canonical delivery tag (or UI emotion preset name) to natural-language instruction text.
#[must_use]
pub fn delivery_tag_to_instruction(tag_or_name: &str) -> Option<&'static str> {
    let key = tag_or_name
        .trim()
        .trim_start_matches(['[', '(', '<'])
        .trim_end_matches([']', ')', '>'])
        .trim()
        .to_ascii_lowercase();
    match key.as_str() {
        "angry" | "furious" => Some("Speak in an angry, sharp, intense tone."),
        "crying" | "sobbing" | "sad" => Some("Speak in a tearful, sorrowful, trembling voice as if crying."),
        "dramatic" => Some("Speak in a dramatic, theatrical, emotionally heightened tone."),
        "fear" | "scared" | "afraid" => Some("Speak in a fearful, anxious, tense voice."),
        "happy" | "cheerful" | "excited" => Some("Speak in a happy, bright, upbeat, cheerful tone."),
        "narration" | "story" | "storytelling" => {
            Some("Speak in a smooth, clear, engaging audiobook narration style.")
        }
        "sarcastic" => Some("Speak in a dry, ironic, sarcastic tone."),
        "surprised" | "shocked" => Some("Speak in a surprised, astonished, wide-eyed tone."),
        "whispering" | "whisper" => Some("Speak softly in a quiet, intimate whisper."),
        "advertisement" | "promo" | "ad" => {
            Some("Speak in an energetic, persuasive, upbeat commercial advertisement voice.")
        }
        "warm" => Some("Speak in a warm, gentle, friendly, reassuring tone."),
        "serious" => Some("Speak in a serious, calm, composed, authoritative tone."),
        "energetic" => Some("Speak in a lively, energetic, dynamic tone."),
        _ => None,
    }
}

/// JSON mapping of canonical delivery tags to their natural-language instructions.
#[must_use]
pub fn delivery_instructions_map() -> serde_json::Value {
    let mut map = serde_json::Map::new();
    for tag in CANONICAL_DELIVERY_TAGS {
        if let Some(inst) = delivery_tag_to_instruction(tag) {
            map.insert((*tag).to_string(), serde_json::Value::String(inst.to_string()));
        }
    }
    serde_json::Value::Object(map)
}

const EMOTION_GROUPS: &[&[&str]] = &[
    // Canonical Sounds (9)
    &["[laugh]", "[laughter]", "(laughing)", "(laughs)", "<laughter>", "<laugh>", "[cười]"],
    &["[chuckle]", "(chuckling)", "(chuckles)", "<chuckle>", "[cười nhẹ]"],
    &["[gasp]", "(gasping)", "(gasps)", "<gasp>"],
    &["[cough]", "(coughing)", "(coughs)", "<cough>"],
    &["[sigh]", "(sighing)", "(sighs)", "<sigh>", "[thở dài]"],
    &["[groan]", "(groaning)", "(groans)", "<groan>"],
    &["[sniff]", "(sniffing)", "<sniffle>"],
    &["[shush]", "(shushing)"],
    &["[clear throat]", "(clearing throat)", "(clears throat)", "<throat-clearing>", "[hắng giọng]"],
    // Canonical Delivery (10)
    &["[angry]", "(angry)", "(furious)", "[tức giận]"],
    &["[crying]", "(crying loudly)", "(sobbing)", "(crying)", "[khóc]"],
    &["[dramatic]", "(dramatic)", "[kịch tính]"],
    &["[fear]", "(scared)", "(fear)", "(fearful)", "[sợ hãi]"],
    &["[happy]", "(happy)", "(cheerful)", "[vui vẻ]"],
    &["[narration]", "(narration)", "[dẫn chuyện]"],
    &["[sarcastic]", "(sarcastic)", "[mỉa mai]"],
    &["[surprised]", "(surprised)", "[ngạc nhiên]"],
    &["[whispering]", "(whispering)", "(whisper)", "[thì thầm]"],
    &["[advertisement]", "(advertisement)", "[quảng cáo]"],
];

const EMOTION_FALLBACKS: &[(&str, &[&str])] = &[
    ("[clear throat]", &["[cough]", "(coughing)", "<cough>", "[hắng giọng]"]),
    ("[chuckle]", &["[laugh]", "[laughter]", "(laughing)", "<laughter>", "[cười]"]),
];

fn extract_delivery_tag(text: &str) -> Option<String> {
    let mut pos = 0_usize;
    while let Some(rel_open) = text[pos..].find('[') {
        let open = pos + rel_open;
        let inner_start = open + 1;
        let Some(rel_close) = text[inner_start..].find(']') else {
            break;
        };
        let close = inner_start + rel_close;
        let inner = &text[inner_start..close];
        if !inner.contains('[') && inner.chars().count() <= 32 {
            let lowered = format!("[{}]", inner.trim().to_lowercase());
            for canon in CANONICAL_DELIVERY_TAGS {
                if lowered == *canon {
                    return Some((*canon).to_string());
                }
            }
            for group in EMOTION_GROUPS {
                let canon = group[0];
                if CANONICAL_DELIVERY_TAGS.contains(&canon) && group.contains(&lowered.as_str()) {
                    return Some(canon.to_string());
                }
            }
        }
        pos = close + 1;
    }
    None
}

fn parse_pause_tag_inner(inner: &str) -> Option<f64> {
    let trimmed = inner.trim();
    let lower = trimmed.to_lowercase();
    let after_kw = lower
        .strip_prefix("pause")
        .or_else(|| lower.strip_prefix("nghỉ"))
        .or_else(|| lower.strip_prefix("nghi"))?;
    let first_sep = after_kw.chars().next()?;
    if !(first_sep.is_whitespace() || matches!(first_sep, '=' | ':')) {
        return None;
    }
    let rest = after_kw.trim_start_matches(|c: char| c.is_whitespace() || matches!(c, '=' | ':'));
    let mut num_end = 0_usize;
    let mut seen_dot = false;
    for (idx, ch) in rest.char_indices() {
        if ch.is_ascii_digit() {
            num_end = idx + ch.len_utf8();
        } else if ch == '.' && !seen_dot && idx > 0 {
            seen_dot = true;
            num_end = idx + 1;
        } else {
            break;
        }
    }
    if num_end == 0 {
        return None;
    }
    let num_str = &rest[..num_end];
    if num_str.ends_with('.') {
        return None;
    }
    let value: f64 = num_str.parse().ok()?;
    let unit = rest[num_end..].trim();
    let sec = match unit {
        "" | "s" => value,
        "ms" => value / 1000.0,
        _ => return None,
    };
    Some(sec.clamp(0.0, MAX_PAUSE_SEC))
}

fn find_pause_tags(text: &str) -> Vec<(usize, usize, f64)> {
    let mut matches = Vec::new();
    let mut pos = 0_usize;
    while let Some(rel_open) = text[pos..].find('[') {
        let open = pos + rel_open;
        let search_start = open + 1;
        let Some(rel_close) = text[search_start..].find(']') else {
            break;
        };
        let close = search_start + rel_close;
        let inner = &text[search_start..close];
        if !inner.contains('[')
            && let Some(pause_sec) = parse_pause_tag_inner(inner)
        {
            matches.push((open, close + 1, pause_sec));
            pos = close + 1;
            continue;
        }
        pos = search_start;
    }
    matches
}

fn collapse_whitespace(input: &str) -> String {
    input.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn map_emotion_tags(text: &str, supported_emotions: &[String]) -> String {
    let supported_lower: Vec<(String, String)> = supported_emotions
        .iter()
        .map(|tag| {
            let trimmed = tag.trim().to_string();
            (trimmed.to_lowercase(), trimmed)
        })
        .collect();

    let find_supported = |cand: &str| -> Option<&str> {
        supported_lower
            .iter()
            .find(|(low, _)| low == cand)
            .map(|(_, orig)| orig.as_str())
    };

    let mut out = String::with_capacity(text.len());
    let mut pos = 0_usize;
    while let Some(rel_open) = text[pos..].find('[') {
        let open = pos + rel_open;
        out.push_str(&text[pos..open]);
        let inner_start = open + 1;
        let Some(rel_close) = text[inner_start..].find(']') else {
            out.push_str(&text[open..]);
            pos = text.len();
            break;
        };
        let close = inner_start + rel_close;
        let inner = &text[inner_start..close];
        let char_len = inner.chars().count();
        if inner.contains('[') || char_len == 0 || char_len > 32 {
            out.push('[');
            pos = inner_start;
            continue;
        }
        let raw_tag = format!("[{}]", inner.trim());
        let lowered = raw_tag.to_lowercase();
        let mut replacement: Option<&str> = find_supported(&lowered);
        if replacement.is_none() {
            for group in EMOTION_GROUPS {
                if group.contains(&lowered.as_str()) {
                    for cand in *group {
                        if let Some(found) = find_supported(cand) {
                            replacement = Some(found);
                            break;
                        }
                    }
                    break;
                }
            }
        }
        if replacement.is_none() {
            for (src, fallbacks) in EMOTION_FALLBACKS {
                if lowered == *src {
                    for cand in *fallbacks {
                        if let Some(found) = find_supported(cand) {
                            replacement = Some(found);
                            break;
                        }
                    }
                    break;
                }
            }
        }
        if let Some(rep) = replacement {
            out.push_str(rep);
        }
        pos = close + 1;
    }
    if pos < text.len() {
        out.push_str(&text[pos..]);
    }
    collapse_whitespace(&out)
}

fn split_lines_with_pauses(
    raw_text: &str,
    supported_emotions: &[String],
    nl_pause: f64,
    outer_pause: f64,
) -> Vec<(String, f64, Option<String>)> {
    let mut result: Vec<(String, f64, Option<String>)> = Vec::new();
    let mut pending_pause = 0.0_f64;
    let mut line_start = 0_usize;
    let bytes = raw_text.as_bytes();
    let mut i = 0_usize;

    while i < bytes.len() {
        if bytes[i] == b'\n' || (bytes[i] == b'\r' && i + 1 < bytes.len() && bytes[i + 1] == b'\n')
        {
            let segment_text = &raw_text[line_start..i];
            let delivery_tag = extract_delivery_tag(segment_text);
            let cleaned = map_emotion_tags(segment_text, supported_emotions);
            if !cleaned.is_empty() {
                if pending_pause > 0.0
                    && let Some(prev) = result.last_mut()
                {
                    prev.1 = pending_pause;
                }
                result.push((cleaned, outer_pause, delivery_tag));
                pending_pause = 0.0;
            }
            let mut newline_count = 0_usize;
            while i < bytes.len() {
                if bytes[i] == b'\r' && i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                    newline_count += 1;
                    i += 2;
                } else if bytes[i] == b'\n' {
                    newline_count += 1;
                    i += 1;
                } else if bytes[i] == b' ' || bytes[i] == b'\t' {
                    let mut look = i;
                    while look < bytes.len() && (bytes[look] == b' ' || bytes[look] == b'\t') {
                        look += 1;
                    }
                    if look < bytes.len() && (bytes[look] == b'\n' || bytes[look] == b'\r') {
                        i = look;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
            let sep_pause = if nl_pause > 0.0 {
                nl_pause
            } else if newline_count >= 2 {
                DEFAULT_PARAGRAPH_BREAK_PAUSE_SEC
            } else {
                DEFAULT_SINGLE_NEWLINE_PAUSE_SEC
            };
            pending_pause = pending_pause.max(sep_pause);
            line_start = i;
            continue;
        }
        i += 1;
    }

    if line_start < bytes.len() {
        let segment_text = &raw_text[line_start..];
        let delivery_tag = extract_delivery_tag(segment_text);
        let cleaned = map_emotion_tags(segment_text, supported_emotions);
        if !cleaned.is_empty() {
            if pending_pause > 0.0
                && let Some(prev) = result.last_mut()
            {
                prev.1 = pending_pause;
            }
            result.push((cleaned, outer_pause, delivery_tag));
        }
    }
    result
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SplitKind {
    EndOfSentence,
    ClauseBreak,
    MidClauseBreak,
}

#[derive(Debug, Clone)]
struct ChunkPiece {
    text: String,
    split_after: SplitKind,
}

const COMMON_ABBREVIATIONS: &[&str] = &[
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "eg", "ie", "tp", "ts", "ths",
    "pgs", "gs", "bs", "ks", "cn", "q", "p", "tx", "tt", "ubnd", "tnhh", "cp", "vv", "vd", "tr",
    "ch",
];

const CONJUNCTIONS: &[&str] = &[
    "nhưng",
    "tuy",
    "nên",
    "vì",
    "bởi",
    "rồi",
    "hoặc",
    "còn",
    "khi",
    "nếu",
    "để",
    "mà",
    "và",
    "hay",
    "song",
    "nhằm",
    "trước",
    "sau",
    "trong",
    "theo",
    "but",
    "however",
    "although",
    "because",
    "while",
    "whereas",
    "which",
    "that",
    "and",
    "or",
    "so",
    "then",
    "when",
    "if",
    "since",
    "before",
    "after",
    "unless",
    "until",
];

fn is_closing_quote_or_bracket(ch: char) -> bool {
    matches!(
        ch,
        '"' | '\'' | '”' | '’' | ')' | ']' | '»' | '」' | '』' | '】'
    )
}

fn is_cjk_sentence_end(ch: char) -> bool {
    matches!(ch, '。' | '！' | '？')
}

fn is_abbreviation_before_dot(buf_before_dot: &str, has_following_word: bool) -> bool {
    let trimmed = buf_before_dot.trim_end();
    if trimmed.is_empty() {
        return false;
    }
    let last_token = trimmed
        .rsplit(|c: char| c.is_whitespace() || matches!(c, '(' | '[' | '"' | '\'' | '“' | '‘' | '/'))
        .next()
        .unwrap_or("");
    if last_token.is_empty() {
        return false;
    }
    // Initials like "A." or "J." when followed by another word in the sentence.
    if has_following_word {
        let mut chars = last_token.chars();
        if let (Some(only), None) = (chars.next(), chars.next())
            && only.is_alphabetic()
            && only.is_uppercase()
        {
            return true;
        }
    }
    let lower = last_token.to_lowercase();
    // Dotted abbreviations like "e.g" or "TP.HCM"
    if lower.contains('.') {
        let parts_ok = lower
            .split('.')
            .all(|seg| !seg.is_empty() && seg.chars().all(|c| c.is_alphabetic()) && seg.chars().count() <= 4);
        if parts_ok {
            return true;
        }
    }
    COMMON_ABBREVIATIONS.contains(&lower.as_str())
}

fn split_sentences(text: &str) -> Vec<String> {
    let mut sentences = Vec::new();
    let mut buf = String::new();
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if is_cjk_sentence_end(ch) {
            buf.push(ch);
            while let Some(&next) = chars.peek() {
                if is_closing_quote_or_bracket(next) {
                    buf.push(chars.next().unwrap());
                } else {
                    break;
                }
            }
            let s = buf.trim();
            if !s.is_empty() {
                sentences.push(s.to_string());
            }
            buf.clear();
            continue;
        }

        if ch == '.' && chars.peek() == Some(&'.') {
            // Consume entire ellipsis run ("..." or "....") as a single unit.
            buf.push(ch);
            while chars.peek() == Some(&'.') {
                buf.push(chars.next().unwrap());
            }
            while let Some(&next) = chars.peek() {
                if is_closing_quote_or_bracket(next) {
                    buf.push(chars.next().unwrap());
                } else {
                    break;
                }
            }
            if chars.peek().is_none() {
                let s = buf.trim();
                if !s.is_empty() {
                    sentences.push(s.to_string());
                }
                buf.clear();
            } else if chars.peek().is_some_and(|next| next.is_whitespace()) {
                let mut lookahead = chars.clone();
                while lookahead.peek().is_some_and(|c| c.is_whitespace()) {
                    lookahead.next();
                }
                if lookahead.peek().is_some_and(|c| c.is_uppercase()) {
                    let s = buf.trim();
                    if !s.is_empty() {
                        sentences.push(s.to_string());
                    }
                    buf.clear();
                }
            }
            continue;
        }

        if matches!(ch, '.' | '!' | '?' | '…') {
            let is_dot = ch == '.';
            // Protect decimals like "1.5" or "v1.0.6".
            if is_dot
                && buf.chars().next_back().is_some_and(|prev| prev.is_ascii_digit())
                && chars.peek().is_some_and(|next| next.is_ascii_digit())
            {
                buf.push(ch);
                continue;
            }
            let before_punct = if is_dot { buf.clone() } else { String::new() };
            buf.push(ch);
            while let Some(&next) = chars.peek() {
                if is_closing_quote_or_bracket(next) {
                    buf.push(chars.next().unwrap());
                } else {
                    break;
                }
            }
            let at_eof = chars.peek().is_none();
            let followed_by_ws = chars.peek().is_some_and(|next| next.is_whitespace());
            if at_eof || followed_by_ws {
                if is_dot && is_abbreviation_before_dot(&before_punct, followed_by_ws) {
                    continue;
                }
                if ch == '…' && followed_by_ws {
                    let mut lookahead = chars.clone();
                    while lookahead.peek().is_some_and(|c| c.is_whitespace()) {
                        lookahead.next();
                    }
                    if lookahead.peek().is_some_and(|c| c.is_lowercase()) {
                        continue;
                    }
                }
                let s = buf.trim();
                if !s.is_empty() {
                    sentences.push(s.to_string());
                }
                buf.clear();
            }
            continue;
        }

        buf.push(ch);
    }
    let tail = buf.trim();
    if !tail.is_empty() {
        sentences.push(tail.to_string());
    }
    sentences
}

fn is_conjunction_word(raw_word: &str) -> bool {
    let cleaned = raw_word
        .trim_start_matches(|c: char| matches!(c, '"' | '\'' | '(' | '[' | '“' | '‘'))
        .trim_end_matches(|c: char| matches!(c, ',' | ';' | ':' | '"' | '\'' | ')' | ']' | '”' | '’'))
        .to_lowercase();
    !cleaned.is_empty() && CONJUNCTIONS.contains(&cleaned.as_str())
}

fn is_orphan_split(left: &str, right: &str, total_words: usize) -> bool {
    if total_words < MIN_ORPHAN_WORDS * 2 {
        return false;
    }
    let left_words = left.split_whitespace().count();
    let right_words = right.split_whitespace().count();
    let left_chars = left.chars().count();
    let right_chars = right.chars().count();
    (left_words < MIN_ORPHAN_WORDS && left_chars < MIN_ORPHAN_CHARS)
        || (right_words < MIN_ORPHAN_WORDS && right_chars < MIN_ORPHAN_CHARS)
}

fn pick_best_candidate(
    candidates: &[(usize, usize, SplitKind)],
    ideal: usize,
) -> Option<(usize, usize, SplitKind)> {
    candidates
        .iter()
        .copied()
        .min_by_key(|&(_, left_chars, _)| left_chars.abs_diff(ideal))
}

fn split_long_sentence_balanced(sentence: &str, hard_max: usize) -> Vec<ChunkPiece> {
    let mut out = Vec::new();
    let mut rem = sentence.trim();

    while rem.chars().count() > hard_max {
        let rem_len = rem.chars().count();
        let parts = rem_len.div_ceil(hard_max).max(2);
        let ideal = rem_len / parts;
        let total_words = rem.split_whitespace().count();
        let min_tail_chars = MIN_ORPHAN_CHARS.min(hard_max / 4);
        let max_left = hard_max.min(rem_len.saturating_sub(min_tail_chars)).max(1);
        let min_left = (ideal / 2).max(min_tail_chars).min(max_left);

        let mut tier1: Vec<(usize, usize, SplitKind)> = Vec::new();
        let mut tier2: Vec<(usize, usize, SplitKind)> = Vec::new();
        let mut tier3: Vec<(usize, usize, SplitKind)> = Vec::new();
        let mut tier4: Vec<(usize, usize, SplitKind)> = Vec::new();
        let mut fallback_ws: Vec<(usize, usize, SplitKind)> = Vec::new();

        let mut iter = rem.char_indices().peekable();
        while let Some((idx, ch)) = iter.next() {
            let after_byte = idx + ch.len_utf8();
            let next_char = iter.peek().map(|&(_, nc)| nc);

            // Tier 1: after strong clause punctuation (; : — – ； ：)
            if matches!(ch, '；' | '：')
                || (matches!(ch, ';' | ':' | '—' | '–')
                    && next_char.is_some_and(|nc| nc.is_whitespace()))
            {
                let left = rem[..after_byte].trim();
                let right = rem[after_byte..].trim();
                let left_chars = left.chars().count();
                if !left.is_empty()
                    && !right.is_empty()
                    && left_chars >= min_left
                    && left_chars <= max_left
                    && !is_orphan_split(left, right, total_words)
                {
                    tier1.push((after_byte, left_chars, SplitKind::ClauseBreak));
                }
            }

            // Tier 2: after comma / CJK comma / closing paren (, ， 、 ))
            if matches!(ch, '，' | '、')
                || (matches!(ch, ',' | ')') && next_char.is_some_and(|nc| nc.is_whitespace()))
            {
                let left = rem[..after_byte].trim();
                let right = rem[after_byte..].trim();
                let left_chars = left.chars().count();
                if !left.is_empty()
                    && !right.is_empty()
                    && left_chars >= min_left
                    && left_chars <= max_left
                    && !is_orphan_split(left, right, total_words)
                {
                    tier2.push((after_byte, left_chars, SplitKind::ClauseBreak));
                }
            }

            // Tier 3 (before conjunction) & Tier 4 (any whitespace word boundary)
            if ch.is_whitespace() && next_char.is_some_and(|nc| !nc.is_whitespace()) {
                let left = rem[..idx].trim();
                let right = rem[after_byte..].trim();
                let left_chars = left.chars().count();
                if !left.is_empty() && !right.is_empty() && left_chars <= hard_max {
                    fallback_ws.push((after_byte, left_chars, SplitKind::MidClauseBreak));
                    if left_chars >= min_left
                        && left_chars <= max_left
                        && !is_orphan_split(left, right, total_words)
                    {
                        let next_word = right.split_whitespace().next().unwrap_or("");
                        if is_conjunction_word(next_word) {
                            tier3.push((after_byte, left_chars, SplitKind::MidClauseBreak));
                        }
                        tier4.push((after_byte, left_chars, SplitKind::MidClauseBreak));
                    }
                }
            }
        }

        let chosen = pick_best_candidate(&tier1, ideal)
            .or_else(|| pick_best_candidate(&tier2, ideal))
            .or_else(|| pick_best_candidate(&tier3, ideal))
            .or_else(|| pick_best_candidate(&tier4, ideal))
            .or_else(|| pick_best_candidate(&fallback_ws, ideal));

        if let Some((split_byte, _, kind)) = chosen {
            let left = rem[..split_byte].trim();
            let right = rem[split_byte..].trim();
            if !left.is_empty() && !right.is_empty() {
                out.push(ChunkPiece {
                    text: left.to_string(),
                    split_after: kind,
                });
                rem = right;
                continue;
            }
        }

        // Last resort: split at UTF-8 char boundary when no whitespace exists.
        let cut_chars = ideal.min(hard_max).max(1);
        let cut_byte = rem
            .char_indices()
            .nth(cut_chars)
            .map_or(rem.len(), |(b, _)| b);
        if cut_byte == 0 || cut_byte >= rem.len() {
            break;
        }
        let left = rem[..cut_byte].trim();
        let right = rem[cut_byte..].trim();
        if left.is_empty() || right.is_empty() {
            break;
        }
        out.push(ChunkPiece {
            text: left.to_string(),
            split_after: SplitKind::MidClauseBreak,
        });
        rem = right;
    }

    if !rem.is_empty() {
        out.push(ChunkPiece {
            text: rem.to_string(),
            split_after: SplitKind::EndOfSentence,
        });
    }
    out
}

fn chunk_text_with_limits(text: &str, limits: ChunkLimits) -> Vec<ChunkPiece> {
    let stripped = text.trim();
    if stripped.is_empty() {
        return Vec::new();
    }
    let target = limits.target_chars.max(40);
    let soft = limits.soft_max_chars.max(target);
    let hard = limits.hard_max_chars.max(soft);

    if stripped.chars().count() <= target {
        return vec![ChunkPiece {
            text: stripped.to_string(),
            split_after: SplitKind::EndOfSentence,
        }];
    }

    let mut chunks = Vec::new();
    let mut current = String::new();
    for sentence in split_sentences(stripped) {
        let s_len = sentence.chars().count();
        if s_len > hard {
            if !current.is_empty() {
                chunks.push(ChunkPiece {
                    text: std::mem::take(&mut current),
                    split_after: SplitKind::EndOfSentence,
                });
            }
            chunks.extend(split_long_sentence_balanced(&sentence, hard));
            continue;
        }
        if current.is_empty() {
            current = sentence;
        } else {
            let joined_len = current.chars().count() + 1 + s_len;
            if joined_len <= target || (s_len <= 35 && joined_len <= soft) {
                current.push(' ');
                current.push_str(&sentence);
            } else {
                chunks.push(ChunkPiece {
                    text: std::mem::take(&mut current),
                    split_after: SplitKind::EndOfSentence,
                });
                current = sentence;
            }
        }
    }
    if !current.is_empty() {
        chunks.push(ChunkPiece {
            text: current,
            split_after: SplitKind::EndOfSentence,
        });
    }
    chunks
}

/// Parse `[pause Xs]`/`[nghỉ Xs]` and emotion tags, then split into sentence-preserving chunks.
#[must_use]
pub fn prepare_speech_segments_with_limits(
    text: &str,
    supported_emotions: &[String],
    limits: ChunkLimits,
    sentence_pause_sec: f64,
    newline_pause_sec: f64,
) -> Vec<SpeechSegment> {
    let sent_pause = sentence_pause_sec.clamp(0.0, 5.0);
    let nl_pause = newline_pause_sec.clamp(0.0, 5.0);

    let mut raw_parts: Vec<(String, f64)> = Vec::new();
    let mut cursor = 0_usize;
    for (start, end, pause_sec) in find_pause_tags(text) {
        let part = text[cursor..start].trim();
        if !map_emotion_tags(part, supported_emotions).is_empty() {
            raw_parts.push((part.to_string(), pause_sec));
        } else if let Some(prev) = raw_parts.last_mut() {
            prev.1 = (prev.1 + pause_sec).min(MAX_PAUSE_SEC);
        }
        cursor = end;
    }
    let tail = text[cursor..].trim();
    if !map_emotion_tags(tail, supported_emotions).is_empty() {
        raw_parts.push((tail.to_string(), 0.0));
    }

    let mut segments = Vec::new();
    for (raw_text, outer_pause) in raw_parts {
        let lines = split_lines_with_pauses(&raw_text, supported_emotions, nl_pause, outer_pause);
        for (clean_line, line_trailing_pause, delivery_tag) in lines {
            let sentences = if sent_pause > 0.0 {
                split_sentences(&clean_line)
            } else {
                vec![clean_line]
            };
            let sent_count = sentences.len();
            for (s_idx, sentence) in sentences.into_iter().enumerate() {
                let sent_trailing = if s_idx + 1 == sent_count {
                    line_trailing_pause
                } else {
                    sent_pause
                };
                let sub_chunks = chunk_text_with_limits(&sentence, limits);
                let chunk_count = sub_chunks.len();
                for (c_idx, piece) in sub_chunks.into_iter().enumerate() {
                    let pause_after_sec = if c_idx + 1 == chunk_count {
                        sent_trailing
                    } else {
                        match piece.split_after {
                            SplitKind::EndOfSentence => DEFAULT_OVERFLOW_PAUSE_SEC,
                            SplitKind::ClauseBreak => CLAUSE_OVERFLOW_PAUSE_SEC,
                            SplitKind::MidClauseBreak => MID_CLAUSE_OVERFLOW_PAUSE_SEC,
                        }
                    };
                    segments.push(SpeechSegment {
                        text: piece.text,
                        pause_after_sec,
                        delivery_tag: delivery_tag.clone(),
                    });
                }
            }
        }
    }
    segments
}

/// Parse `[pause Xs]`/`[nghỉ Xs]` and emotion tags, then split into model-safe speech chunks.
#[must_use]
pub fn prepare_speech_segments(
    text: &str,
    supported_emotions: &[String],
    max_chars: usize,
    sentence_pause_sec: f64,
    newline_pause_sec: f64,
) -> Vec<SpeechSegment> {
    let target = max_chars.max(40);
    let expanded = (target.saturating_mul(135) / 100).max(target);
    prepare_speech_segments_with_limits(
        text,
        supported_emotions,
        ChunkLimits {
            target_chars: target,
            soft_max_chars: expanded,
            hard_max_chars: expanded,
        },
        sentence_pause_sec,
        newline_pause_sec,
    )
}

fn format_timestamp(seconds: f64, sep: char) -> String {
    let clamped = seconds.max(0.0);
    let total_ms = (clamped * 1000.0).round() as u64;
    let ms = total_ms % 1000;
    let total_s = total_ms / 1000;
    let s = total_s % 60;
    let total_m = total_s / 60;
    let m = total_m % 60;
    let h = total_m / 60;
    format!("{h:02}:{m:02}:{s:02}{sep}{ms:03}")
}

/// Format transcript segments as SubRip (`.srt`).
#[must_use]
pub fn format_segments_as_srt(segments: &[TranscriptSegment]) -> String {
    let mut out = Vec::with_capacity(segments.len());
    for (idx, seg) in segments.iter().enumerate() {
        out.push(format!(
            "{}\n{} --> {}\n{}",
            idx + 1,
            format_timestamp(seg.start, ','),
            format_timestamp(seg.end.max(seg.start + 0.1), ','),
            seg.text.trim(),
        ));
    }
    if out.is_empty() {
        String::new()
    } else {
        format!("{}\n", out.join("\n\n"))
    }
}

/// Format transcript segments as WebVTT (`.vtt`).
#[must_use]
pub fn format_segments_as_vtt(segments: &[TranscriptSegment]) -> String {
    let mut lines = vec!["WEBVTT".to_string()];
    for seg in segments {
        lines.push(format!(
            "{} --> {}\n{}",
            format_timestamp(seg.start, '.'),
            format_timestamp(seg.end.max(seg.start + 0.1), '.'),
            seg.text.trim(),
        ));
    }
    format!("{}\n", lines.join("\n\n"))
}

/// Locate FFmpeg binary from `VOICE_STUDIO_FFMPEG_BIN` or `PATH`.
#[must_use]
pub fn resolve_ffmpeg() -> Option<PathBuf> {
    if let Ok(explicit) = env::var("VOICE_STUDIO_FFMPEG_BIN") {
        let p = PathBuf::from(explicit.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    let name = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
    if let Some(path_var) = env::var_os("PATH") {
        for dir in env::split_paths(&path_var) {
            let cand = dir.join(name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

/// Convert input audio/video to 16 kHz mono PCM16 WAV (copies directly if already matching).
pub async fn extract_stt_wav(input: &Path, out_wav: &Path) -> Result<(PathBuf, bool), AppError> {
    if input
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("wav"))
        && let Ok(bytes) = fs::read(input)
        && let Ok(hdr) = parse_wav_header(&bytes)
        && hdr.audio_format == 1
        && hdr.channels == 1
        && hdr.sample_rate == 16_000
        && hdr.bits_per_sample == 16
    {
        return Ok((input.to_path_buf(), false));
    }

    let Some(ffmpeg) = resolve_ffmpeg() else {
        // Fallback: pass original WAV through for native worker resampling.
        if input
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("wav"))
        {
            return Ok((input.to_path_buf(), false));
        }
        return Err(AppError::Internal(
            "ffmpeg binary not found; cannot transcode non-WAV audio".into(),
        ));
    };

    let output = Command::new(ffmpeg)
        .args(["-y", "-i"])
        .arg(input)
        .args(["-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le"])
        .arg(out_wav)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .await
        .map_err(|e| AppError::Internal(format!("ffmpeg execution failed: {e}")))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(AppError::Internal(format!(
            "ffmpeg STT conversion failed: {}",
            stderr.trim()
        )));
    }
    Ok((out_wav.to_path_buf(), true))
}

/// Convert a WAV file to `mp3`, `opus`, `aac`, `flac`, or raw `pcm` using FFmpeg.
pub async fn convert_wav_to_format(
    wav_path: &Path,
    fmt: &str,
    out_path: &Path,
) -> Result<(), AppError> {
    let ffmpeg = resolve_ffmpeg()
        .ok_or_else(|| AppError::Internal("ffmpeg binary not found for audio encoding".into()))?;
    let mut cmd = Command::new(ffmpeg);
    cmd.args(["-y", "-i"]).arg(wav_path);
    match fmt {
        "mp3" => {
            cmd.args(["-codec:a", "libmp3lame", "-q:a", "2"]);
        }
        "opus" => {
            cmd.args(["-codec:a", "libopus"]);
        }
        "aac" => {
            cmd.args(["-codec:a", "aac"]);
        }
        "flac" => {
            cmd.args(["-codec:a", "flac"]);
        }
        "pcm" => {
            cmd.args(["-f", "s16le", "-acodec", "pcm_s16le"]);
        }
        other => {
            return Err(AppError::BadRequest(format!(
                "unsupported audio output format: {other}"
            )));
        }
    }
    let output = cmd
        .arg(out_path)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .await
        .map_err(|e| AppError::Internal(format!("ffmpeg encoding failed: {e}")))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(AppError::Internal(format!(
            "ffmpeg encoding error: {}",
            stderr.trim()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        prepare_speech_segments, prepare_speech_segments_with_limits,
        resolve_model_chunk_limits, resolve_model_expression_support,
        resolve_model_native_inline_tags, resolve_model_supported_tags, split_sentences,
        stitch_wav_files, wav_meta, write_pcm16_wav,
    };

    #[test]
    fn parses_pause_and_nghi_tags_in_seconds_and_ms() {
        let segs = prepare_speech_segments(
            "Xin chào [pause 0.5s] thế giới [nghỉ 500ms]",
            &[],
            280,
            0.0,
            0.0,
        );
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].text, "Xin chào");
        assert!((segs[0].pause_after_sec - 0.5).abs() < 1e-6);
        assert_eq!(segs[1].text, "thế giới");
        assert!((segs[1].pause_after_sec - 0.5).abs() < 1e-6);

        let eq_segs = prepare_speech_segments("A [pause=0.75s] B [NGHI: 2]", &[], 280, 0.0, 0.0);
        assert_eq!(eq_segs.len(), 2);
        assert!((eq_segs[0].pause_after_sec - 0.75).abs() < 1e-6);
        assert!((eq_segs[1].pause_after_sec - 2.0).abs() < 1e-6);
    }

    #[test]
    fn handles_consecutive_pause_tags_and_clamps_to_10s() {
        let segs = prepare_speech_segments(
            "Xin chào [pause 6s] [pause 6s] tiếp theo",
            &[],
            280,
            0.0,
            0.0,
        );
        assert_eq!(segs.len(), 2);
        assert!((segs[0].pause_after_sec - 10.0).abs() < 1e-6);
        assert_eq!(segs[1].text, "tiếp theo");
        assert!((segs[1].pause_after_sec - 0.0).abs() < 1e-6);
    }

    #[test]
    fn maps_supported_emotions_and_strips_unsupported_brackets() {
        let supported = vec!["[laughter]".to_string(), "[sigh]".to_string()];
        let segs = prepare_speech_segments(
            "Hay quá [cười]! [unknown tag] Mệt rồi [thở dài].",
            &supported,
            280,
            0.0,
            0.0,
        );
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].text, "Hay quá [laughter]! Mệt rồi [sigh].");
    }

    #[test]
    fn applies_default_single_and_paragraph_newline_pauses() {
        let segs = prepare_speech_segments("Dòng một\nDòng hai\n\nĐoạn hai", &[], 280, 0.0, 0.0);
        assert_eq!(segs.len(), 3);
        assert!((segs[0].pause_after_sec - 0.25).abs() < 1e-6);
        assert!((segs[1].pause_after_sec - 0.45).abs() < 1e-6);
        assert!((segs[2].pause_after_sec - 0.0).abs() < 1e-6);
    }

    #[test]
    fn stitch_wav_files_inserts_silence_for_pause_and_trailing_pause() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.wav");
        let b = dir.path().join("b.wav");
        let out = dir.path().join("out.wav");
        let pcm = vec![0_u8; 24_000 * 2 / 10]; // 0.1s at 24kHz mono PCM16
        write_pcm16_wav(&a, &pcm, 24_000, 1).unwrap();
        write_pcm16_wav(&b, &pcm, 24_000, 1).unwrap();

        stitch_wav_files(&[(a, 0.5), (b, 0.5)], &out).unwrap();
        let (sr, dur) = wav_meta(&out).unwrap();
        assert_eq!(sr, 24_000);
        assert!((dur - 1.2).abs() < 0.02, "expected ~1.2s, got {dur}");
    }

    #[test]
    fn resolves_supported_tags_matrix_per_model() {
        let turbo = resolve_model_supported_tags("ResembleAI/chatterbox-turbo", "chatterbox", "tts", &[]);
        assert_eq!(turbo.sounds.len(), 9);
        assert!(turbo.delivery.is_empty());

        let cb = resolve_model_supported_tags("ResembleAI/chatterbox", "chatterbox", "tts", &[]);
        assert!(cb.sounds.is_empty());
        assert!(cb.delivery.is_empty());

        let cb_onnx = resolve_model_supported_tags(
            "ResembleAI/chatterbox-turbo-ONNX",
            "chatterbox-onnx",
            "tts",
            &[],
        );
        assert_eq!(cb_onnx.sounds.len(), 9);
        assert!(cb_onnx.delivery.is_empty());

        let cb_flash = resolve_model_supported_tags(
            "ResembleAI/chatterbox-flash",
            "chatterbox-flash",
            "tts",
            &[],
        );
        assert!(cb_flash.sounds.is_empty());
        assert!(cb_flash.delivery.is_empty());

        let fish = resolve_model_supported_tags("fishaudio/openaudio-s1-mini", "fish-speech", "tts", &[]);
        assert_eq!(fish.sounds.len(), 6);
        assert_eq!(fish.delivery.len(), 8);
        assert_eq!(fish.syntax, "parentheses");
        let fish_s1_native =
            resolve_model_native_inline_tags("fishaudio/openaudio-s1-mini", "fish-speech", &[]);
        assert!(fish_s1_native.iter().any(|t| t == "(laughing)"));

        let fish_s2 = resolve_model_supported_tags("fishaudio/s2-pro", "fish-speech", "tts", &[]);
        assert_eq!(fish_s2.sounds.len(), 6);
        assert_eq!(fish_s2.delivery.len(), 8);
        assert_eq!(fish_s2.syntax, "brackets");
        let fish_s2_native =
            resolve_model_native_inline_tags("fishaudio/s2-pro", "fish-speech", &[]);
        assert!(fish_s2_native.iter().any(|t| t == "[laugh]"));

        let fish_s2_mlx = resolve_model_supported_tags(
            "mlx-community/fish-audio-s2-pro-8bit",
            "mlx-audio",
            "tts",
            &[],
        );
        assert_eq!(fish_s2_mlx.syntax, "brackets");

        let drama3 = resolve_model_supported_tags(
            "mlx-community/fish-audio-drama-3-4bit",
            "mlx-audio",
            "tts",
            &[],
        );
        assert_eq!(drama3.syntax, "brackets");
        assert!(!drama3.sounds.is_empty());
        assert!(!drama3.delivery.is_empty());
        let fish_s2_mlx_native = resolve_model_native_inline_tags(
            "mlx-community/fish-audio-s2-pro-8bit",
            "mlx-audio",
            &[],
        );
        assert!(fish_s2_mlx_native.iter().any(|t| t == "[laugh]"));

        let supertonic =
            resolve_model_supported_tags("Supertone/supertonic-3", "supertonic", "tts", &[]);
        assert_eq!(supertonic.syntax, "angle");
        let supertonic_native =
            resolve_model_native_inline_tags("Supertone/supertonic-3", "supertonic", &[]);
        assert!(supertonic_native.iter().any(|t| t == "<laugh>"));

        let cosy = resolve_model_supported_tags("FunAudioLLM/CosyVoice2-0.5B", "cosyvoice", "tts", &[]);
        assert_eq!(cosy.sounds.len(), 4);
        assert_eq!(cosy.delivery.len(), 10);

        let qwen_cv = resolve_model_supported_tags("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", "qwen3-tts", "tts", &[]);
        assert!(qwen_cv.sounds.is_empty());
        assert_eq!(qwen_cv.delivery.len(), 10);

        let qwen_base = resolve_model_supported_tags("Qwen/Qwen3-TTS-12Hz-0.6B-Base", "qwen3-tts", "tts", &[]);
        assert!(qwen_base.sounds.is_empty());
        assert!(qwen_base.delivery.is_empty());

        let qwen_06b_cv = resolve_model_supported_tags("Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice", "qwen3-tts", "tts", &[]);
        assert!(qwen_06b_cv.sounds.is_empty());
        assert!(qwen_06b_cv.delivery.is_empty());

        let omni = resolve_model_supported_tags("k2-fsa/OmniVoice", "omnivoice", "tts", &[]);
        assert_eq!(omni.sounds, vec!["[laugh]", "[sigh]"]);
        assert_eq!(omni.delivery, vec!["[whispering]"]);
        assert_eq!(omni.syntax, "brackets_and_structured_instruct");

        let omni_mlx = resolve_model_supported_tags("mlx-community/OmniVoice-8bit", "mlx-audio", "tts", &[]);
        assert_eq!(omni_mlx.sounds, vec!["[laugh]", "[sigh]"]);
        assert_eq!(omni_mlx.delivery, vec!["[whispering]"]);
        assert_eq!(omni_mlx.syntax, "brackets_and_structured_instruct");

        let vieneu = resolve_model_supported_tags("pnnbao-ump/VieNeu-TTS-v3-Turbo", "vieneu-tts", "tts", &[]);
        assert_eq!(vieneu.sounds.len(), 3);
        assert!(vieneu.delivery.is_empty());
    }

    #[test]
    fn maps_canonical_sound_and_delivery_tags_for_each_engine() {
        let fish_native = resolve_model_native_inline_tags("fishaudio/openaudio-s1-mini", "fish-speech", &[]);
        let fish_segs = prepare_speech_segments("[laugh] Hello [whispering] secret", &fish_native, 280, 0.0, 0.0);
        assert_eq!(fish_segs[0].text, "(laughing) Hello (whispering) secret");

        let cosy_native = resolve_model_native_inline_tags("FunAudioLLM/CosyVoice2-0.5B", "cosyvoice", &[]);
        let cosy_segs = prepare_speech_segments("[laugh] Hi [dramatic] watch out", &cosy_native, 280, 0.0, 0.0);
        assert_eq!(cosy_segs[0].text, "<laughter> Hi watch out");
        assert_eq!(cosy_segs[0].delivery_tag.as_deref(), Some("[dramatic]"));

        let vieneu_native = resolve_model_native_inline_tags("pnnbao-ump/VieNeu-TTS", "vieneu-tts", &[]);
        let vieneu_segs = prepare_speech_segments("[laugh] Xin chào [clear throat]", &vieneu_native, 280, 0.0, 0.0);
        assert_eq!(vieneu_segs[0].text, "[cười] Xin chào [hắng giọng]");

        let kokoro_segs = prepare_speech_segments("[laugh] Hello [whispering] world", &[], 280, 0.0, 0.0);
        assert_eq!(kokoro_segs[0].text, "Hello world");

        let qwen_native = resolve_model_native_inline_tags("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", "qwen3-tts", &[]);
        let qwen_segs = prepare_speech_segments("[whispering] Keep quiet.", &qwen_native, 280, 0.0, 0.0);
        assert_eq!(qwen_segs[0].text, "Keep quiet.");
        assert_eq!(qwen_segs[0].delivery_tag.as_deref(), Some("[whispering]"));

        let orpheus_tags =
            resolve_model_supported_tags("unsloth/orpheus-3b-0.1-ft-GGUF", "orpheus-tts", "tts", &[]);
        assert_eq!(orpheus_tags.syntax, "angle");
        assert_eq!(orpheus_tags.sounds.len(), 7);
        let orpheus_native =
            resolve_model_native_inline_tags("unsloth/orpheus-3b-0.1-ft-GGUF", "orpheus-tts", &[]);
        let orpheus_segs =
            prepare_speech_segments("Hi [laugh] wait [sniff] okay.", &orpheus_native, 240, 0.0, 0.0);
        assert_eq!(orpheus_segs[0].text, "Hi <laugh> wait <sniffle> okay.");

        let dia_tags = resolve_model_supported_tags("nari-labs/Dia-1.6B-0626", "dia", "tts", &[]);
        assert_eq!(dia_tags.syntax, "parentheses");
        assert_eq!(dia_tags.sounds.len(), 7);
        assert!(!dia_tags.sounds.iter().any(|s| s == "[S1]" || s == "[S2]"));
        let dia_native =
            resolve_model_native_inline_tags("nari-labs/Dia-1.6B-0626", "dia", &[]);
        let dia_segs = prepare_speech_segments(
            "[S1] Hello [laugh]! [S2] Nice [sigh].",
            &dia_native,
            260,
            0.0,
            0.0,
        );
        assert_eq!(dia_segs[0].text, "[S1] Hello (laughs)! [S2] Nice (sighs).");

        let dia2_mlx_tags =
            resolve_model_supported_tags("nari-labs/Dia2-2B", "dia2", "tts", &[]);
        assert_eq!(dia2_mlx_tags.syntax, "parentheses");
        assert_eq!(dia2_mlx_tags.sounds.len(), 7);
    }

    #[test]
    fn resolves_model_expression_support_per_model_and_voice_kind() {
        let kokoro = resolve_model_expression_support("hexgrad/Kokoro-82M", "kokoro", "tts", false);
        assert!(!kokoro.supports_emotion_tone);
        assert!(!kokoro.supports_style_prompt);
        assert_eq!(kokoro.style_prompt_mode, "none");
        assert!(kokoro.emotion_presets.is_empty());

        let qwen_preset = resolve_model_expression_support(
            "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
            "qwen3-tts",
            "tts",
            false,
        );
        assert!(qwen_preset.supports_emotion_tone);
        assert!(qwen_preset.supports_style_prompt);
        assert_eq!(qwen_preset.style_prompt_mode, "freeform");
        assert_eq!(qwen_preset.emotion_presets.len(), 6);

        let qwen_cloned = resolve_model_expression_support(
            "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
            "qwen3-tts",
            "tts",
            true,
        );
        assert!(!qwen_cloned.supports_emotion_tone);
        assert!(!qwen_cloned.supports_style_prompt);
        assert_eq!(qwen_cloned.style_prompt_mode, "none");

        let qwen_06b = resolve_model_expression_support(
            "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
            "qwen3-tts",
            "tts",
            false,
        );
        assert!(!qwen_06b.supports_emotion_tone);
        assert!(!qwen_06b.supports_style_prompt);

        let omni_preset =
            resolve_model_expression_support("k2-fsa/OmniVoice", "omnivoice", "tts", false);
        assert!(!omni_preset.supports_emotion_tone);
        assert!(omni_preset.supports_style_prompt);
        assert_eq!(omni_preset.style_prompt_mode, "structured_omnivoice");
        assert!(omni_preset.structured_style_hint.is_some());

        let omni_cloned =
            resolve_model_expression_support("k2-fsa/OmniVoice", "omnivoice", "tts", true);
        assert!(!omni_cloned.supports_emotion_tone);
        assert!(!omni_cloned.supports_style_prompt);
        assert_eq!(omni_cloned.style_prompt_mode, "none");

        let cosy =
            resolve_model_expression_support("FunAudioLLM/CosyVoice2-0.5B", "cosyvoice", "tts", false);
        assert!(cosy.supports_emotion_tone);
        assert!(cosy.supports_style_prompt);

        let vieneu = resolve_model_expression_support(
            "pnnbao-ump/VieNeu-TTS-v3-Turbo",
            "vieneu-tts",
            "tts",
            false,
        );
        assert!(!vieneu.supports_emotion_tone);
        assert!(!vieneu.supports_style_prompt);

        let turbo = resolve_model_expression_support(
            "ResembleAI/chatterbox-turbo",
            "chatterbox",
            "tts",
            false,
        );
        assert!(!turbo.supports_emotion_tone);
        assert!(!turbo.supports_style_prompt);

        let cb = resolve_model_expression_support(
            "ResembleAI/chatterbox",
            "chatterbox",
            "tts",
            false,
        );
        assert!(cb.supports_emotion_tone);
        assert_eq!(cb.emotion_presets.len(), 6);
        assert!(!cb.supports_style_prompt);

        let cb_onnx = resolve_model_expression_support(
            "ResembleAI/chatterbox-turbo-ONNX",
            "chatterbox-onnx",
            "tts",
            false,
        );
        assert!(!cb_onnx.supports_emotion_tone);
        assert!(!cb_onnx.supports_style_prompt);

        let cb_flash = resolve_model_expression_support(
            "ResembleAI/chatterbox-flash",
            "chatterbox-flash",
            "tts",
            false,
        );
        assert!(!cb_flash.supports_emotion_tone);
        assert!(!cb_flash.supports_style_prompt);

        let vox = resolve_model_expression_support(
            "mlx-community/VoxCPM2-4bit",
            "mlx-audio",
            "tts",
            false,
        );
        assert!(!vox.supports_emotion_tone);
        assert!(vox.supports_style_prompt);
        assert_eq!(vox.style_prompt_mode, "freeform");
    }

    #[test]
    fn libra_tts_tags_mapping_and_expression_support() {
        let tags = resolve_model_supported_tags("Ekam/Libra-TTS", "libra-tts", "tts", &[]);
        assert_eq!(tags.sounds.len(), 7);
        assert_eq!(tags.delivery.len(), 7);
        assert_eq!(tags.syntax, "angle_and_style");

        let native = resolve_model_native_inline_tags("Ekam/Libra-TTS", "libra-tts", &[]);
        assert!(native.contains(&"<laugh>".to_string()));
        assert!(native.contains(&"<throat-clearing>".to_string()));

        let segs = prepare_speech_segments(
            "[laugh] Hello [clear throat] world",
            &native,
            400,
            0.0,
            0.0,
        );
        assert_eq!(segs[0].text, "<laugh> Hello <throat-clearing> world");

        let expr = resolve_model_expression_support("Ekam/Libra-TTS", "libra-tts", "tts", false);
        assert!(expr.supports_emotion_tone);
        assert!(expr.supports_style_prompt);
        assert_eq!(expr.style_prompt_mode, "structured_libra");
        assert!(expr.structured_style_hint.is_some());
    }

    #[test]
    fn preserves_complete_sentence_within_soft_cap() {
        let limits = resolve_model_chunk_limits("pnnbao-ump/VieNeu-TTS-v3-Turbo", "vieneu-tts");
        let sentence = "Hôm nay chúng ta sẽ cùng nhau khám phá hành trình phát triển công nghệ giọng nói nhân tạo chạy hoàn toàn trên máy tính cá nhân với tốc độ phản hồi cực nhanh và chất lượng âm thanh tự nhiên sống động như người thật đang trò chuyện trực tiếp cùng bạn mỗi ngày mà không cần kết nối Internet hay gửi dữ liệu ra bên ngoài.";
        let len = sentence.chars().count();
        assert!(len > 280 && len <= limits.soft_max_chars, "unexpected len {len}");

        let segs = prepare_speech_segments_with_limits(sentence, &[], limits, 0.25, 0.25);
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].text, sentence);
    }

    #[test]
    fn balanced_split_prefers_clause_and_avoids_orphan_words() {
        let limits = resolve_model_chunk_limits("pnnbao-ump/VieNeu-TTS-v3-Turbo", "vieneu-tts");
        let sentence = "Trong buổi sáng mùa thu dịu nhẹ ở Hà Nội, khi ánh nắng vàng nhạt len qua từng tán lá xanh mướt trên con phố cổ yên bình, mọi người vẫn thong thả đi dạo bên hồ và nhâm nhi ly cà phê nóng thơm lừng, cùng nhau kể lại những câu chuyện giản dị đầy ắp tiếng cười của những ngày đã qua, rồi ai nấy đều mang theo một cảm giác ấm áp khó quên trước khi quay trở lại với nhịp sống hối hả của thành phố đông đúc này.";
        assert!(sentence.chars().count() > limits.hard_max_chars);

        let segs = prepare_speech_segments_with_limits(sentence, &[], limits, 0.25, 0.25);
        assert_eq!(segs.len(), 2);
        assert!(segs[0].text.ends_with(','));
        assert!((segs[0].pause_after_sec - 0.04).abs() < 1e-6);
        assert!(segs[0].text.split_whitespace().count() >= 4);
        assert!(segs[1].text.split_whitespace().count() >= 4);
        assert!(segs.iter().all(|s| s.text.chars().count() <= limits.hard_max_chars));
    }

    #[test]
    fn balanced_split_without_commas_uses_conjunction_and_zero_pause() {
        let limits = resolve_model_chunk_limits("pnnbao-ump/VieNeu-TTS-v3-Turbo", "vieneu-tts");
        let sentence = "Buổi chiều hôm đó cả nhóm quyết định tiếp tục đi bộ thật xa dọc theo bờ sông rộng lớn để ngắm cảnh hoàng hôn buông xuống phía chân trời nhưng càng đi sâu vào con đường nhỏ ven đê thì gió bắt đầu thổi mạnh hơn rất nhiều vì vậy mọi người bảo nhau nhanh chóng quay lại quán nước quen thuộc ở đầu ngõ để trú gió và uống một cốc trà nóng thơm dịu trong lúc chờ trời tạnh mưa hẳn rồi mới về nhà nghỉ ngơi cho kịp buổi họp sáng mai.";
        assert!(sentence.chars().count() > limits.hard_max_chars);
        assert!(!sentence.contains(','));

        let segs = prepare_speech_segments_with_limits(sentence, &[], limits, 0.25, 0.25);
        assert_eq!(segs.len(), 2);
        assert!((segs[0].pause_after_sec - 0.0).abs() < 1e-6);
        let first_word_second = segs[1].text.split_whitespace().next().unwrap_or("");
        assert!(
            matches!(first_word_second, "nhưng" | "vì" | "và" | "để" | "trong" | "rồi"),
            "expected split before conjunction, got {first_word_second:?}"
        );
        assert!(segs[0].text.split_whitespace().count() >= 4);
        assert!(segs[1].text.split_whitespace().count() >= 4);
        assert!(segs.iter().all(|s| s.text.chars().count() <= limits.hard_max_chars));
    }

    #[test]
    fn sentence_split_protects_decimals_abbreviations_and_quotes() {
        let abbr = split_sentences("Theo TS. Nguyễn Văn A. tại TP. HCM, tỷ lệ đạt 7.5% rồi.");
        assert_eq!(abbr.len(), 1);

        let quoted = split_sentences("Anh ấy nói: \"Xin chào!\" Sau đó rời đi.");
        assert_eq!(quoted, vec!["Anh ấy nói: \"Xin chào!\"", "Sau đó rời đi."]);

        let cjk = split_sentences("你好世界。这是第二句！第三句？");
        assert_eq!(cjk, vec!["你好世界。", "这是第二句！", "第三句？"]);
    }

    #[test]
    fn stitch_wav_files_crossfades_zero_pause_segments() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.wav");
        let b = dir.path().join("b.wav");
        let out = dir.path().join("out.wav");

        let frames = 2_400_usize; // 0.1s at 24kHz mono
        let mut pcm_a = Vec::with_capacity(frames * 2);
        let mut pcm_b = Vec::with_capacity(frames * 2);
        for _ in 0..frames {
            pcm_a.extend_from_slice(&10_000_i16.to_le_bytes());
            pcm_b.extend_from_slice(&(-10_000_i16).to_le_bytes());
        }
        write_pcm16_wav(&a, &pcm_a, 24_000, 1).unwrap();
        write_pcm16_wav(&b, &pcm_b, 24_000, 1).unwrap();

        let (sr, dur) = stitch_wav_files(&[(a, 0.0), (b, 0.0)], &out).unwrap();
        assert_eq!(sr, 24_000);
        // 0.1 + 0.1 - 0.012 = 0.188s
        assert!((dur - 0.188).abs() < 0.002, "expected ~0.188s, got {dur}");

        let raw = std::fs::read(&out).unwrap();
        let hdr = super::parse_wav_header(&raw).unwrap();
        let xfade_frames = 288_usize; // 12ms @ 24kHz
        let mid_frame = frames - xfade_frames / 2;
        let off = hdr.data_offset + mid_frame * 2;
        let mid_sample = i16::from_le_bytes([raw[off], raw[off + 1]]);
        assert!(
            mid_sample.abs() < 1500,
            "expected smooth zero-crossing blend at midpoint, got {mid_sample}"
        );
    }

    #[test]
    fn resolve_model_chunk_limits_syncs_with_worker_ceilings() {
        let xtts = resolve_model_chunk_limits("coqui/XTTS-v2", "coqui-tts");
        assert!(xtts.hard_max_chars <= 240);

        let vieneu_gguf = resolve_model_chunk_limits("pnnbao-ump/VieNeu-TTS-q4", "vieneu-tts");
        assert!(vieneu_gguf.hard_max_chars <= 320);

        let vieneu_v3 = resolve_model_chunk_limits("pnnbao-ump/VieNeu-TTS-v3-Turbo", "vieneu-tts");
        assert!(vieneu_v3.hard_max_chars <= 350);

        let kokoro = resolve_model_chunk_limits("onnx-community/Kokoro-82M-v1.0-ONNX", "kokoro");
        assert!(kokoro.hard_max_chars <= 360);

        let qwen = resolve_model_chunk_limits("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", "qwen3-tts");
        assert!(qwen.hard_max_chars <= 400);
    }
}
