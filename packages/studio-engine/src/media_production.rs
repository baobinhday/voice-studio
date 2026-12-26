// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
//! Production, timeline mixing, music audio, SRT, e-book, and ZIP helpers.

use std::collections::{HashMap, HashSet};
use std::env;
use std::fs::{self, File};
use std::io::{Cursor, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::process::Command;
use uuid::Uuid;
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

use crate::error::AppError;
use crate::media::{convert_wav_to_format, parse_wav_header, resolve_ffmpeg, wav_meta};

/// Video extensions accepted for local SRT dubbing video muxing.
pub const VIDEO_MEDIA_EXTENSIONS: &[&str] = &["mp4", "mov", "mkv", "webm", "avi", "m4v", "ts"];

/// Maximum allowed uploaded e-book size (25 MiB).
pub const MAX_BOOK_UPLOAD_BYTES: usize = 25 * 1024 * 1024;

/// Maximum allowed total uncompressed EPUB payload (100 MiB).
pub const MAX_EPUB_UNCOMPRESSED_BYTES: u64 = 100 * 1024 * 1024;

const WIN_RESERVED_NAMES: &[&str] = &[
    "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8",
    "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
];

/// Subtitle cue with optional per-cue voice/model/speed overrides.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SrtEntry {
    pub index: u32,
    pub start_sec: f64,
    pub end_sec: f64,
    pub text: String,
    #[serde(default)]
    pub voice_id: Option<String>,
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default = "default_speed")]
    pub speed: f32,
}

fn default_speed() -> f32 {
    1.0
}

/// Cue entry ready for timestamped WAV assembly.
#[derive(Debug, Clone)]
pub struct TimestampedCue {
    pub index: u32,
    pub start_sec: f64,
    pub end_sec: f64,
    pub wav_path: PathBuf,
    pub tempo: f64,
}

/// Clip placement spec for offline timeline mixdown.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimelineClipSpec {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub generation_id: Option<String>,
    #[serde(default = "default_clip_label")]
    pub label: String,
    pub audio_path: String,
    #[serde(default)]
    pub start_sec: f64,
    #[serde(default)]
    pub offset_sec: f64,
    #[serde(default)]
    pub duration_sec: f64,
    #[serde(default)]
    pub fade_in_sec: f64,
    #[serde(default)]
    pub fade_out_sec: f64,
    #[serde(default)]
    pub gain_db: f64,
}

fn default_clip_label() -> String {
    "Clip".to_string()
}

/// Track spec for offline timeline mixdown.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimelineTrackSpec {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default = "default_track_name")]
    pub name: String,
    #[serde(default = "default_track_type")]
    pub track_type: String,
    #[serde(default)]
    pub order_index: i64,
    #[serde(default)]
    pub gain_db: f64,
    #[serde(default)]
    pub pan: f64,
    #[serde(default)]
    pub muted: bool,
    #[serde(default)]
    pub solo: bool,
    #[serde(default)]
    pub clips: Vec<TimelineClipSpec>,
}

fn default_track_name() -> String {
    "Track".to_string()
}

fn default_track_type() -> String {
    "voice".to_string()
}

/// Locate FFprobe binary from `VOICE_STUDIO_FFPROBE_BIN`, sibling of FFmpeg, or `PATH`.
#[must_use]
pub fn resolve_ffprobe() -> Option<PathBuf> {
    if let Ok(explicit) = env::var("VOICE_STUDIO_FFPROBE_BIN") {
        let p = PathBuf::from(explicit.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    let name = if cfg!(windows) {
        "ffprobe.exe"
    } else {
        "ffprobe"
    };
    if let Some(ffmpeg) = resolve_ffmpeg()
        && let Some(parent) = ffmpeg.parent()
    {
        let sibling = parent.join(name);
        if sibling.is_file() {
            return Some(sibling);
        }
    }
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

/// Measure audio duration in seconds (fast WAV header parse first, then `ffprobe` fallback).
pub async fn probe_audio_duration(path: &Path) -> f64 {
    if let Ok((_, dur)) = wav_meta(path)
        && dur.is_finite()
        && dur >= 0.0
    {
        return (dur * 1000.0).round() / 1000.0;
    }
    let Some(ffprobe) = resolve_ffprobe() else {
        return 0.0;
    };
    let output = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
        ])
        .arg(path)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .await;
    let Ok(out) = output else {
        return 0.0;
    };
    if !out.status.success() {
        return 0.0;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let parsed = text.trim().parse::<f64>().unwrap_or(0.0);
    if parsed.is_finite() && parsed > 0.0 {
        (parsed * 1000.0).round() / 1000.0
    } else {
        0.0
    }
}

async fn run_ffmpeg_checked(args: &[String], context: &str) -> Result<(), AppError> {
    let ffmpeg = resolve_ffmpeg()
        .ok_or_else(|| AppError::Internal("ffmpeg binary not found".into()))?;
    let output = Command::new(ffmpeg)
        .args(args)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .await
        .map_err(|e| AppError::Internal(format!("{context} spawn failed: {e}")))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let tail = if stderr.len() > 800 {
            format!("...{}", &stderr[stderr.ceil_char_boundary(stderr.len() - 800)..])
        } else {
            stderr.trim().to_string()
        };
        return Err(AppError::Internal(format!("{context}: {tail}")));
    }
    Ok(())
}

/// Normalize any audio file into 24 kHz mono PCM16 WAV (copies directly if already matching).
pub async fn normalize_to_24k_mono_wav(src: &Path, dst: &Path) -> Result<f64, AppError> {
    if !src.is_file() {
        return Err(AppError::NotFound(format!(
            "Audio file not found: {}",
            src.display()
        )));
    }
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)?;
    }
    if src
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("wav"))
        && let Ok(bytes) = fs::read(src)
        && let Ok(hdr) = parse_wav_header(&bytes)
        && hdr.audio_format == 1
        && hdr.channels == 1
        && hdr.sample_rate == 24_000
        && hdr.bits_per_sample == 16
    {
        if src != dst {
            fs::copy(src, dst)?;
        }
        return Ok(wav_meta(dst).map(|(_, d)| d).unwrap_or(0.0));
    }

    let args = vec![
        "-y".into(),
        "-i".into(),
        src.to_string_lossy().into_owned(),
        "-vn".into(),
        "-ac".into(),
        "1".into(),
        "-ar".into(),
        "24000".into(),
        "-c:a".into(),
        "pcm_s16le".into(),
        dst.to_string_lossy().into_owned(),
    ];
    run_ffmpeg_checked(&args, "ffmpeg normalize 24k mono failed").await?;
    Ok(wav_meta(dst).map(|(_, d)| d).unwrap_or(0.0))
}

/// Post-TTS voice tone shaping parameters applied via FFmpeg built-in filters.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct VoiceToneDsp {
    pub pitch_semitones: f32,
    pub warmth_db: f32,
    pub brightness_db: f32,
}

impl VoiceToneDsp {
    /// Clamp parameters to safe single-stage FFmpeg bounds (`atempo` in 0.5..2.0).
    #[must_use]
    pub fn clamped(self) -> Self {
        let clamp = |v: f32, lo: f32, hi: f32| if v.is_finite() { v.clamp(lo, hi) } else { 0.0 };
        Self {
            pitch_semitones: clamp(self.pitch_semitones, -4.0, 4.0),
            warmth_db: clamp(self.warmth_db, -6.0, 6.0),
            brightness_db: clamp(self.brightness_db, -6.0, 6.0),
        }
    }

    /// Return `true` when all parameters are effectively zero (skip FFmpeg).
    #[must_use]
    pub fn is_neutral(&self) -> bool {
        let c = self.clamped();
        c.pitch_semitones.abs() < 0.05 && c.warmth_db.abs() < 0.1 && c.brightness_db.abs() < 0.1
    }

    /// Short deterministic fingerprint for preview cache keys.
    #[must_use]
    pub fn cache_key(&self) -> String {
        let c = self.clamped();
        format!(
            "p{:+.1}_w{:+.1}_b{:+.1}",
            c.pitch_semitones, c.warmth_db, c.brightness_db
        )
    }
}

/// Build an FFmpeg `-af` filter string for [`VoiceToneDsp`] at `sample_rate`, or `None` if neutral.
#[must_use]
pub fn build_voice_tone_filter(sample_rate: u32, dsp: VoiceToneDsp) -> Option<String> {
    let c = dsp.clamped();
    if c.is_neutral() {
        return None;
    }
    let sr = sample_rate.max(8_000);
    let mut filters = Vec::new();
    if c.pitch_semitones.abs() >= 0.05 {
        let factor = 2.0_f64.powf(f64::from(c.pitch_semitones) / 12.0);
        filters.push(format!(
            "asetrate={:.2},aresample={sr},atempo={:.6}",
            f64::from(sr) * factor,
            1.0 / factor
        ));
    }
    if c.warmth_db.abs() >= 0.1 {
        filters.push(format!("bass=g={:.2}:f=180:w=0.6", c.warmth_db));
    }
    if c.brightness_db.abs() >= 0.1 {
        filters.push(format!("treble=g={:.2}:f=3200:w=0.6", c.brightness_db));
    }
    filters.push("alimiter=limit=0.95".to_string());
    Some(filters.join(","))
}

/// Apply post-TTS voice tone shaping in place via FFmpeg (`0ms` no-op when neutral).
pub async fn apply_voice_tone_dsp(wav_path: &Path, dsp: VoiceToneDsp) -> Result<(u32, f64), AppError> {
    let clamped = dsp.clamped();
    if clamped.is_neutral() {
        return wav_meta(wav_path).map_err(|e| AppError::Internal(e.to_string()));
    }
    let sr = wav_meta(wav_path).map(|(r, _)| r).unwrap_or(24_000).max(8_000);
    let Some(filter_chain) = build_voice_tone_filter(sr, clamped) else {
        return wav_meta(wav_path).map_err(|e| AppError::Internal(e.to_string()));
    };
    let parent = wav_path.parent().unwrap_or_else(|| Path::new("."));
    let stem = wav_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("voice");
    let tmp_path = parent.join(format!(
        "{stem}.dsp_{}.wav",
        &Uuid::new_v4().simple().to_string()[..10]
    ));
    let args = vec![
        "-y".into(),
        "-i".into(),
        wav_path.to_string_lossy().into_owned(),
        "-af".into(),
        filter_chain,
        "-ar".into(),
        sr.to_string(),
        "-c:a".into(),
        "pcm_s16le".into(),
        tmp_path.to_string_lossy().into_owned(),
    ];
    if let Err(err) = run_ffmpeg_checked(&args, "ffmpeg voice tone DSP failed").await {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp_path, wav_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err.into());
    }
    wav_meta(wav_path).map_err(|e| AppError::Internal(e.to_string()))
}

/// Normalize an uploaded voice reference clip into 24 kHz mono PCM16 WAV with optional trim/cleanup.
pub async fn normalize_voice_sample(
    src: &Path,
    dst: &Path,
    trim_start_sec: Option<f64>,
    trim_end_sec: Option<f64>,
    clean_audio: bool,
) -> Result<f64, AppError> {
    if !src.is_file() {
        return Err(AppError::NotFound(format!(
            "Audio file not found: {}",
            src.display()
        )));
    }
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)?;
    }

    let build_args = |with_clean: bool| {
        let mut args = vec!["-y".to_string()];
        if let Some(start) = trim_start_sec.filter(|v| v.is_finite() && *v > 0.0) {
            args.push("-ss".to_string());
            args.push(format!("{start:.3}"));
        }
        args.push("-i".to_string());
        args.push(src.to_string_lossy().into_owned());
        if let Some(end) = trim_end_sec.filter(|v| v.is_finite() && *v > 0.0) {
            let start = trim_start_sec.filter(|v| v.is_finite() && *v > 0.0).unwrap_or(0.0);
            if end > start {
                args.push("-t".to_string());
                args.push(format!("{:.3}", end - start));
            }
        }
        args.push("-vn".to_string());
        if with_clean {
            args.push("-af".to_string());
            args.push("highpass=f=80,afftdn=nf=-25,loudnorm=I=-16:TP=-1.5:LRA=11".to_string());
        }
        args.extend([
            "-ac".to_string(),
            "1".to_string(),
            "-ar".to_string(),
            "24000".to_string(),
            "-c:a".to_string(),
            "pcm_s16le".to_string(),
            dst.to_string_lossy().into_owned(),
        ]);
        args
    };

    if clean_audio {
        if run_ffmpeg_checked(&build_args(true), "ffmpeg clean voice sample failed")
            .await
            .is_err()
        {
            let _ = fs::remove_file(dst);
            run_ffmpeg_checked(&build_args(false), "ffmpeg normalize voice sample failed").await?;
        }
    } else {
        run_ffmpeg_checked(&build_args(false), "ffmpeg normalize voice sample failed").await?;
    }
    Ok(wav_meta(dst).map(|(_, d)| d).unwrap_or(0.0))
}

/// Convert uploaded audio/media into standard stereo 44.1 kHz PCM16 WAV for Music/SVC workers.
pub async fn ensure_stereo_44k_wav(src: &Path, dst: &Path) -> Result<PathBuf, AppError> {
    if !src.is_file() {
        return Err(AppError::NotFound(format!(
            "Input audio not found: {}",
            src.display()
        )));
    }
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)?;
    }
    if src
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("wav"))
    {
        fs::copy(src, dst)?;
        return Ok(dst.to_path_buf());
    }
    let args = vec![
        "-y".into(),
        "-i".into(),
        src.to_string_lossy().into_owned(),
        "-vn".into(),
        "-acodec".into(),
        "pcm_s16le".into(),
        "-ar".into(),
        "44100".into(),
        "-ac".into(),
        "2".into(),
        dst.to_string_lossy().into_owned(),
    ];
    run_ffmpeg_checked(&args, "ffmpeg stereo 44.1k conversion failed").await?;
    Ok(dst.to_path_buf())
}

/// Apply EBU R128 loudness normalization via FFmpeg `loudnorm` and encode to `output_format`.
pub async fn normalize_loudness(
    src_wav: &Path,
    dst_path: &Path,
    target_lufs: f64,
    output_format: &str,
) -> Result<(), AppError> {
    let parent = dst_path
        .parent()
        .ok_or_else(|| AppError::Internal("invalid output path".into()))?;
    fs::create_dir_all(parent)?;
    let temp_norm = parent.join(format!(
        ".loudnorm_{}.wav",
        &Uuid::new_v4().simple().to_string()[..10]
    ));
    let args = vec![
        "-y".into(),
        "-i".into(),
        src_wav.to_string_lossy().into_owned(),
        "-af".into(),
        format!("loudnorm=I={target_lufs}:TP=-1.5:LRA=11"),
        "-ar".into(),
        "24000".into(),
        "-ac".into(),
        "1".into(),
        "-sample_fmt".into(),
        "s16".into(),
        temp_norm.to_string_lossy().into_owned(),
    ];
    let norm_res = run_ffmpeg_checked(&args, "ffmpeg loudnorm failed").await;
    if let Err(err) = norm_res {
        let _ = fs::remove_file(&temp_norm);
        return Err(err);
    }

    let encode_res = if output_format.eq_ignore_ascii_case("wav") {
        fs::rename(&temp_norm, dst_path)
            .or_else(|_| fs::copy(&temp_norm, dst_path).map(|_| ()))
            .map_err(AppError::from)
    } else {
        convert_wav_to_format(&temp_norm, output_format, dst_path).await
    };
    let _ = fs::remove_file(&temp_norm);
    encode_res
}

fn build_atempo_filter(tempo: f64) -> String {
    let mut remaining = tempo.max(0.5);
    let mut stages = Vec::new();
    while remaining > 2.0 {
        stages.push("atempo=2.0".to_string());
        remaining /= 2.0;
    }
    while remaining < 0.5 {
        stages.push("atempo=0.5".to_string());
        remaining /= 0.5;
    }
    stages.push(format!("atempo={remaining:.4}"));
    stages.join(",")
}

/// Write a silent mono PCM16 WAV file of `duration_sec` seconds.
pub fn write_silence_wav(
    path: &Path,
    duration_sec: f64,
    sample_rate: u32,
) -> Result<f64, AppError> {
    let sr = sample_rate.max(8_000);
    let frames = (duration_sec.max(0.05) * f64::from(sr)).round().max(1.0) as usize;
    let silence = vec![0_u8; frames * 2];
    crate::media::write_pcm16_wav(path, &silence, sr, 1)
}

fn read_wav_as_f32_mono(path: &Path) -> Result<(u32, Vec<f32>), AppError> {
    let bytes = fs::read(path)?;
    let hdr = parse_wav_header(&bytes)?;
    let ch = usize::from(hdr.channels.max(1));
    let end = hdr.data_offset.saturating_add(hdr.data_len).min(bytes.len());
    let data = &bytes[hdr.data_offset..end];

    match (hdr.audio_format, hdr.bits_per_sample) {
        (1, 16) => {
            let frame_bytes = ch * 2;
            let frames = data.len() / frame_bytes;
            let mut out = Vec::with_capacity(frames);
            if ch == 1 {
                for chunk in data.chunks_exact(2) {
                    let s = i16::from_le_bytes([chunk[0], chunk[1]]);
                    out.push(f32::from(s) / 32768.0);
                }
            } else {
                let inv = 1.0 / (ch as f32 * 32768.0);
                for frame in data.chunks_exact(frame_bytes) {
                    let mut sum = 0.0_f32;
                    for c in frame.chunks_exact(2) {
                        sum += f32::from(i16::from_le_bytes([c[0], c[1]]));
                    }
                    out.push(sum * inv);
                }
            }
            Ok((hdr.sample_rate, out))
        }
        (3, 32) => {
            let frame_bytes = ch * 4;
            let frames = data.len() / frame_bytes;
            let mut out = Vec::with_capacity(frames);
            if ch == 1 {
                for chunk in data.chunks_exact(4) {
                    let s = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    out.push(if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 });
                }
            } else {
                let inv = 1.0 / (ch as f32);
                for frame in data.chunks_exact(frame_bytes) {
                    let mut sum = 0.0_f32;
                    for c in frame.chunks_exact(4) {
                        let s = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                        sum += if s.is_finite() { s } else { 0.0 };
                    }
                    out.push((sum * inv).clamp(-1.0, 1.0));
                }
            }
            Ok((hdr.sample_rate, out))
        }
        _ => Err(AppError::BadRequest(format!(
            "Unsupported WAV format={} bits={}",
            hdr.audio_format, hdr.bits_per_sample
        ))),
    }
}

#[inline]
fn f32_to_i16(sample: f32) -> i16 {
    (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16
}

fn resample_catmull_rom(samples: &[f32], src_sr: u32, dst_sr: u32) -> Vec<i16> {
    if samples.is_empty() || src_sr == 0 || dst_sr == 0 {
        return Vec::new();
    }
    let ratio = f64::from(src_sr) / f64::from(dst_sr);
    let out_len = ((samples.len() as f64) * f64::from(dst_sr) / f64::from(src_sr))
        .round()
        .max(1.0) as usize;
    let last = samples.len() as isize - 1;
    let at = |idx: isize| -> f32 { samples[idx.clamp(0, last) as usize] };

    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let base = pos.floor() as isize;
        let t = (pos - base as f64) as f32;
        let p0 = at(base - 1);
        let p1 = at(base);
        let p2 = at(base + 1);
        let p3 = at(base + 2);
        let t2 = t * t;
        let t3 = t2 * t;
        let val = 0.5
            * ((2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3);
        out.push(f32_to_i16(val));
    }
    out
}

/// Decode a PCM16 or IEEE float32 WAV file into mono PCM16 samples at `target_sr` without FFmpeg.
pub fn read_wav_as_pcm16_mono(path: &Path, target_sr: u32) -> Result<Vec<i16>, AppError> {
    let bytes = fs::read(path)?;
    let hdr = parse_wav_header(&bytes)?;
    if hdr.audio_format == 1
        && hdr.bits_per_sample == 16
        && hdr.channels == 1
        && hdr.sample_rate == target_sr
    {
        let end = hdr.data_offset.saturating_add(hdr.data_len).min(bytes.len());
        let data = &bytes[hdr.data_offset..end];
        let mut out = Vec::with_capacity(data.len() / 2);
        for chunk in data.chunks_exact(2) {
            out.push(i16::from_le_bytes([chunk[0], chunk[1]]));
        }
        return Ok(out);
    }

    let (src_sr, mono_f32) = read_wav_as_f32_mono(path)?;
    if src_sr == target_sr {
        return Ok(mono_f32.into_iter().map(f32_to_i16).collect());
    }
    if src_sr == target_sr.saturating_mul(2) {
        let mut out = Vec::with_capacity(mono_f32.len() / 2);
        for pair in mono_f32.chunks_exact(2) {
            out.push(f32_to_i16(0.5 * (pair[0] + pair[1])));
        }
        return Ok(out);
    }
    Ok(resample_catmull_rom(&mono_f32, src_sr, target_sr))
}

fn write_wav_header_to<W: Write>(writer: &mut W, data_len: u32, sample_rate: u32) -> std::io::Result<()> {
    let byte_rate = sample_rate.saturating_mul(2);
    let riff_len = 36_u32.saturating_add(data_len);
    writer.write_all(b"RIFF")?;
    writer.write_all(&riff_len.to_le_bytes())?;
    writer.write_all(b"WAVE")?;
    writer.write_all(b"fmt ")?;
    writer.write_all(&16_u32.to_le_bytes())?;
    writer.write_all(&1_u16.to_le_bytes())?;
    writer.write_all(&1_u16.to_le_bytes())?;
    writer.write_all(&sample_rate.to_le_bytes())?;
    writer.write_all(&byte_rate.to_le_bytes())?;
    writer.write_all(&2_u16.to_le_bytes())?;
    writer.write_all(&16_u16.to_le_bytes())?;
    writer.write_all(b"data")?;
    writer.write_all(&data_len.to_le_bytes())?;
    Ok(())
}

/// Speed up audio with pitch preservation if it exceeds `target_duration_sec`.
pub async fn time_stretch_wav(
    src_wav: &Path,
    dst_wav: &Path,
    target_duration_sec: f64,
    max_speedup: f64,
) -> Result<(f64, f64), AppError> {
    if let Some(parent) = dst_wav.parent() {
        fs::create_dir_all(parent)?;
    }
    let actual = wav_meta(src_wav).map(|(_, d)| d).unwrap_or(0.0);
    if target_duration_sec <= 0.05 || actual <= target_duration_sec + 0.02 {
        if src_wav != dst_wav {
            fs::copy(src_wav, dst_wav)?;
        }
        return Ok((actual, 1.0));
    }
    let raw_tempo = actual / target_duration_sec;
    let tempo = raw_tempo.clamp(1.0, max_speedup.max(1.0));
    if tempo <= 1.02 {
        if src_wav != dst_wav {
            fs::copy(src_wav, dst_wav)?;
        }
        return Ok((actual, 1.0));
    }

    let args = vec![
        "-y".into(),
        "-i".into(),
        src_wav.to_string_lossy().into_owned(),
        "-filter:a".into(),
        build_atempo_filter(tempo),
        "-ac".into(),
        "1".into(),
        "-ar".into(),
        "24000".into(),
        "-sample_fmt".into(),
        "s16".into(),
        dst_wav.to_string_lossy().into_owned(),
    ];
    run_ffmpeg_checked(&args, "ffmpeg atempo failed").await?;
    let out_dur = wav_meta(dst_wav).map(|(_, d)| d).unwrap_or(0.0);
    Ok((out_dur, (tempo * 1000.0).round() / 1000.0))
}

/// Patch a single cue's PCM16 mono region in-place inside `raw_wav` without loading the full file into RAM.
///
/// For interior cues (`max_end_sec` is `Some`), samples are capped cleanly before the next cue's start
/// and any leftover tail from the previous cue is zeroed so neighboring cues stay bit-for-bit untouched.
/// For the last cue (`max_end_sec` is `None`), the WAV file is truncated or extended to fit `new_samples`.
pub fn patch_wav_region(
    raw_wav: &Path,
    sample_rate: u32,
    actual_start_sec: f64,
    old_duration_sec: f64,
    max_end_sec: Option<f64>,
    new_samples: &[i16],
) -> Result<(f64, f64), AppError> {
    use std::fs::OpenOptions;
    use std::io::{Read, Seek, SeekFrom};

    let mut file = OpenOptions::new().read(true).write(true).open(raw_wav)?;
    let file_len = file.metadata()?.len();
    let head_len = file_len.min(4096) as usize;
    let mut head_buf = vec![0_u8; head_len];
    file.read_exact(&mut head_buf)?;
    let hdr = parse_wav_header(&head_buf)?;
    if hdr.audio_format != 1 || hdr.bits_per_sample != 16 || hdr.channels != 1 {
        return Err(AppError::BadRequest(format!(
            "Cannot patch non-PCM16 mono WAV (format={}, bits={}, ch={})",
            hdr.audio_format, hdr.bits_per_sample, hdr.channels
        )));
    }
    if hdr.sample_rate != sample_rate {
        return Err(AppError::BadRequest(format!(
            "WAV sample rate mismatch: expected {sample_rate}, got {}",
            hdr.sample_rate
        )));
    }

    let sr = f64::from(sample_rate.max(1));
    let actual_data_bytes = file_len.saturating_sub(hdr.data_offset as u64);
    let declared_data_bytes = if hdr.data_offset >= 4 {
        u32::from_le_bytes([
            head_buf[hdr.data_offset - 4],
            head_buf[hdr.data_offset - 3],
            head_buf[hdr.data_offset - 2],
            head_buf[hdr.data_offset - 1],
        ]) as u64
    } else {
        actual_data_bytes
    };
    let valid_data_bytes = actual_data_bytes.min(declared_data_bytes.max(actual_data_bytes));
    let total_frames = (valid_data_bytes / 2) as usize;
    let start_frame = (actual_start_sec.max(0.0) * sr).round() as usize;
    let old_frames = (old_duration_sec.max(0.0) * sr).round() as usize;

    let (clear_end_frame, max_write_frames, is_last_cue) = if let Some(next_start) = max_end_sec {
        let limit_frame = (next_start.max(actual_start_sec) * sr).round() as usize;
        (
            start_frame.saturating_add(old_frames).min(limit_frame).min(total_frames),
            limit_frame.saturating_sub(start_frame),
            false,
        )
    } else {
        (
            total_frames.max(start_frame.saturating_add(old_frames)),
            usize::MAX,
            true,
        )
    };

    let mut was_truncated = false;
    let cap_frames = if !is_last_cue && new_samples.len() > max_write_frames {
        was_truncated = true;
        if max_write_frames > 120 {
            max_write_frames - 60
        } else {
            max_write_frames
        }
    } else {
        new_samples.len().min(max_write_frames)
    };

    let mut write_samples = new_samples[..cap_frames].to_vec();
    let len = write_samples.len();
    if len > 4 {
        let fade_in = 72_usize.min(len / 4);
        for (i, s) in write_samples[..fade_in].iter_mut().enumerate() {
            let gain = (i as f32 + 1.0) / fade_in as f32;
            *s = (f32::from(*s) * gain).round() as i16;
        }
        let fade_out_target = if was_truncated { 240_usize } else { 72_usize };
        let fade_out = fade_out_target.min(len / 4);
        for (i, s) in write_samples[len - fade_out..].iter_mut().enumerate() {
            let gain = 1.0 - (i as f32 + 1.0) / fade_out as f32;
            *s = (f32::from(*s) * gain).round() as i16;
        }
    }

    const ZERO_BUF: [u8; 16 * 1024] = [0_u8; 16 * 1024];
    let write_zeros = |f: &mut fs::File, mut count_bytes: usize| -> std::io::Result<()> {
        while count_bytes > 0 {
            let chunk = count_bytes.min(ZERO_BUF.len());
            f.write_all(&ZERO_BUF[..chunk])?;
            count_bytes -= chunk;
        }
        Ok(())
    };

    if start_frame > total_frames {
        let pad_bytes = (start_frame - total_frames).saturating_mul(2);
        file.seek(SeekFrom::Start(hdr.data_offset as u64 + (total_frames as u64) * 2))?;
        write_zeros(&mut file, pad_bytes)?;
    }

    let mut pcm_bytes = Vec::with_capacity(write_samples.len().saturating_mul(2));
    for s in &write_samples {
        pcm_bytes.extend_from_slice(&s.to_le_bytes());
    }
    file.seek(SeekFrom::Start(hdr.data_offset as u64 + (start_frame as u64) * 2))?;
    file.write_all(&pcm_bytes)?;

    let written_end = start_frame.saturating_add(write_samples.len());
    let new_total_frames = if is_last_cue {
        let new_bytes_len = hdr.data_offset as u64 + (written_end as u64) * 2;
        file.set_len(new_bytes_len)?;
        written_end
    } else {
        if written_end < clear_end_frame {
            write_zeros(&mut file, (clear_end_frame - written_end).saturating_mul(2))?;
        }
        total_frames.max(written_end)
    };

    let new_data_bytes = (new_total_frames as u64).saturating_mul(2);
    if new_data_bytes > u64::from(u32::MAX - 36) {
        return Err(AppError::BadRequest(
            "Patched WAV exceeds 4 GiB RIFF limit; export as MP3 or FLAC for ultra-long projects."
                .into(),
        ));
    }

    if new_total_frames != total_frames {
        if hdr.data_offset == 44 {
            file.seek(SeekFrom::Start(0))?;
            write_wav_header_to(&mut file, new_data_bytes as u32, sample_rate)?;
        } else {
            let riff_len = 36_u32.saturating_add(new_data_bytes as u32);
            file.seek(SeekFrom::Start(4))?;
            file.write_all(&riff_len.to_le_bytes())?;
            file.seek(SeekFrom::Start((hdr.data_offset - 4) as u64))?;
            file.write_all(&(new_data_bytes as u32).to_le_bytes())?;
        }
    }
    file.flush()?;

    Ok((round3(new_total_frames as f64 / sr), round3(write_samples.len() as f64 / sr)))
}

/// Stream-assemble normalized PCM16 mono WAV cues at target timestamps using pure-Rust resampling.
///
/// Falls back to FFmpeg per cue only if a cue uses a non-PCM WAV encoding.
pub async fn assemble_timestamped_track(
    cues: &[TimestampedCue],
    output_wav: &Path,
    sample_rate: u32,
) -> Result<(f64, Vec<Value>), AppError> {
    use std::io::{BufWriter, Seek, SeekFrom};

    if let Some(parent) = output_wav.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut ordered = cues.to_vec();
    ordered.sort_by(|a, b| {
        a.start_sec
            .total_cmp(&b.start_sec)
            .then_with(|| a.index.cmp(&b.index))
    });

    // Decode/resample in pure Rust first; only fall back to FFmpeg for unsupported encodings.
    let mut fallback_norm_paths: HashMap<usize, PathBuf> = HashMap::new();
    for (idx, cue) in ordered.iter().enumerate() {
        if read_wav_as_pcm16_mono(&cue.wav_path, sample_rate).is_err() {
            let norm_path = cue.wav_path.with_extension(format!("norm{idx}.wav"));
            if let Err(err) = normalize_to_24k_mono_wav(&cue.wav_path, &norm_path).await {
                let _ = fs::remove_file(&norm_path);
                return Err(err);
            }
            fallback_norm_paths.insert(idx, norm_path);
        }
    }

    let out_path = output_wav.to_path_buf();
    let res = tokio::task::spawn_blocking(move || -> Result<(f64, Vec<Value>), AppError> {
        let file = File::create(&out_path)?;
        let mut writer = BufWriter::with_capacity(64 * 1024, file);
        write_wav_header_to(&mut writer, 0, sample_rate)?;

        const ZERO_BUF: [u8; 16 * 1024] = [0_u8; 16 * 1024];
        let mut cursor_sec = 0.0_f64;
        let mut total_data_bytes: u64 = 0;
        let mut pcm_bytes: Vec<u8> = Vec::new();
        let mut timing_report = Vec::with_capacity(ordered.len());

        for (idx, cue) in ordered.iter().enumerate() {
            let src_path = fallback_norm_paths
                .get(&idx)
                .map(PathBuf::as_path)
                .unwrap_or(&cue.wav_path);
            let samples = read_wav_as_pcm16_mono(src_path, sample_rate)?;
            if let Some(tmp_norm) = fallback_norm_paths.get(&idx) {
                let _ = fs::remove_file(tmp_norm);
            }

            let actual_start = cue.start_sec.max(cursor_sec);
            let gap_sec = (actual_start - cursor_sec).max(0.0);
            let gap_frames = (gap_sec * f64::from(sample_rate)).round() as usize;
            let mut gap_bytes = gap_frames.saturating_mul(2);
            while gap_bytes > 0 {
                let chunk = gap_bytes.min(ZERO_BUF.len());
                writer.write_all(&ZERO_BUF[..chunk])?;
                total_data_bytes = total_data_bytes.saturating_add(chunk as u64);
                gap_bytes -= chunk;
            }

            pcm_bytes.clear();
            pcm_bytes.reserve(samples.len().saturating_mul(2));
            for s in &samples {
                pcm_bytes.extend_from_slice(&s.to_le_bytes());
            }
            writer.write_all(&pcm_bytes)?;
            total_data_bytes = total_data_bytes.saturating_add(pcm_bytes.len() as u64);

            let actual_duration = samples.len() as f64 / f64::from(sample_rate.max(1));
            cursor_sec = actual_start + actual_duration;
            timing_report.push(json!({
                "index": cue.index,
                "target_start": round3(cue.start_sec),
                "target_end": round3(cue.end_sec),
                "actual_start": round3(actual_start),
                "actual_duration": round3(actual_duration),
                "tempo": cue.tempo,
                "drift_sec": round3(actual_start - cue.start_sec),
            }));
        }

        if total_data_bytes > u64::from(u32::MAX - 36) {
            return Err(AppError::BadRequest(
                "Merged WAV exceeds 4 GiB RIFF limit; export as MP3 or FLAC for ultra-long projects.".into(),
            ));
        }

        writer.flush()?;
        let mut file = writer
            .into_inner()
            .map_err(|e| AppError::Internal(format!("WAV buffer flush failed: {e}")))?;
        file.seek(SeekFrom::Start(0))?;
        write_wav_header_to(&mut file, total_data_bytes as u32, sample_rate)?;
        file.flush()?;

        let total_frames = total_data_bytes / 2;
        let total_dur = total_frames as f64 / f64::from(sample_rate.max(1));
        Ok((round3(total_dur), timing_report))
    })
    .await
    .map_err(|e| AppError::Internal(format!("WAV assembly task panicked: {e}")))?;

    res
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

/// Mux dubbed WAV audio onto a source video with `-c:v copy` (or `libx264` fallback).
pub async fn mux_dubbed_video(
    video_path: &Path,
    dubbed_wav: &Path,
    output_mp4: &Path,
    original_audio_mode: &str,
    original_volume: f64,
) -> Result<(), AppError> {
    if let Some(parent) = output_mp4.parent() {
        fs::create_dir_all(parent)?;
    }
    let vol = original_volume.clamp(0.0, 1.0);
    let wants_duck = original_audio_mode == "duck" && vol > 0.01;
    let codec_attempts: [&[&str]; 2] = [
        &["-c:v", "copy"],
        &["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"],
    ];

    let mut last_err = String::new();
    for codec_args in codec_attempts {
        let modes: &[bool] = if wants_duck { &[true, false] } else { &[false] };
        for &use_duck in modes {
            let mut args = vec![
                "-y".into(),
                "-i".into(),
                video_path.to_string_lossy().into_owned(),
                "-i".into(),
                dubbed_wav.to_string_lossy().into_owned(),
            ];
            if use_duck {
                let graph = format!(
                    "[0:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,volume={vol:.3}[bg];\
                     [1:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,asplit=2[voice][sc];\
                     [bg][sc]sidechaincompress=threshold=0.02:ratio=6:attack=25:release=350[ducked];\
                     [ducked][voice]amix=inputs=2:duration=longest:normalize=0[aout]"
                );
                args.extend([
                    "-filter_complex".into(),
                    graph,
                    "-map".into(),
                    "0:v:0".into(),
                    "-map".into(),
                    "[aout]".into(),
                ]);
            } else {
                args.extend([
                    "-map".into(),
                    "0:v:0".into(),
                    "-map".into(),
                    "1:a:0".into(),
                ]);
            }
            for &c in codec_args {
                args.push(c.to_string());
            }
            args.extend([
                "-c:a".into(),
                "aac".into(),
                "-b:a".into(),
                "192k".into(),
                "-movflags".into(),
                "+faststart".into(),
                output_mp4.to_string_lossy().into_owned(),
            ]);

            match run_ffmpeg_checked(&args, "ffmpeg video dub muxing failed").await {
                Ok(()) => return Ok(()),
                Err(err) => {
                    let _ = fs::remove_file(output_mp4);
                    last_err = err.to_string();
                }
            }
        }
    }
    Err(AppError::Internal(last_err))
}

fn escape_ffmetadata(value: &str) -> String {
    value
        .replace('\\', "\\\\")
        .replace('=', "\\=")
        .replace(';', "\\;")
        .replace('#', "\\#")
        .replace('\n', " ")
}

/// Concatenate chapter WAVs with optional pauses, metadata, and cover art into `.m4b` or `.mp3`.
#[allow(clippy::too_many_arguments)]
pub async fn export_m4b_audiobook(
    chapters: &[(String, PathBuf)],
    output_path: &Path,
    title: &str,
    author: &str,
    target_lufs: Option<f64>,
    cover_image_path: Option<&Path>,
    chapter_pause_sec: f64,
    output_format: &str,
) -> Result<Vec<Value>, AppError> {
    if chapters.is_empty() {
        return Err(AppError::BadRequest(
            "Cannot export audiobook without chapters".into(),
        ));
    }
    let parent = output_path
        .parent()
        .ok_or_else(|| AppError::Internal("invalid audiobook output path".into()))?;
    fs::create_dir_all(parent)?;
    let work_id = Uuid::new_v4().simple().to_string()[..10].to_string();
    let concat_file = parent.join(format!(".concat_{work_id}.txt"));
    let meta_file = parent.join(format!(".ffmeta_{work_id}.txt"));
    let mut norm_paths: Vec<PathBuf> = Vec::new();
    let mut silence_wav: Option<PathBuf> = None;

    let res: Result<Vec<Value>, AppError> = async {
        let mut pause_ms: u64 = 0;
        let mut escaped_silence = String::new();
        if chapter_pause_sec > 0.05 && chapters.len() > 1 {
            let s_path = parent.join(format!(".ab_silence_{work_id}.wav"));
            let frames = (chapter_pause_sec * 24_000.0).round().max(1.0) as usize;
            let silence_bytes = vec![0_u8; frames * 2];
            let dur = crate::media::write_pcm16_wav(&s_path, &silence_bytes, 24_000, 1)?;
            pause_ms = (dur * 1000.0).round() as u64;
            let abs = s_path.canonicalize().unwrap_or_else(|_| s_path.clone());
            escaped_silence = abs.to_string_lossy().replace('\'', "'\\''");
            silence_wav = Some(s_path);
        }

        let mut meta_lines = vec![
            ";FFMETADATA1".to_string(),
            format!("title={}", escape_ffmetadata(title)),
            format!("artist={}", escape_ffmetadata(author)),
            format!("album={}", escape_ffmetadata(title)),
            String::new(),
        ];
        let mut concat_lines = Vec::new();
        let mut markers = Vec::with_capacity(chapters.len());
        let mut cursor_ms: u64 = 0;

        for (idx, (chap_title, chap_wav)) in chapters.iter().enumerate() {
            let norm_wav = parent.join(format!(".chap_{work_id}_{}.wav", idx + 1));
            normalize_to_24k_mono_wav(chap_wav, &norm_wav).await?;
            let dur_sec = wav_meta(&norm_wav).map(|(_, d)| d).unwrap_or(0.0);
            let dur_ms = (dur_sec * 1000.0).round().max(1.0) as u64;
            let start_ms = cursor_ms;
            let end_ms = cursor_ms + dur_ms;
            cursor_ms = end_ms;

            let abs = norm_wav.canonicalize().unwrap_or_else(|_| norm_wav.clone());
            concat_lines.push(format!("file '{}'", abs.to_string_lossy().replace('\'', "'\\''")));
            if silence_wav.is_some() && idx + 1 < chapters.len() {
                concat_lines.push(format!("file '{escaped_silence}'"));
                cursor_ms += pause_ms;
            }
            norm_paths.push(norm_wav);

            meta_lines.extend([
                "[CHAPTER]".to_string(),
                "TIMEBASE=1/1000".to_string(),
                format!("START={start_ms}"),
                format!("END={end_ms}"),
                format!("title={}", escape_ffmetadata(chap_title)),
                String::new(),
            ]);
            markers.push(json!({
                "index": idx + 1,
                "title": chap_title,
                "start_sec": round3(start_ms as f64 / 1000.0),
                "end_sec": round3(end_ms as f64 / 1000.0),
                "duration_sec": round3(dur_sec),
            }));
        }

        fs::write(&concat_file, format!("{}\n", concat_lines.join("\n")))?;
        fs::write(&meta_file, meta_lines.join("\n"))?;

        let has_cover = cover_image_path.is_some_and(Path::is_file);
        let mut args = vec![
            "-y".into(),
            "-f".into(),
            "concat".into(),
            "-safe".into(),
            "0".into(),
            "-i".into(),
            concat_file.to_string_lossy().into_owned(),
            "-i".into(),
            meta_file.to_string_lossy().into_owned(),
        ];
        if let Some(cover) = cover_image_path.filter(|p| p.is_file()) {
            args.extend(["-i".into(), cover.to_string_lossy().into_owned()]);
        }
        args.extend(["-map".into(), "0:a".into(), "-map_metadata".into(), "1".into()]);
        if output_format == "m4b" {
            args.extend(["-map_chapters".into(), "1".into()]);
        }
        if let Some(lufs) = target_lufs {
            args.extend(["-af".into(), format!("loudnorm=I={lufs}:TP=-1.5:LRA=11")]);
        }

        if output_format == "mp3" {
            args.extend([
                "-c:a".into(),
                "libmp3lame".into(),
                "-b:a".into(),
                "192k".into(),
                "-id3v2_version".into(),
                "3".into(),
            ]);
            if has_cover {
                args.extend([
                    "-map".into(),
                    "2:v:0".into(),
                    "-c:v".into(),
                    "mjpeg".into(),
                    "-disposition:v:0".into(),
                    "attached_pic".into(),
                    "-metadata:s:v".into(),
                    "title=Cover".into(),
                ]);
            }
        } else {
            args.extend(["-c:a".into(), "aac".into(), "-b:a".into(), "128k".into()]);
            if has_cover {
                args.extend([
                    "-map".into(),
                    "2:v:0".into(),
                    "-c:v".into(),
                    "mjpeg".into(),
                    "-disposition:v:0".into(),
                    "attached_pic".into(),
                ]);
            }
            args.extend(["-movflags".into(), "+faststart".into(), "-f".into(), "ipod".into()]);
        }
        args.push(output_path.to_string_lossy().into_owned());

        run_ffmpeg_checked(&args, &format!("ffmpeg {output_format} muxing failed")).await?;
        Ok(markers)
    }
    .await;

    let _ = fs::remove_file(&concat_file);
    let _ = fs::remove_file(&meta_file);
    if let Some(s) = silence_wav {
        let _ = fs::remove_file(s);
    }
    for p in norm_paths {
        let _ = fs::remove_file(p);
    }
    res
}

fn timeline_encode_args(output_format: &str) -> Vec<String> {
    match output_format {
        "mp3" => vec!["-c:a".into(), "libmp3lame".into(), "-b:a".into(), "192k".into(), "-f".into(), "mp3".into()],
        "flac" => vec!["-c:a".into(), "flac".into(), "-f".into(), "flac".into()],
        "m4b" => vec!["-c:a".into(), "aac".into(), "-b:a".into(), "128k".into(), "-movflags".into(), "+faststart".into(), "-f".into(), "ipod".into()],
        _ => vec!["-c:a".into(), "pcm_s16le".into(), "-f".into(), "wav".into()],
    }
}

/// Mix audible timeline tracks with fades, pan, optional BGM sidechain ducking, and LUFS mastery.
pub async fn render_timeline_mix(
    tracks: &[TimelineTrackSpec],
    output_path: &Path,
    output_format: &str,
    normalize_lufs: Option<f64>,
    bgm_ducking: bool,
) -> Result<f64, AppError> {
    let any_solo = tracks.iter().any(|t| t.solo);
    let mut flat_clips: Vec<(&TimelineTrackSpec, &TimelineClipSpec)> = Vec::new();
    for tr in tracks {
        let audible = if any_solo { tr.solo } else { !tr.muted };
        if !audible || tr.clips.is_empty() {
            continue;
        }
        for clip in &tr.clips {
            if !Path::new(&clip.audio_path).is_file() {
                return Err(AppError::NotFound(format!(
                    "Clip audio file not found: {}",
                    clip.audio_path
                )));
            }
            flat_clips.push((tr, clip));
        }
    }
    if flat_clips.is_empty() {
        return Err(AppError::BadRequest(
            "No audible clips found to render".into(),
        ));
    }
    if let Some(parent) = output_path.parent() {
        fs::create_dir_all(parent)?;
    }

    let mut args = vec!["-y".to_string()];
    let mut filter_parts = Vec::new();
    let mut voice_labels = Vec::new();
    let mut bgm_labels = Vec::new();
    let mut max_end_sec = 0.0_f64;

    for (idx, (tr, clip)) in flat_clips.iter().enumerate() {
        args.extend(["-i".into(), clip.audio_path.clone()]);
        let raw_dur = if clip.duration_sec > 0.0 {
            clip.duration_sec
        } else {
            probe_audio_duration(Path::new(&clip.audio_path)).await
        };
        let clip_dur = raw_dur.max(0.05);
        max_end_sec = max_end_sec.max(clip.start_sec.max(0.0) + clip_dur);

        let mut chain = vec![
            format!("[{idx}:a]atrim=start={:.3}:duration={clip_dur:.3}", clip.offset_sec.max(0.0)),
            "asetpts=PTS-STARTPTS".to_string(),
            "aformat=sample_fmts=fltp:sample_rates=24000:channel_layouts=stereo".to_string(),
        ];
        if clip.fade_in_sec > 0.01 {
            let fade_in = clip.fade_in_sec.min(clip_dur * 0.5);
            chain.push(format!("afade=t=in:st=0:d={fade_in:.3}"));
        }
        if clip.fade_out_sec > 0.01 && clip_dur > clip.fade_out_sec {
            let fade_out = clip.fade_out_sec.min(clip_dur * 0.5);
            let st = (clip_dur - fade_out).max(0.0);
            chain.push(format!("afade=t=out:st={st:.3}:d={fade_out:.3}"));
        }
        let total_gain = tr.gain_db + clip.gain_db;
        chain.push(format!("volume={total_gain:.2}dB"));
        if tr.pan.abs() > 0.01 {
            let left = (1.0 - tr.pan).clamp(0.0, 1.0);
            let right = (1.0 + tr.pan).clamp(0.0, 1.0);
            chain.push(format!("pan=stereo|c0={left:.3}*c0|c1={right:.3}*c1"));
        }
        let delay_ms = (clip.start_sec.max(0.0) * 1000.0).round() as u64;
        if delay_ms > 0 {
            chain.push(format!("adelay={delay_ms}|{delay_ms}"));
        }
        let label = format!("[c{idx}]");
        filter_parts.push(format!("{}{label}", chain.join(",")));
        if tr.track_type == "bgm" {
            bgm_labels.push(label);
        } else {
            voice_labels.push(label);
        }
    }

    let voice_bus = match voice_labels.len() {
        0 => None,
        1 => Some(voice_labels[0].clone()),
        n => {
            filter_parts.push(format!(
                "{}amix=inputs={n}:duration=longest:normalize=0[voice_bus]",
                voice_labels.join("")
            ));
            Some("[voice_bus]".to_string())
        }
    };
    let bgm_bus = match bgm_labels.len() {
        0 => None,
        1 => Some(bgm_labels[0].clone()),
        n => {
            filter_parts.push(format!(
                "{}amix=inputs={n}:duration=longest:normalize=0[bgm_bus]",
                bgm_labels.join("")
            ));
            Some("[bgm_bus]".to_string())
        }
    };

    let final_bus = match (voice_bus, bgm_bus) {
        (Some(v), Some(b)) if bgm_ducking => {
            let pad_samples = ((max_end_sec + 0.5) * 24_000.0).round().max(24_000.0) as u64;
            filter_parts.push(format!("{v}asplit=2[v_main][v_sc]"));
            filter_parts.push(format!("[v_sc]apad=whole_len={pad_samples}[v_sc_pad]"));
            filter_parts.push(format!(
                "{b}[v_sc_pad]sidechaincompress=threshold=0.03:ratio=6:attack=40:release=350:makeup=1[bgm_ducked]"
            ));
            filter_parts.push("[v_main][bgm_ducked]amix=inputs=2:duration=longest:normalize=0[mixed]".into());
            "[mixed]".to_string()
        }
        (Some(v), Some(b)) => {
            filter_parts.push(format!("{v}{b}amix=inputs=2:duration=longest:normalize=0[mixed]"));
            "[mixed]".to_string()
        }
        (Some(v), None) => v,
        (None, Some(b)) => b,
        (None, None) => "[c0]".to_string(),
    };

    let map_label = if let Some(lufs) = normalize_lufs {
        filter_parts.push(format!("{final_bus}loudnorm=I={lufs}:TP=-1.5:LRA=11[out_audio]"));
        "[out_audio]".to_string()
    } else {
        final_bus
    };

    args.extend([
        "-filter_complex".into(),
        filter_parts.join(";"),
        "-map".into(),
        map_label,
        "-ar".into(),
        "24000".into(),
        "-ac".into(),
        "2".into(),
    ]);
    args.extend(timeline_encode_args(output_format));
    args.push(output_path.to_string_lossy().into_owned());

    run_ffmpeg_checked(&args, "ffmpeg timeline mix failed").await?;
    let probed = probe_audio_duration(output_path).await;
    Ok(if probed > 0.0 { probed } else { round3(max_end_sec) })
}

/// Mix converted singing vocals and instrumental backing via FFmpeg and return duration.
pub async fn mix_vocal_and_instrumental(
    vocal_path: &Path,
    instrumental_path: &Path,
    output_path: &Path,
    vocal_gain_db: f64,
    instrumental_gain_db: f64,
    normalize_lufs: Option<f64>,
) -> Result<f64, AppError> {
    if !vocal_path.is_file() {
        return Err(AppError::NotFound(format!(
            "Vocal audio not found: {}",
            vocal_path.display()
        )));
    }
    if !instrumental_path.is_file() {
        return Err(AppError::NotFound(format!(
            "Instrumental audio not found: {}",
            instrumental_path.display()
        )));
    }
    if let Some(parent) = output_path.parent() {
        fs::create_dir_all(parent)?;
    }

    let mut filter_parts = vec![
        format!("[0:a]volume={vocal_gain_db:.2}dB[v]"),
        format!("[1:a]volume={instrumental_gain_db:.2}dB[b]"),
        "[v][b]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0[mixed]".to_string(),
    ];
    let final_pad = if let Some(lufs) = normalize_lufs {
        filter_parts.push(format!("[mixed]loudnorm=I={lufs:.1}:TP=-1.0:LRA=11[out]"));
        "[out]"
    } else {
        "[mixed]"
    };

    let args = vec![
        "-y".into(),
        "-i".into(),
        vocal_path.to_string_lossy().into_owned(),
        "-i".into(),
        instrumental_path.to_string_lossy().into_owned(),
        "-filter_complex".into(),
        filter_parts.join(";"),
        "-map".into(),
        final_pad.into(),
        "-c:a".into(),
        "pcm_s16le".into(),
        "-ar".into(),
        "44100".into(),
        "-ac".into(),
        "2".into(),
        output_path.to_string_lossy().into_owned(),
    ];
    run_ffmpeg_checked(&args, "ffmpeg vocal/instrumental mix failed").await?;
    Ok(probe_audio_duration(output_path).await)
}

/// Export a generated WAV music track into WAV, MP3 (320 kbps), or FLAC.
pub async fn export_music_audio(
    src_path: &Path,
    dst_path: &Path,
    output_format: &str,
) -> Result<(), AppError> {
    if !src_path.is_file() {
        return Err(AppError::NotFound(format!(
            "Music audio not found: {}",
            src_path.display()
        )));
    }
    if let Some(parent) = dst_path.parent() {
        fs::create_dir_all(parent)?;
    }
    if output_format == "wav"
        && src_path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("wav"))
    {
        if src_path.canonicalize().ok() != dst_path.canonicalize().ok() {
            fs::copy(src_path, dst_path)?;
        }
        return Ok(());
    }
    let codec: &[&str] = match output_format {
        "wav" => &["-c:a", "pcm_s16le", "-f", "wav"],
        "mp3" => &["-c:a", "libmp3lame", "-b:a", "320k", "-f", "mp3"],
        "flac" => &["-c:a", "flac", "-f", "flac"],
        other => {
            return Err(AppError::BadRequest(format!(
                "unsupported music export format: {other}"
            )));
        }
    };
    let mut args = vec![
        "-y".into(),
        "-i".into(),
        src_path.to_string_lossy().into_owned(),
        "-vn".into(),
    ];
    for &c in codec {
        args.push(c.to_string());
    }
    args.push(dst_path.to_string_lossy().into_owned());
    run_ffmpeg_checked(&args, "ffmpeg music export failed").await
}

/// Strip unsafe filesystem characters while preserving Unicode characters.
#[must_use]
pub fn sanitize_output_stem(raw: Option<&str>) -> String {
    let mut text = raw.unwrap_or("").trim().to_string();
    if let Some((stem, ext)) = text.split_at_checked(text.len().saturating_sub(4))
        && ext.eq_ignore_ascii_case(".srt")
    {
        text.truncate(stem.len());
    }
    let replaced: String = text
        .chars()
        .map(|c| {
            if c.is_control() || matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|') {
                ' '
            } else {
                c
            }
        })
        .collect();
    let collapsed = replaced.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut cleaned: String = collapsed
        .trim_matches(|c| c == ' ' || c == '.')
        .chars()
        .take(100)
        .collect();
    cleaned = cleaned.trim_matches(|c| c == ' ' || c == '.').to_string();
    if WIN_RESERVED_NAMES
        .iter()
        .any(|r| cleaned.eq_ignore_ascii_case(r))
    {
        cleaned.push('_');
    }
    cleaned
}

/// Format seconds as filesystem-safe `HH-MM-SS.mmm`.
#[must_use]
pub fn format_cue_ts_filename(sec: f64) -> String {
    let total_ms = (sec.max(0.0) * 1000.0).round() as u64;
    let hrs = total_ms / 3_600_000;
    let mins = (total_ms % 3_600_000) / 60_000;
    let secs = (total_ms % 60_000) / 1000;
    let ms = total_ms % 1000;
    format!("{hrs:02}-{mins:02}-{secs:02}.{ms:03}")
}

/// Build cross-platform safe per-cue filename: `001_00-00-00.200_00-00-01.000.wav`.
#[must_use]
pub fn build_cue_filename(
    index: u32,
    start_sec: f64,
    end_sec: f64,
    ext: &str,
    pad_width: usize,
) -> String {
    format!(
        "{index:0pad_width$}_{}_{}.{ext}",
        format_cue_ts_filename(start_sec),
        format_cue_ts_filename(end_sec),
    )
}

/// Deduplicate a folder name case-insensitively inside a ZIP archive.
pub fn deduplicate_folder_name(raw_folder: &str, seen: &mut HashSet<String>) -> String {
    let base = {
        let s = sanitize_output_stem(Some(raw_folder));
        if s.is_empty() {
            "dubbed".to_string()
        } else {
            s
        }
    };
    let mut candidate = base.clone();
    let mut counter = 2_u32;
    while seen.contains(&candidate.to_ascii_lowercase()) {
        candidate = format!("{base} ({counter})");
        counter += 1;
    }
    seen.insert(candidate.to_ascii_lowercase());
    candidate
}

fn clean_leaf(raw: &str) -> String {
    let leaf = Path::new(raw)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("output.wav")
        .trim();
    let replaced: String = leaf
        .chars()
        .map(|c| {
            if c.is_control() || matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|') {
                '_'
            } else {
                c
            }
        })
        .collect();
    if replaced.is_empty() {
        "output.wav".to_string()
    } else {
        replaced
    }
}

/// Deduplicate a flat archive entry filename case-insensitively.
pub fn deduplicate_archive_name(raw_name: &str, seen: &mut HashSet<String>) -> String {
    let base = clean_leaf(raw_name);
    let stem = Path::new(&base)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let ext = Path::new(&base)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| format!(".{e}"))
        .unwrap_or_default();
    let mut candidate = base.clone();
    let mut counter = 2_u32;
    while seen.contains(&candidate.to_ascii_lowercase()) {
        candidate = format!("{stem} ({counter}){ext}");
        counter += 1;
    }
    seen.insert(candidate.to_ascii_lowercase());
    candidate
}

/// Deduplicate a nested POSIX archive path case-insensitively.
pub fn deduplicate_archive_path(raw_path: &str, seen: &mut HashSet<String>) -> String {
    let (parent, leaf_raw) = match raw_path.rsplit_once('/') {
        Some((p, l)) => (format!("{p}/"), l),
        None => (String::new(), raw_path),
    };
    let leaf = clean_leaf(leaf_raw);
    let stem = Path::new(&leaf)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let ext = Path::new(&leaf)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| format!(".{e}"))
        .unwrap_or_default();
    let mut candidate = format!("{parent}{leaf}");
    let mut counter = 2_u32;
    while seen.contains(&candidate.to_ascii_lowercase()) {
        candidate = format!("{parent}{stem} ({counter}){ext}");
        counter += 1;
    }
    seen.insert(candidate.to_ascii_lowercase());
    candidate
}

/// Safely resolve a direct child file inside `outputs_dir` rejecting traversal.
pub fn resolve_output_child(resolved_root: &Path, filename: &str) -> Result<PathBuf, AppError> {
    let raw = filename.trim();
    if raw.is_empty() || raw.contains('/') || raw.contains('\\') || raw.contains("..") {
        return Err(AppError::BadRequest(format!(
            "Invalid output filename '{filename}'"
        )));
    }
    let target = resolved_root
        .join(raw)
        .canonicalize()
        .map_err(|_| AppError::BadRequest(format!("Output file not found: {raw}")))?;
    if target.parent() != Some(resolved_root) || !target.is_file() {
        return Err(AppError::BadRequest(format!(
            "Output file not found: {raw}"
        )));
    }
    Ok(target)
}

/// Write a list of `(source_path, archive_name)` pairs into a deflated ZIP file.
pub fn write_zip_entries(zip_path: &Path, entries: &[(PathBuf, String)]) -> Result<usize, AppError> {
    if let Some(parent) = zip_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let file = File::create(zip_path)?;
    let mut writer = ZipWriter::new(file);
    let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
    let mut count = 0_usize;
    for (src, arc_name) in entries {
        if !src.is_file() {
            continue;
        }
        writer
            .start_file(arc_name, opts)
            .map_err(|e| AppError::Internal(format!("zip start_file failed: {e}")))?;
        let mut src_file = File::open(src)?;
        std::io::copy(&mut src_file, &mut writer)?;
        count += 1;
    }
    writer
        .finish()
        .map_err(|e| AppError::Internal(format!("zip finish failed: {e}")))?;
    Ok(count)
}

/// Package separated stem audio files into a clean ZIP archive.
pub fn pack_stems_zip(
    stems: &HashMap<String, PathBuf>,
    zip_path: &Path,
    folder_stem: &str,
) -> Result<usize, AppError> {
    let folder = {
        let s = sanitize_output_stem(Some(folder_stem));
        if s.is_empty() {
            "stems".to_string()
        } else {
            s
        }
    };
    let mut sorted: Vec<(&String, &PathBuf)> = stems.iter().collect();
    sorted.sort_by_key(|(k, _)| k.as_str());
    let entries: Vec<(PathBuf, String)> = sorted
        .into_iter()
        .filter(|(_, p)| p.is_file())
        .map(|(name, p)| {
            let safe_name = {
                let s = sanitize_output_stem(Some(name));
                if s.is_empty() {
                    "stem".to_string()
                } else {
                    s
                }
            };
            let ext = p
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| format!(".{e}"))
                .unwrap_or_else(|| ".wav".to_string());
            (p.clone(), format!("{folder}/{safe_name}{ext}"))
        })
        .collect();
    if entries.is_empty() {
        return Err(AppError::NotFound(
            "No valid stem files found to bundle into ZIP".into(),
        ));
    }
    write_zip_entries(zip_path, &entries)
}

/// Bundle output files and nested per-SRT package ZIPs into one master archive.
pub fn bundle_outputs_zip(
    outputs_dir: &Path,
    files: &[(String, String)],
    packages: &[(String, String)],
) -> Result<(String, usize), AppError> {
    if files.is_empty() && packages.is_empty() {
        return Err(AppError::BadRequest(
            "Provide at least one output file or package to bundle".into(),
        ));
    }
    let resolved_root = outputs_dir
        .canonicalize()
        .map_err(|e| AppError::Internal(format!("outputs_dir unavailable: {e}")))?;

    let mut seen_names = HashSet::new();
    let mut resolved_pairs = Vec::with_capacity(files.len());
    for (out_name, arc_name) in files {
        let target = resolve_output_child(&resolved_root, out_name)?;
        let safe_arc = deduplicate_archive_name(
            if arc_name.trim().is_empty() {
                out_name
            } else {
                arc_name
            },
            &mut seen_names,
        );
        resolved_pairs.push((target, safe_arc));
    }

    let mut seen_folders = HashSet::new();
    let mut resolved_packages = Vec::with_capacity(packages.len());
    for (pkg_name, folder_name) in packages {
        let target_zip = resolve_output_child(&resolved_root, pkg_name)?;
        let fallback = Path::new(pkg_name)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("dubbed");
        let safe_folder = deduplicate_folder_name(
            if folder_name.trim().is_empty() {
                fallback
            } else {
                folder_name
            },
            &mut seen_folders,
        );
        resolved_packages.push((target_zip, safe_folder));
    }

    let zip_filename = format!(
        "dubbing_batch_{}.zip",
        &Uuid::new_v4().simple().to_string()[..8]
    );
    let zip_path = resolved_root.join(&zip_filename);
    let mut seen_paths: HashSet<String> = resolved_pairs
        .iter()
        .map(|(_, n)| n.to_ascii_lowercase())
        .collect();
    let mut written_count = 0_usize;

    let out_file = File::create(&zip_path)?;
    let mut writer = ZipWriter::new(out_file);
    let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);

    for (src_path, arc_name) in &resolved_pairs {
        writer
            .start_file(arc_name, opts)
            .map_err(|e| AppError::Internal(format!("zip write failed: {e}")))?;
        let mut src = File::open(src_path)?;
        std::io::copy(&mut src, &mut writer)?;
        written_count += 1;
    }

    for (src_zip_path, top_folder) in &resolved_packages {
        let zf = File::open(src_zip_path)?;
        let mut archive = ZipArchive::new(zf)
            .map_err(|e| AppError::BadRequest(format!("Invalid package ZIP: {e}")))?;
        for idx in 0..archive.len() {
            let mut entry = archive
                .by_index(idx)
                .map_err(|e| AppError::BadRequest(format!("Corrupt ZIP entry: {e}")))?;
            if entry.is_dir() {
                continue;
            }
            let entry_name = entry
                .name()
                .map_err(|e| AppError::BadRequest(format!("Invalid ZIP entry name: {e}")))?
                .into_owned();
            let parts: Vec<&str> = entry_name
                .split('/')
                .filter(|p| !p.is_empty() && *p != ".")
                .collect();
            if parts.is_empty()
                || parts
                    .iter()
                    .any(|p| *p == ".." || p.contains(':') || p.contains('\\') || p.starts_with('/'))
            {
                let _ = fs::remove_file(&zip_path);
                return Err(AppError::BadRequest(format!(
                    "Unsafe entry in package '{entry_name}'"
                )));
            }
            let rel_parts = if parts.len() >= 2 { &parts[1..] } else { &parts[..] };
            let arc_path = deduplicate_archive_path(
                &format!("{top_folder}/{}", rel_parts.join("/")),
                &mut seen_paths,
            );
            writer
                .start_file(&arc_path, opts)
                .map_err(|e| AppError::Internal(format!("zip write failed: {e}")))?;
            let mut buf = Vec::new();
            entry.read_to_end(&mut buf)?;
            writer.write_all(&buf)?;
            written_count += 1;
        }
    }

    writer
        .finish()
        .map_err(|e| AppError::Internal(format!("zip finish failed: {e}")))?;
    Ok((zip_filename, written_count))
}

fn parse_srt_timestamp(token: &str) -> Option<f64> {
    let normalized = token.trim().replace(',', ".");
    let mut parts = normalized.split(':');
    let h: f64 = parts.next()?.parse().ok()?;
    let m: f64 = parts.next()?.parse().ok()?;
    let s: f64 = parts.next()?.parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some(round3(h * 3600.0 + m * 60.0 + s))
}

/// Parse raw `.srt` content into ordered [`SrtEntry`] cues.
#[must_use]
pub fn parse_srt(raw: &str) -> Vec<SrtEntry> {
    let cleaned = raw
        .trim_start_matches('\u{feff}')
        .replace("\r\n", "\n")
        .replace('\r', "\n");
    let cleaned = cleaned.trim();
    if cleaned.is_empty() {
        return Vec::new();
    }

    let mut entries = Vec::new();
    let mut block = Vec::new();
    let flush = |lines: &mut Vec<&str>, out: &mut Vec<SrtEntry>| {
        if lines.len() < 2 {
            lines.clear();
            return;
        }
        let mut ts_idx = 0_usize;
        let mut cue_index = (out.len() + 1) as u32;
        if let Ok(parsed_idx) = lines[0].parse::<u32>() {
            cue_index = parsed_idx.max(1);
            ts_idx = 1;
        }
        if ts_idx >= lines.len() {
            lines.clear();
            return;
        }
        let Some((start_raw, end_raw)) = lines[ts_idx].split_once("-->") else {
            lines.clear();
            return;
        };
        let (Some(start_sec), Some(end_sec)) =
            (parse_srt_timestamp(start_raw), parse_srt_timestamp(end_raw))
        else {
            lines.clear();
            return;
        };
        let text = lines[ts_idx + 1..].join(" ").trim().to_string();
        if !text.is_empty() {
            out.push(SrtEntry {
                index: cue_index,
                start_sec,
                end_sec: end_sec.max(start_sec),
                text,
                voice_id: None,
                model_id: None,
                speed: 1.0,
            });
        }
        lines.clear();
    };

    for line in cleaned.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            flush(&mut block, &mut entries);
        } else {
            block.push(trimmed);
        }
    }
    flush(&mut block, &mut entries);
    entries
}

fn is_chapter_heading(line: &str) -> Option<String> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.chars().count() > 120 {
        return None;
    }
    if let Some(rest) = trimmed.strip_prefix('#') {
        let stripped = rest.trim_start_matches('#').trim();
        if !stripped.is_empty() && trimmed.starts_with('#') {
            return Some(stripped.to_string());
        }
    }
    let lower = trimmed.to_lowercase();
    for prefix in [
        "chương", "phần", "hồi", "mục", "chapter", "part", "book", "prologue", "epilogue",
    ] {
        if let Some(rest) = lower.strip_prefix(prefix)
            && (rest.is_empty()
                || rest.starts_with(' ')
                || rest.starts_with(':')
                || rest.starts_with('.'))
        {
            return Some(trimmed.to_string());
        }
    }
    None
}

fn split_oversized_text(text: &str, limit: usize) -> Vec<String> {
    if text.chars().count() <= 15_000 {
        return vec![text.to_string()];
    }
    let mut chunks = Vec::new();
    let mut current = Vec::new();
    let mut current_len = 0_usize;
    for para in text.split("\n\n").map(str::trim).filter(|p| !p.is_empty()) {
        let plen = para.chars().count();
        if !current.is_empty() && current_len + plen + 2 > limit {
            chunks.push(current.join("\n\n"));
            current.clear();
            current_len = 0;
        }
        current.push(para.to_string());
        current_len += plen + 2;
    }
    if !current.is_empty() {
        chunks.push(current.join("\n\n"));
    }
    chunks
}

fn parse_plain_text_book(stem: &str, raw: &[u8]) -> Result<Value, AppError> {
    let text = String::from_utf8_lossy(raw)
        .trim_start_matches('\u{feff}')
        .replace("\r\n", "\n")
        .replace('\r', "\n");
    let normalized = text.trim();
    if normalized.is_empty() {
        return Err(AppError::BadRequest(
            "Uploaded book file contains no readable text".into(),
        ));
    }

    let mut chapters: Vec<Value> = Vec::new();
    let mut current_title: Option<String> = None;
    let mut buffer: Vec<&str> = Vec::new();

    let flush = |title: &Option<String>, lines: &mut Vec<&str>, out: &mut Vec<Value>| {
        let body = lines.join("\n").trim().to_string();
        lines.clear();
        if body.is_empty() {
            return;
        }
        let resolved = title.clone().unwrap_or_else(|| {
            if !out.is_empty() {
                "Mở đầu".to_string()
            } else if !stem.is_empty() {
                stem.to_string()
            } else {
                "Chapter 1".to_string()
            }
        });
        out.push(json!({ "title": resolved, "text": body }));
    };

    for line in normalized.lines() {
        if let Some(heading) = is_chapter_heading(line) {
            flush(&current_title, &mut buffer, &mut chapters);
            current_title = Some(heading);
        } else {
            buffer.push(line);
        }
    }
    flush(&current_title, &mut buffer, &mut chapters);

    if chapters.is_empty() {
        return Err(AppError::BadRequest(
            "No readable chapters found in text file".into(),
        ));
    }

    if chapters.len() == 1
        && let Some(body) = chapters[0].get("text").and_then(Value::as_str)
        && body.chars().count() > 15_000
    {
        chapters = split_oversized_text(body, 8_000)
            .into_iter()
            .enumerate()
            .map(|(i, part)| json!({ "title": format!("Part {}", i + 1), "text": part }))
            .collect();
    }

    Ok(json!({
        "title": if stem.is_empty() { "Audiobook" } else { stem },
        "author": "Voice Studio",
        "chapters": chapters,
    }))
}

fn is_safe_zip_member(name: &str) -> bool {
    let norm = name.replace('\\', "/");
    !norm.is_empty()
        && !norm.starts_with('/')
        && !norm.split('/').any(|p| p == "..")
}

fn strip_xml_tag_attr(tag: &str, attr: &str) -> Option<String> {
    let needle = format!("{attr}=");
    let pos = tag.find(&needle)?;
    let rest = &tag[pos + needle.len()..];
    let quote = rest.chars().next()?;
    if quote != '"' && quote != '\'' {
        return None;
    }
    let val = &rest[1..];
    let end = val.find(quote)?;
    Some(val[..end].to_string())
}

fn decode_html_entities(input: &str) -> String {
    input
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
        .replace("&nbsp;", " ")
}

fn extract_xhtml_text_and_heading(html: &str) -> (String, String) {
    let mut out = String::with_capacity(html.len() / 2);
    let mut first_heading = String::new();
    let mut in_tag = false;
    let mut tag_buf = String::new();
    let mut skip_depth = 0_usize;
    let mut in_heading = false;
    let mut heading_buf = String::new();

    for ch in html.chars() {
        if ch == '<' {
            in_tag = true;
            tag_buf.clear();
            continue;
        }
        if in_tag {
            if ch == '>' {
                in_tag = false;
                let trimmed = tag_buf.trim();
                let is_closing = trimmed.starts_with('/');
                let name = trimmed
                    .trim_start_matches('/')
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .trim_end_matches('/')
                    .to_ascii_lowercase();
                if matches!(name.as_str(), "script" | "style" | "head" | "title") {
                    if is_closing {
                        skip_depth = skip_depth.saturating_sub(1);
                    } else if !trimmed.ends_with('/') {
                        skip_depth += 1;
                    }
                } else if skip_depth == 0 {
                    if matches!(
                        name.as_str(),
                        "p" | "div" | "section" | "article" | "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "li" | "blockquote" | "br"
                    ) {
                        out.push_str("\n\n");
                    }
                    if matches!(name.as_str(), "h1" | "h2" | "h3") {
                        if is_closing {
                            if first_heading.is_empty() {
                                let cand = decode_html_entities(&heading_buf)
                                    .split_whitespace()
                                    .collect::<Vec<_>>()
                                    .join(" ");
                                if !cand.is_empty() {
                                    first_heading = cand;
                                }
                            }
                            in_heading = false;
                            heading_buf.clear();
                        } else {
                            in_heading = true;
                        }
                    }
                }
            } else {
                tag_buf.push(ch);
            }
            continue;
        }
        if skip_depth == 0 {
            out.push(ch);
            if in_heading {
                heading_buf.push(ch);
            }
        }
    }

    let decoded = decode_html_entities(&out);
    let mut paragraphs = Vec::new();
    for line in decoded.lines() {
        let collapsed = line.split_whitespace().collect::<Vec<_>>().join(" ");
        if !collapsed.is_empty() {
            paragraphs.push(collapsed);
        }
    }
    (paragraphs.join("\n\n"), first_heading)
}

fn extract_tag_inner(xml: &str, local_name: &str) -> Option<String> {
    let open_needle = local_name;
    let mut rest = xml;
    while let Some(lt) = rest.find('<') {
        let after_lt = &rest[lt + 1..];
        let gt = after_lt.find('>')?;
        let tag_body = after_lt[..gt].trim();
        let tag_name = tag_body
            .split_whitespace()
            .next()
            .unwrap_or("")
            .rsplit(':')
            .next()
            .unwrap_or("");
        if tag_name.eq_ignore_ascii_case(open_needle) && !tag_body.starts_with('/') {
            let content_start = &after_lt[gt + 1..];
            if let Some(end_lt) = content_start.find("</") {
                let inner = decode_html_entities(content_start[..end_lt].trim());
                if !inner.is_empty() {
                    return Some(inner);
                }
            }
        }
        rest = &after_lt[gt + 1..];
    }
    None
}

fn posix_join_norm(base_dir: &str, rel: &str) -> String {
    let combined = if base_dir.is_empty() {
        rel.to_string()
    } else {
        format!("{base_dir}/{rel}")
    };
    let mut stack: Vec<&str> = Vec::new();
    for part in combined.split('/') {
        if part.is_empty() || part == "." {
            continue;
        }
        if part == ".." {
            stack.pop();
        } else {
            stack.push(part);
        }
    }
    stack.join("/")
}

fn parse_epub_book(stem: &str, raw: &[u8]) -> Result<Value, AppError> {
    let cursor = Cursor::new(raw);
    let mut archive = ZipArchive::new(cursor)
        .map_err(|_| AppError::BadRequest("Invalid EPUB archive".into()))?;

    let mut total_uncompressed = 0_u64;
    let mut safe_members = HashSet::new();
    for idx in 0..archive.len() {
        let entry = archive
            .by_index(idx)
            .map_err(|_| AppError::BadRequest("Corrupt EPUB entry".into()))?;
        total_uncompressed = total_uncompressed.saturating_add(entry.size());
        if total_uncompressed > MAX_EPUB_UNCOMPRESSED_BYTES {
            return Err(AppError::BadRequest(
                "EPUB archive exceeds uncompressed size safety limit".into(),
            ));
        }
        let entry_name = entry
            .name()
            .map_err(|_| AppError::BadRequest("Invalid EPUB entry name".into()))?
            .into_owned();
        if is_safe_zip_member(&entry_name) {
            safe_members.insert(entry_name);
        }
    }

    let read_member = |arc: &mut ZipArchive<Cursor<&[u8]>>, name: &str| -> Option<String> {
        let mut f = arc.by_name(name).ok()?;
        let mut buf = String::new();
        f.read_to_string(&mut buf).ok()?;
        Some(buf)
    };

    let mut opf_path: Option<String> = None;
    if safe_members.contains("META-INF/container.xml")
        && let Some(container_xml) = read_member(&mut archive, "META-INF/container.xml")
    {
        for chunk in container_xml.split('<') {
            if chunk.contains("rootfile")
                && let Some(fp) = strip_xml_tag_attr(chunk, "full-path")
                && safe_members.contains(&fp)
            {
                opf_path = Some(fp);
                break;
            }
        }
    }
    let opf_path = opf_path
        .or_else(|| {
            safe_members
                .iter()
                .find(|m| m.to_ascii_lowercase().ends_with(".opf"))
                .cloned()
        })
        .ok_or_else(|| AppError::BadRequest("EPUB package metadata (.opf) not found".into()))?;

    let opf_dir = opf_path
        .rsplit_once('/')
        .map_or("", |(d, _)| d)
        .to_string();
    let opf_xml = read_member(&mut archive, &opf_path)
        .ok_or_else(|| AppError::BadRequest("Unable to read EPUB OPF metadata".into()))?;

    let book_title = extract_tag_inner(&opf_xml, "title")
        .unwrap_or_else(|| if stem.is_empty() { "Audiobook".into() } else { stem.into() });
    let book_author = extract_tag_inner(&opf_xml, "creator")
        .unwrap_or_else(|| "Voice Studio".into());

    let mut manifest: HashMap<String, (String, String)> = HashMap::new();
    let mut spine_ids: Vec<String> = Vec::new();
    for part in opf_xml.split('<') {
        let head = part.split('>').next().unwrap_or("");
        let tag_name = head
            .split_whitespace()
            .next()
            .unwrap_or("")
            .rsplit(':')
            .next()
            .unwrap_or("");
        if tag_name.eq_ignore_ascii_case("item") {
            if let (Some(id), Some(href)) = (strip_xml_tag_attr(head, "id"), strip_xml_tag_attr(head, "href")) {
                let mtype = strip_xml_tag_attr(head, "media-type").unwrap_or_default();
                manifest.insert(id, (href, mtype));
            }
        } else if tag_name.eq_ignore_ascii_case("itemref")
            && let Some(idref) = strip_xml_tag_attr(head, "idref")
        {
            spine_ids.push(idref);
        }
    }

    let mut chapters = Vec::new();
    for idref in spine_ids {
        let Some((href, mtype)) = manifest.get(&idref) else {
            continue;
        };
        if !mtype.is_empty()
            && !mtype.to_ascii_lowercase().contains("html")
            && !mtype.to_ascii_lowercase().contains("xml")
        {
            continue;
        }
        let full_path = posix_join_norm(&opf_dir, href);
        if !safe_members.contains(&full_path) {
            continue;
        }
        let Some(html) = read_member(&mut archive, &full_path) else {
            continue;
        };
        let (text, heading) = extract_xhtml_text_and_heading(&html);
        if text.chars().filter(|c| !c.is_whitespace()).count() < 15 {
            continue;
        }
        let chap_title = if heading.is_empty() {
            format!("Chapter {}", chapters.len() + 1)
        } else {
            heading
        };
        chapters.push(json!({ "title": chap_title, "text": text }));
    }

    if chapters.is_empty() {
        return Err(AppError::BadRequest(
            "No readable text chapters found in EPUB".into(),
        ));
    }

    Ok(json!({
        "title": book_title,
        "author": book_author,
        "chapters": chapters,
    }))
}

/// Parse uploaded `.epub`, `.txt`, or `.md` bytes into metadata and chapter entries.
pub fn parse_ebook_bytes(filename: &str, raw: &[u8]) -> Result<Value, AppError> {
    if raw.len() > MAX_BOOK_UPLOAD_BYTES {
        return Err(AppError::PayloadTooLarge(
            "Book file exceeds 25 MB limit".into(),
        ));
    }
    let path = Path::new(if filename.trim().is_empty() {
        "book.txt"
    } else {
        filename
    });
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .trim();

    match ext.as_str() {
        "epub" => parse_epub_book(stem, raw),
        "txt" | "md" | "markdown" => parse_plain_text_book(stem, raw),
        _ => Err(AppError::BadRequest(
            "Unsupported book format; upload .epub, .txt, or .md".into(),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voice_tone_dsp_neutral_clamping_and_filter_chain() {
        assert!(VoiceToneDsp::default().is_neutral());
        assert!(build_voice_tone_filter(24_000, VoiceToneDsp::default()).is_none());

        let tiny = VoiceToneDsp {
            pitch_semitones: 0.02,
            warmth_db: 0.05,
            brightness_db: -0.05,
        };
        assert!(tiny.is_neutral());

        let extreme = VoiceToneDsp {
            pitch_semitones: 99.0,
            warmth_db: -20.0,
            brightness_db: f32::NAN,
        }
        .clamped();
        assert_eq!(extreme.pitch_semitones, 4.0);
        assert_eq!(extreme.warmth_db, -6.0);
        assert_eq!(extreme.brightness_db, 0.0);

        let chain = build_voice_tone_filter(
            24_000,
            VoiceToneDsp {
                pitch_semitones: -1.2,
                warmth_db: 1.5,
                brightness_db: 0.5,
            },
        )
        .expect("non-neutral DSP should emit filter chain");
        assert!(chain.contains("asetrate="));
        assert!(chain.contains("aresample=24000"));
        assert!(chain.contains("atempo="));
        assert!(chain.contains("bass=g=1.50"));
        assert!(chain.contains("treble=g=0.50"));
        assert!(chain.contains("alimiter=limit=0.95"));
    }

    #[test]
    fn output_stem_accepts_multibyte_names() {
        assert_eq!(sanitize_output_stem(Some("a日本")), "a日本");
        assert_eq!(sanitize_output_stem(Some("a日本.SRT")), "a日本");
    }

    #[tokio::test]
    async fn ffmpeg_error_keeps_multibyte_stderr() {
        // Shift the path by one byte at a time so the cut lands inside a character.
        for pad in ["", "a", "aa"] {
            let input = format!("/missing/{}{pad}", "─".repeat(400));
            let err = run_ffmpeg_checked(&["-i".to_string(), input], "test")
                .await
                .unwrap_err();
            assert!(err.to_string().contains('─'));
        }
    }

    #[test]
    fn read_wav_as_pcm16_mono_resamples_48k_and_44k1_without_ffmpeg() {
        let dir = tempfile::tempdir().unwrap();
        let make_sine = |path: &Path, sr: u32, dur_sec: f64| {
            let frames = (f64::from(sr) * dur_sec).round() as usize;
            let mut bytes = Vec::with_capacity(frames * 2);
            for i in 0..frames {
                let t = i as f64 / f64::from(sr);
                let s = ((2.0 * std::f64::consts::PI * 440.0 * t).sin() * 16000.0).round() as i16;
                bytes.extend_from_slice(&s.to_le_bytes());
            }
            crate::media::write_pcm16_wav(path, &bytes, sr, 1).unwrap();
        };

        let p48 = dir.path().join("tone48.wav");
        make_sine(&p48, 48_000, 0.5);
        let s24_from_48 = read_wav_as_pcm16_mono(&p48, 24_000).unwrap();
        assert_eq!(s24_from_48.len(), 12_000);

        let p44 = dir.path().join("tone44.wav");
        make_sine(&p44, 44_100, 0.5);
        let s24_from_44 = read_wav_as_pcm16_mono(&p44, 24_000).unwrap();
        assert!((s24_from_44.len() as isize - 12_000).abs() <= 2);
    }

    #[tokio::test]
    async fn assemble_timestamped_track_streams_mixed_rates_accurately() {
        let dir = tempfile::tempdir().unwrap();
        let c1 = dir.path().join("c1.wav");
        let c2 = dir.path().join("c2.wav");
        let out = dir.path().join("merged.wav");

        let pcm48 = vec![0_u8; 48_000 * 2 / 2]; // 0.5s at 48kHz
        let pcm24 = vec![0_u8; 24_000 * 2 / 4]; // 0.25s at 24kHz
        crate::media::write_pcm16_wav(&c1, &pcm48, 48_000, 1).unwrap();
        crate::media::write_pcm16_wav(&c2, &pcm24, 24_000, 1).unwrap();

        let cues = vec![
            TimestampedCue {
                index: 1,
                start_sec: 0.25,
                end_sec: 0.75,
                wav_path: c1,
                tempo: 1.0,
            },
            TimestampedCue {
                index: 2,
                start_sec: 0.6, // overlaps c1 end (0.75), should drift +0.15s
                end_sec: 1.0,
                wav_path: c2,
                tempo: 1.2,
            },
        ];

        let (dur, report) = assemble_timestamped_track(&cues, &out, 24_000).await.unwrap();
        let (sr, file_dur) = wav_meta(&out).unwrap();
        assert_eq!(sr, 24_000);
        assert!((dur - 1.0).abs() < 0.01);
        assert!((file_dur - 1.0).abs() < 0.01);
        assert_eq!(report.len(), 2);
        assert_eq!(report[0]["actual_start"].as_f64().unwrap(), 0.25);
        assert_eq!(report[0]["drift_sec"].as_f64().unwrap(), 0.0);
        assert_eq!(report[1]["actual_start"].as_f64().unwrap(), 0.75);
        assert_eq!(report[1]["drift_sec"].as_f64().unwrap(), 0.15);
    }

    #[test]
    fn patch_wav_region_replaces_interior_and_last_cues_without_corrupting_neighbors() {
        let dir = tempfile::tempdir().unwrap();
        let raw_path = dir.path().join("raw.wav");
        let sr = 24_000_u32;

        // Build 3-cue track: [0.0..0.5: 1000] [0.5..1.0: 0] [1.0..1.5: 2000]
        let mut initial = vec![0_i16; 36_000];
        for s in &mut initial[0..12_000] {
            *s = 1000;
        }
        for s in &mut initial[12_000..24_000] {
            *s = 500;
        }
        for s in &mut initial[24_000..36_000] {
            *s = 2000;
        }
        let mut init_bytes = Vec::with_capacity(initial.len() * 2);
        for s in &initial {
            init_bytes.extend_from_slice(&s.to_le_bytes());
        }
        crate::media::write_pcm16_wav(&raw_path, &init_bytes, sr, 1).unwrap();

        // 1. Shorter replacement for cue 2 (0.25s instead of 0.5s) zeros leftover tail & keeps cue 3 intact.
        let short_new = vec![3000_i16; 6_000];
        let (total_dur, written_dur) =
            patch_wav_region(&raw_path, sr, 0.5, 0.5, Some(1.0), &short_new).unwrap();
        assert!((total_dur - 1.5).abs() < 0.002);
        assert!((written_dur - 0.25).abs() < 0.002);
        let after_short = read_wav_as_pcm16_mono(&raw_path, sr).unwrap();
        assert_eq!(after_short.len(), 36_000);
        assert_eq!(after_short[6_000], 1000);
        assert_eq!(after_short[15_000], 3000);
        assert_eq!(after_short[20_000], 0); // old tail zeroed
        assert_eq!(after_short[24_000], 2000); // next cue untouched

        // 2. Overflowing replacement for cue 2 (0.8s) is capped safely before cue 3 (1.0s).
        let long_new = vec![4000_i16; 19_200];
        let (total_dur, written_dur) =
            patch_wav_region(&raw_path, sr, 0.5, 0.25, Some(1.0), &long_new).unwrap();
        assert!((total_dur - 1.5).abs() < 0.002);
        assert!(written_dur < 0.5);
        let after_long = read_wav_as_pcm16_mono(&raw_path, sr).unwrap();
        assert_eq!(after_long.len(), 36_000);
        assert_eq!(after_long[15_000], 4000);
        assert_eq!(after_long[23_999], 0); // safety margin gap before next cue
        assert_eq!(after_long[24_000], 2000); // next cue bit-for-bit untouched

        // 3. Last cue extension grows file & updates header.
        let last_new = vec![-1500_i16; 18_000]; // 0.75s instead of 0.5s
        let (total_dur, written_dur) =
            patch_wav_region(&raw_path, sr, 1.0, 0.5, None, &last_new).unwrap();
        assert!((total_dur - 1.75).abs() < 0.002);
        assert!((written_dur - 0.75).abs() < 0.002);
        let after_ext = read_wav_as_pcm16_mono(&raw_path, sr).unwrap();
        assert_eq!(after_ext.len(), 42_000);
        assert_eq!(after_ext[6_000], 1000);
        assert_eq!(after_ext[30_000], -1500);
    }
}
