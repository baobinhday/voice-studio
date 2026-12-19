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
        fs::create_dir_all(parent)?;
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
    fs::write(path, &buf)?;

    let frames = pcm_bytes.len() / (usize::from(ch) * 2);
    Ok(frames as f64 / f64::from(sample_rate.max(1)))
}

/// Concatenate compatible PCM16 WAV chunk files with optional silence padding between chunks.
pub fn stitch_wav_files(segments: &[(PathBuf, f64)], out_path: &Path) -> Result<(u32, f64), AppError> {
    if segments.is_empty() {
        return Err(AppError::BadRequest("no audio segments to stitch".into()));
    }
    let mut sample_rate = 24_000_u32;
    let mut channels = 1_u16;
    let mut merged = Vec::new();

    for (idx, (seg_path, pause_sec)) in segments.iter().enumerate() {
        let bytes = fs::read(seg_path)?;
        let hdr = parse_wav_header(&bytes)?;
        if idx == 0 {
            sample_rate = hdr.sample_rate;
            channels = hdr.channels.max(1);
        }
        let end = hdr.data_offset.saturating_add(hdr.data_len).min(bytes.len());
        merged.extend_from_slice(&bytes[hdr.data_offset..end]);
        if *pause_sec > 0.0 && idx + 1 < segments.len() {
            let pause_frames = (f64::from(sample_rate) * pause_sec.clamp(0.0, 5.0)).round() as usize;
            let silence_bytes = pause_frames * usize::from(channels) * 2;
            merged.resize(merged.len() + silence_bytes, 0);
        }
    }

    let duration = write_pcm16_wav(out_path, &merged, sample_rate, channels)?;
    Ok((sample_rate, duration))
}

/// Split input text into sentence/paragraph-aligned chunks suitable for streaming TTS synthesis.
#[must_use]
pub fn prepare_speech_segments(
    text: &str,
    max_chars: usize,
    sentence_pause_sec: f64,
    newline_pause_sec: f64,
) -> Vec<SpeechSegment> {
    let limit = max_chars.max(40);
    let mut segments = Vec::new();
    let paragraphs: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();

    for (p_idx, para) in paragraphs.iter().enumerate() {
        let is_last_para = p_idx + 1 == paragraphs.len();
        let mut buf = String::new();
        let mut sentences = Vec::new();
        for ch in para.chars() {
            buf.push(ch);
            if matches!(ch, '.' | '!' | '?' | ';') {
                let s = buf.trim();
                if !s.is_empty() {
                    sentences.push(s.to_string());
                }
                buf.clear();
            }
        }
        let tail = buf.trim();
        if !tail.is_empty() {
            sentences.push(tail.to_string());
        }

        let mut current = String::new();
        let mut para_chunks = Vec::new();
        for sentence in sentences {
            if sentence.chars().count() > limit {
                if !current.is_empty() {
                    para_chunks.push(std::mem::take(&mut current));
                }
                let mut part = String::new();
                for word in sentence.split_whitespace() {
                    if part.is_empty() {
                        part.push_str(word);
                    } else if part.chars().count() + 1 + word.chars().count() <= limit {
                        part.push(' ');
                        part.push_str(word);
                    } else {
                        para_chunks.push(std::mem::take(&mut part));
                        part.push_str(word);
                    }
                }
                if !part.is_empty() {
                    para_chunks.push(part);
                }
                continue;
            }
            if current.is_empty() {
                current = sentence;
            } else if current.chars().count() + 1 + sentence.chars().count() <= limit {
                current.push(' ');
                current.push_str(&sentence);
            } else {
                para_chunks.push(std::mem::take(&mut current));
                current = sentence;
            }
        }
        if !current.is_empty() {
            para_chunks.push(current);
        }

        let count = para_chunks.len();
        for (c_idx, chunk) in para_chunks.into_iter().enumerate() {
            let is_last_in_para = c_idx + 1 == count;
            let pause_after_sec = if is_last_in_para {
                if is_last_para { 0.0 } else { newline_pause_sec }
            } else {
                sentence_pause_sec
            };
            segments.push(SpeechSegment {
                text: chunk,
                pause_after_sec,
            });
        }
    }
    segments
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
