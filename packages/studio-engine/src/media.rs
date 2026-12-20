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
        if *pause_sec > 0.0 {
            let pause_frames = (f64::from(sample_rate) * pause_sec.clamp(0.0, 10.0)).round() as usize;
            let silence_bytes = pause_frames * usize::from(channels) * 2;
            merged.resize(merged.len() + silence_bytes, 0);
        }
    }

    let duration = write_pcm16_wav(out_path, &merged, sample_rate, channels)?;
    Ok((sample_rate, duration))
}

const DEFAULT_SINGLE_NEWLINE_PAUSE_SEC: f64 = 0.25;
const DEFAULT_PARAGRAPH_BREAK_PAUSE_SEC: f64 = 0.45;
const DEFAULT_OVERFLOW_PAUSE_SEC: f64 = 0.08;
const MAX_PAUSE_SEC: f64 = 10.0;

const EMOTION_GROUPS: &[&[&str]] = &[
    &["[laugh]", "[laughter]", "[chuckle]", "(laughing)", "[cười]"],
    &["[sigh]", "[thở dài]"],
    &["[clear throat]", "[cough]", "[hắng giọng]"],
];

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
) -> Vec<(String, f64)> {
    let mut result: Vec<(String, f64)> = Vec::new();
    let mut pending_pause = 0.0_f64;
    let mut line_start = 0_usize;
    let bytes = raw_text.as_bytes();
    let mut i = 0_usize;

    while i < bytes.len() {
        if bytes[i] == b'\n' || (bytes[i] == b'\r' && i + 1 < bytes.len() && bytes[i + 1] == b'\n')
        {
            let segment_text = &raw_text[line_start..i];
            let cleaned = map_emotion_tags(segment_text, supported_emotions);
            if !cleaned.is_empty() {
                if pending_pause > 0.0
                    && let Some(prev) = result.last_mut()
                {
                    prev.1 = pending_pause;
                }
                result.push((cleaned, outer_pause));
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
        let cleaned = map_emotion_tags(&raw_text[line_start..], supported_emotions);
        if !cleaned.is_empty() {
            if pending_pause > 0.0
                && let Some(prev) = result.last_mut()
            {
                prev.1 = pending_pause;
            }
            result.push((cleaned, outer_pause));
        }
    }
    result
}

fn split_sentences(text: &str) -> Vec<String> {
    let mut sentences = Vec::new();
    let mut buf = String::new();
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        buf.push(ch);
        if matches!(ch, '.' | '!' | '?' | ';' | '…')
            && chars.peek().is_none_or(|next| next.is_whitespace())
        {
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
    sentences
}

fn split_by_words(text: &str, max_chars: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    for word in text.split_whitespace() {
        if current.is_empty() {
            current.push_str(word);
        } else if current.chars().count() + 1 + word.chars().count() <= max_chars {
            current.push(' ');
            current.push_str(word);
        } else {
            out.push(std::mem::take(&mut current));
            current.push_str(word);
        }
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

fn split_long_sentence(sentence: &str, max_chars: usize) -> Vec<String> {
    let mut clauses = Vec::new();
    let mut buf = String::new();
    let mut chars = sentence.chars().peekable();
    while let Some(ch) = chars.next() {
        buf.push(ch);
        if matches!(ch, ',' | ':' | ';' | '—' | '–')
            && chars.peek().is_some_and(|next| next.is_whitespace())
        {
            let c = buf.trim();
            if !c.is_empty() {
                clauses.push(c.to_string());
            }
            buf.clear();
        }
    }
    let tail = buf.trim();
    if !tail.is_empty() {
        clauses.push(tail.to_string());
    }
    if clauses.len() <= 1 {
        return split_by_words(sentence, max_chars);
    }

    let mut out = Vec::new();
    let mut current = String::new();
    for clause in clauses {
        if clause.chars().count() > max_chars {
            if !current.is_empty() {
                out.push(std::mem::take(&mut current));
            }
            out.extend(split_by_words(&clause, max_chars));
            continue;
        }
        if current.is_empty() {
            current = clause;
        } else if current.chars().count() + 1 + clause.chars().count() <= max_chars {
            current.push(' ');
            current.push_str(&clause);
        } else {
            out.push(std::mem::take(&mut current));
            current = clause;
        }
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

fn chunk_text(text: &str, max_chars: usize) -> Vec<String> {
    let stripped = text.trim();
    if stripped.is_empty() {
        return Vec::new();
    }
    if stripped.chars().count() <= max_chars {
        return vec![stripped.to_string()];
    }
    let mut chunks = Vec::new();
    let mut current = String::new();
    for sentence in split_sentences(stripped) {
        if sentence.chars().count() > max_chars {
            if !current.is_empty() {
                chunks.push(std::mem::take(&mut current));
            }
            chunks.extend(split_long_sentence(&sentence, max_chars));
            continue;
        }
        if current.is_empty() {
            current = sentence;
        } else if current.chars().count() + 1 + sentence.chars().count() <= max_chars {
            current.push(' ');
            current.push_str(&sentence);
        } else {
            chunks.push(std::mem::take(&mut current));
            current = sentence;
        }
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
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
    let limit = max_chars.max(40);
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
        for (clean_line, line_trailing_pause) in lines {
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
                let sub_chunks = chunk_text(&sentence, limit);
                let chunk_count = sub_chunks.len();
                for (c_idx, chunk) in sub_chunks.into_iter().enumerate() {
                    let pause_after_sec = if c_idx + 1 == chunk_count {
                        sent_trailing
                    } else {
                        DEFAULT_OVERFLOW_PAUSE_SEC
                    };
                    segments.push(SpeechSegment {
                        text: chunk,
                        pause_after_sec,
                    });
                }
            }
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

#[cfg(test)]
mod tests {
    use super::{prepare_speech_segments, stitch_wav_files, wav_meta, write_pcm16_wav};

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
}
