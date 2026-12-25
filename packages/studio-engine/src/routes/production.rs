// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
//! Production suite routes: multi-speaker dialogue, SRT dubbing, batch TTS, and M4B audiobooks.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::extract::{ConnectInfo, DefaultBodyLimit, Multipart, State};
use axum::http::Extensions;
use axum::routing::post;
use axum::{Json, Router};
use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64_STD;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::RwLock;
use tracing::warn;
use uuid::Uuid;

use crate::error::AppError;
use crate::inference::{SynthesizeWavParams, synthesize_to_wav_unlocked};
use crate::media::{convert_wav_to_format, stitch_wav_files, wav_meta};
use crate::media_production::{
    MAX_BOOK_UPLOAD_BYTES, SrtEntry, TimestampedCue,
    assemble_timestamped_track, build_cue_filename, bundle_outputs_zip, deduplicate_archive_name,
    export_m4b_audiobook, mux_dubbed_video, normalize_loudness, parse_ebook_bytes, parse_srt,
    sanitize_output_stem, time_stretch_wav, write_zip_entries,
};
use crate::security::is_loopback_ip;
use crate::state::AppState;
use crate::uploads::{
    MAX_VIDEO_UPLOAD_BYTES, UPLOAD_MAX_AGE, prune_stale_uploads, resolve_video_upload, save_upload,
    video_extension,
};

const MAX_COVER_IMAGE_BYTES: usize = 5 * 1024 * 1024;

/// Room for multipart boundaries and headers around a maximum-size video.
const MULTIPART_OVERHEAD_BYTES: usize = 1024 * 1024;

/// Register production suite routes.
pub fn router() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/v1/tts/dialogue", post(render_dialogue))
        .route("/api/v1/dubbing/srt/parse", post(parse_srt_endpoint))
        .route("/api/v1/dubbing/srt", post(dub_srt))
        .route(
            "/api/v1/dubbing/video",
            post(upload_dub_video).layer(DefaultBodyLimit::max(
                MAX_VIDEO_UPLOAD_BYTES as usize + MULTIPART_OVERHEAD_BYTES,
            )),
        )
        .route("/api/v1/dubbing/bundle-zip", post(bundle_dubbing_zip))
        .route("/api/v1/batch", post(run_batch))
        .route("/api/v1/audiobook/import", post(import_audiobook_file))
        .route("/api/v1/audiobook/export", post(export_audiobook))
}

/// Single speaker turn in a dialogue script.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct DialogueLine {
    #[serde(default = "default_speaker")]
    pub speaker: String,
    pub text: String,
    #[serde(default)]
    pub voice_id: Option<String>,
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default = "default_speed_f32")]
    pub speed: f32,
    #[serde(default)]
    pub pause_after_sec: Option<f64>,
}

fn default_speaker() -> String {
    "Speaker 1".to_string()
}

fn default_speed_f32() -> f32 {
    1.0
}

fn default_pause_between() -> f64 {
    0.35
}

fn default_lufs_opt() -> Option<f64> {
    Some(-16.0)
}

fn default_wav_fmt() -> String {
    "wav".to_string()
}

fn default_max_speedup() -> f64 {
    1.65
}

fn default_mute() -> String {
    "mute".to_string()
}

fn default_orig_vol() -> f64 {
    0.2
}

fn default_author() -> String {
    "Voice Studio".to_string()
}

fn default_chapter_pause() -> f64 {
    1.5
}

fn default_m4b_fmt() -> String {
    "m4b".to_string()
}

const fn default_true() -> bool {
    true
}

/// Single row for batch synthesis.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct BatchItem {
    #[serde(default)]
    pub id: Option<String>,
    pub text: String,
    #[serde(default)]
    pub voice_id: Option<String>,
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default = "default_speed_f32")]
    pub speed: f32,
    #[serde(default)]
    pub language: Option<String>,
}

/// Chapter definition for chaptered audiobook export.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct AudiobookChapter {
    pub title: String,
    pub text: String,
    #[serde(default)]
    pub voice_id: Option<String>,
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default)]
    pub speed: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct DialogueRequest {
    lines: Vec<DialogueLine>,
    default_model_id: Option<String>,
    #[serde(default = "default_pause_between")]
    pause_between_sec: f64,
    #[serde(default = "default_lufs_opt")]
    normalize_lufs: Option<f64>,
    #[serde(default = "default_wav_fmt")]
    output_format: String,
}

#[derive(Debug, Deserialize)]
struct SrtParseRequest {
    srt_text: String,
}

#[derive(Debug, Deserialize)]
struct SrtDubRequest {
    srt_text: Option<String>,
    entries: Option<Vec<SrtEntry>>,
    default_model_id: Option<String>,
    default_voice_id: Option<String>,
    #[serde(default = "default_true")]
    time_stretch: bool,
    #[serde(default = "default_max_speedup")]
    max_speedup: f64,
    #[serde(default = "default_lufs_opt")]
    normalize_lufs: Option<f64>,
    #[serde(default = "default_wav_fmt")]
    output_format: String,
    video_path: Option<String>,
    video_upload_id: Option<String>,
    #[serde(default = "default_mute")]
    original_audio_mode: String,
    #[serde(default = "default_orig_vol")]
    original_volume: f64,
    output_stem: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ZipBundleEntry {
    output_filename: String,
    archive_name: String,
}

#[derive(Debug, Deserialize)]
struct ZipPackageEntry {
    package_zip_filename: String,
    folder_name: String,
}

#[derive(Debug, Deserialize, Default)]
struct DubBundleZipRequest {
    #[serde(default)]
    files: Vec<ZipBundleEntry>,
    #[serde(default)]
    packages: Vec<ZipPackageEntry>,
}

#[derive(Debug, Deserialize, Default)]
struct BatchRequest {
    #[serde(default)]
    items: Vec<BatchItem>,
    csv_text: Option<String>,
    default_model_id: Option<String>,
    default_voice_id: Option<String>,
    #[serde(default = "default_wav_fmt")]
    output_format: String,
    #[serde(default = "default_true")]
    bundle_zip: bool,
}

#[derive(Debug, Deserialize)]
struct AudiobookExportRequest {
    title: String,
    #[serde(default = "default_author")]
    author: String,
    chapters: Vec<AudiobookChapter>,
    default_model_id: Option<String>,
    default_voice_id: Option<String>,
    #[serde(default = "default_lufs_opt")]
    normalize_lufs: Option<f64>,
    #[serde(default = "default_speed_f32")]
    default_speed: f32,
    #[serde(default)]
    sentence_pause_sec: f64,
    #[serde(default)]
    newline_pause_sec: f64,
    #[serde(default = "default_chapter_pause")]
    chapter_pause_sec: f64,
    #[serde(default = "default_true")]
    speak_chapter_title: bool,
    #[serde(default = "default_m4b_fmt")]
    output_format: String,
    cover_image_base64: Option<String>,
}

/// Parameters for [`dub_srt_pipeline`].
pub struct DubSrtParams {
    pub srt_text: Option<String>,
    pub entries: Option<Vec<SrtEntry>>,
    pub default_model_id: Option<String>,
    pub default_voice_id: Option<String>,
    pub time_stretch: bool,
    pub max_speedup: f64,
    pub normalize_lufs: Option<f64>,
    pub output_format: String,
    pub video_path: Option<PathBuf>,
    pub original_audio_mode: String,
    pub original_volume: f64,
    pub output_stem: Option<String>,
}

/// Parameters for [`export_audiobook_pipeline`].
pub struct AudiobookExportParams {
    pub title: String,
    pub author: String,
    pub chapters: Vec<AudiobookChapter>,
    pub default_model_id: Option<String>,
    pub default_voice_id: Option<String>,
    pub normalize_lufs: Option<f64>,
    pub default_speed: f32,
    pub sentence_pause_sec: f64,
    pub newline_pause_sec: f64,
    pub chapter_pause_sec: f64,
    pub speak_chapter_title: bool,
    pub output_format: String,
    pub cover_image_base64: Option<String>,
}

fn cleanup_paths(paths: &[PathBuf]) {
    for p in paths {
        let _ = fs::remove_file(p);
    }
}

fn get_or_create_anchor(
    anchors: &mut HashMap<String, PathBuf>,
    key: String,
    outputs_dir: &Path,
    work_id: &str,
) -> PathBuf {
    let next_idx = anchors.len();
    anchors
        .entry(key)
        .or_insert_with(|| outputs_dir.join(format!(".prod_anchor_{work_id}_{next_idx}.wav")))
        .clone()
}

fn decode_cover_image(cover_b64: &str, dst_dir: &Path, work_id: &str) -> Result<PathBuf, AppError> {
    let mut payload = cover_b64.trim();
    if payload.starts_with("data:")
        && let Some((_, rest)) = payload.split_once(',')
    {
        payload = rest;
    }
    let raw = BASE64_STD
        .decode(payload)
        .map_err(|_| AppError::BadRequest("Invalid cover image base64 payload".into()))?;
    if raw.is_empty() || raw.len() > MAX_COVER_IMAGE_BYTES {
        return Err(AppError::BadRequest(
            "Cover image must be non-empty and under 5 MB".into(),
        ));
    }
    let ext = if raw.starts_with(&[0xff, 0xd8, 0xff]) {
        ".jpg"
    } else if raw.starts_with(&[0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1a, b'\n']) {
        ".png"
    } else if raw.len() >= 12 && &raw[0..4] == b"RIFF" && &raw[8..12] == b"WEBP" {
        ".webp"
    } else {
        return Err(AppError::BadRequest(
            "Cover image must be a valid JPEG, PNG, or WebP file".into(),
        ));
    };
    fs::create_dir_all(dst_dir)?;
    let target = dst_dir.join(format!(".ab_cover_{work_id}{ext}"));
    fs::write(&target, &raw)?;
    Ok(target)
}

fn parse_csv_line(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '"' if in_quotes => {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    current.push('"');
                } else {
                    in_quotes = false;
                }
            }
            '"' => in_quotes = true,
            ',' if !in_quotes => {
                out.push(std::mem::take(&mut current));
            }
            other => current.push(other),
        }
    }
    out.push(current);
    out
}

fn parse_batch_csv(csv_text: &str) -> Vec<BatchItem> {
    let cleaned = csv_text.trim_start_matches('\u{feff}');
    let mut lines = cleaned.lines().filter(|l| !l.trim().is_empty());
    let Some(header_line) = lines.next() else {
        return Vec::new();
    };
    let headers: Vec<String> = parse_csv_line(header_line)
        .into_iter()
        .map(|h| h.trim().to_ascii_lowercase())
        .collect();
    let col = |row: &[String], name: &str| -> String {
        headers
            .iter()
            .position(|h| h == name)
            .and_then(|idx| row.get(idx))
            .map(|s| s.trim().to_string())
            .unwrap_or_default()
    };

    let mut items = Vec::new();
    for (idx, line) in lines.enumerate() {
        let fields = parse_csv_line(line);
        let text = col(&fields, "text");
        if text.is_empty() {
            continue;
        }
        let speed = col(&fields, "speed").parse::<f32>().unwrap_or(1.0).clamp(0.5, 2.0);
        let id = {
            let v = col(&fields, "id");
            if v.is_empty() { (idx + 1).to_string() } else { v }
        };
        let voice = {
            let v = col(&fields, "voice_id");
            if v.is_empty() { col(&fields, "voice") } else { v }
        };
        let model = {
            let v = col(&fields, "model_id");
            if v.is_empty() { col(&fields, "model") } else { v }
        };
        let lang = col(&fields, "language");
        items.push(BatchItem {
            id: Some(id),
            text,
            voice_id: (!voice.is_empty()).then_some(voice),
            model_id: (!model.is_empty()).then_some(model),
            speed,
            language: (!lang.is_empty()).then_some(lang),
        });
    }
    items
}

/// Synthesize and master a multi-speaker dialogue script (reused by HTTP and MCP).
pub async fn render_dialogue_pipeline(
    state: Arc<AppState>,
    lines: Vec<DialogueLine>,
    default_model_id: Option<String>,
    pause_between_sec: f64,
    normalize_lufs: Option<f64>,
    output_format: String,
) -> Result<Value, AppError> {
    if lines.is_empty() {
        return Err(AppError::BadRequest(
            "Dialogue requires at least one line".into(),
        ));
    }
    let fmt = output_format.to_ascii_lowercase();
    if !matches!(fmt.as_str(), "wav" | "mp3" | "flac") {
        return Err(AppError::BadRequest(
            "output_format must be wav, mp3, or flac".into(),
        ));
    }
    let pause_between = pause_between_sec.clamp(0.0, 5.0);
    let lufs = normalize_lufs.map(|v| v.clamp(-30.0, -6.0));
    let work_id = Uuid::new_v4().simple().to_string()[..10].to_string();
    let filename = format!("dialogue_{work_id}.{fmt}");

    let st_job = state.clone();
    let job_id_slot = Arc::new(RwLock::new(String::new()));
    let job_id_read = job_id_slot.clone();
    let filename_job = filename.clone();

    let (job_state, rx) = state
        .queue
        .submit("dialogue_render", 2, json!({ "lines_count": lines.len() }), move || async move {
            let job_id = job_id_read.read().await.clone();
            let outputs_dir = st_job.settings.read().await.outputs_dir();
            fs::create_dir_all(&outputs_dir).map_err(|e| e.to_string())?;
            let final_path = outputs_dir.join(&filename_job);
            let raw_wav = outputs_dir.join(format!(".dlg_raw_{work_id}.wav"));

            let mut temp_parts: Vec<(PathBuf, f64)> = Vec::with_capacity(lines.len());
            let mut anchors: HashMap<String, PathBuf> = HashMap::new();
            let total = lines.len();

            let exec: Result<f64, String> = async {
                for (idx, line) in lines.iter().enumerate() {
                    if !job_id.is_empty() && st_job.queue.is_cancelled(&job_id).await {
                        return Err("Dialogue render cancelled".to_string());
                    }
                    let part_wav = outputs_dir.join(format!(".dlg_part_{work_id}_{idx}.wav"));
                    let eff_model = line.model_id.clone().or_else(|| default_model_id.clone());
                    let anchor_path = if line.voice_id.is_none() {
                        let key = format!(
                            "{}::{}",
                            eff_model.as_deref().unwrap_or(""),
                            line.speaker.trim().to_lowercase()
                        );
                        Some(get_or_create_anchor(&mut anchors, key, &outputs_dir, &work_id))
                    } else {
                        None
                    };
                    synthesize_to_wav_unlocked(
                        st_job.clone(),
                        SynthesizeWavParams {
                            model_id_or_repo: eff_model,
                            text: line.text.clone(),
                            voice_id_or_name: line.voice_id.clone(),
                            speed: line.speed.clamp(0.5, 2.0),
                            language: None,
                            extra_params: json!({}),
                            output_path: part_wav.clone(),
                            record_history: false,
                            job_id: (!job_id.is_empty()).then(|| job_id.clone()),
                            report_progress: false,
                            voice_anchor_path: anchor_path,
                            pcm_tx: None,
                        },
                    )
                    .await
                    .map_err(|e| e.to_string())?;
                    let pause = line
                        .pause_after_sec
                        .unwrap_or(if idx + 1 < total { pause_between } else { 0.0 })
                        .clamp(0.0, 10.0);
                    temp_parts.push((part_wav, pause));
                    if !job_id.is_empty() {
                        st_job
                            .queue
                            .update_progress(
                                &job_id,
                                (idx + 1) as f64 / (total + 1) as f64,
                                Some(json!({
                                    "chunk": idx + 1,
                                    "total_chunks": total,
                                    "stage": "synthesizing",
                                })),
                            )
                            .await;
                    }
                }
                if !job_id.is_empty() {
                    st_job
                        .queue
                        .update_progress(
                            &job_id,
                            total as f64 / (total + 1) as f64,
                            Some(json!({
                                "chunk": total,
                                "total_chunks": total,
                                "stage": "finalizing",
                            })),
                        )
                        .await;
                }
                let (_, dur) = stitch_wav_files(&temp_parts, &raw_wav).map_err(|e| e.to_string())?;
                if let Some(target_lufs) = lufs {
                    normalize_loudness(&raw_wav, &final_path, target_lufs, &fmt)
                        .await
                        .map_err(|e| e.to_string())?;
                } else if fmt == "wav" {
                    fs::rename(&raw_wav, &final_path)
                        .or_else(|_| fs::copy(&raw_wav, &final_path).map(|_| ()))
                        .map_err(|e| e.to_string())?;
                } else {
                    convert_wav_to_format(&raw_wav, &fmt, &final_path)
                        .await
                        .map_err(|e| e.to_string())?;
                }
                Ok(dur)
            }
            .await;

            let _ = fs::remove_file(&raw_wav);
            let part_paths: Vec<PathBuf> = temp_parts.iter().map(|(p, _)| p.clone()).collect();
            cleanup_paths(&part_paths);
            let anchor_paths: Vec<PathBuf> = anchors.into_values().collect();
            cleanup_paths(&anchor_paths);

            match exec {
                Ok(duration_sec) => Ok(json!({
                    "filename": filename_job,
                    "audio_path": final_path.to_string_lossy(),
                    "audio_url": format!("/api/v1/outputs/{filename_job}"),
                    "duration_sec": (duration_sec * 1000.0).round() / 1000.0,
                    "lines_count": total,
                    "format": fmt,
                    "lufs": lufs,
                })),
                Err(err) => {
                    let _ = fs::remove_file(&final_path);
                    Err(err)
                }
            }
        })
        .await;

    *job_id_slot.write().await = job_state.id.clone();
    let mut result = rx
        .await
        .map_err(|_| AppError::Internal("Dialogue job channel dropped".into()))?
        .map_err(AppError::Internal)?;
    if let Some(obj) = result.as_object_mut() {
        obj.insert("job_id".to_string(), json!(job_state.id));
    }
    Ok(result)
}

/// Dub SRT subtitle cues onto exact timestamps with optional time-stretch and MP4 mux.
pub async fn dub_srt_pipeline(
    state: Arc<AppState>,
    params: DubSrtParams,
) -> Result<Value, AppError> {
    let cues = params
        .entries
        .unwrap_or_else(|| parse_srt(params.srt_text.as_deref().unwrap_or("")));
    if cues.is_empty() {
        return Err(AppError::BadRequest("No valid SRT cues found".into()));
    }
    let fmt = params.output_format.to_ascii_lowercase();
    if !matches!(fmt.as_str(), "wav" | "mp3" | "flac" | "mp4") {
        return Err(AppError::BadRequest(
            "output_format must be wav, mp3, flac, or mp4".into(),
        ));
    }
    if fmt == "mp4" && params.video_path.is_none() {
        return Err(AppError::BadRequest(
            "MP4 video export requires a source video".into(),
        ));
    }
    let max_speedup = params.max_speedup.clamp(1.0, 3.0);
    let lufs = params.normalize_lufs.map(|v| v.clamp(-30.0, -6.0));
    let work_id = Uuid::new_v4().simple().to_string()[..10].to_string();
    let filename = format!("dubbed_{work_id}.{fmt}");
    let package_zip_filename = format!("dubbed_{work_id}_pack.zip");

    let st_job = state.clone();
    let job_id_slot = Arc::new(RwLock::new(String::new()));
    let job_id_read = job_id_slot.clone();
    let filename_job = filename.clone();
    let pkg_zip_job = package_zip_filename.clone();

    let (job_state, rx) = state
        .queue
        .submit("srt_dubbing", 2, json!({ "cues_count": cues.len() }), move || async move {
            let job_id = job_id_read.read().await.clone();
            let outputs_dir = st_job.settings.read().await.outputs_dir();
            fs::create_dir_all(&outputs_dir).map_err(|e| e.to_string())?;
            let final_path = outputs_dir.join(&filename_job);
            let pkg_zip_path = outputs_dir.join(&pkg_zip_job);
            let raw_wav = outputs_dir.join(format!(".dub_raw_{work_id}.wav"));
            let mastered_wav = outputs_dir.join(format!(".dub_master_{work_id}.wav"));

            let mut temp_paths: Vec<PathBuf> = Vec::new();
            let mut anchors: HashMap<String, PathBuf> = HashMap::new();
            let mut assembled: Vec<TimestampedCue> = Vec::with_capacity(cues.len());
            let total = cues.len();

            let exec: Result<Value, String> = async {
                for (idx, cue) in cues.iter().enumerate() {
                    if !job_id.is_empty() && st_job.queue.is_cancelled(&job_id).await {
                        return Err("SRT dubbing cancelled".to_string());
                    }
                    let cue_wav = outputs_dir.join(format!(".dub_cue_{work_id}_{idx}.wav"));
                    temp_paths.push(cue_wav.clone());
                    let eff_model = cue.model_id.clone().or_else(|| params.default_model_id.clone());
                    let eff_voice = cue.voice_id.clone().or_else(|| params.default_voice_id.clone());
                    let anchor = if eff_voice.is_none() {
                        let key = eff_model.clone().unwrap_or_default();
                        Some(get_or_create_anchor(&mut anchors, key, &outputs_dir, &work_id))
                    } else {
                        None
                    };
                    synthesize_to_wav_unlocked(
                        st_job.clone(),
                        SynthesizeWavParams {
                            model_id_or_repo: eff_model,
                            text: cue.text.clone(),
                            voice_id_or_name: eff_voice,
                            speed: cue.speed.clamp(0.5, 2.0),
                            language: None,
                            extra_params: json!({}),
                            output_path: cue_wav.clone(),
                            record_history: false,
                            job_id: (!job_id.is_empty()).then(|| job_id.clone()),
                            report_progress: false,
                            voice_anchor_path: anchor,
                            pcm_tx: None,
                        },
                    )
                    .await
                    .map_err(|e| e.to_string())?;

                    let slot_dur = (cue.end_sec - cue.start_sec).max(0.0);
                    let mut final_cue_wav = cue_wav.clone();
                    let mut tempo = 1.0_f64;
                    if params.time_stretch && slot_dur > 0.05 {
                        let stretched = outputs_dir.join(format!(".dub_stretch_{work_id}_{idx}.wav"));
                        temp_paths.push(stretched.clone());
                        let (_, applied_tempo) =
                            time_stretch_wav(&cue_wav, &stretched, slot_dur, max_speedup)
                                .await
                                .map_err(|e| e.to_string())?;
                        tempo = applied_tempo;
                        final_cue_wav = stretched;
                    }
                    assembled.push(TimestampedCue {
                        index: cue.index,
                        start_sec: cue.start_sec,
                        end_sec: cue.end_sec,
                        wav_path: final_cue_wav,
                        tempo,
                    });
                    if !job_id.is_empty() {
                        st_job
                            .queue
                            .update_progress(
                                &job_id,
                                (idx + 1) as f64 / (total + 1) as f64,
                                Some(json!({
                                    "chunk": idx + 1,
                                    "total_chunks": total,
                                    "stage": "synthesizing",
                                })),
                            )
                            .await;
                    }
                }

                if !job_id.is_empty() {
                    st_job
                        .queue
                        .update_progress(
                            &job_id,
                            total as f64 / (total + 1) as f64,
                            Some(json!({
                                "chunk": total,
                                "total_chunks": total,
                                "stage": "finalizing",
                            })),
                        )
                        .await;
                }
                let (duration_sec, timing_report) =
                    assemble_timestamped_track(&assembled, &raw_wav, 24_000)
                        .await
                        .map_err(|e| e.to_string())?;

                if fmt == "mp4" {
                    let video_path = params
                        .video_path
                        .as_ref()
                        .ok_or_else(|| "MP4 video export requires a source video".to_string())?;
                    let mux_src = if let Some(target_lufs) = lufs {
                        normalize_loudness(&raw_wav, &mastered_wav, target_lufs, "wav")
                            .await
                            .map_err(|e| e.to_string())?;
                        &mastered_wav
                    } else {
                        &raw_wav
                    };
                    mux_dubbed_video(
                        video_path,
                        mux_src,
                        &final_path,
                        &params.original_audio_mode,
                        params.original_volume,
                    )
                    .await
                    .map_err(|e| e.to_string())?;
                } else if let Some(target_lufs) = lufs {
                    normalize_loudness(&raw_wav, &final_path, target_lufs, &fmt)
                        .await
                        .map_err(|e| e.to_string())?;
                } else if fmt == "wav" {
                    fs::rename(&raw_wav, &final_path)
                        .or_else(|_| fs::copy(&raw_wav, &final_path).map(|_| ()))
                        .map_err(|e| e.to_string())?;
                } else {
                    convert_wav_to_format(&raw_wav, &fmt, &final_path)
                        .await
                        .map_err(|e| e.to_string())?;
                }

                let safe_stem = sanitize_output_stem(params.output_stem.as_deref());
                let download_filename = if safe_stem.is_empty() {
                    filename_job.clone()
                } else {
                    format!("{safe_stem}.{fmt}")
                };
                let folder_name = if safe_stem.is_empty() {
                    Path::new(&filename_job)
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("dubbed")
                        .to_string()
                } else {
                    safe_stem
                };
                let package_download_filename = format!("{folder_name}.zip");
                let cue_fmt = if fmt == "mp4" { "wav" } else { fmt.as_str() };
                let max_idx = cues.iter().map(|c| c.index).max().unwrap_or(1);
                let pad_width = max_idx.to_string().len().max(3);

                let mut seen_cue_names = HashSet::new();
                let mut zip_entries: Vec<(PathBuf, String)> = Vec::with_capacity(assembled.len() + 1);
                zip_entries.push((
                    final_path.clone(),
                    format!("{folder_name}/{download_filename}"),
                ));
                for (c_idx, info) in assembled.iter().enumerate() {
                    let cue_export_path = if cue_fmt == "wav" {
                        info.wav_path.clone()
                    } else {
                        let dst = outputs_dir.join(format!(".dub_cue_exp_{work_id}_{c_idx}.{cue_fmt}"));
                        temp_paths.push(dst.clone());
                        convert_wav_to_format(&info.wav_path, cue_fmt, &dst)
                            .await
                            .map_err(|e| e.to_string())?;
                        dst
                    };
                    let raw_cue_name = build_cue_filename(
                        info.index,
                        info.start_sec,
                        info.end_sec,
                        cue_fmt,
                        pad_width,
                    );
                    let safe_name = deduplicate_archive_name(&raw_cue_name, &mut seen_cue_names);
                    zip_entries.push((cue_export_path, format!("{folder_name}/cues/{safe_name}")));
                }
                write_zip_entries(&pkg_zip_path, &zip_entries).map_err(|e| e.to_string())?;

                let output_url = format!("/api/v1/outputs/{filename_job}");
                let video_url = (fmt == "mp4").then(|| output_url.clone());
                Ok(json!({
                    "filename": filename_job,
                    "download_filename": download_filename,
                    "folder_name": folder_name,
                    "package_zip_filename": pkg_zip_job,
                    "package_zip_url": format!("/api/v1/outputs/{pkg_zip_job}"),
                    "package_download_filename": package_download_filename,
                    "audio_path": final_path.to_string_lossy(),
                    "audio_url": output_url,
                    "is_video": fmt == "mp4",
                    "video_url": video_url,
                    "duration_sec": duration_sec,
                    "cues_count": total,
                    "format": fmt,
                    "timing_report": timing_report,
                }))
            }
            .await;

            let _ = fs::remove_file(&raw_wav);
            let _ = fs::remove_file(&mastered_wav);
            cleanup_paths(&temp_paths);
            let anchor_paths: Vec<PathBuf> = anchors.into_values().collect();
            cleanup_paths(&anchor_paths);

            if exec.is_err() {
                let _ = fs::remove_file(&final_path);
                let _ = fs::remove_file(&pkg_zip_path);
            }
            exec
        })
        .await;

    *job_id_slot.write().await = job_state.id.clone();
    let mut result = rx
        .await
        .map_err(|_| AppError::Internal("SRT dubbing channel dropped".into()))?
        .map_err(AppError::Internal)?;
    if let Some(obj) = result.as_object_mut() {
        obj.insert("job_id".to_string(), json!(job_state.id));
    }
    Ok(result)
}

/// Synthesize a batch of items and optionally bundle them into a ZIP file.
pub async fn run_batch_pipeline(
    state: Arc<AppState>,
    items: Vec<BatchItem>,
    default_model_id: Option<String>,
    default_voice_id: Option<String>,
    output_format: String,
    bundle_zip: bool,
) -> Result<Value, AppError> {
    if items.is_empty() {
        return Err(AppError::BadRequest(
            "Batch requires at least one item".into(),
        ));
    }
    let fmt = output_format.to_ascii_lowercase();
    if !matches!(fmt.as_str(), "wav" | "mp3" | "flac") {
        return Err(AppError::BadRequest(
            "output_format must be wav, mp3, or flac".into(),
        ));
    }
    let batch_id = Uuid::new_v4().simple().to_string()[..10].to_string();
    let st_job = state.clone();
    let job_id_slot = Arc::new(RwLock::new(String::new()));
    let job_id_read = job_id_slot.clone();

    let (job_state, rx) = state
        .queue
        .submit("batch_tts", 2, json!({ "items_count": items.len() }), move || async move {
            let job_id = job_id_read.read().await.clone();
            let outputs_dir = st_job.settings.read().await.outputs_dir();
            fs::create_dir_all(&outputs_dir).map_err(|e| e.to_string())?;

            let mut outputs = Vec::with_capacity(items.len());
            let mut created_files: Vec<(PathBuf, String)> = Vec::new();
            let mut anchors: HashMap<String, PathBuf> = HashMap::new();
            let total = items.len();
            let denom = total + usize::from(bundle_zip);

            let exec: Result<(Option<String>, Option<String>), String> = async {
                for (idx, item) in items.iter().enumerate() {
                    if !job_id.is_empty() && st_job.queue.is_cancelled(&job_id).await {
                        return Err("Batch synthesis cancelled".to_string());
                    }
                    let num = idx + 1;
                    let raw_id = item
                        .id
                        .clone()
                        .filter(|s| !s.trim().is_empty())
                        .unwrap_or_else(|| format!("item_{num:03}"));
                    let slug = sanitize_output_stem(Some(&raw_id));
                    let safe_slug = if slug.is_empty() {
                        format!("item_{num:03}")
                    } else {
                        slug
                    };
                    let raw_wav = outputs_dir.join(format!(".batch_{batch_id}_{num}.wav"));
                    let out_name = format!("batch_{batch_id}_{safe_slug}.{fmt}");
                    let out_path = outputs_dir.join(&out_name);
                    let eff_model = item.model_id.clone().or_else(|| default_model_id.clone());
                    let eff_voice = item.voice_id.clone().or_else(|| default_voice_id.clone());
                    let anchor = if eff_voice.is_none() {
                        let key = eff_model.clone().unwrap_or_default();
                        Some(get_or_create_anchor(&mut anchors, key, &outputs_dir, &batch_id))
                    } else {
                        None
                    };
                    synthesize_to_wav_unlocked(
                        st_job.clone(),
                        SynthesizeWavParams {
                            model_id_or_repo: eff_model,
                            text: item.text.clone(),
                            voice_id_or_name: eff_voice,
                            speed: item.speed.clamp(0.5, 2.0),
                            language: item.language.clone(),
                            extra_params: json!({}),
                            output_path: raw_wav.clone(),
                            record_history: false,
                            job_id: (!job_id.is_empty()).then(|| job_id.clone()),
                            report_progress: false,
                            voice_anchor_path: anchor,
                            pcm_tx: None,
                        },
                    )
                    .await
                    .map_err(|e| e.to_string())?;
                    let dur = wav_meta(&raw_wav).map(|(_, d)| d).unwrap_or(0.0);
                    if fmt == "wav" {
                        fs::rename(&raw_wav, &out_path)
                            .or_else(|_| fs::copy(&raw_wav, &out_path).map(|_| ()))
                            .map_err(|e| e.to_string())?;
                        let _ = fs::remove_file(&raw_wav);
                    } else {
                        let conv = convert_wav_to_format(&raw_wav, &fmt, &out_path).await;
                        let _ = fs::remove_file(&raw_wav);
                        conv.map_err(|e| e.to_string())?;
                    }
                    created_files.push((out_path, out_name.clone()));
                    outputs.push(json!({
                        "id": raw_id,
                        "filename": out_name,
                        "audio_url": format!("/api/v1/outputs/{out_name}"),
                        "duration_sec": (dur * 1000.0).round() / 1000.0,
                    }));
                    if !job_id.is_empty() {
                        st_job
                            .queue
                            .update_progress(
                                &job_id,
                                num as f64 / denom as f64,
                                Some(json!({
                                    "chunk": num,
                                    "total_chunks": total,
                                    "stage": "synthesizing",
                                })),
                            )
                            .await;
                    }
                }
                if bundle_zip {
                    let zip_name = format!("batch_{batch_id}.zip");
                    let zip_path = outputs_dir.join(&zip_name);
                    write_zip_entries(&zip_path, &created_files).map_err(|e| e.to_string())?;
                    Ok((
                        Some(zip_name.clone()),
                        Some(format!("/api/v1/outputs/{zip_name}")),
                    ))
                } else {
                    Ok((None, None))
                }
            }
            .await;

            let anchor_paths: Vec<PathBuf> = anchors.into_values().collect();
            cleanup_paths(&anchor_paths);

            match exec {
                Ok((zip_filename, zip_url)) => Ok(json!({
                    "count": outputs.len(),
                    "items": outputs,
                    "zip_filename": zip_filename,
                    "zip_url": zip_url,
                })),
                Err(err) => {
                    for (p, _) in &created_files {
                        let _ = fs::remove_file(p);
                    }
                    Err(err)
                }
            }
        })
        .await;

    *job_id_slot.write().await = job_state.id.clone();
    let mut result = rx
        .await
        .map_err(|_| AppError::Internal("Batch job channel dropped".into()))?
        .map_err(AppError::Internal)?;
    if let Some(obj) = result.as_object_mut() {
        obj.insert("job_id".to_string(), json!(job_state.id));
    }
    Ok(result)
}

/// Synthesize chapters and export a chaptered `.m4b` or `.mp3` audiobook (reused by HTTP and MCP).
pub async fn export_audiobook_pipeline(
    state: Arc<AppState>,
    params: AudiobookExportParams,
) -> Result<Value, AppError> {
    if params.chapters.is_empty() {
        return Err(AppError::BadRequest(
            "Audiobook requires at least one chapter".into(),
        ));
    }
    let fmt = params.output_format.to_ascii_lowercase();
    if !matches!(fmt.as_str(), "m4b" | "mp3") {
        return Err(AppError::BadRequest(
            "output_format must be m4b or mp3".into(),
        ));
    }
    let work_id = Uuid::new_v4().simple().to_string()[..10].to_string();
    let outputs_dir = state.settings.read().await.outputs_dir();
    fs::create_dir_all(&outputs_dir)?;
    let cover_path = match params.cover_image_base64.as_deref().map(str::trim) {
        Some(raw) if !raw.is_empty() => Some(decode_cover_image(raw, &outputs_dir, &work_id)?),
        _ => None,
    };
    let has_cover = cover_path.is_some();
    let filename = format!("audiobook_{work_id}.{fmt}");
    let lufs = params.normalize_lufs.map(|v| v.clamp(-30.0, -6.0));
    let chap_pause = params.chapter_pause_sec.clamp(0.0, 5.0);

    let st_job = state.clone();
    let job_id_slot = Arc::new(RwLock::new(String::new()));
    let job_id_read = job_id_slot.clone();
    let filename_job = filename.clone();

    let (job_state, rx) = state
        .queue
        .submit("audiobook_m4b", 2, json!({ "chapters": params.chapters.len() }), move || async move {
            let job_id = job_id_read.read().await.clone();
            let out_dir = st_job.settings.read().await.outputs_dir();
            let out_book = out_dir.join(&filename_job);
            let mut chap_wavs: Vec<(String, PathBuf)> = Vec::with_capacity(params.chapters.len());
            let mut anchors: HashMap<String, PathBuf> = HashMap::new();
            let total = params.chapters.len();

            let exec: Result<Vec<Value>, String> = async {
                for (idx, chap) in params.chapters.iter().enumerate() {
                    if !job_id.is_empty() && st_job.queue.is_cancelled(&job_id).await {
                        return Err("Audiobook export cancelled".to_string());
                    }
                    let chap_wav = out_dir.join(format!(".ab_chap_{work_id}_{idx}.wav"));
                    let eff_model = chap.model_id.clone().or_else(|| params.default_model_id.clone());
                    let eff_voice = chap.voice_id.clone().or_else(|| params.default_voice_id.clone());
                    let eff_speed = chap.speed.unwrap_or(params.default_speed).clamp(0.5, 2.0);
                    let clean_title = chap.title.trim();
                    let clean_body = chap.text.trim();
                    let chap_text = if params.speak_chapter_title
                        && !clean_title.is_empty()
                        && !clean_body
                            .to_lowercase()
                            .starts_with(&clean_title.to_lowercase())
                    {
                        format!("{clean_title} [pause 1.2s]\n\n{clean_body}")
                    } else {
                        clean_body.to_string()
                    };
                    let anchor = if eff_voice.is_none() {
                        let key = eff_model.clone().unwrap_or_default();
                        Some(get_or_create_anchor(&mut anchors, key, &out_dir, &work_id))
                    } else {
                        None
                    };
                    synthesize_to_wav_unlocked(
                        st_job.clone(),
                        SynthesizeWavParams {
                            model_id_or_repo: eff_model,
                            text: chap_text,
                            voice_id_or_name: eff_voice,
                            speed: eff_speed,
                            language: None,
                            extra_params: json!({
                                "sentence_pause_sec": params.sentence_pause_sec.clamp(0.0, 5.0),
                                "newline_pause_sec": params.newline_pause_sec.clamp(0.0, 5.0),
                            }),
                            output_path: chap_wav.clone(),
                            record_history: false,
                            job_id: (!job_id.is_empty()).then(|| job_id.clone()),
                            report_progress: false,
                            voice_anchor_path: anchor,
                            pcm_tx: None,
                        },
                    )
                    .await
                    .map_err(|e| e.to_string())?;
                    chap_wavs.push((chap.title.clone(), chap_wav));
                    if !job_id.is_empty() {
                        st_job
                            .queue
                            .update_progress(
                                &job_id,
                                (idx + 1) as f64 / (total + 1) as f64,
                                Some(json!({
                                    "chunk": idx + 1,
                                    "total_chunks": total,
                                    "stage": "synthesizing",
                                })),
                            )
                            .await;
                    }
                }
                if !job_id.is_empty() {
                    st_job
                        .queue
                        .update_progress(
                            &job_id,
                            total as f64 / (total + 1) as f64,
                            Some(json!({
                                "chunk": total,
                                "total_chunks": total,
                                "stage": "finalizing",
                            })),
                        )
                        .await;
                }
                export_m4b_audiobook(
                    &chap_wavs,
                    &out_book,
                    &params.title,
                    &params.author,
                    lufs,
                    cover_path.as_deref(),
                    chap_pause,
                    &fmt,
                )
                .await
                .map_err(|e| e.to_string())
            }
            .await;

            if let Some(ref c) = cover_path {
                let _ = fs::remove_file(c);
            }
            let wav_paths: Vec<PathBuf> = chap_wavs.iter().map(|(_, p)| p.clone()).collect();
            cleanup_paths(&wav_paths);
            let anchor_paths: Vec<PathBuf> = anchors.into_values().collect();
            cleanup_paths(&anchor_paths);

            match exec {
                Ok(markers) => {
                    let duration_sec = markers
                        .last()
                        .and_then(|m| m.get("end_sec").and_then(Value::as_f64))
                        .unwrap_or(0.0);
                    Ok(json!({
                        "filename": filename_job,
                        "audio_path": out_book.to_string_lossy(),
                        "audio_url": format!("/api/v1/outputs/{filename_job}"),
                        "format": fmt,
                        "has_cover": has_cover,
                        "duration_sec": duration_sec,
                        "chapters": markers,
                    }))
                }
                Err(err) => {
                    let _ = fs::remove_file(&out_book);
                    Err(err)
                }
            }
        })
        .await;

    *job_id_slot.write().await = job_state.id.clone();
    let mut result = rx
        .await
        .map_err(|_| AppError::Internal("Audiobook job channel dropped".into()))?
        .map_err(AppError::Internal)?;
    if let Some(obj) = result.as_object_mut() {
        obj.insert("job_id".to_string(), json!(job_state.id));
    }
    Ok(result)
}

async fn render_dialogue(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<DialogueRequest>,
) -> Result<Json<Value>, AppError> {
    let res = render_dialogue_pipeline(
        state,
        payload.lines,
        payload.default_model_id,
        payload.pause_between_sec,
        payload.normalize_lufs,
        payload.output_format,
    )
    .await?;
    Ok(Json(res))
}

async fn parse_srt_endpoint(Json(payload): Json<SrtParseRequest>) -> Json<Value> {
    let entries = parse_srt(&payload.srt_text);
    Json(json!({ "count": entries.len(), "entries": entries }))
}

/// Pick the source video from a local path (loopback only) or a previous upload.
fn resolve_dub_video(
    video_path: Option<&str>,
    video_upload_id: Option<&str>,
    is_loopback: bool,
    uploads_dir: &Path,
) -> Result<Option<PathBuf>, AppError> {
    let non_empty = |raw: &&str| !raw.is_empty();
    let video_path = video_path.map(str::trim).filter(non_empty);
    let video_upload_id = video_upload_id.map(str::trim).filter(non_empty);
    let raw_path = match (video_path, video_upload_id) {
        (Some(_), Some(_)) => {
            return Err(AppError::BadRequest(
                "Provide either video_path or video_upload_id, not both".into(),
            ));
        }
        (None, Some(id)) => return resolve_video_upload(uploads_dir, id).map(Some),
        (None, None) => return Ok(None),
        (Some(raw), None) => raw,
    };
    if !is_loopback {
        return Err(AppError::Forbidden(
            "Local video path dubbing is only permitted from localhost".into(),
        ));
    }
    let cand = PathBuf::from(raw_path)
        .canonicalize()
        .ok()
        .filter(|p| p.is_file())
        .ok_or_else(|| AppError::NotFound("Source video file not found".into()))?;
    if cand.to_str().and_then(video_extension).is_none() {
        return Err(AppError::BadRequest(
            "Unsupported video file extension".into(),
        ));
    }
    Ok(Some(cand))
}

/// Stream a source video to disk so remote clients can dub it without a server-side path.
async fn upload_dub_video(
    State(state): State<Arc<AppState>>,
    mut multipart: Multipart,
) -> Result<Json<Value>, AppError> {
    let uploads_dir = state.settings.read().await.uploads_dir();
    if let Err(err) = prune_stale_uploads(&uploads_dir, UPLOAD_MAX_AGE) {
        warn!("Could not prune old uploads: {err}");
    }
    while let Some(field) = multipart.next_field().await? {
        if field.name() != Some("file") {
            continue;
        }
        let name = field
            .file_name()
            .and_then(|n| Path::new(n).file_name()?.to_str())
            .unwrap_or_default()
            .to_string();
        let ext = video_extension(&name)
            .ok_or_else(|| AppError::BadRequest("Unsupported video file extension".into()))?;
        let (upload_id, size) =
            save_upload(&uploads_dir, &ext, field, MAX_VIDEO_UPLOAD_BYTES).await?;
        return Ok(Json(json!({
            "video_upload_id": upload_id,
            "name": name,
            "size": size,
        })));
    }
    Err(AppError::BadRequest("missing 'file' field".into()))
}

async fn dub_srt(
    extensions: Extensions,
    State(state): State<Arc<AppState>>,
    Json(payload): Json<SrtDubRequest>,
) -> Result<Json<Value>, AppError> {
    let is_loopback = match extensions.get::<ConnectInfo<SocketAddr>>() {
        Some(ConnectInfo(addr)) => is_loopback_ip(addr.ip()),
        None => true,
    };
    let uploads_dir = state.settings.read().await.uploads_dir();
    let resolved_video = resolve_dub_video(
        payload.video_path.as_deref(),
        payload.video_upload_id.as_deref(),
        is_loopback,
        &uploads_dir,
    )?;

    let res = dub_srt_pipeline(
        state,
        DubSrtParams {
            srt_text: payload.srt_text,
            entries: payload.entries,
            default_model_id: payload.default_model_id,
            default_voice_id: payload.default_voice_id,
            time_stretch: payload.time_stretch,
            max_speedup: payload.max_speedup,
            normalize_lufs: payload.normalize_lufs,
            output_format: payload.output_format,
            video_path: resolved_video,
            original_audio_mode: payload.original_audio_mode,
            original_volume: payload.original_volume,
            output_stem: payload.output_stem,
        },
    )
    .await?;
    Ok(Json(res))
}

async fn bundle_dubbing_zip(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<DubBundleZipRequest>,
) -> Result<Json<Value>, AppError> {
    if payload.files.is_empty() && payload.packages.is_empty() {
        return Err(AppError::BadRequest(
            "Provide at least one output file or package".into(),
        ));
    }
    let outputs_dir = state.settings.read().await.outputs_dir();
    let files: Vec<(String, String)> = payload
        .files
        .into_iter()
        .map(|f| (f.output_filename, f.archive_name))
        .collect();
    let packages: Vec<(String, String)> = payload
        .packages
        .into_iter()
        .map(|p| (p.package_zip_filename, p.folder_name))
        .collect();
    let (filename, count) = bundle_outputs_zip(&outputs_dir, &files, &packages)?;
    Ok(Json(json!({
        "filename": filename,
        "zip_url": format!("/api/v1/outputs/{filename}"),
        "count": count,
    })))
}

async fn run_batch(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<BatchRequest>,
) -> Result<Json<Value>, AppError> {
    let mut items = payload.items;
    if items.is_empty()
        && let Some(ref csv_text) = payload.csv_text
    {
        items = parse_batch_csv(csv_text);
    }
    if items.is_empty() {
        return Err(AppError::BadRequest(
            "Provide non-empty items or csv_text".into(),
        ));
    }
    let res = run_batch_pipeline(
        state,
        items,
        payload.default_model_id,
        payload.default_voice_id,
        payload.output_format,
        payload.bundle_zip,
    )
    .await?;
    Ok(Json(res))
}

async fn import_audiobook_file(mut multipart: Multipart) -> Result<Json<Value>, AppError> {
    let mut filename = "book.txt".to_string();
    let mut raw: Option<Vec<u8>> = None;
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| AppError::BadRequest(format!("invalid multipart form: {e}")))?
    {
        if field.name() == Some("file") {
            if let Some(name) = field.file_name() {
                filename = Path::new(name)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("book.txt")
                    .to_string();
            }
            let data = field
                .bytes()
                .await
                .map_err(|e| AppError::BadRequest(format!("failed to read upload: {e}")))?;
            if data.len() > MAX_BOOK_UPLOAD_BYTES {
                return Err(AppError::PayloadTooLarge(
                    "Book file exceeds 25 MB limit".into(),
                ));
            }
            raw = Some(data.to_vec());
        }
    }
    let bytes = raw.ok_or_else(|| AppError::BadRequest("missing 'file' field".into()))?;
    let parsed = parse_ebook_bytes(&filename, &bytes)?;
    let chapters = parsed
        .get("chapters")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    Ok(Json(json!({
        "title": parsed.get("title").and_then(Value::as_str).unwrap_or("Audiobook"),
        "author": parsed.get("author").and_then(Value::as_str).unwrap_or("Voice Studio"),
        "chapters_count": chapters.len(),
        "chapters": chapters,
    })))
}

async fn export_audiobook(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<AudiobookExportRequest>,
) -> Result<Json<Value>, AppError> {
    if payload.title.trim().is_empty() {
        return Err(AppError::BadRequest("title cannot be empty".into()));
    }
    let res = export_audiobook_pipeline(
        state,
        AudiobookExportParams {
            title: payload.title,
            author: payload.author,
            chapters: payload.chapters,
            default_model_id: payload.default_model_id,
            default_voice_id: payload.default_voice_id,
            normalize_lufs: payload.normalize_lufs,
            default_speed: payload.default_speed,
            sentence_pause_sec: payload.sentence_pause_sec,
            newline_pause_sec: payload.newline_pause_sec,
            chapter_pause_sec: payload.chapter_pause_sec,
            speak_chapter_title: payload.speak_chapter_title,
            output_format: payload.output_format,
            cover_image_base64: payload.cover_image_base64,
        },
    )
    .await?;
    Ok(Json(res))
}
