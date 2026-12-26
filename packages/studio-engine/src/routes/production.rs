// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
//! Production suite routes: multi-speaker dialogue, SRT dubbing, batch TTS, and M4B audiobooks.

use std::collections::HashMap;
use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use axum::extract::{ConnectInfo, DefaultBodyLimit, Multipart, State};
use axum::http::Extensions;
use axum::routing::post;
use axum::{Json, Router};
use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64_STD;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::{Mutex, RwLock, Semaphore};
use tokio::task::JoinSet;
use tracing::warn;
use uuid::Uuid;

use crate::config::PerformanceMode;
use crate::error::AppError;
use crate::hardware::memory_snapshot;
use crate::inference::{
    PreparedTtsTarget, SynthesizeWavParams, acquire_driver_worker, prepare_tts_target,
    spawn_ephemeral_tts_worker, synthesize_prepared_to_wav, synthesize_to_wav_unlocked,
};
use crate::media::{convert_wav_to_format, prepare_speech_segments_with_limits, stitch_wav_files, wav_meta};
use crate::media_production::{
    MAX_BOOK_UPLOAD_BYTES, SrtEntry, TimestampedCue, assemble_timestamped_track,
    bundle_outputs_zip, export_m4b_audiobook, mux_dubbed_video, normalize_loudness,
    normalize_to_24k_mono_wav, parse_ebook_bytes, parse_srt, patch_wav_region,
    read_wav_as_pcm16_mono, sanitize_output_stem, time_stretch_wav, write_silence_wav,
    write_zip_entries,
};
use crate::security::is_loopback_ip;
use crate::state::AppState;
use crate::uploads::{
    MAX_VIDEO_UPLOAD_BYTES, UPLOAD_MAX_AGE, prune_stale_uploads, resolve_video_upload, save_upload,
    video_extension,
};
use crate::workers::{WorkerProcess, load_driver_registry};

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
        .route("/api/v1/dubbing/srt/patch", post(patch_dub_srt))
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
                                "workers_used": 1,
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

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;
const DUB_RAM_RESERVE_BYTES: u64 = 2560 * MIB;
const DUB_RAM_RESERVE_MAX_BYTES: u64 = 1024 * MIB;
const MAX_CONSECUTIVE_INITIAL_FAILURES: usize = 5;

fn is_lightweight_cpu_python_driver(driver_id: &str) -> bool {
    matches!(
        driver_id,
        "kokoro" | "pocket-tts" | "supertonic" | "zerotts" | "vieneu-tts"
    )
}

/// Automatically select safe parallel TTS worker count from hardware, RAM/VRAM, runtime, and performance mode.
#[allow(clippy::too_many_arguments)]
fn compute_dub_worker_count(
    cues_count: usize,
    runtime_kind: &str,
    driver_id: &str,
    preferred_device: &str,
    model_size_bytes: u64,
    avail_ram_bytes: u64,
    vram_bytes: Option<u64>,
    cpu_cores: usize,
    needs_voice_anchor: bool,
    perf_mode: PerformanceMode,
) -> usize {
    if perf_mode == PerformanceMode::Eco || needs_voice_anchor {
        return 1;
    }
    let min_cues = if perf_mode == PerformanceMode::Max { 4 } else { 8 };
    if cues_count < min_cues {
        return 1;
    }
    let cores = cpu_cores.max(1);

    match perf_mode {
        PerformanceMode::Eco => 1,
        PerformanceMode::Balanced => {
            let headroom = avail_ram_bytes.saturating_sub(DUB_RAM_RESERVE_BYTES);
            if runtime_kind == "native" {
                let per_worker = model_size_bytes.saturating_mul(2).max(512 * MIB);
                let cpu_cap = (cores / 2).clamp(1, 4);
                let ram_cap = (headroom / per_worker) as usize;
                return cpu_cap.min(ram_cap.max(1)).clamp(1, 4);
            }
            if matches!(preferred_device, "cpu" | "mlx")
                && is_lightweight_cpu_python_driver(driver_id)
            {
                let per_worker = model_size_bytes.saturating_mul(2).max(1536 * MIB);
                let cpu_cap = (cores / 3).clamp(1, 3);
                let ram_cap = (headroom / per_worker) as usize;
                return cpu_cap.min(ram_cap.max(1)).clamp(1, 3);
            }
            if preferred_device == "cuda"
                && vram_bytes.is_some_and(|v| v >= 16 * GIB)
                && model_size_bytes <= 2 * GIB
                && headroom >= 6 * GIB
            {
                return 2;
            }
            1
        }
        PerformanceMode::Max => {
            let headroom = avail_ram_bytes.saturating_sub(DUB_RAM_RESERVE_MAX_BYTES);
            if runtime_kind == "native" {
                let per_worker = (model_size_bytes.saturating_mul(3) / 2).max(384 * MIB);
                let cpu_cap = cores.clamp(2, 8);
                let ram_cap = (headroom / per_worker) as usize;
                return cpu_cap.min(ram_cap.max(1)).clamp(1, 8);
            }
            if matches!(preferred_device, "cpu" | "mlx")
                && is_lightweight_cpu_python_driver(driver_id)
            {
                let per_worker = (model_size_bytes.saturating_mul(3) / 2).max(1024 * MIB);
                let cpu_cap = (cores.saturating_mul(2) / 3).clamp(2, 6);
                let ram_cap = (headroom / per_worker) as usize;
                return cpu_cap.min(ram_cap.max(1)).clamp(1, 6);
            }
            if preferred_device == "cuda"
                && let Some(vram) = vram_bytes
                && vram >= 8 * GIB
            {
                let per_worker_vram = (model_size_bytes.saturating_mul(5) / 2).max(3 * GIB);
                let vram_cap = (vram.saturating_sub(2 * GIB) / per_worker_vram) as usize;
                let per_worker_ram = model_size_bytes.saturating_mul(2).max(1536 * MIB);
                let ram_cap = (headroom / per_worker_ram) as usize;
                return vram_cap.min(ram_cap).clamp(1, 4);
            }
            1
        }
    }
}

fn is_speakable_cue(text: &str, target: &PreparedTtsTarget) -> bool {
    if !text.chars().any(char::is_alphanumeric) {
        return false;
    }
    !prepare_speech_segments_with_limits(
        text.trim(),
        &target.native_inline_tags,
        target.chunk_limits,
        0.0,
        0.0,
    )
    .is_empty()
}

const MAX_DUB_SESSIONS: usize = 5;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DubSessionCueMeta {
    index: u32,
    start_sec: f64,
    end_sec: f64,
    actual_start: f64,
    actual_duration: f64,
    tempo: f64,
    #[serde(default)]
    model_id: Option<String>,
    #[serde(default)]
    voice_id: Option<String>,
    #[serde(default = "default_speed_f32")]
    speed: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DubSessionFailedCue {
    index: u32,
    error: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DubSessionManifest {
    session_id: String,
    created_at_epoch_ms: u64,
    sample_rate: u32,
    output_filename: String,
    download_filename: String,
    folder_name: String,
    output_format: String,
    normalize_lufs: Option<f64>,
    time_stretch: bool,
    max_speedup: f64,
    video_path: Option<String>,
    original_audio_mode: String,
    original_volume: f64,
    default_model_id: Option<String>,
    default_voice_id: Option<String>,
    revision: u32,
    skipped_cues_count: usize,
    cues: Vec<DubSessionCueMeta>,
    failed_cues: Vec<DubSessionFailedCue>,
}

#[derive(Debug, Deserialize)]
struct PatchCueInput {
    index: u32,
    text: String,
    #[serde(default)]
    voice_id: Option<String>,
    #[serde(default)]
    model_id: Option<String>,
    #[serde(default)]
    speed: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct SrtDubPatchRequest {
    session_id: String,
    cues: Vec<PatchCueInput>,
}

fn dub_sessions_root(outputs_dir: &Path) -> PathBuf {
    outputs_dir.join(".dub_sessions")
}

fn is_valid_session_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

fn now_epoch_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn prune_dub_sessions(outputs_dir: &Path, keep: usize) {
    let root = dub_sessions_root(outputs_dir);
    let Ok(entries) = fs::read_dir(&root) else {
        return;
    };
    let mut dirs: Vec<(u64, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let manifest_path = path.join("manifest.json");
        let ts = fs::read_to_string(&manifest_path)
            .ok()
            .and_then(|s| serde_json::from_str::<DubSessionManifest>(&s).ok())
            .map(|m| m.created_at_epoch_ms)
            .or_else(|| {
                fs::metadata(&path)
                    .ok()
                    .and_then(|m| m.modified().ok())
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                    .map(|d| d.as_millis() as u64)
            })
            .unwrap_or(0);
        dirs.push((ts, path));
    }
    dirs.sort_by(|a, b| b.0.cmp(&a.0));
    for (_, old_dir) in dirs.into_iter().skip(keep) {
        let _ = fs::remove_dir_all(old_dir);
    }
}

fn build_timing_report_from_session(cues: &[DubSessionCueMeta]) -> Vec<Value> {
    cues.iter()
        .map(|c| {
            let drift = ((c.actual_start - c.start_sec) * 1000.0).round() / 1000.0;
            json!({
                "index": c.index,
                "target_start": (c.start_sec * 1000.0).round() / 1000.0,
                "target_end": (c.end_sec * 1000.0).round() / 1000.0,
                "actual_start": (c.actual_start * 1000.0).round() / 1000.0,
                "actual_duration": (c.actual_duration * 1000.0).round() / 1000.0,
                "tempo": c.tempo,
                "drift_sec": drift,
            })
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
async fn finalize_dubbed_output(
    raw_wav: &Path,
    mastered_wav: &Path,
    final_path: &Path,
    fmt: &str,
    lufs: Option<f64>,
    video_path: Option<&Path>,
    original_audio_mode: &str,
    original_volume: f64,
) -> Result<(), String> {
    if fmt == "mp4" {
        let vp = video_path
            .ok_or_else(|| "MP4 video export requires a source video".to_string())?;
        let mux_src = if let Some(target_lufs) = lufs {
            normalize_loudness(raw_wav, mastered_wav, target_lufs, "wav")
                .await
                .map_err(|e| e.to_string())?;
            mastered_wav
        } else {
            raw_wav
        };
        mux_dubbed_video(vp, mux_src, final_path, original_audio_mode, original_volume)
            .await
            .map_err(|e| e.to_string())
    } else if let Some(target_lufs) = lufs {
        normalize_loudness(raw_wav, final_path, target_lufs, fmt)
            .await
            .map_err(|e| e.to_string())
    } else if fmt == "wav" {
        fs::copy(raw_wav, final_path)
            .map(|_| ())
            .map_err(|e| e.to_string())
    } else {
        convert_wav_to_format(raw_wav, fmt, final_path)
            .await
            .map_err(|e| e.to_string())
    }
}

struct CueResultSlot {
    cue: TimestampedCue,
    stretch_task: Option<tokio::task::JoinHandle<Result<(PathBuf, f64), String>>>,
    temp_paths: Vec<PathBuf>,
}

/// Dub SRT subtitle cues onto exact timestamps with automatic parallelism, streaming WAV assembly,
/// fault tolerance, optional time-stretch, and MP4 mux (no per-cue ZIP generation).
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

    let st_job = state.clone();
    let filename_job = filename.clone();

    let safe_stem_meta = sanitize_output_stem(params.output_stem.as_deref());
    let (job_state, rx) = state
        .queue
        .submit_with_id(
            "srt_dubbing",
            2,
            json!({
                "cues_count": cues.len(),
                "total_chunks": cues.len(),
                "output_stem": (!safe_stem_meta.is_empty()).then_some(safe_stem_meta),
                "format": fmt,
            }),
            move |job_id| async move {
            let cfg_snapshot = st_job.settings.read().await.clone();
            let outputs_dir = cfg_snapshot.outputs_dir();
            fs::create_dir_all(&outputs_dir).map_err(|e| e.to_string())?;
            let final_path = outputs_dir.join(&filename_job);
            let raw_wav = outputs_dir.join(format!(".dub_raw_{work_id}.wav"));
            let mastered_wav = outputs_dir.join(format!(".dub_master_{work_id}.wav"));

            let total = cues.len();
            let temp_paths: Arc<Mutex<Vec<PathBuf>>> = Arc::new(Mutex::new(Vec::new()));
            let mut anchors: HashMap<String, PathBuf> = HashMap::new();
            let mut ephemeral_workers: Vec<Arc<WorkerProcess>> = Vec::new();
            let results: Arc<Mutex<Vec<Option<CueResultSlot>>>> =
                Arc::new(Mutex::new((0..total).map(|_| None).collect()));

            let exec: Result<Value, String> = async {
                // 1. Pre-resolve driver registry and all unique (model, voice) targets ONCE.
                let registry = load_driver_registry(&cfg_snapshot);
                let mut resolved_targets: HashMap<(Option<String>, Option<String>), Arc<PreparedTtsTarget>> =
                    HashMap::new();
                let mut cue_targets: Vec<Arc<PreparedTtsTarget>> = Vec::with_capacity(total);
                let mut unique_model_ids: HashMap<String, Arc<PreparedTtsTarget>> = HashMap::new();
                let mut needs_any_anchor = false;

                for cue in &cues {
                    let eff_model = cue.model_id.clone().or_else(|| params.default_model_id.clone());
                    let eff_voice = cue.voice_id.clone().or_else(|| params.default_voice_id.clone());
                    let key = (eff_model.clone(), eff_voice.clone());
                    let target = if let Some(cached) = resolved_targets.get(&key) {
                        cached.clone()
                    } else {
                        let prepared = Arc::new(
                            prepare_tts_target(
                                &st_job,
                                &registry,
                                eff_model.as_deref(),
                                eff_voice.as_deref(),
                            )
                            .await
                            .map_err(|e| e.to_string())?,
                        );
                        resolved_targets.insert(key, prepared.clone());
                        prepared
                    };
                    if target.can_auto_anchor && !target.has_explicit_voice {
                        needs_any_anchor = true;
                    }
                    unique_model_ids
                        .entry(target.model.id.clone())
                        .or_insert_with(|| target.clone());
                    cue_targets.push(target);
                }

                // 2. Acquire primary worker + optional RAM/CPU-aware ephemeral helper workers.
                let perf_mode = cfg_snapshot.performance_mode;
                let cpu_cores = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4);
                let stretch_permits = match perf_mode {
                    PerformanceMode::Eco => 2,
                    PerformanceMode::Balanced => cpu_cores.clamp(2, 6),
                    PerformanceMode::Max => cpu_cores.clamp(4, 12),
                };
                let stretch_sem = Arc::new(Semaphore::new(stretch_permits));
                let failed_cues: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
                let skipped_count = Arc::new(AtomicUsize::new(0));
                let completed = Arc::new(AtomicUsize::new(0));
                let any_succeeded = Arc::new(AtomicBool::new(false));
                let consecutive_initial_failures = Arc::new(AtomicUsize::new(0));
                let last_progress_at = Arc::new(Mutex::new(Instant::now() - Duration::from_secs(1)));

                let homogeneous_target = (unique_model_ids.len() == 1 && !needs_any_anchor)
                    .then(|| unique_model_ids.into_values().next())
                    .flatten();

                let mut workers_used = 1_usize;

                let report_progress_throttled = |st: Arc<AppState>,
                                                 jid: String,
                                                 done: usize,
                                                 total_n: usize,
                                                 last_at: Arc<Mutex<Instant>>| async move {
                    if jid.is_empty() {
                        return;
                    }
                    let should_emit = done == total_n || total_n <= 50 || {
                        let mut guard = last_at.lock().await;
                        if guard.elapsed() >= Duration::from_millis(200) {
                            *guard = Instant::now();
                            true
                        } else {
                            false
                        }
                    };
                    if should_emit {
                        st.queue
                            .update_progress(
                                &jid,
                                done as f64 / (total_n + 1) as f64,
                                Some(json!({
                                    "chunk": done,
                                    "total_chunks": total_n,
                                    "stage": "synthesizing",
                                })),
                            )
                            .await;
                    }
                };

                if let Some(primary_target) = homogeneous_target {
                    let primary_worker = acquire_driver_worker(
                        &st_job,
                        &primary_target.model,
                        &primary_target.driver,
                        "tts",
                    )
                    .await
                    .map_err(|e| e.to_string())?;

                    let mem = memory_snapshot();
                    let target_workers = compute_dub_worker_count(
                        total,
                        primary_worker.runtime_kind(),
                        &primary_target.driver.manifest.id,
                        &st_job.hardware.preferred_device,
                        primary_target.model.size_bytes.max(0) as u64,
                        mem.available_bytes,
                        st_job.hardware.vram_bytes,
                        cpu_cores,
                        false,
                        perf_mode,
                    );

                    let mut pool_workers: Vec<(bool, Arc<WorkerProcess>)> =
                        vec![(true, primary_worker)];
                    if target_workers > 1 {
                        let intra_threads = (cpu_cores / target_workers).max(1);
                        let mut spawn_set = JoinSet::new();
                        for _ in 1..target_workers {
                            let st_s = st_job.clone();
                            let m_s = primary_target.model.clone();
                            let d_s = primary_target.driver.clone();
                            spawn_set.spawn(async move {
                                spawn_ephemeral_tts_worker(&st_s, &m_s, &d_s, intra_threads).await
                            });
                        }
                        while let Some(joined) = spawn_set.join_next().await {
                            if let Ok(Ok(helper)) = joined {
                                ephemeral_workers.push(helper.clone());
                                pool_workers.push((false, helper));
                            }
                        }
                    }
                    workers_used = pool_workers.len();
                    if !job_id.is_empty() {
                        st_job
                            .queue
                            .update_progress(
                                &job_id,
                                0.0,
                                Some(json!({
                                    "chunk": 0,
                                    "total_chunks": total,
                                    "stage": "synthesizing",
                                    "workers_used": workers_used,
                                })),
                            )
                            .await;
                    }
                    let intra_threads_respawn = (cpu_cores / workers_used).max(1);

                    let cues_arc = Arc::new(cues.clone());
                    let targets_arc = Arc::new(cue_targets);
                    let next_idx = Arc::new(AtomicUsize::new(0));
                    let fatal_err: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));

                    let mut worker_tasks = JoinSet::new();
                    for (is_primary, initial_worker) in pool_workers {
                        let st_w = st_job.clone();
                        let jid_w = job_id.clone();
                        let cues_w = cues_arc.clone();
                        let targets_w = targets_arc.clone();
                        let next_w = next_idx.clone();
                        let out_dir_w = outputs_dir.clone();
                        let work_id_w = work_id.clone();
                        let sem_w = stretch_sem.clone();
                        let results_w = results.clone();
                        let failed_w = failed_cues.clone();
                        let skipped_w = skipped_count.clone();
                        let done_w = completed.clone();
                        let any_ok_w = any_succeeded.clone();
                        let consec_fail_w = consecutive_initial_failures.clone();
                        let fatal_w = fatal_err.clone();
                        let last_prog_w = last_progress_at.clone();
                        let time_stretch = params.time_stretch;

                        worker_tasks.spawn(async move {
                            let mut cur_worker = initial_worker;
                            loop {
                                if fatal_w.lock().await.is_some() {
                                    break;
                                }
                                if !jid_w.is_empty() && st_w.queue.is_cancelled(&jid_w).await {
                                    let mut guard = fatal_w.lock().await;
                                    if guard.is_none() {
                                        *guard = Some("SRT dubbing cancelled".to_string());
                                    }
                                    break;
                                }
                                let idx = next_w.fetch_add(1, Ordering::Relaxed);
                                if idx >= total {
                                    break;
                                }
                                let cue = &cues_w[idx];
                                let target = &targets_w[idx];
                                let slot_dur = (cue.end_sec - cue.start_sec).max(0.0);
                                let cue_wav = out_dir_w.join(format!(".dub_cue_{work_id_w}_{idx}.wav"));
                                let mut local_temps = vec![cue_wav.clone()];

                                if !is_speakable_cue(&cue.text, target) {
                                    let _ = write_silence_wav(&cue_wav, slot_dur.max(0.05), 24_000);
                                    skipped_w.fetch_add(1, Ordering::Relaxed);
                                    results_w.lock().await[idx] = Some(CueResultSlot {
                                        cue: TimestampedCue {
                                            index: cue.index,
                                            start_sec: cue.start_sec,
                                            end_sec: cue.end_sec,
                                            wav_path: cue_wav,
                                            tempo: 1.0,
                                        },
                                        stretch_task: None,
                                        temp_paths: local_temps,
                                    });
                                    let done_n = done_w.fetch_add(1, Ordering::Relaxed) + 1;
                                    report_progress_throttled(
                                        st_w.clone(),
                                        jid_w.clone(),
                                        done_n,
                                        total,
                                        last_prog_w.clone(),
                                    )
                                    .await;
                                    continue;
                                }

                                let mut synth_out = synthesize_prepared_to_wav(
                                    target,
                                    &cur_worker,
                                    &cue.text,
                                    cue.speed,
                                    None,
                                    &cue_wav,
                                    &out_dir_w,
                                    None,
                                )
                                .await;

                                if synth_out.is_err() {
                                    // Retry once, respawning/reacquiring if worker died.
                                    if !cur_worker.is_alive().await {
                                        if is_primary {
                                            if let Ok(re_w) = acquire_driver_worker(
                                                &st_w,
                                                &target.model,
                                                &target.driver,
                                                "tts",
                                            )
                                            .await
                                            {
                                                cur_worker = re_w;
                                            }
                                        } else if let Ok(re_w) = spawn_ephemeral_tts_worker(
                                            &st_w,
                                            &target.model,
                                            &target.driver,
                                            intra_threads_respawn,
                                        )
                                        .await
                                        {
                                            cur_worker.terminate().await;
                                            cur_worker = re_w;
                                        }
                                    }
                                    synth_out = synthesize_prepared_to_wav(
                                        target,
                                        &cur_worker,
                                        &cue.text,
                                        cue.speed,
                                        None,
                                        &cue_wav,
                                        &out_dir_w,
                                        None,
                                    )
                                    .await;
                                }

                                let actual_dur = match synth_out {
                                    Ok((_, dur)) => {
                                        any_ok_w.store(true, Ordering::Relaxed);
                                        dur
                                    }
                                    Err(err) => {
                                        let err_msg = err.to_string();
                                        if !any_ok_w.load(Ordering::Relaxed) {
                                            let fails = consec_fail_w.fetch_add(1, Ordering::Relaxed) + 1;
                                            if fails >= MAX_CONSECUTIVE_INITIAL_FAILURES {
                                                let mut guard = fatal_w.lock().await;
                                                if guard.is_none() {
                                                    *guard = Some(format!(
                                                        "Aborting SRT dubbing after {fails} consecutive initial failures: {err_msg}"
                                                    ));
                                                }
                                                break;
                                            }
                                        }
                                        let _ = write_silence_wav(&cue_wav, slot_dur.max(0.05), 24_000);
                                        failed_w.lock().await.push(json!({
                                            "index": cue.index,
                                            "error": err_msg,
                                        }));
                                        slot_dur.max(0.05)
                                    }
                                };

                                // Pipeline FFmpeg time-stretch concurrently only when speedup is actually needed.
                                let needs_stretch = time_stretch
                                    && slot_dur > 0.05
                                    && actual_dur > slot_dur + 0.02
                                    && (actual_dur / slot_dur).clamp(1.0, max_speedup) > 1.02;
                                let stretch_task = if needs_stretch {
                                    let stretched = out_dir_w.join(format!(".dub_stretch_{work_id_w}_{idx}.wav"));
                                    local_temps.push(stretched.clone());
                                    let src = cue_wav.clone();
                                    let dst = stretched.clone();
                                    let sem = sem_w.clone();
                                    Some(tokio::spawn(async move {
                                        let _permit = sem.acquire_owned().await.map_err(|e| e.to_string())?;
                                        let (_, tempo) =
                                            time_stretch_wav(&src, &dst, slot_dur, max_speedup)
                                                .await
                                                .map_err(|e| e.to_string())?;
                                        Ok((dst, tempo))
                                    }))
                                } else {
                                    None
                                };

                                results_w.lock().await[idx] = Some(CueResultSlot {
                                    cue: TimestampedCue {
                                        index: cue.index,
                                        start_sec: cue.start_sec,
                                        end_sec: cue.end_sec,
                                        wav_path: cue_wav,
                                        tempo: 1.0,
                                    },
                                    stretch_task,
                                    temp_paths: local_temps,
                                });

                                let done_n = done_w.fetch_add(1, Ordering::Relaxed) + 1;
                                report_progress_throttled(
                                    st_w.clone(),
                                    jid_w.clone(),
                                    done_n,
                                    total,
                                    last_prog_w.clone(),
                                )
                                .await;
                            }
                            if !is_primary {
                                cur_worker.terminate().await;
                            }
                        });
                    }

                    while worker_tasks.join_next().await.is_some() {}
                    if let Some(err_msg) = fatal_err.lock().await.take() {
                        return Err(err_msg);
                    }
                } else {
                    // Heterogeneous models or auto-anchor mode: single sequential worker using pre-resolved targets.
                    for (idx, cue) in cues.iter().enumerate() {
                        if !job_id.is_empty() && st_job.queue.is_cancelled(&job_id).await {
                            return Err("SRT dubbing cancelled".to_string());
                        }
                        let target = &cue_targets[idx];
                        let slot_dur = (cue.end_sec - cue.start_sec).max(0.0);
                        let cue_wav = outputs_dir.join(format!(".dub_cue_{work_id}_{idx}.wav"));
                        let mut local_temps = vec![cue_wav.clone()];

                        if !is_speakable_cue(&cue.text, target) {
                            let _ = write_silence_wav(&cue_wav, slot_dur.max(0.05), 24_000);
                            skipped_count.fetch_add(1, Ordering::Relaxed);
                            results.lock().await[idx] = Some(CueResultSlot {
                                cue: TimestampedCue {
                                    index: cue.index,
                                    start_sec: cue.start_sec,
                                    end_sec: cue.end_sec,
                                    wav_path: cue_wav,
                                    tempo: 1.0,
                                },
                                stretch_task: None,
                                temp_paths: local_temps,
                            });
                            let done_n = completed.fetch_add(1, Ordering::Relaxed) + 1;
                            report_progress_throttled(
                                st_job.clone(),
                                job_id.clone(),
                                done_n,
                                total,
                                last_progress_at.clone(),
                            )
                            .await;
                            continue;
                        }

                        let anchor = if target.can_auto_anchor && !target.has_explicit_voice {
                            Some(get_or_create_anchor(
                                &mut anchors,
                                target.model.id.clone(),
                                &outputs_dir,
                                &work_id,
                            ))
                        } else {
                            None
                        };

                        let mut synth_out = {
                            let worker = acquire_driver_worker(
                                &st_job,
                                &target.model,
                                &target.driver,
                                "tts",
                            )
                            .await
                            .map_err(|e| e.to_string())?;
                            synthesize_prepared_to_wav(
                                target,
                                &worker,
                                &cue.text,
                                cue.speed,
                                None,
                                &cue_wav,
                                &outputs_dir,
                                anchor.as_deref(),
                            )
                            .await
                        };
                        if synth_out.is_err()
                            && let Ok(worker) = acquire_driver_worker(
                                &st_job,
                                &target.model,
                                &target.driver,
                                "tts",
                            )
                            .await
                        {
                            synth_out = synthesize_prepared_to_wav(
                                target,
                                &worker,
                                &cue.text,
                                cue.speed,
                                None,
                                &cue_wav,
                                &outputs_dir,
                                anchor.as_deref(),
                            )
                            .await;
                        }

                        let actual_dur = match synth_out {
                            Ok((_, dur)) => {
                                any_succeeded.store(true, Ordering::Relaxed);
                                dur
                            }
                            Err(err) => {
                                let err_msg = err.to_string();
                                if !any_succeeded.load(Ordering::Relaxed) {
                                    let fails = consecutive_initial_failures.fetch_add(1, Ordering::Relaxed) + 1;
                                    if fails >= MAX_CONSECUTIVE_INITIAL_FAILURES {
                                        return Err(format!(
                                            "Aborting SRT dubbing after {fails} consecutive initial failures: {err_msg}"
                                        ));
                                    }
                                }
                                let _ = write_silence_wav(&cue_wav, slot_dur.max(0.05), 24_000);
                                failed_cues.lock().await.push(json!({
                                    "index": cue.index,
                                    "error": err_msg,
                                }));
                                slot_dur.max(0.05)
                            }
                        };

                        let needs_stretch = params.time_stretch
                            && slot_dur > 0.05
                            && actual_dur > slot_dur + 0.02
                            && (actual_dur / slot_dur).clamp(1.0, max_speedup) > 1.02;
                        let stretch_task = if needs_stretch {
                            let stretched = outputs_dir.join(format!(".dub_stretch_{work_id}_{idx}.wav"));
                            local_temps.push(stretched.clone());
                            let src = cue_wav.clone();
                            let dst = stretched.clone();
                            let sem = stretch_sem.clone();
                            Some(tokio::spawn(async move {
                                let _permit = sem.acquire_owned().await.map_err(|e| e.to_string())?;
                                let (_, tempo) =
                                    time_stretch_wav(&src, &dst, slot_dur, max_speedup)
                                        .await
                                        .map_err(|e| e.to_string())?;
                                Ok((dst, tempo))
                            }))
                        } else {
                            None
                        };

                        results.lock().await[idx] = Some(CueResultSlot {
                            cue: TimestampedCue {
                                index: cue.index,
                                start_sec: cue.start_sec,
                                end_sec: cue.end_sec,
                                wav_path: cue_wav,
                                tempo: 1.0,
                            },
                            stretch_task,
                            temp_paths: local_temps,
                        });

                        let done_n = completed.fetch_add(1, Ordering::Relaxed) + 1;
                        report_progress_throttled(
                            st_job.clone(),
                            job_id.clone(),
                            done_n,
                            total,
                            last_progress_at.clone(),
                        )
                        .await;
                    }
                }

                // 3. Await any remaining pipelined time-stretch tasks and gather temp paths.
                let slots = {
                    let mut guard = results.lock().await;
                    std::mem::take(&mut *guard)
                };
                let mut assembled: Vec<TimestampedCue> = Vec::with_capacity(total);
                let mut all_temps = temp_paths.lock().await;
                for slot_opt in slots {
                    let Some(mut slot) = slot_opt else {
                        continue;
                    };
                    all_temps.extend(slot.temp_paths);
                    if let Some(handle) = slot.stretch_task {
                        match handle.await {
                            Ok(Ok((dst, tempo))) => {
                                slot.cue.wav_path = dst;
                                slot.cue.tempo = tempo;
                            }
                            Ok(Err(err)) => return Err(err),
                            Err(err) => return Err(format!("Time-stretch task failed: {err}")),
                        }
                    }
                    assembled.push(slot.cue);
                }
                drop(all_temps);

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
                                "workers_used": 1,
                            })),
                        )
                        .await;
                }

                // 4. Stream-assemble merged track in pure Rust (zero per-cue FFmpeg spawns).
                let (duration_sec, timing_report) =
                    assemble_timestamped_track(&assembled, &raw_wav, 24_000)
                        .await
                        .map_err(|e| e.to_string())?;

                finalize_dubbed_output(
                    &raw_wav,
                    &mastered_wav,
                    &final_path,
                    &fmt,
                    lufs,
                    params.video_path.as_deref(),
                    &params.original_audio_mode,
                    params.original_volume,
                )
                .await?;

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

                let mut failed_list = failed_cues.lock().await;
                failed_list.sort_by_key(|v| v.get("index").and_then(Value::as_u64).unwrap_or(0));
                let skipped_n = skipped_count.load(Ordering::Relaxed);

                // Persist lightweight session (raw.wav + manifest.json) for instant single-cue patching.
                let cue_by_index: HashMap<u32, &SrtEntry> =
                    cues.iter().map(|c| (c.index, c)).collect();
                let session_cues: Vec<DubSessionCueMeta> = timing_report
                    .iter()
                    .filter_map(|rep| {
                        let idx = rep.get("index").and_then(Value::as_u64)? as u32;
                        let orig = cue_by_index.get(&idx)?;
                        Some(DubSessionCueMeta {
                            index: idx,
                            start_sec: orig.start_sec,
                            end_sec: orig.end_sec,
                            actual_start: rep
                                .get("actual_start")
                                .and_then(Value::as_f64)
                                .unwrap_or(orig.start_sec),
                            actual_duration: rep
                                .get("actual_duration")
                                .and_then(Value::as_f64)
                                .unwrap_or(0.0),
                            tempo: rep.get("tempo").and_then(Value::as_f64).unwrap_or(1.0),
                            model_id: orig.model_id.clone(),
                            voice_id: orig.voice_id.clone(),
                            speed: orig.speed,
                        })
                    })
                    .collect();
                let session_failed: Vec<DubSessionFailedCue> = failed_list
                    .iter()
                    .filter_map(|v| {
                        Some(DubSessionFailedCue {
                            index: v.get("index").and_then(Value::as_u64)? as u32,
                            error: v.get("error").and_then(Value::as_str)?.to_string(),
                        })
                    })
                    .collect();

                let session_dir = dub_sessions_root(&outputs_dir).join(&work_id);
                let session_raw = session_dir.join("raw.wav");
                let mut session_saved = false;
                if fs::create_dir_all(&session_dir).is_ok()
                    && (fs::rename(&raw_wav, &session_raw).is_ok()
                        || fs::copy(&raw_wav, &session_raw).is_ok())
                {
                    let manifest = DubSessionManifest {
                        session_id: work_id.clone(),
                        created_at_epoch_ms: now_epoch_ms(),
                        sample_rate: 24_000,
                        output_filename: filename_job.clone(),
                        download_filename: download_filename.clone(),
                        folder_name: folder_name.clone(),
                        output_format: fmt.clone(),
                        normalize_lufs: lufs,
                        time_stretch: params.time_stretch,
                        max_speedup,
                        video_path: params
                            .video_path
                            .as_ref()
                            .map(|p| p.to_string_lossy().into_owned()),
                        original_audio_mode: params.original_audio_mode.clone(),
                        original_volume: params.original_volume,
                        default_model_id: params.default_model_id.clone(),
                        default_voice_id: params.default_voice_id.clone(),
                        revision: 1,
                        skipped_cues_count: skipped_n,
                        cues: session_cues,
                        failed_cues: session_failed,
                    };
                    if let Ok(manifest_json) = serde_json::to_string(&manifest)
                        && fs::write(session_dir.join("manifest.json"), manifest_json).is_ok()
                    {
                        session_saved = true;
                        prune_dub_sessions(&outputs_dir, MAX_DUB_SESSIONS);
                    } else {
                        let _ = fs::remove_dir_all(&session_dir);
                    }
                }

                let output_url = format!("/api/v1/outputs/{filename_job}");
                let video_url = (fmt == "mp4").then(|| output_url.clone());
                Ok(json!({
                    "session_id": session_saved.then(|| work_id.clone()),
                    "revision": 1,
                    "filename": filename_job,
                    "download_filename": download_filename,
                    "folder_name": folder_name,
                    "audio_path": final_path.to_string_lossy(),
                    "audio_url": output_url,
                    "is_video": fmt == "mp4",
                    "video_url": video_url,
                    "duration_sec": duration_sec,
                    "cues_count": total,
                    "format": fmt,
                    "timing_report": timing_report,
                    "workers_used": workers_used,
                    "skipped_cues_count": skipped_n,
                    "failed_cues": *failed_list,
                }))
            }
            .await;

            // Always clean up ephemeral helper workers & temp files on every exit path.
            for helper in ephemeral_workers {
                helper.terminate().await;
            }
            let _ = fs::remove_file(&raw_wav);
            let _ = fs::remove_file(&mastered_wav);
            let gathered_temps = {
                let mut guard = temp_paths.lock().await;
                std::mem::take(&mut *guard)
            };
            cleanup_paths(&gathered_temps);
            // Also sweep any leftover temp files from early-exit slots.
            let leftover_slots = {
                let mut guard = results.lock().await;
                std::mem::take(&mut *guard)
            };
            for slot in leftover_slots.into_iter().flatten() {
                if let Some(handle) = slot.stretch_task {
                    handle.abort();
                }
                cleanup_paths(&slot.temp_paths);
            }
            let anchor_paths: Vec<PathBuf> = anchors.into_values().collect();
            cleanup_paths(&anchor_paths);

            if exec.is_err() {
                let _ = fs::remove_file(&final_path);
            }
            exec
        })
        .await;

    let mut result = rx
        .await
        .map_err(|_| AppError::Internal("SRT dubbing channel dropped".into()))?
        .map_err(AppError::Internal)?;
    if let Some(obj) = result.as_object_mut() {
        obj.insert("job_id".to_string(), json!(job_state.id));
    }
    Ok(result)
}

/// Restart the expiry clock of a session's uploaded source video, or fail before any cue is
/// replaced when that upload is already gone. Local videos picked on this machine are left alone.
fn refresh_session_upload(video_path: Option<&str>, uploads_dir: &Path) -> Result<(), AppError> {
    let Some(path) = video_path.map(Path::new) else {
        return Ok(());
    };
    let root = uploads_dir
        .canonicalize()
        .unwrap_or_else(|_| uploads_dir.to_path_buf());
    if path.parent() == Some(root.as_path())
        && let Some(upload_id) = path.file_name().and_then(|n| n.to_str())
    {
        resolve_video_upload(&root, upload_id)?;
    }
    Ok(())
}

async fn patch_dub_srt(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<SrtDubPatchRequest>,
) -> Result<Json<Value>, AppError> {
    if !is_valid_session_id(&payload.session_id) {
        return Err(AppError::BadRequest("Invalid dubbing session_id".into()));
    }
    if payload.cues.is_empty() {
        return Err(AppError::BadRequest(
            "Patch requires at least one cue".into(),
        ));
    }
    let (outputs_dir, uploads_dir) = {
        let cfg = state.settings.read().await;
        (cfg.outputs_dir(), cfg.uploads_dir())
    };
    let session_dir = dub_sessions_root(&outputs_dir).join(&payload.session_id);
    let manifest_path = session_dir.join("manifest.json");
    let raw_wav = session_dir.join("raw.wav");
    if !manifest_path.is_file() || !raw_wav.is_file() {
        return Err(AppError::NotFound(
            "Dubbing session not found or expired; please re-run full dubbing once.".into(),
        ));
    }
    let manifest: DubSessionManifest = fs::read_to_string(&manifest_path)
        .map_err(AppError::from)
        .and_then(|s| {
            serde_json::from_str(&s)
                .map_err(|e| AppError::Internal(format!("Corrupt dub session manifest: {e}")))
        })?;
    refresh_session_upload(manifest.video_path.as_deref(), &uploads_dir)?;

    let st_job = state.clone();
    let total_patch = payload.cues.len();
    let session_id = payload.session_id.clone();
    let patch_cues = payload.cues;
    let folder_stem = manifest.folder_name.clone();
    let out_fmt = manifest.output_format.clone();

    let (job_state, rx) = state
        .queue
        .submit_with_id(
            "srt_dubbing",
            2,
            json!({
                "total_chunks": total_patch,
                "stage": "synthesizing",
                "session_id": session_id,
                "output_stem": folder_stem,
                "format": out_fmt,
            }),
            move |job_id| async move {
                let cfg_snapshot = st_job.settings.read().await.clone();
                let outputs_dir = cfg_snapshot.outputs_dir();
                let session_dir = dub_sessions_root(&outputs_dir).join(&session_id);
                let manifest_path = session_dir.join("manifest.json");
                let raw_wav = session_dir.join("raw.wav");
                let final_path = outputs_dir.join(&manifest.output_filename);
                let mastered_wav = outputs_dir.join(format!(".dub_patch_master_{session_id}.wav"));

                let mut manifest = manifest;
                let mut temp_files: Vec<PathBuf> = vec![mastered_wav.clone()];
                let mut patched_indices: Vec<u32> = Vec::new();
                let mut still_failed: Vec<DubSessionFailedCue> = Vec::new();

                let exec: Result<Value, String> = async {
                    let registry = load_driver_registry(&cfg_snapshot);

                    for (step_i, patch_cue) in patch_cues.iter().enumerate() {
                        if !job_id.is_empty() && st_job.queue.is_cancelled(&job_id).await {
                            return Err("SRT cue patch cancelled".to_string());
                        }
                        let Some(pos) = manifest.cues.iter().position(|c| c.index == patch_cue.index)
                        else {
                            still_failed.push(DubSessionFailedCue {
                                index: patch_cue.index,
                                error: format!("Cue #{} not found in dubbing session", patch_cue.index),
                            });
                            continue;
                        };

                        let cue_meta = manifest.cues[pos].clone();
                        let next_actual_start = manifest.cues.get(pos + 1).map(|c| c.actual_start);
                        let slot_dur = (cue_meta.end_sec - cue_meta.start_sec).max(0.05);
                        let available_slot = next_actual_start
                            .map(|ns| (ns - cue_meta.actual_start).max(0.05))
                            .unwrap_or(slot_dur);
                        let target_dur = if next_actual_start.is_some() {
                            slot_dur.min(available_slot)
                        } else {
                            slot_dur
                        };

                        let eff_model = patch_cue
                            .model_id
                            .clone()
                            .or_else(|| cue_meta.model_id.clone())
                            .or_else(|| manifest.default_model_id.clone());
                        let eff_voice = patch_cue
                            .voice_id
                            .clone()
                            .or_else(|| cue_meta.voice_id.clone())
                            .or_else(|| manifest.default_voice_id.clone());
                        let eff_speed = patch_cue.speed.unwrap_or(cue_meta.speed).clamp(0.5, 2.0);

                        let target = match prepare_tts_target(
                            &st_job,
                            &registry,
                            eff_model.as_deref(),
                            eff_voice.as_deref(),
                        )
                        .await
                        {
                            Ok(t) => t,
                            Err(err) => {
                                let msg = err.to_string();
                                manifest.failed_cues.retain(|f| f.index != patch_cue.index);
                                manifest.failed_cues.push(DubSessionFailedCue {
                                    index: patch_cue.index,
                                    error: msg.clone(),
                                });
                                still_failed.push(DubSessionFailedCue {
                                    index: patch_cue.index,
                                    error: msg,
                                });
                                continue;
                            }
                        };

                        let patch_id = Uuid::new_v4().simple().to_string()[..8].to_string();
                        let cue_wav = outputs_dir
                            .join(format!(".dub_patch_{session_id}_{}_{patch_id}.wav", patch_cue.index));
                        temp_files.push(cue_wav.clone());

                        let (actual_dur, mut final_cue_wav, mut tempo) =
                            if !is_speakable_cue(&patch_cue.text, &target) {
                                let dur = write_silence_wav(
                                    &cue_wav,
                                    slot_dur.max(0.05),
                                    manifest.sample_rate,
                                )
                                .map_err(|e| e.to_string())?;
                                (dur, cue_wav.clone(), 1.0)
                            } else {
                                let worker = acquire_driver_worker(
                                    &st_job,
                                    &target.model,
                                    &target.driver,
                                    "tts",
                                )
                                .await;
                                let mut synth_res = match worker {
                                    Ok(w) => {
                                        synthesize_prepared_to_wav(
                                            &target,
                                            &w,
                                            &patch_cue.text,
                                            eff_speed,
                                            None,
                                            &cue_wav,
                                            &outputs_dir,
                                            None,
                                        )
                                        .await
                                    }
                                    Err(err) => Err(err),
                                };
                                if synth_res.is_err()
                                    && let Ok(retry_w) = acquire_driver_worker(
                                        &st_job,
                                        &target.model,
                                        &target.driver,
                                        "tts",
                                    )
                                    .await
                                {
                                    synth_res = synthesize_prepared_to_wav(
                                        &target,
                                        &retry_w,
                                        &patch_cue.text,
                                        eff_speed,
                                        None,
                                        &cue_wav,
                                        &outputs_dir,
                                        None,
                                    )
                                    .await;
                                }
                                match synth_res {
                                    Ok((_, dur)) => (dur, cue_wav.clone(), 1.0),
                                    Err(err) => {
                                        let msg = err.to_string();
                                        manifest.failed_cues.retain(|f| f.index != patch_cue.index);
                                        manifest.failed_cues.push(DubSessionFailedCue {
                                            index: patch_cue.index,
                                            error: msg.clone(),
                                        });
                                        still_failed.push(DubSessionFailedCue {
                                            index: patch_cue.index,
                                            error: msg,
                                        });
                                        if !job_id.is_empty() {
                                            st_job
                                                .queue
                                                .update_progress(
                                                    &job_id,
                                                    (step_i + 1) as f64 / (total_patch + 1) as f64,
                                                    Some(json!({
                                                        "chunk": step_i + 1,
                                                        "total_chunks": total_patch,
                                                        "stage": "synthesizing",
                                                    })),
                                                )
                                                .await;
                                        }
                                        continue;
                                    }
                                }
                            };

                        let would_overflow_next =
                            next_actual_start.is_some() && actual_dur > available_slot + 0.02;
                        if (manifest.time_stretch && actual_dur > target_dur + 0.02)
                            || would_overflow_next
                        {
                            let stretch_target = if manifest.time_stretch {
                                target_dur
                            } else {
                                available_slot
                            };
                            let stretch_max = if would_overflow_next {
                                manifest.max_speedup.max(2.0)
                            } else {
                                manifest.max_speedup
                            };
                            let stretched_wav = outputs_dir.join(format!(
                                ".dub_patch_stretch_{session_id}_{}_{patch_id}.wav",
                                patch_cue.index
                            ));
                            temp_files.push(stretched_wav.clone());
                            if let Ok((_, used_tempo)) =
                                time_stretch_wav(&final_cue_wav, &stretched_wav, stretch_target, stretch_max)
                                    .await
                            {
                                final_cue_wav = stretched_wav;
                                tempo = used_tempo;
                            }
                        }

                        let sr = manifest.sample_rate;
                        let samples = match read_wav_as_pcm16_mono(&final_cue_wav, sr) {
                            Ok(s) => s,
                            Err(_) => {
                                let norm_wav = outputs_dir.join(format!(
                                    ".dub_patch_norm_{session_id}_{}_{patch_id}.wav",
                                    patch_cue.index
                                ));
                                temp_files.push(norm_wav.clone());
                                normalize_to_24k_mono_wav(&final_cue_wav, &norm_wav)
                                    .await
                                    .map_err(|e| e.to_string())?;
                                read_wav_as_pcm16_mono(&norm_wav, sr).map_err(|e| e.to_string())?
                            }
                        };

                        let raw_clone = raw_wav.clone();
                        let actual_start = cue_meta.actual_start;
                        let old_dur = cue_meta.actual_duration;
                        let (_, written_dur) = tokio::task::spawn_blocking(move || {
                            patch_wav_region(&raw_clone, sr, actual_start, old_dur, next_actual_start, &samples)
                        })
                        .await
                        .map_err(|e| format!("WAV patch task panicked: {e}"))?
                        .map_err(|e| e.to_string())?;

                        manifest.cues[pos].actual_duration = written_dur;
                        manifest.cues[pos].tempo = tempo;
                        manifest.cues[pos].model_id = patch_cue.model_id.clone().or(cue_meta.model_id);
                        manifest.cues[pos].voice_id = patch_cue.voice_id.clone().or(cue_meta.voice_id);
                        manifest.cues[pos].speed = eff_speed;
                        manifest.failed_cues.retain(|f| f.index != patch_cue.index);
                        patched_indices.push(patch_cue.index);

                        if !job_id.is_empty() {
                            st_job
                                .queue
                                .update_progress(
                                    &job_id,
                                    (step_i + 1) as f64 / (total_patch + 1) as f64,
                                    Some(json!({
                                        "chunk": step_i + 1,
                                        "total_chunks": total_patch,
                                        "stage": "synthesizing",
                                    })),
                                )
                                .await;
                        }
                    }

                    if !patched_indices.is_empty() {
                        if !job_id.is_empty() {
                            st_job
                                .queue
                                .update_progress(
                                    &job_id,
                                    total_patch as f64 / (total_patch + 1) as f64,
                                    Some(json!({
                                        "chunk": total_patch,
                                        "total_chunks": total_patch,
                                        "stage": "finalizing",
                                    })),
                                )
                                .await;
                        }
                        manifest.revision = manifest.revision.saturating_add(1);
                        manifest.failed_cues.sort_by_key(|f| f.index);
                        finalize_dubbed_output(
                            &raw_wav,
                            &mastered_wav,
                            &final_path,
                            &manifest.output_format,
                            manifest.normalize_lufs,
                            manifest.video_path.as_deref().map(Path::new),
                            &manifest.original_audio_mode,
                            manifest.original_volume,
                        )
                        .await?;
                        let updated_json =
                            serde_json::to_string(&manifest).map_err(|e| e.to_string())?;
                        fs::write(&manifest_path, updated_json).map_err(|e| e.to_string())?;
                    }

                    let duration_sec = wav_meta(&raw_wav).map(|(_, d)| d).unwrap_or(0.0);
                    let rev = manifest.revision;
                    let output_url = format!("/api/v1/outputs/{}?v={rev}", manifest.output_filename);
                    let is_video = manifest.output_format == "mp4";
                    let video_url = is_video.then(|| output_url.clone());

                    Ok(json!({
                        "session_id": manifest.session_id,
                        "revision": rev,
                        "filename": manifest.output_filename,
                        "download_filename": manifest.download_filename,
                        "folder_name": manifest.folder_name,
                        "audio_path": final_path.to_string_lossy(),
                        "audio_url": output_url,
                        "is_video": is_video,
                        "video_url": video_url,
                        "duration_sec": (duration_sec * 1000.0).round() / 1000.0,
                        "cues_count": manifest.cues.len(),
                        "format": manifest.output_format,
                        "timing_report": build_timing_report_from_session(&manifest.cues),
                        "skipped_cues_count": manifest.skipped_cues_count,
                        "failed_cues": manifest.failed_cues,
                        "patched_indices": patched_indices,
                        "still_failed_cues": still_failed,
                    }))
                }
                .await;

                cleanup_paths(&temp_files);
                exec
            },
        )
        .await;

    let mut result = rx
        .await
        .map_err(|_| AppError::Internal("SRT cue patch channel dropped".into()))?
        .map_err(AppError::Internal)?;
    if let Some(obj) = result.as_object_mut() {
        obj.insert("job_id".to_string(), json!(job_state.id));
    }
    Ok(Json(result))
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
                                "workers_used": 1,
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

#[cfg(test)]
mod tests {
    use super::{GIB, MIB, PerformanceMode, compute_dub_worker_count, refresh_session_upload};

    #[test]
    fn cue_patch_needs_its_uploaded_video_but_not_a_local_one() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let upload = root.join("abc.mp4");
        std::fs::write(&upload, b"video").unwrap();

        assert!(refresh_session_upload(None, &root).is_ok());
        assert!(refresh_session_upload(Some("/elsewhere/gone.mp4"), &root).is_ok());
        assert!(refresh_session_upload(upload.to_str(), &root).is_ok());
        std::fs::remove_file(&upload).unwrap();
        assert!(refresh_session_upload(upload.to_str(), &root).is_err());
    }

    #[test]
    fn compute_dub_worker_count_scales_safely_across_tiers() {
        // Eco mode always runs a single worker.
        assert_eq!(
            compute_dub_worker_count(6000, "native", "vieneu-tts", "cpu", 350 * MIB, 32 * GIB, None, 16, false, PerformanceMode::Eco),
            1
        );

        // Short job or auto-anchor mode stays single-worker in Balanced.
        assert_eq!(
            compute_dub_worker_count(5, "native", "kokoro", "cpu", 200 * MIB, 16 * GIB, None, 8, false, PerformanceMode::Balanced),
            1
        );
        assert_eq!(
            compute_dub_worker_count(100, "native", "kokoro", "cpu", 200 * MIB, 16 * GIB, None, 8, true, PerformanceMode::Balanced),
            1
        );

        // Balanced: Native 8-core / 16 GiB avail -> 4 workers; 4-core -> 2 workers.
        assert_eq!(
            compute_dub_worker_count(6000, "native", "vieneu-tts", "cpu", 350 * MIB, 16 * GIB, None, 8, false, PerformanceMode::Balanced),
            4
        );
        assert_eq!(
            compute_dub_worker_count(6000, "native", "kokoro", "cpu", 300 * MIB, 16 * GIB, None, 4, false, PerformanceMode::Balanced),
            2
        );

        // Balanced: Tight RAM caps native workers cleanly.
        assert_eq!(
            compute_dub_worker_count(6000, "native", "vieneu-tts", "cpu", 500 * MIB, 3 * GIB, None, 12, false, PerformanceMode::Balanced),
            1
        );

        // Balanced: Lightweight Python CPU/MLX driver capped at 3.
        assert_eq!(
            compute_dub_worker_count(6000, "python", "kokoro", "cpu", 350 * MIB, 16 * GIB, None, 12, false, PerformanceMode::Balanced),
            3
        );
        assert_eq!(
            compute_dub_worker_count(6000, "python", "pocket-tts", "mlx", 350 * MIB, 16 * GIB, None, 12, false, PerformanceMode::Balanced),
            3
        );

        // Balanced: CUDA 8 GiB VRAM stays 1, 24 GiB VRAM + small model allows 2.
        assert_eq!(
            compute_dub_worker_count(6000, "python", "f5-tts", "cuda", 1500 * MIB, 16 * GIB, Some(8 * GIB), 12, false, PerformanceMode::Balanced),
            1
        );
        assert_eq!(
            compute_dub_worker_count(6000, "python", "f5-tts", "cuda", 1500 * MIB, 16 * GIB, Some(24 * GIB), 12, false, PerformanceMode::Balanced),
            2
        );

        // Max: allows >= 4 cues, scales Native 8-core up to 8, respects tight RAM.
        assert_eq!(
            compute_dub_worker_count(4, "native", "vieneu-tts", "cpu", 350 * MIB, 16 * GIB, None, 8, false, PerformanceMode::Max),
            8
        );
        assert_eq!(
            compute_dub_worker_count(6000, "native", "vieneu-tts", "cpu", 500 * MIB, 2 * GIB, None, 12, false, PerformanceMode::Max),
            1
        );

        // Max: lightweight Python MLX/CPU scales up to 6.
        assert_eq!(
            compute_dub_worker_count(6000, "python", "pocket-tts", "mlx", 350 * MIB, 16 * GIB, None, 12, false, PerformanceMode::Max),
            6
        );

        // Max: CUDA 12 GiB -> 2 workers, 24 GiB -> 4 workers (bounded by RAM).
        assert_eq!(
            compute_dub_worker_count(6000, "python", "f5-tts", "cuda", 1500 * MIB, 16 * GIB, Some(12 * GIB), 12, false, PerformanceMode::Max),
            2
        );
        assert_eq!(
            compute_dub_worker_count(6000, "python", "f5-tts", "cuda", 1500 * MIB, 16 * GIB, Some(24 * GIB), 12, false, PerformanceMode::Max),
            4
        );
    }
}
