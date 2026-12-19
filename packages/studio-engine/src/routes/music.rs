//! Music Studio REST routes: Create, Cover, Repaint, Stems, Singing Voice Swap & Library.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::extract::{Multipart, Path as AxumPath, State};
use axum::http::{StatusCode, header};
use axum::response::Response;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use uuid::Uuid;

use crate::db::{ModelRow, MusicTrackRow, NewMusicTrack};
use crate::error::AppError;
use crate::hardware::HardwareProfile;
use crate::hf::catalog::resolve_feature_readiness;
use crate::inference::{acquire_driver_worker_opts, resolve_driver, resolve_voice_reference};
use crate::media::wav_meta;
use crate::media_production::{
    ensure_stereo_44k_wav, export_music_audio, mix_vocal_and_instrumental, pack_stems_zip,
};
use crate::state::AppState;
use crate::workers::{DriverSpec, load_driver_registry};

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

/// Register `/api/v1/music/*` routes.
pub fn router() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/v1/music/tracks", get(list_music_tracks))
        .route(
            "/api/v1/music/tracks/{track_id}",
            get(get_music_track).delete(delete_music_track),
        )
        .route(
            "/api/v1/music/tracks/{track_id}/stems/{stem_name}",
            get(serve_music_stem),
        )
        .route(
            "/api/v1/music/tracks/{track_id}/export",
            post(export_track),
        )
        .route(
            "/api/v1/music/tracks/{track_id}/stems-zip",
            post(bundle_stems_zip),
        )
        .route("/api/v1/music/generate", post(generate_music))
        .route("/api/v1/music/cover", post(cover_music))
        .route("/api/v1/music/repaint", post(repaint_music))
        .route("/api/v1/music/stems", post(separate_stems))
        .route("/api/v1/music/voice-swap", post(swap_singing_voice))
}

#[derive(Debug, Deserialize)]
struct MusicGenerateRequest {
    model_id: Option<String>,
    title: Option<String>,
    #[serde(default)]
    prompt: String,
    #[serde(default)]
    lyrics: String,
    #[serde(default)]
    style_tags: String,
    #[serde(default)]
    instrumental: bool,
    language: Option<String>,
    bpm: Option<i64>,
    musical_key: Option<String>,
    duration_sec: Option<f64>,
    seed: Option<i64>,
    #[serde(default)]
    use_lm_planner: bool,
    vocal_style: Option<String>,
}

#[derive(Debug, Deserialize)]
struct MusicRepaintRequest {
    track_id: String,
    model_id: Option<String>,
    repaint_start_sec: f64,
    repaint_end_sec: f64,
    #[serde(default)]
    style_tags: String,
    #[serde(default)]
    lyrics: String,
    title: Option<String>,
    seed: Option<i64>,
}

#[derive(Debug, Deserialize)]
struct MusicExportRequest {
    #[serde(default = "default_mp3")]
    output_format: String,
}

fn default_mp3() -> String {
    "mp3".to_string()
}

fn missing_models_error(
    message: String,
    feature_id: &str,
    hw: &HardwareProfile,
    installed: &[ModelRow],
    registry: &HashMap<String, DriverSpec>,
) -> AppError {
    let readiness = resolve_feature_readiness(hw, installed, registry);
    let bundle = readiness.get(feature_id);
    let missing_reqs = bundle
        .and_then(|b| b.get("missing_requirements"))
        .cloned()
        .unwrap_or_else(|| json!([]));
    let total_missing = bundle
        .and_then(|b| b.get("total_missing_bytes"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    AppError::FailedDependency(json!({
        "code": "missing_models",
        "message": message,
        "feature_id": feature_id,
        "missing_requirements": missing_reqs,
        "total_missing_bytes": total_missing,
    }))
}

fn model_capabilities(model: &ModelRow, driver: Option<&DriverSpec>) -> HashSet<String> {
    let mut caps = HashSet::new();
    if let Ok(meta) = serde_json::from_str::<Value>(&model.metadata_json)
        && let Some(arr) = meta.get("capabilities").and_then(Value::as_array)
    {
        for item in arr {
            if let Some(s) = item.as_str() {
                caps.insert(s.to_string());
            }
        }
    }
    if let Some(drv) = driver {
        if drv.manifest.capabilities.voice_cloning {
            caps.insert("voice_cloning".to_string());
        }
        if drv.manifest.capabilities.voice_design {
            caps.insert("voice_design".to_string());
        }
        if drv.manifest.capabilities.streaming {
            caps.insert("streaming".to_string());
        }
        let manifest_path = drv.root_dir.join("manifest.yaml");
        if let Ok(raw) = fs::read_to_string(manifest_path)
            && let Ok(doc) = serde_yaml::from_str::<serde_yaml::Value>(&raw)
            && let Some(cap_map) = doc.get("capabilities").and_then(serde_yaml::Value::as_mapping)
        {
            for (k, v) in cap_map {
                if v.as_bool() == Some(true)
                    && let Some(name) = k.as_str()
                {
                    caps.insert(name.to_string());
                }
            }
        }
    }
    caps
}

async fn resolve_capable_model(
    state: &AppState,
    task_type: &str,
    model_id: Option<&str>,
    required_capabilities: &[&str],
    feature_id: &str,
) -> Result<(ModelRow, DriverSpec), AppError> {
    let cfg = state.settings.read().await.clone();
    let registry = load_driver_registry(&cfg);
    let rows = state.db.list_models().await?;

    if let Some(raw) = model_id.map(str::trim).filter(|s| !s.is_empty()) {
        let candidate = rows
            .iter()
            .find(|r| r.id == raw || r.hf_repo_id == raw)
            .cloned()
            .ok_or_else(|| AppError::NotFound(format!("Model '{raw}' not found")))?;
        if candidate.task_type != task_type {
            return Err(AppError::NotFound(format!(
                "Model '{}' has task '{}', expected '{task_type}'",
                candidate.hf_repo_id, candidate.task_type
            )));
        }
        let drv = registry.get(&candidate.driver_id);
        let caps = model_capabilities(&candidate, drv);
        let missing: Vec<&str> = required_capabilities
            .iter()
            .copied()
            .filter(|c| !caps.contains(*c))
            .collect();
        if !missing.is_empty() {
            return Err(missing_models_error(
                format!(
                    "Model '{}' lacks required capabilities: {}",
                    candidate.hf_repo_id,
                    missing.join(", ")
                ),
                feature_id,
                &state.hardware,
                &rows,
                &registry,
            ));
        }
        let resolved = resolve_driver(state, &candidate).await?;
        return Ok((candidate, resolved));
    }

    let matching: Vec<ModelRow> = rows
        .iter()
        .filter(|r| r.task_type == task_type)
        .filter(|r| {
            let caps = model_capabilities(r, registry.get(&r.driver_id));
            required_capabilities.iter().all(|c| caps.contains(*c))
        })
        .cloned()
        .collect();

    if matching.is_empty() {
        let suffix = if required_capabilities.is_empty() {
            String::new()
        } else {
            format!(" ({})", required_capabilities.join(", "))
        };
        return Err(missing_models_error(
            format!("No installed model satisfies task '{task_type}'{suffix}"),
            feature_id,
            &state.hardware,
            &rows,
            &registry,
        ));
    }

    let mut chosen = None;
    for row in &matching {
        if state.pool.get_loaded_worker(&row.id).await.is_some() {
            chosen = Some(row.clone());
            break;
        }
    }
    let selected = chosen.unwrap_or_else(|| matching[0].clone());
    let driver = resolve_driver(state, &selected).await?;
    Ok((selected, driver))
}

fn derive_track_title(title: Option<&str>, prompt: &str, style_tags: &str, mode: &str) -> String {
    if let Some(t) = title.map(str::trim).filter(|s| !s.is_empty()) {
        return t.chars().take(180).collect();
    }
    let src = if !prompt.trim().is_empty() {
        prompt.trim()
    } else {
        style_tags.trim()
    };
    if let Some(first_line) = src.lines().next().map(str::trim).filter(|s| !s.is_empty()) {
        if first_line.chars().count() > 60 {
            let prefix: String = first_line.chars().take(60).collect();
            return format!("{prefix}...");
        }
        return first_line.to_string();
    }
    format!("Music Track ({mode})")
}

fn apply_vocal_style_tags(text: &str, vocal_style: Option<&str>, instrumental: bool) -> String {
    if instrumental {
        return text.to_string();
    }
    let tag = match vocal_style.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("male") => "male lead vocal",
        Some("female") => "female lead vocal",
        Some("duet") => "male and female duet vocals",
        Some("choir") => "choir, layered group vocals",
        _ => return text.to_string(),
    };
    let trimmed = text.trim();
    if trimmed.to_ascii_lowercase().contains(tag) {
        return text.to_string();
    }
    if trimmed.is_empty() {
        tag.to_string()
    } else {
        format!("{trimmed}, {tag}")
    }
}

fn compute_max_music_duration_sec(hw: &HardwareProfile, driver_id: &str) -> i64 {
    let total_ram_gib = hw.total_ram_bytes as f64 / GIB;
    let vram_gib = hw.vram_bytes.unwrap_or(0) as f64 / GIB;
    let has_discrete_vram = vram_gib > 0.0 && !hw.os.eq_ignore_ascii_case("darwin");
    let hw_cap = if (total_ram_gib > 0.0 && total_ram_gib <= 16.5)
        || (has_discrete_vram && vram_gib <= 8.5 && total_ram_gib <= 24.5)
    {
        180
    } else if (total_ram_gib > 0.0 && total_ram_gib <= 28.0)
        || (has_discrete_vram && vram_gib <= 16.5)
    {
        240
    } else {
        360
    };
    match driver_id.trim().to_ascii_lowercase().as_str() {
        "transformers" => hw_cap.min(30),
        "heartmula" => hw_cap.min(240),
        _ => hw_cap,
    }
}

fn estimate_lyrics_duration_sec(
    lyrics: &str,
    bpm: Option<i64>,
    instrumental: bool,
    max_sec: i64,
) -> f64 {
    let floor_sec = 30.min(max_sec);
    let default_sec = floor_sec.max(60.min(max_sec)) as f64;
    if instrumental || lyrics.trim().is_empty() {
        return default_sec;
    }
    let mut tag_sec = 0.0_f64;
    let mut has_intro_or_outro = false;
    let lower = lyrics.to_lowercase();
    let mut rest = lower.as_str();
    while let Some(open) = rest.find('[') {
        let after = &rest[open + 1..];
        let Some(close) = after.find(']') else {
            break;
        };
        let tag = &after[..close];
        if ["intro", "outro", "instrumental", "solo", "interlude"]
            .iter()
            .any(|t| tag.contains(t))
        {
            tag_sec += 10.0;
            if tag.contains("intro") || tag.contains("outro") {
                has_intro_or_outro = true;
            }
        } else if ["verse", "chorus", "bridge", "pre-chorus", "hook"]
            .iter()
            .any(|t| tag.contains(t))
        {
            tag_sec += 3.0;
        }
        rest = &after[close + 1..];
    }

    let mut lyric_lines = 0_usize;
    let mut total_units = 0_usize;
    for raw_line in lyrics.lines() {
        let mut stripped = String::with_capacity(raw_line.len());
        let mut in_bracket = false;
        for ch in raw_line.chars() {
            match ch {
                '[' => in_bracket = true,
                ']' => in_bracket = false,
                _ if !in_bracket => stripped.push(ch),
                _ => {}
            }
        }
        let cleaned = stripped.trim();
        if cleaned.is_empty() {
            continue;
        }
        lyric_lines += 1;
        let cjk = cleaned
            .chars()
            .filter(|c| ('\u{4e00}'..='\u{9fff}').contains(c) || ('\u{3040}'..='\u{30ff}').contains(c))
            .count();
        let words = cleaned.split_whitespace().count();
        total_units += cjk + words;
    }
    if lyric_lines == 0 {
        return default_sec;
    }
    let eff_bpm = bpm.unwrap_or(100).clamp(50, 200) as f64;
    let wps = (1.35 * (eff_bpm / 100.0)).clamp(0.9, 2.6);
    let vocal_sec = (total_units as f64 / wps).max(lyric_lines as f64 * (4.0 * (100.0 / eff_bpm)));
    let cushion = if has_intro_or_outro { 0.0 } else { 10.0 };
    let rounded = ((tag_sec + vocal_sec + cushion) / 5.0).ceil() * 5.0;
    rounded.clamp(floor_sec as f64, max_sec as f64)
}

fn serialize_music_track(row: &MusicTrackRow) -> Value {
    let stems_raw: HashMap<String, String> =
        serde_json::from_str(&row.stems_json).unwrap_or_default();
    let mut stems_api = Map::new();
    for (name, raw_path) in stems_raw {
        let p = Path::new(&raw_path);
        let exists = p.is_file();
        let filename = p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_string();
        let audio_url = exists.then(|| format!("/api/v1/music/tracks/{}/stems/{name}", row.id));
        stems_api.insert(
            name.clone(),
            json!({
                "name": name,
                "filename": filename,
                "available": exists,
                "audio_url": audio_url,
            }),
        );
    }
    let audio_filename = Path::new(&row.audio_path)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_string();
    json!({
        "id": row.id,
        "title": row.title,
        "mode": row.mode,
        "parent_track_id": row.parent_track_id,
        "model_id": row.model_id,
        "voice_id": row.voice_id,
        "prompt": row.prompt,
        "lyrics": row.lyrics,
        "style_tags": row.style_tags,
        "instrumental": row.instrumental,
        "language": row.language,
        "bpm": row.bpm,
        "musical_key": row.musical_key,
        "duration_sec": row.duration_sec,
        "sample_rate": row.sample_rate,
        "seed": row.seed,
        "filename": audio_filename,
        "audio_url": format!("/api/v1/outputs/{audio_filename}"),
        "audio_path": row.audio_path,
        "stems": stems_api,
        "created_at": row.created_at,
    })
}

async fn read_multipart_fields(
    multipart: &mut Multipart,
    outputs_dir: &Path,
    prefix: &str,
) -> Result<(HashMap<String, String>, Option<(PathBuf, String)>), AppError> {
    let mut fields = HashMap::new();
    let mut upload = None;
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| AppError::BadRequest(format!("invalid multipart form: {e}")))?
    {
        let name = field.name().unwrap_or("").to_string();
        if name == "file" {
            let orig = field.file_name().unwrap_or("audio.wav").to_string();
            let ext = Path::new(&orig)
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| format!(".{}", e.to_ascii_lowercase()))
                .unwrap_or_else(|| ".wav".to_string());
            let label = Path::new(&orig)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("Uploaded Audio")
                .to_string();
            let bytes = field
                .bytes()
                .await
                .map_err(|e| AppError::BadRequest(format!("failed to read upload: {e}")))?;
            fs::create_dir_all(outputs_dir)?;
            let target = outputs_dir.join(format!(
                ".{prefix}_{}{ext}",
                &Uuid::new_v4().simple().to_string()[..10]
            ));
            fs::write(&target, &bytes)?;
            upload = Some((target, label));
        } else if let Ok(text) = field.text().await {
            fields.insert(name, text);
        }
    }
    Ok((fields, upload))
}

async fn list_music_tracks(State(state): State<Arc<AppState>>) -> Result<Json<Value>, AppError> {
    let rows = state.db.list_music_tracks().await?;
    let tracks: Vec<Value> = rows.iter().map(serialize_music_track).collect();
    Ok(Json(json!({ "tracks": tracks })))
}

async fn get_music_track(
    AxumPath(track_id): AxumPath<String>,
    State(state): State<Arc<AppState>>,
) -> Result<Json<Value>, AppError> {
    let row = state
        .db
        .get_music_track(&track_id)
        .await?
        .ok_or_else(|| AppError::NotFound("Music track not found".into()))?;
    Ok(Json(json!({ "track": serialize_music_track(&row) })))
}

async fn serve_music_stem(
    AxumPath((track_id, stem_name)): AxumPath<(String, String)>,
    State(state): State<Arc<AppState>>,
) -> Result<Response, AppError> {
    let row = state
        .db
        .get_music_track(&track_id)
        .await?
        .ok_or_else(|| AppError::NotFound("Music track not found".into()))?;
    let stems: HashMap<String, String> = serde_json::from_str(&row.stems_json).unwrap_or_default();
    let raw_path = stems
        .get(&stem_name)
        .ok_or_else(|| AppError::NotFound(format!("Stem '{stem_name}' not found")))?;
    let outputs_root = state
        .settings
        .read()
        .await
        .outputs_dir()
        .canonicalize()
        .map_err(|_| AppError::NotFound("Outputs directory missing".into()))?;
    let target = Path::new(raw_path)
        .canonicalize()
        .map_err(|_| AppError::NotFound("Stem file missing on disk".into()))?;
    if !target.starts_with(&outputs_root) || !target.is_file() {
        return Err(AppError::Forbidden("Invalid stem path".into()));
    }
    let bytes = fs::read(&target)?;
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "audio/wav")
        .header(
            header::CONTENT_DISPOSITION,
            format!("inline; filename=\"{stem_name}.wav\""),
        )
        .body(Body::from(bytes))
        .map_err(|e| AppError::Internal(e.to_string()))
}

async fn export_track(
    AxumPath(track_id): AxumPath<String>,
    State(state): State<Arc<AppState>>,
    Json(payload): Json<MusicExportRequest>,
) -> Result<Json<Value>, AppError> {
    let fmt = payload.output_format.to_ascii_lowercase();
    if !matches!(fmt.as_str(), "wav" | "mp3" | "flac") {
        return Err(AppError::BadRequest(
            "output_format must be wav, mp3, or flac".into(),
        ));
    }
    let row = state
        .db
        .get_music_track(&track_id)
        .await?
        .ok_or_else(|| AppError::NotFound("Music track not found".into()))?;
    let src = Path::new(&row.audio_path);
    if !src.is_file() {
        return Err(AppError::NotFound("Track audio file missing on disk".into()));
    }
    let short_id: String = row.id.chars().take(12).collect();
    let out_name = format!("export_{short_id}.{fmt}");
    let dst = state.settings.read().await.outputs_dir().join(&out_name);
    export_music_audio(src, &dst, &fmt).await?;
    Ok(Json(json!({
        "filename": out_name,
        "audio_url": format!("/api/v1/outputs/{out_name}"),
        "output_format": fmt,
    })))
}

async fn bundle_stems_zip(
    AxumPath(track_id): AxumPath<String>,
    State(state): State<Arc<AppState>>,
) -> Result<Json<Value>, AppError> {
    let row = state
        .db
        .get_music_track(&track_id)
        .await?
        .ok_or_else(|| AppError::NotFound("Music track not found".into()))?;
    let raw_stems: HashMap<String, String> =
        serde_json::from_str(&row.stems_json).unwrap_or_default();
    if raw_stems.is_empty() {
        return Err(AppError::BadRequest(
            "Track has no separated stems yet".into(),
        ));
    }
    let stem_paths: HashMap<String, PathBuf> = raw_stems
        .into_iter()
        .map(|(k, v)| (k, PathBuf::from(v)))
        .collect();
    let short_id: String = row.id.chars().take(12).collect();
    let zip_name = format!("stems_{short_id}.zip");
    let zip_path = state.settings.read().await.outputs_dir().join(&zip_name);
    let count = pack_stems_zip(&stem_paths, &zip_path, &row.title)?;
    Ok(Json(json!({
        "filename": zip_name,
        "zip_url": format!("/api/v1/outputs/{zip_name}"),
        "count": count,
    })))
}

async fn delete_music_track(
    AxumPath(track_id): AxumPath<String>,
    State(state): State<Arc<AppState>>,
) -> Result<Json<Value>, AppError> {
    let row = state
        .db
        .get_music_track(&track_id)
        .await?
        .ok_or_else(|| AppError::NotFound("Music track not found".into()))?;
    let _ = state.db.delete_music_track(&track_id).await?;
    if let Ok(outputs_root) = state.settings.read().await.outputs_dir().canonicalize() {
        if let Ok(audio_resolved) = Path::new(&row.audio_path).canonicalize()
            && audio_resolved.parent() == Some(outputs_root.as_path())
        {
            let _ = fs::remove_file(audio_resolved);
        }
        let short_id: String = track_id.chars().take(12).collect();
        let stems_dir = outputs_root.join(format!("stems_{short_id}"));
        if stems_dir.is_dir() && stems_dir.parent() == Some(outputs_root.as_path()) {
            let _ = fs::remove_dir_all(stems_dir);
        }
    }
    Ok(Json(json!({ "deleted": true, "id": track_id })))
}

async fn generate_music(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<MusicGenerateRequest>,
) -> Result<Json<Value>, AppError> {
    if payload.prompt.trim().is_empty()
        && payload.style_tags.trim().is_empty()
        && payload.lyrics.trim().is_empty()
    {
        return Err(AppError::BadRequest(
            "Provide a prompt, style tags, or lyrics".into(),
        ));
    }
    let req_caps: &[&str] = if payload.instrumental {
        &["instrumental"]
    } else {
        &[]
    };
    let (record, driver) = resolve_capable_model(
        &state,
        "music",
        payload.model_id.as_deref(),
        req_caps,
        "music_core",
    )
    .await?;

    let is_auto = payload.duration_sec.is_none_or(|d| d <= 0.0);
    let max_cap = compute_max_music_duration_sec(&state.hardware, &record.driver_id);
    let effective_dur = if is_auto {
        estimate_lyrics_duration_sec(&payload.lyrics, payload.bpm, payload.instrumental, max_cap)
    } else {
        payload.duration_sec.unwrap_or(60.0).clamp(10.0, 360.0)
    };
    let (eff_prompt, eff_tags) = if !payload.style_tags.trim().is_empty() {
        (
            payload.prompt.clone(),
            apply_vocal_style_tags(&payload.style_tags, payload.vocal_style.as_deref(), payload.instrumental),
        )
    } else if !payload.prompt.trim().is_empty() {
        let tagged = apply_vocal_style_tags(&payload.prompt, payload.vocal_style.as_deref(), payload.instrumental);
        (tagged.clone(), tagged)
    } else {
        (
            payload.prompt.clone(),
            apply_vocal_style_tags(&payload.style_tags, payload.vocal_style.as_deref(), payload.instrumental),
        )
    };

    let track_id = Uuid::new_v4().to_string();
    let short_id: String = track_id.chars().take(12).collect();
    let st_job = state.clone();
    let job_id_slot = Arc::new(tokio::sync::RwLock::new(String::new()));
    let job_id_read = job_id_slot.clone();

    let (job_state, rx) = state
        .queue
        .submit("music_generate", 1, json!({ "model_id": record.id }), move || async move {
            let job_id = job_id_read.read().await.clone();
            let outputs_dir = st_job.settings.read().await.outputs_dir();
            fs::create_dir_all(&outputs_dir).map_err(|e| e.to_string())?;
            let out_wav = outputs_dir.join(format!("music_{short_id}.wav"));

            let worker = acquire_driver_worker_opts(&st_job, &record, &driver, "music", true)
                .await
                .map_err(|e| e.to_string())?;
            if !job_id.is_empty() {
                st_job
                    .queue
                    .update_progress(&job_id, 0.35, Some(json!({ "stage": "generating_audio" })))
                    .await;
            }
            let res = worker
                .call(
                    "generate_music",
                    json!({
                        "mode": "create",
                        "prompt": eff_prompt,
                        "lyrics": payload.lyrics,
                        "style_tags": eff_tags,
                        "instrumental": payload.instrumental,
                        "language": payload.language,
                        "bpm": payload.bpm,
                        "musical_key": payload.musical_key,
                        "duration_sec": effective_dur,
                        "seed": payload.seed,
                        "output_path": out_wav.to_string_lossy(),
                        "extra_params": {
                            "use_lm_planner": payload.use_lm_planner,
                            "auto_duration": is_auto,
                            "max_duration_sec": max_cap,
                        },
                    }),
                    Duration::from_secs(1200),
                    None,
                )
                .await
                .map_err(|e| e.to_string())?;

            let resolved_lyrics = res
                .get("lyrics")
                .and_then(Value::as_str)
                .unwrap_or(&payload.lyrics);
            let resolved_tags = res
                .get("style_tags")
                .and_then(Value::as_str)
                .unwrap_or(&eff_tags);
            let resolved_title = derive_track_title(
                payload
                    .title
                    .as_deref()
                    .or_else(|| res.get("title").and_then(Value::as_str)),
                &payload.prompt,
                resolved_tags,
                "create",
            );
            let resolved_dur = res
                .get("duration_sec")
                .and_then(Value::as_f64)
                .filter(|d| *d > 0.0)
                .unwrap_or_else(|| wav_meta(&out_wav).map(|(_, d)| d).unwrap_or(0.0));
            let audio_path = res
                .get("audio_path")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| out_wav.to_string_lossy().into_owned());
            let row = st_job
                .db
                .insert_music_track(NewMusicTrack {
                    id: Some(&track_id),
                    title: &resolved_title,
                    mode: "create",
                    parent_track_id: None,
                    model_id: Some(&record.id),
                    voice_id: None,
                    prompt: &payload.prompt,
                    lyrics: resolved_lyrics,
                    style_tags: resolved_tags,
                    instrumental: payload.instrumental,
                    language: payload.language.as_deref(),
                    bpm: res.get("bpm").and_then(Value::as_i64).or(payload.bpm),
                    musical_key: res
                        .get("musical_key")
                        .and_then(Value::as_str)
                        .or(payload.musical_key.as_deref()),
                    duration_sec: resolved_dur,
                    sample_rate: res.get("sample_rate").and_then(Value::as_i64).unwrap_or(44_100),
                    seed: res.get("seed").and_then(Value::as_i64).or(payload.seed),
                    audio_path: &audio_path,
                    stems_json: "{}",
                    params_json: "{}",
                })
                .await
                .map_err(|e| e.to_string())?;
            Ok(json!({ "job_id": job_id, "track": serialize_music_track(&row) }))
        })
        .await;

    *job_id_slot.write().await = job_state.id.clone();
    let result = rx
        .await
        .map_err(|_| AppError::Internal("Music generation channel dropped".into()))?
        .map_err(AppError::Internal)?;
    Ok(Json(result))
}

async fn cover_music(
    State(state): State<Arc<AppState>>,
    mut multipart: Multipart,
) -> Result<Json<Value>, AppError> {
    let outputs_dir = state.settings.read().await.outputs_dir();
    let (fields, upload) = read_multipart_fields(&mut multipart, &outputs_dir, "cover_in").await?;
    let tmp_path = upload.as_ref().map(|(p, _)| p.clone());
    let style_tags = fields.get("style_tags").cloned().unwrap_or_default();
    if style_tags.trim().is_empty() {
        if let Some(p) = tmp_path {
            let _ = fs::remove_file(p);
        }
        return Err(AppError::BadRequest(
            "style_tags is required for Cover / Remix".into(),
        ));
    }

    let model_id = fields.get("model_id").filter(|s| !s.is_empty()).map(String::as_str);
    let resolved = resolve_capable_model(&state, "music", model_id, &["music_cover"], "music_cover").await;
    let (record, driver) = match resolved {
        Ok(pair) => pair,
        Err(err) => {
            if let Some(p) = tmp_path {
                let _ = fs::remove_file(p);
            }
            return Err(err);
        }
    };

    let source_track_id = fields.get("source_track_id").filter(|s| !s.is_empty()).cloned();
    let parent_row = if let Some(ref tid) = source_track_id {
        state.db.get_music_track(tid).await?
    } else {
        None
    };
    let src_path = if let Some(ref pr) = parent_row {
        PathBuf::from(&pr.audio_path)
    } else if let Some((ref up, _)) = upload {
        up.clone()
    } else {
        return Err(AppError::BadRequest(
            "Either source_track_id or an uploaded audio file is required".into(),
        ));
    };
    if !src_path.is_file() {
        if let Some(p) = tmp_path {
            let _ = fs::remove_file(p);
        }
        return Err(AppError::NotFound("Source audio file not found".into()));
    }

    let instrumental = fields
        .get("instrumental")
        .is_some_and(|v| v.eq_ignore_ascii_case("true") || v == "1");
    let cover_strength = fields
        .get("cover_strength")
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(0.65)
        .clamp(0.05, 1.0);
    let lyrics = fields.get("lyrics").cloned().unwrap_or_default();
    let title_override = fields.get("title").filter(|s| !s.is_empty()).cloned();
    let language = fields.get("language").filter(|s| !s.is_empty()).cloned();
    let seed = fields.get("seed").and_then(|v| v.parse::<i64>().ok());
    let vocal_style = fields.get("vocal_style").filter(|s| !s.is_empty()).cloned();
    let source_label = upload.as_ref().map(|(_, l)| l.clone());

    let track_id = Uuid::new_v4().to_string();
    let short_id: String = track_id.chars().take(12).collect();
    let st_job = state.clone();
    let job_id_slot = Arc::new(tokio::sync::RwLock::new(String::new()));
    let job_id_read = job_id_slot.clone();

    let (job_state, rx) = state
        .queue
        .submit("music_cover", 1, json!({ "model_id": record.id }), move || async move {
            let job_id = job_id_read.read().await.clone();
            let out_dir = st_job.settings.read().await.outputs_dir();
            let out_wav = out_dir.join(format!("music_{short_id}.wav"));
            let tmp_src = out_dir.join(format!(".music_src_{}.wav", &Uuid::new_v4().simple().to_string()[..10]));

            let res: Result<Value, String> = async {
                let prepared = ensure_stereo_44k_wav(&src_path, &tmp_src)
                    .await
                    .map_err(|e| e.to_string())?;
                let dur = wav_meta(&prepared).map(|(_, d)| d).unwrap_or(30.0);
                let worker = acquire_driver_worker_opts(&st_job, &record, &driver, "music", true)
                    .await
                    .map_err(|e| e.to_string())?;
                let eff_lyrics = if !lyrics.trim().is_empty() {
                    lyrics.clone()
                } else if !instrumental {
                    parent_row.as_ref().map(|p| p.lyrics.clone()).unwrap_or_default()
                } else {
                    String::new()
                };
                let eff_tags = apply_vocal_style_tags(&style_tags, vocal_style.as_deref(), instrumental);
                let rpc = worker
                    .call(
                        "generate_music",
                        json!({
                            "mode": "cover",
                            "prompt": eff_tags,
                            "style_tags": eff_tags,
                            "lyrics": eff_lyrics,
                            "instrumental": instrumental,
                            "language": language,
                            "duration_sec": dur.max(10.0),
                            "seed": seed,
                            "source_audio_path": prepared.to_string_lossy(),
                            "cover_strength": cover_strength,
                            "output_path": out_wav.to_string_lossy(),
                        }),
                        Duration::from_secs(900),
                        None,
                    )
                    .await
                    .map_err(|e| e.to_string())?;
                let fallback_title = parent_row
                    .as_ref()
                    .map(|p| format!("{} (Cover)", p.title))
                    .or(source_label)
                    .unwrap_or_else(|| "Music Cover".to_string());
                let resolved_tags = rpc.get("style_tags").and_then(Value::as_str).unwrap_or(&eff_tags);
                let resolved_title = derive_track_title(
                    title_override.as_deref().or(Some(fallback_title.as_str())),
                    &style_tags,
                    resolved_tags,
                    "cover",
                );
                let audio_path = rpc
                    .get("audio_path")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .unwrap_or_else(|| out_wav.to_string_lossy().into_owned());
                let params_json = json!({ "cover_strength": cover_strength }).to_string();
                let row = st_job
                    .db
                    .insert_music_track(NewMusicTrack {
                        id: Some(&track_id),
                        title: &resolved_title,
                        mode: "cover",
                        parent_track_id: parent_row.as_ref().map(|p| p.id.as_str()),
                        model_id: Some(&record.id),
                        voice_id: None,
                        prompt: &style_tags,
                        lyrics: rpc.get("lyrics").and_then(Value::as_str).unwrap_or(&eff_lyrics),
                        style_tags: resolved_tags,
                        instrumental,
                        language: language.as_deref(),
                        bpm: rpc.get("bpm").and_then(Value::as_i64),
                        musical_key: rpc.get("musical_key").and_then(Value::as_str),
                        duration_sec: rpc.get("duration_sec").and_then(Value::as_f64).unwrap_or(dur),
                        sample_rate: rpc.get("sample_rate").and_then(Value::as_i64).unwrap_or(44_100),
                        seed: rpc.get("seed").and_then(Value::as_i64).or(seed),
                        audio_path: &audio_path,
                        stems_json: "{}",
                        params_json: &params_json,
                    })
                    .await
                    .map_err(|e| e.to_string())?;
                Ok(json!({ "job_id": job_id, "track": serialize_music_track(&row) }))
            }
            .await;

            let _ = fs::remove_file(&tmp_src);
            if let Some(p) = tmp_path {
                let _ = fs::remove_file(p);
            }
            res
        })
        .await;

    *job_id_slot.write().await = job_state.id.clone();
    let result = rx
        .await
        .map_err(|_| AppError::Internal("Music cover channel dropped".into()))?
        .map_err(AppError::Internal)?;
    Ok(Json(result))
}

async fn repaint_music(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<MusicRepaintRequest>,
) -> Result<Json<Value>, AppError> {
    let (record, driver) = resolve_capable_model(
        &state,
        "music",
        payload.model_id.as_deref(),
        &["music_repaint"],
        "music_repaint",
    )
    .await?;
    let parent_row = state
        .db
        .get_music_track(&payload.track_id)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("Music track '{}' not found", payload.track_id)))?;
    let src_path = PathBuf::from(&parent_row.audio_path);
    if !src_path.is_file() {
        return Err(AppError::NotFound("Track audio not found".into()));
    }
    let total_dur = if parent_row.duration_sec > 0.0 {
        parent_row.duration_sec
    } else {
        wav_meta(&src_path).map(|(_, d)| d).unwrap_or(0.0)
    };
    if payload.repaint_start_sec < 0.0
        || payload.repaint_end_sec <= payload.repaint_start_sec
        || payload.repaint_end_sec > total_dur + 0.25
    {
        return Err(AppError::BadRequest(format!(
            "Invalid repaint window [{}, {}] for {total_dur:.2}s track",
            payload.repaint_start_sec, payload.repaint_end_sec
        )));
    }

    let new_id = Uuid::new_v4().to_string();
    let short_id: String = new_id.chars().take(12).collect();
    let st_job = state.clone();
    let job_id_slot = Arc::new(tokio::sync::RwLock::new(String::new()));
    let job_id_read = job_id_slot.clone();

    let (job_state, rx) = state
        .queue
        .submit("music_repaint", 1, json!({ "model_id": record.id }), move || async move {
            let job_id = job_id_read.read().await.clone();
            let out_wav = st_job
                .settings
                .read()
                .await
                .outputs_dir()
                .join(format!("music_{short_id}.wav"));
            let worker = acquire_driver_worker_opts(&st_job, &record, &driver, "music", true)
                .await
                .map_err(|e| e.to_string())?;
            let eff_tags = if payload.style_tags.trim().is_empty() {
                parent_row.style_tags.clone()
            } else {
                payload.style_tags.clone()
            };
            let eff_lyrics = if payload.lyrics.trim().is_empty() {
                parent_row.lyrics.clone()
            } else {
                payload.lyrics.clone()
            };
            let rpc = worker
                .call(
                    "generate_music",
                    json!({
                        "mode": "repaint",
                        "prompt": eff_tags,
                        "style_tags": eff_tags,
                        "lyrics": eff_lyrics,
                        "instrumental": parent_row.instrumental,
                        "language": parent_row.language,
                        "bpm": parent_row.bpm,
                        "musical_key": parent_row.musical_key,
                        "duration_sec": total_dur.max(5.0),
                        "seed": payload.seed,
                        "source_audio_path": src_path.to_string_lossy(),
                        "repaint_start_sec": payload.repaint_start_sec,
                        "repaint_end_sec": payload.repaint_end_sec.min(total_dur),
                        "output_path": out_wav.to_string_lossy(),
                    }),
                    Duration::from_secs(900),
                    None,
                )
                .await
                .map_err(|e| e.to_string())?;
            let default_title = format!("{} (Repaint)", parent_row.title);
            let resolved_title = derive_track_title(
                payload.title.as_deref().or(Some(default_title.as_str())),
                &eff_tags,
                &eff_tags,
                "repaint",
            );
            let audio_path = rpc
                .get("audio_path")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| out_wav.to_string_lossy().into_owned());
            let params_json = json!({
                "repaint_start_sec": payload.repaint_start_sec,
                "repaint_end_sec": payload.repaint_end_sec,
            })
            .to_string();
            let row = st_job
                .db
                .insert_music_track(NewMusicTrack {
                    id: Some(&new_id),
                    title: &resolved_title,
                    mode: "repaint",
                    parent_track_id: Some(&parent_row.id),
                    model_id: Some(&record.id),
                    voice_id: None,
                    prompt: &eff_tags,
                    lyrics: rpc.get("lyrics").and_then(Value::as_str).unwrap_or(&eff_lyrics),
                    style_tags: rpc.get("style_tags").and_then(Value::as_str).unwrap_or(&eff_tags),
                    instrumental: parent_row.instrumental,
                    language: parent_row.language.as_deref(),
                    bpm: rpc.get("bpm").and_then(Value::as_i64).or(parent_row.bpm),
                    musical_key: rpc
                        .get("musical_key")
                        .and_then(Value::as_str)
                        .or(parent_row.musical_key.as_deref()),
                    duration_sec: rpc.get("duration_sec").and_then(Value::as_f64).unwrap_or(total_dur),
                    sample_rate: rpc.get("sample_rate").and_then(Value::as_i64).unwrap_or(44_100),
                    seed: rpc.get("seed").and_then(Value::as_i64).or(payload.seed),
                    audio_path: &audio_path,
                    stems_json: "{}",
                    params_json: &params_json,
                })
                .await
                .map_err(|e| e.to_string())?;
            Ok(json!({ "job_id": job_id, "track": serialize_music_track(&row) }))
        })
        .await;

    *job_id_slot.write().await = job_state.id.clone();
    let result = rx
        .await
        .map_err(|_| AppError::Internal("Music repaint channel dropped".into()))?
        .map_err(AppError::Internal)?;
    Ok(Json(result))
}

async fn separate_stems(
    State(state): State<Arc<AppState>>,
    mut multipart: Multipart,
) -> Result<Json<Value>, AppError> {
    let outputs_dir = state.settings.read().await.outputs_dir();
    let (fields, upload) = read_multipart_fields(&mut multipart, &outputs_dir, "stem_in").await?;
    let tmp_path = upload.as_ref().map(|(p, _)| p.clone());
    let stems_count = fields
        .get("stems")
        .and_then(|v| v.parse::<i64>().ok())
        .unwrap_or(2);
    if stems_count != 2 && stems_count != 4 {
        if let Some(p) = tmp_path {
            let _ = fs::remove_file(p);
        }
        return Err(AppError::BadRequest("stems must be 2 or 4".into()));
    }
    let req_cap = if stems_count == 4 { "stem_4" } else { "stem_2" };
    let model_id = fields.get("model_id").filter(|s| !s.is_empty()).map(String::as_str);
    let (record, driver) = match resolve_capable_model(&state, "stem", model_id, &[req_cap], "music_stems").await {
        Ok(pair) => pair,
        Err(err) => {
            if let Some(p) = tmp_path {
                let _ = fs::remove_file(p);
            }
            return Err(err);
        }
    };

    let track_id = fields.get("track_id").filter(|s| !s.is_empty()).cloned();
    let existing = if let Some(ref tid) = track_id {
        state.db.get_music_track(tid).await?
    } else {
        None
    };
    let src_path = if let Some(ref ex) = existing {
        PathBuf::from(&ex.audio_path)
    } else if let Some((ref up, _)) = upload {
        up.clone()
    } else {
        return Err(AppError::BadRequest(
            "Either track_id or an uploaded audio file is required".into(),
        ));
    };
    if !src_path.is_file() {
        if let Some(p) = tmp_path {
            let _ = fs::remove_file(p);
        }
        return Err(AppError::NotFound("Source audio not found".into()));
    }

    let target_id = existing
        .as_ref()
        .map(|e| e.id.clone())
        .unwrap_or_else(|| Uuid::new_v4().to_string());
    let short_id: String = target_id.chars().take(12).collect();
    let source_label = upload.as_ref().map(|(_, l)| l.clone());
    let st_job = state.clone();
    let job_id_slot = Arc::new(tokio::sync::RwLock::new(String::new()));
    let job_id_read = job_id_slot.clone();

    let (job_state, rx) = state
        .queue
        .submit("music_stems", 1, json!({ "model_id": record.id }), move || async move {
            let job_id = job_id_read.read().await.clone();
            let out_dir = st_job.settings.read().await.outputs_dir();
            let stems_dir = out_dir.join(format!("stems_{short_id}"));
            let tmp_src = out_dir.join(format!(".stem_src_{}.wav", &Uuid::new_v4().simple().to_string()[..10]));

            let res: Result<Value, String> = async {
                let prepared = ensure_stereo_44k_wav(&src_path, &tmp_src)
                    .await
                    .map_err(|e| e.to_string())?;
                let worker = acquire_driver_worker_opts(&st_job, &record, &driver, "stem", false)
                    .await
                    .map_err(|e| e.to_string())?;
                let rpc = worker
                    .call(
                        "separate_stems",
                        json!({
                            "audio_path": prepared.to_string_lossy(),
                            "output_dir": stems_dir.to_string_lossy(),
                            "stems": stems_count,
                        }),
                        Duration::from_secs(600),
                        None,
                    )
                    .await
                    .map_err(|e| e.to_string())?;
                let mut stem_files = HashMap::new();
                if let Some(map) = rpc.get("stems").and_then(Value::as_object) {
                    for (k, v) in map {
                        if let Some(s) = v.as_str() {
                            stem_files.insert(k.clone(), s.to_string());
                        }
                    }
                }
                let track = if let Some(ex) = existing {
                    let mut merged: HashMap<String, String> =
                        serde_json::from_str(&ex.stems_json).unwrap_or_default();
                    merged.extend(stem_files);
                    let stems_json = serde_json::to_string(&merged).unwrap_or_else(|_| "{}".into());
                    let updated = st_job
                        .db
                        .update_music_track_stems(&ex.id, &stems_json)
                        .await
                        .map_err(|e| e.to_string())?
                        .ok_or_else(|| "Music track not found".to_string())?;
                    serialize_music_track(&updated)
                } else {
                    let persisted = out_dir.join(format!("music_{short_id}.wav"));
                    ensure_stereo_44k_wav(&src_path, &persisted)
                        .await
                        .map_err(|e| e.to_string())?;
                    let dur = rpc
                        .get("duration_sec")
                        .and_then(Value::as_f64)
                        .unwrap_or_else(|| wav_meta(&persisted).map(|(_, d)| d).unwrap_or(0.0));
                    let stems_json = serde_json::to_string(&stem_files).unwrap_or_else(|_| "{}".into());
                    let row = st_job
                        .db
                        .insert_music_track(NewMusicTrack {
                            id: Some(&target_id),
                            title: source_label.as_deref().unwrap_or("Uploaded Track"),
                            mode: "stems",
                            parent_track_id: None,
                            model_id: Some(&record.id),
                            voice_id: None,
                            prompt: "",
                            lyrics: "",
                            style_tags: "",
                            instrumental: false,
                            language: None,
                            bpm: None,
                            musical_key: None,
                            duration_sec: dur,
                            sample_rate: rpc.get("sample_rate").and_then(Value::as_i64).unwrap_or(44_100),
                            seed: None,
                            audio_path: &persisted.to_string_lossy(),
                            stems_json: &stems_json,
                            params_json: "{}",
                        })
                        .await
                        .map_err(|e| e.to_string())?;
                    serialize_music_track(&row)
                };
                Ok(json!({ "job_id": job_id, "track": track }))
            }
            .await;

            let _ = fs::remove_file(&tmp_src);
            if let Some(p) = tmp_path {
                let _ = fs::remove_file(p);
            }
            res
        })
        .await;

    *job_id_slot.write().await = job_state.id.clone();
    let result = rx
        .await
        .map_err(|_| AppError::Internal("Stem separation channel dropped".into()))?
        .map_err(AppError::Internal)?;
    Ok(Json(result))
}

async fn swap_singing_voice(
    State(state): State<Arc<AppState>>,
    mut multipart: Multipart,
) -> Result<Json<Value>, AppError> {
    let outputs_dir = state.settings.read().await.outputs_dir();
    let (fields, upload) = read_multipart_fields(&mut multipart, &outputs_dir, "swap_in").await?;
    let tmp_path = upload.as_ref().map(|(p, _)| p.clone());
    let cleanup = |p: &Option<PathBuf>| {
        if let Some(path) = p {
            let _ = fs::remove_file(path);
        }
    };

    let voice_id = fields.get("voice_id").cloned().unwrap_or_default();
    if voice_id.trim().is_empty() {
        cleanup(&tmp_path);
        return Err(AppError::BadRequest("voice_id is required".into()));
    }
    let stem_model_id = fields.get("stem_model_id").filter(|s| !s.is_empty()).map(String::as_str);
    let svc_model_id = fields.get("svc_model_id").filter(|s| !s.is_empty()).map(String::as_str);

    let (stem_rec, stem_drv) = match resolve_capable_model(&state, "stem", stem_model_id, &["stem_2"], "music_voice_swap").await {
        Ok(pair) => pair,
        Err(err) => {
            cleanup(&tmp_path);
            return Err(err);
        }
    };
    let (svc_rec, svc_drv) = match resolve_capable_model(&state, "svc", svc_model_id, &["voice_cloning"], "music_voice_swap").await {
        Ok(pair) => pair,
        Err(err) => {
            cleanup(&tmp_path);
            return Err(err);
        }
    };

    let (voice_profile, voice_sample, _, _) = resolve_voice_reference(&state, Some(&voice_id)).await?;
    let (Some(vp), Some(vs)) = (voice_profile, voice_sample) else {
        cleanup(&tmp_path);
        return Err(AppError::NotFound(format!(
            "Voice profile '{voice_id}' with a valid reference audio sample is required for Voice Swap"
        )));
    };
    if !Path::new(&vs.audio_path).is_file() {
        cleanup(&tmp_path);
        return Err(AppError::NotFound(
            "Target voice reference audio missing on disk".into(),
        ));
    }

    let source_track_id = fields.get("source_track_id").filter(|s| !s.is_empty()).cloned();
    let parent_row = if let Some(ref tid) = source_track_id {
        state.db.get_music_track(tid).await?
    } else {
        None
    };
    let src_path = if let Some(ref pr) = parent_row {
        PathBuf::from(&pr.audio_path)
    } else if let Some((ref up, _)) = upload {
        up.clone()
    } else {
        return Err(AppError::BadRequest(
            "Either source_track_id or an uploaded audio file is required".into(),
        ));
    };
    if !src_path.is_file() {
        cleanup(&tmp_path);
        return Err(AppError::NotFound("Source audio file not found".into()));
    }

    let pitch_shift = fields.get("pitch_shift").and_then(|v| v.parse::<i64>().ok()).unwrap_or(0).clamp(-12, 12);
    let diffusion_steps = fields.get("diffusion_steps").and_then(|v| v.parse::<i64>().ok()).unwrap_or(35).clamp(10, 60);
    let vocal_gain_db = fields.get("vocal_gain_db").and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0).clamp(-12.0, 12.0);
    let inst_gain_db = fields.get("instrumental_gain_db").and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0).clamp(-12.0, 12.0);
    let title_override = fields.get("title").filter(|s| !s.is_empty()).cloned();
    let source_label = upload.as_ref().map(|(_, l)| l.clone());

    let new_id = Uuid::new_v4().to_string();
    let short_id: String = new_id.chars().take(12).collect();
    let st_job = state.clone();
    let job_id_slot = Arc::new(tokio::sync::RwLock::new(String::new()));
    let job_id_read = job_id_slot.clone();

    let (job_state, rx) = state
        .queue
        .submit("music_voice_swap", 1, json!({ "model_id": svc_rec.id }), move || async move {
            let job_id = job_id_read.read().await.clone();
            let out_dir = st_job.settings.read().await.outputs_dir();
            let out_wav = out_dir.join(format!("music_{short_id}.wav"));
            let tmp_src = out_dir.join(format!(".swap_src_{}.wav", &Uuid::new_v4().simple().to_string()[..10]));
            let tmp_voc = out_dir.join(format!(".swap_voc_{}.wav", &Uuid::new_v4().simple().to_string()[..10]));

            let res: Result<Value, String> = async {
                let mut vocal_path: Option<PathBuf> = None;
                let mut inst_path: Option<PathBuf> = None;
                if let Some(ref pr) = parent_row
                    && let Ok(existing_stems) = serde_json::from_str::<HashMap<String, String>>(&pr.stems_json)
                    && let (Some(v), Some(i)) = (existing_stems.get("vocals"), existing_stems.get("instrumental"))
                    && Path::new(v).is_file()
                    && Path::new(i).is_file()
                {
                    vocal_path = Some(PathBuf::from(v));
                    inst_path = Some(PathBuf::from(i));
                }

                if vocal_path.is_none() || inst_path.is_none() {
                    let prepared = ensure_stereo_44k_wav(&src_path, &tmp_src)
                        .await
                        .map_err(|e| e.to_string())?;
                    let stem_id_prefix: String = parent_row
                        .as_ref()
                        .map(|p| p.id.chars().take(12).collect())
                        .unwrap_or_else(|| short_id.clone());
                    let stems_dir = out_dir.join(format!("stems_{stem_id_prefix}"));
                    let stem_worker = acquire_driver_worker_opts(&st_job, &stem_rec, &stem_drv, "stem", false)
                        .await
                        .map_err(|e| e.to_string())?;
                    let stem_res = stem_worker
                        .call(
                            "separate_stems",
                            json!({
                                "audio_path": prepared.to_string_lossy(),
                                "output_dir": stems_dir.to_string_lossy(),
                                "stems": 2,
                            }),
                            Duration::from_secs(600),
                            None,
                        )
                        .await;
                    let _ = st_job.pool.unload_model(&stem_rec.id).await;
                    let stem_rpc = stem_res.map_err(|e| e.to_string())?;
                    let stems_map = stem_rpc.get("stems").and_then(Value::as_object);
                    let v_str = stems_map.and_then(|m| m.get("vocals")).and_then(Value::as_str);
                    let i_str = stems_map.and_then(|m| m.get("instrumental")).and_then(Value::as_str);
                    if let (Some(v), Some(i)) = (v_str, i_str) {
                        vocal_path = Some(PathBuf::from(v));
                        inst_path = Some(PathBuf::from(i));
                        if let Some(ref pr) = parent_row {
                            let sj = json!({ "vocals": v, "instrumental": i }).to_string();
                            let _ = st_job.db.update_music_track_stems(&pr.id, &sj).await;
                        }
                    }
                }

                let (Some(vp_path), Some(ip_path)) = (vocal_path, inst_path) else {
                    return Err("Failed to obtain separated vocal and instrumental stems".into());
                };
                if !vp_path.is_file() || !ip_path.is_file() {
                    return Err("Failed to obtain separated vocal and instrumental stems".into());
                }

                let svc_worker = acquire_driver_worker_opts(&st_job, &svc_rec, &svc_drv, "svc", false)
                    .await
                    .map_err(|e| e.to_string())?;
                let svc_res = svc_worker
                    .call(
                        "convert_voice",
                        json!({
                            "source_audio_path": vp_path.to_string_lossy(),
                            "target_voice_path": vs.audio_path,
                            "output_path": tmp_voc.to_string_lossy(),
                            "f0_condition": true,
                            "auto_f0_adjust": false,
                            "pitch_shift": pitch_shift,
                            "diffusion_steps": diffusion_steps,
                            "cfg_rate": 0.7,
                        }),
                        Duration::from_secs(900),
                        None,
                    )
                    .await;
                let _ = st_job.pool.unload_model(&svc_rec.id).await;
                svc_res.map_err(|e| e.to_string())?;

                let duration_sec = mix_vocal_and_instrumental(
                    &tmp_voc,
                    &ip_path,
                    &out_wav,
                    vocal_gain_db,
                    inst_gain_db,
                    Some(-14.0),
                )
                .await
                .map_err(|e| e.to_string())?;

                let default_title = parent_row
                    .as_ref()
                    .map(|p| format!("{} ({})", p.title, vp.name))
                    .unwrap_or_else(|| format!("{} ({})", source_label.as_deref().unwrap_or("Song"), vp.name));
                let final_title = title_override
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(&default_title);
                let stems_json = json!({
                    "vocals": vp_path.to_string_lossy(),
                    "instrumental": ip_path.to_string_lossy(),
                })
                .to_string();
                let params_json = json!({
                    "pitch_shift": pitch_shift,
                    "vocal_gain_db": vocal_gain_db,
                    "instrumental_gain_db": inst_gain_db,
                })
                .to_string();

                let row = st_job
                    .db
                    .insert_music_track(NewMusicTrack {
                        id: Some(&new_id),
                        title: final_title,
                        mode: "voice_swap",
                        parent_track_id: parent_row.as_ref().map(|p| p.id.as_str()),
                        model_id: Some(&svc_rec.id),
                        voice_id: Some(&vp.id),
                        prompt: parent_row.as_ref().map(|p| p.prompt.as_str()).unwrap_or(""),
                        lyrics: parent_row.as_ref().map(|p| p.lyrics.as_str()).unwrap_or(""),
                        style_tags: parent_row.as_ref().map(|p| p.style_tags.as_str()).unwrap_or(""),
                        instrumental: false,
                        language: parent_row.as_ref().and_then(|p| p.language.as_deref()),
                        bpm: parent_row.as_ref().and_then(|p| p.bpm),
                        musical_key: parent_row.as_ref().and_then(|p| p.musical_key.as_deref()),
                        duration_sec,
                        sample_rate: 44_100,
                        seed: None,
                        audio_path: &out_wav.to_string_lossy(),
                        stems_json: &stems_json,
                        params_json: &params_json,
                    })
                    .await
                    .map_err(|e| e.to_string())?;
                Ok(json!({ "job_id": job_id, "track": serialize_music_track(&row) }))
            }
            .await;

            let _ = fs::remove_file(&tmp_src);
            let _ = fs::remove_file(&tmp_voc);
            if let Some(p) = tmp_path {
                let _ = fs::remove_file(p);
            }
            res
        })
        .await;

    *job_id_slot.write().await = job_state.id.clone();
    let result = rx
        .await
        .map_err(|_| AppError::Internal("Music voice swap channel dropped".into()))?
        .map_err(AppError::Internal)?;
    Ok(Json(result))
}
