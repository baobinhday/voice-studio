//! Voice profile and reference sample management routes (`/api/v1/voices`).

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use axum::body::Body;
use axum::extract::{Multipart, Path as AxumPath, Query, State};
use axum::http::{StatusCode, header};
use axum::response::Response;
use axum::routing::{get, patch, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};
use uuid::Uuid;

use crate::config::Settings;
use crate::db::{ModelRow, NewVoiceProfile, VoiceProfilePatch, VoiceProfileRow};
use crate::error::AppError;
use crate::media::wav_meta;
use crate::model_voices::{
    compute_preset_preview_info, discover_model_voices, sync_model_preset_voices,
    validate_voice_meta_fields,
};
use crate::state::AppState;

/// Register voice profile, reference sample, and static sample serving routes.
pub fn router() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/v1/voices", get(list_voices).post(create_voice))
        .route("/api/v1/voices/samples/{filename}", get(serve_sample))
        .route(
            "/api/v1/voices/{voice_id}",
            patch(update_voice).delete(delete_voice),
        )
        .route("/api/v1/voices/{voice_id}/samples", post(upload_sample))
        .route(
            "/api/v1/voices/{voice_id}/samples/{sample_id}",
            patch(update_sample).delete(delete_sample),
        )
}

#[derive(Debug, Deserialize, Default)]
struct VoicesQuery {
    #[serde(rename = "type")]
    voice_type: Option<String>,
    model_id: Option<String>,
}

#[derive(Debug, Deserialize)]
struct CreateVoiceRequest {
    name: String,
    #[serde(default = "default_lang")]
    language: String,
    #[serde(default)]
    description: String,
    default_model_id: Option<String>,
    design_prompt: Option<String>,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    gender: String,
    #[serde(default)]
    age: String,
    #[serde(default)]
    accent: String,
    #[serde(default)]
    style: String,
}

fn default_lang() -> String {
    "vi".to_string()
}

#[derive(Debug, Deserialize, Default)]
struct UpdateVoiceRequest {
    name: Option<String>,
    language: Option<String>,
    description: Option<String>,
    default_model_id: Option<String>,
    design_prompt: Option<String>,
    tags: Option<Vec<String>>,
    gender: Option<String>,
    age: Option<String>,
    accent: Option<String>,
    style: Option<String>,
    favorite: Option<bool>,
    is_default: Option<bool>,
    #[serde(default)]
    reset_meta: bool,
}

#[derive(Debug, Deserialize)]
struct UpdateSampleRequest {
    transcript: String,
}

async fn serialize_voice(
    state: &AppState,
    row: VoiceProfileRow,
    models_by_id: &HashMap<String, ModelRow>,
    cfg: &Settings,
) -> Result<Value, AppError> {
    let samples = state.db.list_voice_samples(&row.id).await?;
    let sample_values: Vec<Value> = samples
        .into_iter()
        .map(|s| {
            let filename = Path::new(&s.audio_path)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_string();
            json!({
                "id": s.id,
                "voice_id": s.voice_id,
                "filename": filename,
                "audio_url": format!("/api/v1/voices/samples/{filename}"),
                "transcript": s.transcript,
                "duration_sec": s.duration_sec,
            })
        })
        .collect();
    let tags: Value = serde_json::from_str(&row.tags_json).unwrap_or_else(|_| json!([]));
    let mut payload = json!({
        "id": row.id,
        "type": row.voice_type,
        "voice_type": row.voice_type,
        "source_model_id": row.source_model_id,
        "preset_voice_id": row.preset_voice_id,
        "name": row.name,
        "language": row.language,
        "description": row.description,
        "default_model_id": row.default_model_id,
        "design_prompt": row.design_prompt,
        "tags": tags,
        "gender": row.gender,
        "age": row.age,
        "accent": row.accent,
        "style": row.style,
        "favorite": row.favorite,
        "is_default": row.is_default,
        "is_customized": row.is_customized,
        "created_at": row.created_at,
        "samples": sample_values,
    });
    if row.voice_type == "preset"
        && let Some(obj) = payload.as_object_mut()
    {
        let raw_vid = row.preset_voice_id.as_deref().unwrap_or("").trim();
        let model_id = row
            .source_model_id
            .as_deref()
            .or(row.default_model_id.as_deref());
        let model_ref = model_id.and_then(|mid| models_by_id.get(mid));
        let scoped_id = match (model_id, raw_vid.is_empty()) {
            (Some(mid), false) => Some(format!("preset:{mid}:{raw_vid}")),
            _ => None,
        };
        let (preview_url, preview_cached) = match (model_ref, raw_vid.is_empty()) {
            (Some(m), false) => compute_preset_preview_info(m, cfg, raw_vid),
            _ => (None, false),
        };
        obj.insert("model_id".to_string(), json!(model_id));
        obj.insert("voice_id".to_string(), json!(raw_vid));
        obj.insert("scoped_id".to_string(), json!(scoped_id));
        obj.insert(
            "hf_repo_id".to_string(),
            json!(model_ref.map(|m| m.hf_repo_id.as_str())),
        );
        obj.insert(
            "driver_id".to_string(),
            json!(model_ref.map(|m| m.driver_id.as_str())),
        );
        obj.insert("preview_audio_url".to_string(), json!(preview_url));
        obj.insert("preview_cached".to_string(), json!(preview_cached));
    }
    Ok(payload)
}

async fn load_models_map(state: &AppState) -> Result<HashMap<String, ModelRow>, AppError> {
    let models = state.db.list_models().await?;
    Ok(models.into_iter().map(|m| (m.id.clone(), m)).collect())
}

async fn list_voices(
    Query(query): Query<VoicesQuery>,
    State(state): State<Arc<AppState>>,
) -> Result<Json<Value>, AppError> {
    let cfg = state.settings.read().await.clone();
    if query.voice_type.as_deref() != Some("cloned") {
        let tts_models = state.db.list_models_by_task("tts").await?;
        for model in tts_models {
            let existing = state
                .db
                .list_voice_profiles(Some("preset"), Some(&model.id))
                .await?;
            if existing.is_empty() {
                let _ = sync_model_preset_voices(&state.db, &model, &cfg, Some(&state.pool)).await;
            }
        }
    }
    let models_by_id = load_models_map(&state).await?;
    let rows = state
        .db
        .list_voice_profiles(query.voice_type.as_deref(), query.model_id.as_deref())
        .await?;
    let mut voices = Vec::with_capacity(rows.len());
    for row in rows {
        voices.push(serialize_voice(&state, row, &models_by_id, &cfg).await?);
    }
    Ok(Json(json!({ "voices": voices })))
}

async fn create_voice(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<CreateVoiceRequest>,
) -> Result<Json<Value>, AppError> {
    let name = payload.name.trim();
    if name.is_empty() {
        return Err(AppError::BadRequest("voice name cannot be empty".into()));
    }
    let tags_json = serde_json::to_string(&payload.tags).unwrap_or_else(|_| "[]".to_string());
    let row = state
        .db
        .create_voice_profile(NewVoiceProfile {
            voice_type: "cloned",
            source_model_id: None,
            preset_voice_id: None,
            name,
            language: payload.language.trim(),
            description: payload.description.trim(),
            default_model_id: payload.default_model_id.as_deref(),
            design_prompt: payload.design_prompt.as_deref(),
            tags_json: &tags_json,
            gender: payload.gender.trim(),
            age: payload.age.trim(),
            accent: payload.accent.trim(),
            style: payload.style.trim(),
            favorite: false,
            is_default: false,
        })
        .await?;
    let cfg = state.settings.read().await.clone();
    let models_by_id = load_models_map(&state).await?;
    Ok(Json(serialize_voice(&state, row, &models_by_id, &cfg).await?))
}

async fn update_voice(
    AxumPath(voice_id): AxumPath<String>,
    State(state): State<Arc<AppState>>,
    Json(payload): Json<UpdateVoiceRequest>,
) -> Result<Json<Value>, AppError> {
    let existing = state
        .db
        .get_voice_profile(&voice_id)
        .await?
        .ok_or_else(|| AppError::NotFound("Voice profile not found".into()))?;
    let cfg = state.settings.read().await.clone();
    let models_by_id = load_models_map(&state).await?;

    let validated = validate_voice_meta_fields(
        payload.name.as_deref(),
        payload.gender.as_deref(),
        payload.age.as_deref(),
        payload.accent.as_deref(),
        payload.style.as_deref(),
        payload.language.as_deref(),
        payload.description.as_deref(),
    )?;
    let tags_json = payload
        .tags
        .map(|t| serde_json::to_string(&t).unwrap_or_else(|_| "[]".to_string()));

    let patch = if payload.reset_meta && existing.voice_type == "preset" {
        let model_opt = existing
            .source_model_id
            .as_deref()
            .and_then(|mid| models_by_id.get(mid));
        let raw_vid = existing.preset_voice_id.as_deref().unwrap_or(&existing.id);
        let default_opt = if let Some(model) = model_opt {
            let (_, defaults) = discover_model_voices(model, &cfg, Some(&state.pool)).await;
            defaults.into_iter().find(|v| v.id == raw_vid)
        } else {
            None
        };
        if let Some(def) = default_opt {
            VoiceProfilePatch {
                name: Some(def.name),
                language: Some(def.language),
                description: Some(def.description),
                default_model_id: payload.default_model_id,
                design_prompt: payload.design_prompt,
                tags_json,
                gender: Some(def.gender),
                age: Some(def.age),
                accent: Some(def.accent),
                style: Some(def.style),
                favorite: payload.favorite,
                is_default: payload.is_default,
                is_customized: Some(false),
            }
        } else {
            VoiceProfilePatch {
                default_model_id: payload.default_model_id,
                design_prompt: payload.design_prompt,
                tags_json,
                favorite: payload.favorite,
                is_default: payload.is_default,
                is_customized: Some(false),
                ..Default::default()
            }
        }
    } else {
        let name_edit = validated.name.filter(|n| !n.is_empty());
        let has_meta_edit = name_edit.is_some()
            || validated.language.is_some()
            || validated.description.is_some()
            || validated.gender.is_some()
            || validated.age.is_some()
            || validated.accent.is_some()
            || validated.style.is_some();
        let is_customized = if existing.voice_type == "preset" && has_meta_edit {
            Some(true)
        } else {
            None
        };
        VoiceProfilePatch {
            name: name_edit,
            language: validated.language,
            description: validated.description,
            default_model_id: payload.default_model_id,
            design_prompt: payload.design_prompt,
            tags_json,
            gender: validated.gender,
            age: validated.age,
            accent: validated.accent,
            style: validated.style,
            favorite: payload.favorite,
            is_default: payload.is_default,
            is_customized,
        }
    };

    let updated = state
        .db
        .update_voice_profile(&voice_id, patch)
        .await?
        .ok_or_else(|| AppError::NotFound("Voice profile not found".into()))?;
    Ok(Json(serialize_voice(&state, updated, &models_by_id, &cfg).await?))
}

async fn delete_voice(
    AxumPath(voice_id): AxumPath<String>,
    State(state): State<Arc<AppState>>,
) -> Result<Json<Value>, AppError> {
    let samples = state.db.list_voice_samples(&voice_id).await?;
    let deleted = state.db.delete_voice_profile(&voice_id).await?;
    if !deleted {
        return Err(AppError::NotFound("Voice profile not found".into()));
    }
    for sample in samples {
        let _ = fs::remove_file(sample.audio_path);
    }
    Ok(Json(json!({ "deleted": true, "id": voice_id })))
}

async fn upload_sample(
    AxumPath(voice_id): AxumPath<String>,
    State(state): State<Arc<AppState>>,
    mut multipart: Multipart,
) -> Result<Json<Value>, AppError> {
    if state.db.get_voice_profile(&voice_id).await?.is_none() {
        return Err(AppError::NotFound("Voice profile not found".into()));
    }

    let mut file_bytes: Option<Vec<u8>> = None;
    let mut orig_name = "sample.wav".to_string();
    let mut transcript = String::new();

    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| AppError::BadRequest(format!("invalid multipart form: {e}")))?
    {
        match field.name() {
            Some("file") => {
                if let Some(name) = field.file_name() {
                    orig_name = Path::new(name)
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("sample.wav")
                        .to_string();
                }
                let data = field
                    .bytes()
                    .await
                    .map_err(|e| AppError::BadRequest(format!("failed to read upload: {e}")))?;
                file_bytes = Some(data.to_vec());
            }
            Some("transcript") => {
                if let Ok(text) = field.text().await {
                    transcript = text;
                }
            }
            _ => {}
        }
    }

    let bytes = file_bytes.ok_or_else(|| AppError::BadRequest("missing 'file' field".into()))?;
    let ext = Path::new(&orig_name)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("wav")
        .to_ascii_lowercase();
    let filename = format!(
        "sample_{}.{}",
        &Uuid::new_v4().simple().to_string()[..12],
        ext
    );
    let voices_dir = state.settings.read().await.voices_dir();
    fs::create_dir_all(&voices_dir)?;
    let target = voices_dir.join(&filename);
    fs::write(&target, &bytes)?;

    let duration_sec = wav_meta(&target).map(|(_, d)| d).unwrap_or(0.0);
    let sample = state
        .db
        .insert_voice_sample(&voice_id, &target.to_string_lossy(), transcript.trim(), duration_sec)
        .await?;

    Ok(Json(json!({
        "id": sample.id,
        "voice_id": sample.voice_id,
        "filename": filename,
        "audio_url": format!("/api/v1/voices/samples/{filename}"),
        "transcript": sample.transcript,
        "duration_sec": sample.duration_sec,
    })))
}

async fn update_sample(
    AxumPath((voice_id, sample_id)): AxumPath<(String, String)>,
    State(state): State<Arc<AppState>>,
    Json(payload): Json<UpdateSampleRequest>,
) -> Result<Json<Value>, AppError> {
    let updated = state
        .db
        .update_voice_sample_transcript(&voice_id, &sample_id, payload.transcript.trim())
        .await?
        .ok_or_else(|| AppError::NotFound("Voice sample not found".into()))?;
    let filename = Path::new(&updated.audio_path)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_string();
    Ok(Json(json!({
        "id": updated.id,
        "voice_id": updated.voice_id,
        "filename": filename,
        "audio_url": format!("/api/v1/voices/samples/{filename}"),
        "transcript": updated.transcript,
        "duration_sec": updated.duration_sec,
    })))
}

async fn delete_sample(
    AxumPath((voice_id, sample_id)): AxumPath<(String, String)>,
    State(state): State<Arc<AppState>>,
) -> Result<Json<Value>, AppError> {
    let path = state
        .db
        .delete_voice_sample(&voice_id, &sample_id)
        .await?
        .ok_or_else(|| AppError::NotFound("Voice sample not found".into()))?;
    let _ = fs::remove_file(path);
    Ok(Json(json!({ "deleted": true, "id": sample_id })))
}

fn audio_mime(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("wav") => "audio/wav",
        Some("mp3") => "audio/mpeg",
        Some("flac") => "audio/flac",
        Some("m4a" | "mp4") => "audio/mp4",
        Some("ogg" | "opus") => "audio/ogg",
        _ => "application/octet-stream",
    }
}

async fn serve_sample(
    AxumPath(filename): AxumPath<String>,
    State(state): State<Arc<AppState>>,
) -> Result<Response, AppError> {
    let root = state
        .settings
        .read()
        .await
        .voices_dir()
        .canonicalize()
        .map_err(|_| AppError::NotFound("Sample file not found".into()))?;
    let safe_name = Path::new(&filename)
        .file_name()
        .ok_or_else(|| AppError::NotFound("Sample file not found".into()))?;
    let target = root
        .join(safe_name)
        .canonicalize()
        .map_err(|_| AppError::NotFound("Sample file not found".into()))?;
    if target.parent() != Some(root.as_path()) || !target.is_file() {
        return Err(AppError::NotFound("Sample file not found".into()));
    }
    let bytes = fs::read(&target)?;
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, audio_mime(&target))
        .body(Body::from(bytes))
        .map_err(|e| AppError::Internal(e.to_string()))
}
