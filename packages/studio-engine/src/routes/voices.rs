//! Voice profile and reference sample management routes (`/api/v1/voices`).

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

use crate::db::{NewVoiceProfile, VoiceProfilePatch, VoiceProfileRow};
use crate::error::AppError;
use crate::media::wav_meta;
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
}

#[derive(Debug, Deserialize)]
struct UpdateSampleRequest {
    transcript: String,
}

async fn serialize_voice(state: &AppState, row: VoiceProfileRow) -> Result<Value, AppError> {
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
    Ok(json!({
        "id": row.id,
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
    }))
}

async fn list_voices(
    Query(query): Query<VoicesQuery>,
    State(state): State<Arc<AppState>>,
) -> Result<Json<Value>, AppError> {
    let rows = state
        .db
        .list_voice_profiles(query.voice_type.as_deref(), query.model_id.as_deref())
        .await?;
    let mut voices = Vec::with_capacity(rows.len());
    for row in rows {
        voices.push(serialize_voice(&state, row).await?);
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
    Ok(Json(serialize_voice(&state, row).await?))
}

async fn update_voice(
    AxumPath(voice_id): AxumPath<String>,
    State(state): State<Arc<AppState>>,
    Json(payload): Json<UpdateVoiceRequest>,
) -> Result<Json<Value>, AppError> {
    let tags_json = payload
        .tags
        .map(|t| serde_json::to_string(&t).unwrap_or_else(|_| "[]".to_string()));
    let updated = state
        .db
        .update_voice_profile(
            &voice_id,
            VoiceProfilePatch {
                name: payload.name.map(|s| s.trim().to_string()),
                language: payload.language,
                description: payload.description,
                default_model_id: payload.default_model_id,
                design_prompt: payload.design_prompt,
                tags_json,
                gender: payload.gender,
                age: payload.age,
                accent: payload.accent,
                style: payload.style,
                favorite: payload.favorite,
                is_default: payload.is_default,
            },
        )
        .await?
        .ok_or_else(|| AppError::NotFound("Voice profile not found".into()))?;
    Ok(Json(serialize_voice(&state, updated).await?))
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
