// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
//! Inference routes (`/api/v1/tts/generate`, `/api/v1/stt/transcribe*`, `/api/v1/generations`, `/api/v1/outputs/*`).

use std::collections::HashSet;
use std::fs;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;

use axum::body::Body;
use axum::extract::{ConnectInfo, Multipart, Path as AxumPath, Query, State};
use axum::http::{Extensions, StatusCode, header};
use axum::response::Response;
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};
use uuid::Uuid;

use crate::config::expand_tilde;
use crate::error::AppError;
use crate::inference::{SttPipelineRequest, TtsPipelineRequest, run_stt_pipeline, run_tts_pipeline};
use crate::media::{
    CANONICAL_DELIVERY_TAGS, CANONICAL_SOUND_TAGS, STT_MEDIA_EXTENSIONS, TranscriptSegment,
    delivery_instructions_map, format_segments_as_srt, format_segments_as_vtt,
    resolve_model_supported_tags,
};
use crate::security::is_loopback_ip;
use crate::state::AppState;
use crate::uploads::resolve_video_upload;
use crate::workers::load_driver_registry;

/// Register TTS, STT, generation history, and output file serving routes.
pub fn router() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/v1/tts/generate", post(generate_tts))
        .route("/api/v1/tts/tags", get(list_tts_tags))
        .route("/api/v1/stt/transcribe", post(transcribe_stt))
        .route("/api/v1/stt/transcribe-path", post(transcribe_stt_local_path))
        .route("/api/v1/generations", get(list_generations))
        .route("/api/v1/generations/{gen_id}", delete(delete_generation))
        .route("/api/v1/outputs/{filename}", get(serve_output))
}

#[derive(Debug, Deserialize)]
struct TtsGenerateRequest {
    model_id: String,
    text: String,
    voice_id: Option<String>,
    #[serde(default = "default_speed")]
    speed: f32,
    language: Option<String>,
    #[serde(default = "default_extra")]
    extra_params: Value,
}

const fn default_speed() -> f32 {
    1.0
}

fn default_extra() -> Value {
    json!({})
}

#[derive(Debug, Deserialize)]
struct SttTranscribePathRequest {
    file_path: String,
    model_id: Option<String>,
    language: Option<String>,
    #[serde(default = "default_stt_task")]
    task: String,
}

fn default_stt_task() -> String {
    "transcribe".to_string()
}

fn normalize_stt_params(language: Option<String>, task: &str) -> Result<(Option<String>, String), AppError> {
    let normalized_task = task.trim().to_ascii_lowercase();
    if !matches!(normalized_task.as_str(), "transcribe" | "translate") {
        return Err(AppError::BadRequest(
            "task must be 'transcribe' or 'translate'".into(),
        ));
    }
    let normalized_lang = language
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty() && !l.eq_ignore_ascii_case("auto"));
    Ok((normalized_lang, normalized_task))
}

fn format_stt_response(mut raw: Value) -> Value {
    let segments: Vec<TranscriptSegment> = raw
        .get("segments")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|s| serde_json::from_value::<TranscriptSegment>(s.clone()).ok())
        .collect();
    let srt = format_segments_as_srt(&segments);
    let vtt = format_segments_as_vtt(&segments);
    if let Some(obj) = raw.as_object_mut() {
        obj.insert("srt".to_string(), json!(srt));
        obj.insert("vtt".to_string(), json!(vtt));
    }
    raw
}

#[derive(Debug, Deserialize)]
struct TtsTagsQuery {
    model_id: Option<String>,
}

async fn list_tts_tags(
    Query(query): Query<TtsTagsQuery>,
    State(state): State<Arc<AppState>>,
) -> Result<Json<Value>, AppError> {
    let cfg = state.settings.read().await.clone();
    let registry = load_driver_registry(&cfg);
    let pool_status = state.pool.status().await;
    let loaded_ids: HashSet<String> = pool_status
        .get("slots")
        .and_then(Value::as_object)
        .into_iter()
        .flat_map(|m| m.values())
        .filter_map(|slot| slot.get("model_id").and_then(Value::as_str).map(str::to_string))
        .collect();
    let filter_ref = query
        .model_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let rows = state.db.list_models().await?;
    let models: Vec<Value> = rows
        .into_iter()
        .filter(|m| m.task_type.eq_ignore_ascii_case("tts"))
        .filter(|m| {
            filter_ref.is_none_or(|f| {
                m.id.eq_ignore_ascii_case(f) || m.hf_repo_id.eq_ignore_ascii_case(f)
            })
        })
        .map(|m| {
            let driver_emotions: Vec<String> = registry
                .get(&m.driver_id)
                .map(|d| d.manifest.capabilities.emotions.clone())
                .unwrap_or_default();
            let supported_tags = resolve_model_supported_tags(
                &m.hf_repo_id,
                &m.driver_id,
                &m.task_type,
                &driver_emotions,
            );
            json!({
                "id": m.id,
                "hf_repo_id": m.hf_repo_id,
                "driver_id": m.driver_id,
                "loaded": loaded_ids.contains(&m.id),
                "supported_tags": supported_tags,
            })
        })
        .collect();

    Ok(Json(json!({
        "canonical": {
            "sounds": CANONICAL_SOUND_TAGS,
            "delivery": CANONICAL_DELIVERY_TAGS,
            "pause": {
                "example": "[pause 0.5s]",
                "min_sec": 0.0,
                "max_sec": 10.0,
            },
        },
        "delivery_instructions": delivery_instructions_map(),
        "models": models,
    })))
}

async fn generate_tts(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<TtsGenerateRequest>,
) -> Result<Json<Value>, AppError> {
    if !(0.5..=2.0).contains(&payload.speed) {
        return Err(AppError::BadRequest("speed must be between 0.5 and 2.0".into()));
    }
    let res = run_tts_pipeline(
        state,
        TtsPipelineRequest {
            model_id_or_repo: Some(payload.model_id),
            text: payload.text,
            voice_id_or_name: payload.voice_id,
            speed: payload.speed,
            language: payload.language,
            extra_params: payload.extra_params,
            priority: 1,
            record_history: true,
            pcm_tx: None,
        },
    )
    .await?;
    Ok(Json(res))
}

async fn transcribe_stt(
    State(state): State<Arc<AppState>>,
    mut multipart: Multipart,
) -> Result<Json<Value>, AppError> {
    let mut file_bytes: Option<Vec<u8>> = None;
    let mut safe_name = "audio.wav".to_string();
    let mut model_id: Option<String> = None;
    let mut language: Option<String> = None;
    let mut task = "transcribe".to_string();
    let mut video_upload_id: Option<String> = None;

    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| AppError::BadRequest(format!("invalid multipart form: {e}")))?
    {
        match field.name() {
            Some("file") => {
                if let Some(name) = field.file_name() {
                    safe_name = Path::new(name)
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("audio.wav")
                        .to_string();
                }
                let data = field
                    .bytes()
                    .await
                    .map_err(|e| AppError::BadRequest(format!("failed to read upload: {e}")))?;
                file_bytes = Some(data.to_vec());
            }
            Some("model_id") => {
                model_id = field.text().await.ok().filter(|s| !s.trim().is_empty());
            }
            Some("language") => {
                language = field.text().await.ok();
            }
            Some("task") => {
                if let Ok(t) = field.text().await {
                    task = t;
                }
            }
            Some("video_upload_id") => {
                video_upload_id = field.text().await.ok().filter(|s| !s.trim().is_empty());
            }
            _ => {}
        }
    }

    let (norm_lang, norm_task) = normalize_stt_params(language, &task)?;
    if let Some(upload_id) = video_upload_id {
        if file_bytes.is_some() {
            return Err(AppError::BadRequest(
                "Provide either file or video_upload_id, not both".into(),
            ));
        }
        let uploads_dir = state.settings.read().await.uploads_dir();
        let audio_path = resolve_video_upload(&uploads_dir, upload_id.trim())?;
        let res = run_stt_pipeline(
            state,
            SttPipelineRequest {
                model_id_or_repo: model_id,
                audio_path,
                language: norm_lang,
                task: norm_task,
                priority: 1,
            },
        )
        .await?;
        return Ok(Json(format_stt_response(res)));
    }

    let bytes = file_bytes.ok_or_else(|| AppError::BadRequest("missing 'file' field".into()))?;
    let outputs_dir = state.settings.read().await.outputs_dir();
    fs::create_dir_all(&outputs_dir)?;
    let temp_audio = outputs_dir.join(format!(
        "stt_{}_{}",
        &Uuid::new_v4().simple().to_string()[..12],
        safe_name
    ));
    fs::write(&temp_audio, &bytes)?;

    let res = run_stt_pipeline(
        state,
        SttPipelineRequest {
            model_id_or_repo: model_id,
            audio_path: temp_audio.clone(),
            language: norm_lang,
            task: norm_task,
            priority: 1,
        },
    )
    .await;
    let _ = fs::remove_file(&temp_audio);
    Ok(Json(format_stt_response(res?)))
}

async fn transcribe_stt_local_path(
    extensions: Extensions,
    State(state): State<Arc<AppState>>,
    Json(payload): Json<SttTranscribePathRequest>,
) -> Result<Json<Value>, AppError> {
    if let Some(ConnectInfo(addr)) = extensions.get::<ConnectInfo<SocketAddr>>()
        && !is_loopback_ip(addr.ip())
    {
        return Err(AppError::Forbidden(
            "Local file path transcription is only permitted from localhost".into(),
        ));
    }

    let (norm_lang, norm_task) = normalize_stt_params(payload.language, &payload.task)?;
    let target = expand_tilde(payload.file_path.trim())
        .canonicalize()
        .map_err(|_| AppError::NotFound("Media file not found".into()))?;
    if !target.is_file() {
        return Err(AppError::NotFound("Media file not found".into()));
    }
    let ext = target
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    if !STT_MEDIA_EXTENSIONS.contains(&ext.as_str()) {
        return Err(AppError::BadRequest(
            "Unsupported audio/video file extension".into(),
        ));
    }

    let raw = run_stt_pipeline(
        state,
        SttPipelineRequest {
            model_id_or_repo: payload.model_id,
            audio_path: target,
            language: norm_lang,
            task: norm_task,
            priority: 1,
        },
    )
    .await?;
    Ok(Json(format_stt_response(raw)))
}

async fn list_generations(State(state): State<Arc<AppState>>) -> Result<Json<Value>, AppError> {
    let rows = state.db.list_generations(50).await?;
    let generations: Vec<Value> = rows
        .into_iter()
        .map(|g| {
            let filename = Path::new(&g.audio_path)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_string();
            json!({
                "id": g.id,
                "model_id": g.model_id,
                "voice_id": g.voice_id,
                "text_input": g.text_input,
                "filename": filename,
                "audio_url": format!("/api/v1/outputs/{filename}"),
                "sample_rate": g.sample_rate,
                "duration_sec": g.duration_sec,
                "created_at": g.created_at,
            })
        })
        .collect();
    Ok(Json(json!({ "generations": generations })))
}

async fn delete_generation(
    AxumPath(gen_id): AxumPath<String>,
    State(state): State<Arc<AppState>>,
) -> Result<Json<Value>, AppError> {
    let audio_path = state
        .db
        .delete_generation(&gen_id)
        .await?
        .ok_or_else(|| AppError::NotFound("Generation not found".into()))?;
    let _ = fs::remove_file(audio_path);
    Ok(Json(json!({ "deleted": true, "id": gen_id })))
}

fn output_mime_type(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("wav") => "audio/wav",
        Some("mp3") => "audio/mpeg",
        Some("flac") => "audio/flac",
        Some("m4b") => "audio/mp4",
        Some("mp4") => "video/mp4",
        Some("zip") => "application/zip",
        _ => "application/octet-stream",
    }
}

async fn serve_output(
    AxumPath(filename): AxumPath<String>,
    State(state): State<Arc<AppState>>,
) -> Result<Response, AppError> {
    let root = state
        .settings
        .read()
        .await
        .outputs_dir()
        .canonicalize()
        .map_err(|_| AppError::NotFound("Output file not found".into()))?;
    let safe_name = Path::new(&filename)
        .file_name()
        .ok_or_else(|| AppError::NotFound("Output file not found".into()))?;
    let target = root
        .join(safe_name)
        .canonicalize()
        .map_err(|_| AppError::NotFound("Output file not found".into()))?;
    if target.parent() != Some(root.as_path()) || !target.is_file() {
        return Err(AppError::NotFound("Output file not found".into()));
    }
    let bytes = fs::read(&target)?;
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, output_mime_type(&target))
        .body(Body::from(bytes))
        .map_err(|e| AppError::Internal(e.to_string()))
}
