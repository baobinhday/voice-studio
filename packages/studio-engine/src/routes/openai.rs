// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
//! OpenAI-compatible audio endpoints (`/v1/models`, `/v1/audio/voices`, `/v1/audio/speech`, `/v1/audio/transcriptions`).

use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use axum::body::{Body, Bytes};
use axum::extract::{Multipart, Query, State};
use axum::http::{StatusCode, header};
use axum::response::Response;
use axum::routing::{get, post};
use axum::{Json, Router};
use chrono::DateTime;
use futures_util::stream;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc::unbounded_channel;
use uuid::Uuid;

use crate::error::AppError;
use crate::inference::{SttPipelineRequest, TtsPipelineRequest, run_stt_pipeline, run_tts_pipeline};
use crate::media::{
    TranscriptSegment, convert_wav_to_format, format_segments_as_srt, format_segments_as_vtt,
};
use crate::model_voices::sync_model_preset_voices;
use crate::pcm_stream::streaming_wav_header;
use crate::routes::voices::{
    collect_loaded_model_ids, serialize_voice_enriched, sync_all_tts_presets_if_needed,
};
use crate::state::AppState;
use crate::workers::load_driver_registry;

/// Register OpenAI-compatible `/v1/*` routes.
pub fn router() -> Router<Arc<AppState>> {
    Router::new()
        .route("/v1/models", get(list_models))
        .route("/v1/audio/voices", get(list_voices))
        .route("/v1/audio/speech", post(audio_speech))
        .route("/v1/audio/transcriptions", post(audio_transcriptions))
}

#[derive(Debug, Deserialize, Default)]
struct VoicesQuery {
    model: Option<String>,
    #[serde(rename = "type", default = "default_voice_type")]
    voice_type: String,
}

fn default_voice_type() -> String {
    "all".to_string()
}

#[derive(Debug, Deserialize)]
struct OpenAiSpeechRequest {
    model: Option<String>,
    input: String,
    voice: Option<String>,
    #[serde(default = "default_format")]
    response_format: String,
    #[serde(default = "default_speed")]
    speed: f32,
    /// Send `wav`/`pcm` audio while it is generated. Other formats are always sent complete.
    #[serde(default)]
    stream: bool,
    /// Keep the audio file and list it in the history. When `false`, only the response has the audio.
    #[serde(default = "default_save_history")]
    save_history: bool,
}

const fn default_save_history() -> bool {
    true
}

fn default_format() -> String {
    "mp3".to_string()
}

const fn default_speed() -> f32 {
    1.0
}

fn mime_for_format(fmt: &str) -> &'static str {
    match fmt {
        "mp3" => "audio/mpeg",
        "opus" => "audio/opus",
        "aac" => "audio/aac",
        "flac" => "audio/flac",
        "wav" => "audio/wav",
        _ => "application/octet-stream",
    }
}

async fn list_models(State(state): State<Arc<AppState>>) -> Result<Json<Value>, AppError> {
    let rows = state.db.list_models().await?;
    let data: Vec<Value> = rows
        .into_iter()
        .map(|m| {
            let created = DateTime::parse_from_rfc3339(&m.created_at)
                .map(|dt| dt.timestamp())
                .unwrap_or(0);
            json!({
                "id": m.hf_repo_id,
                "object": "model",
                "created": created,
                "owned_by": "voice-studio",
                "task_type": m.task_type,
                "driver_id": m.driver_id,
            })
        })
        .collect();
    Ok(Json(json!({ "object": "list", "data": data })))
}

async fn list_voices(
    Query(query): Query<VoicesQuery>,
    State(state): State<Arc<AppState>>,
) -> Result<Json<Value>, AppError> {
    let cfg = state.settings.read().await.clone();
    sync_all_tts_presets_if_needed(&state, &cfg, Some(query.voice_type.as_str())).await?;

    let model_ref = query.model.as_deref().map(str::trim).filter(|s| !s.is_empty());
    let model = match model_ref {
        Some(r) => match state.db.get_model(r).await? {
            Some(m) => Some(m),
            None => state.db.get_model_by_repo(r).await?,
        },
        None => None,
    };
    let model_id_filter = model
        .as_ref()
        .map(|m| m.id.clone())
        .or_else(|| model_ref.map(str::to_string));

    // Same list as `/api/v1/models/{id}/voices`: saved presets the model no longer offers are left out.
    let current_presets: Option<HashSet<String>> = match &model {
        Some(m) if m.task_type == "tts" && query.voice_type != "cloned" => {
            let (_, synced) =
                sync_model_preset_voices(&state.db, m, &cfg, Some(&state.pool)).await?;
            Some(synced.into_iter().map(|row| row.id).collect())
        }
        _ => None,
    };

    let models = state.db.list_models().await?;
    let registry = load_driver_registry(&cfg);
    let loaded_ids = collect_loaded_model_ids(&state).await;
    let mut rows = state
        .db
        .list_voice_profiles(Some(&query.voice_type), model_id_filter.as_deref())
        .await?;
    if let Some(current) = &current_presets {
        rows.retain(|row| row.voice_type != "preset" || current.contains(&row.id));
    }
    let mut items = Vec::with_capacity(rows.len());
    for p in rows {
        items.push(
            serialize_voice_enriched(
                &state,
                p,
                &models,
                &registry,
                &loaded_ids,
                &cfg,
                model_id_filter.as_deref(),
            )
            .await?,
        );
    }
    Ok(Json(json!({
        "object": "list",
        "voices": items,
        "data": items,
    })))
}

async fn audio_speech(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<OpenAiSpeechRequest>,
) -> Result<Response, AppError> {
    let fmt = payload.response_format.trim().to_ascii_lowercase();
    if !matches!(fmt.as_str(), "mp3" | "opus" | "aac" | "flac" | "wav" | "pcm") {
        return Err(AppError::BadRequest(format!(
            "unsupported response_format: {fmt}"
        )));
    }
    let request = TtsPipelineRequest {
        model_id_or_repo: payload.model,
        text: payload.input,
        voice_id_or_name: payload.voice,
        speed: payload.speed.clamp(0.5, 2.0),
        language: None,
        extra_params: json!({}),
        priority: 1,
        record_history: payload.save_history,
        pcm_tx: None,
    };
    if payload.stream
        && matches!(fmt.as_str(), "wav" | "pcm")
        && state.settings.read().await.tts_streaming
    {
        return stream_speech(state, request, &fmt).await;
    }
    let mime = mime_for_format(&fmt);
    // A separate task, so an unsaved file is still deleted when the client disconnects.
    let bytes = tokio::spawn(async move {
        let save = request.record_history;
        let res = run_tts_pipeline(state.clone(), request).await?;
        let wav_path = pipeline_audio_path(&res)?;
        let bytes = read_as_format(&state, wav_path, &fmt).await;
        if !save {
            let _ = fs::remove_file(wav_path);
        }
        bytes
    })
    .await
    .map_err(|e| AppError::Internal(e.to_string()))??;

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, mime)
        .body(Body::from(bytes))
        .map_err(|e| AppError::Internal(e.to_string()))
}

fn pipeline_audio_path(res: &Value) -> Result<&Path, AppError> {
    res.get("audio_path")
        .and_then(Value::as_str)
        .map(Path::new)
        .ok_or_else(|| AppError::Internal("TTS pipeline did not return audio_path".into()))
}

async fn read_as_format(state: &AppState, wav_path: &Path, fmt: &str) -> Result<Vec<u8>, AppError> {
    if fmt == "wav" {
        return Ok(fs::read(wav_path)?);
    }
    let outputs_dir = state.settings.read().await.outputs_dir();
    let converted = outputs_dir.join(format!(
        ".openai_{}.{}",
        &Uuid::new_v4().simple().to_string()[..10],
        fmt
    ));
    let conv_res = convert_wav_to_format(wav_path, fmt, &converted).await;
    let data = conv_res.and_then(|()| fs::read(&converted).map_err(AppError::from));
    let _ = fs::remove_file(&converted);
    data
}

/// Answer with audio as the pipeline produces it.
///
/// Waits for the first audio so failures before that still get a proper error status. A later
/// failure aborts the response body.
async fn stream_speech(
    state: Arc<AppState>,
    mut request: TtsPipelineRequest,
    fmt: &str,
) -> Result<Response, AppError> {
    let (tx, mut rx) = unbounded_channel();
    request.pcm_tx = Some(tx);
    let job = tokio::spawn(async move {
        let save = request.record_history;
        let res = run_tts_pipeline(state, request).await?;
        if !save {
            let _ = fs::remove_file(pipeline_audio_path(&res)?);
        }
        Ok::<_, AppError>(())
    });

    let Some(first) = rx.recv().await else {
        job.await.map_err(|e| AppError::Internal(e.to_string()))??;
        return Err(AppError::Internal("TTS produced no audio".into()));
    };
    let mut head = if fmt == "wav" {
        streaming_wav_header(first.sample_rate, first.channels)
    } else {
        Vec::new()
    };
    head.extend(first.data);

    let rest = stream::unfold(Some((rx, job)), |live| async move {
        let (mut rx, job) = live?;
        if let Some(chunk) = rx.recv().await {
            return Some((Ok(Bytes::from(chunk.data)), Some((rx, job))));
        }
        let error = match job.await {
            Ok(Ok(())) => return None,
            Ok(Err(err)) => err.to_string(),
            Err(err) => err.to_string(),
        };
        Some((Err(std::io::Error::other(error)), None))
    });
    let body = stream::StreamExt::chain(stream::iter([Ok(Bytes::from(head))]), rest);

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, mime_for_format(fmt))
        .header("x-sample-rate", first.sample_rate)
        .body(Body::from_stream(body))
        .map_err(|e| AppError::Internal(e.to_string()))
}

async fn audio_transcriptions(
    State(state): State<Arc<AppState>>,
    mut multipart: Multipart,
) -> Result<Response, AppError> {
    let mut file_bytes: Option<Vec<u8>> = None;
    let mut safe_name = "audio.wav".to_string();
    let mut model: Option<String> = None;
    let mut language: Option<String> = None;
    let mut response_format = "json".to_string();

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
            Some("model") => {
                model = field.text().await.ok().filter(|s| !s.trim().is_empty());
            }
            Some("language") => {
                language = field.text().await.ok().filter(|s| !s.trim().is_empty());
            }
            Some("response_format") => {
                if let Ok(fmt) = field.text().await {
                    response_format = fmt;
                }
            }
            _ => {}
        }
    }

    let bytes = file_bytes.ok_or_else(|| AppError::BadRequest("missing 'file' field".into()))?;
    let outputs_dir = state.settings.read().await.outputs_dir();
    fs::create_dir_all(&outputs_dir)?;
    let temp_audio = outputs_dir.join(format!(
        "oa_stt_{}_{}",
        &Uuid::new_v4().simple().to_string()[..12],
        safe_name
    ));
    fs::write(&temp_audio, &bytes)?;

    let res = run_stt_pipeline(
        state,
        SttPipelineRequest {
            model_id_or_repo: model,
            audio_path: temp_audio.clone(),
            language,
            task: "transcribe".to_string(),
            priority: 0,
        },
    )
    .await;
    let _ = fs::remove_file(&temp_audio);
    let raw = res?;

    let fmt = response_format.trim().to_ascii_lowercase();
    let text = raw.get("text").and_then(Value::as_str).unwrap_or("");
    let segments: Vec<TranscriptSegment> = raw
        .get("segments")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|s| serde_json::from_value::<TranscriptSegment>(s.clone()).ok())
        .collect();

    let (content_type, body_text) = match fmt.as_str() {
        "text" => ("text/plain; charset=utf-8", text.to_string()),
        "srt" => ("text/plain; charset=utf-8", format_segments_as_srt(&segments)),
        "vtt" => ("text/plain; charset=utf-8", format_segments_as_vtt(&segments)),
        "verbose_json" => (
            "application/json",
            json!({
                "text": text,
                "language": raw.get("language").cloned().unwrap_or(Value::Null),
                "segments": segments,
            })
            .to_string(),
        ),
        _ => ("application/json", json!({ "text": text }).to_string()),
    };

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, content_type)
        .body(Body::from(body_text))
        .map_err(|e| AppError::Internal(e.to_string()))
}
