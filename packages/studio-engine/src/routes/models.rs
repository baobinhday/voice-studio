// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
//! Installed model management and preset voice routes (`/api/v1/models`).

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::body::Body;
use axum::extract::{Path as AxumPath, Query, State};
use axum::http::{StatusCode, header};
use axum::response::Response;
use axum::routing::{delete, get, patch, post, put};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};
use uuid::Uuid;

use crate::config::Settings;
use crate::db::{ModelRow, NewVoiceProfile, VoiceProfilePatch};
use crate::error::AppError;
use crate::hf::catalog::{
    compute_model_dependents, detect_native_runtime_hint, get_model_capabilities,
    get_model_estimated_ram_bytes, get_model_requires_tasks,
};
use crate::routes::hf::invalidate_model_updates_cache;
use crate::inference::{
    SynthesizeWavParams, acquire_driver_worker, resolve_driver, synthesize_to_wav_unlocked,
};
use crate::media::{resolve_model_expression_support, resolve_model_supported_tags, wav_meta};
use crate::media_production::{VoiceToneDsp, apply_voice_tone_dsp};
use crate::model_voices::{
    cleanup_model_preview_cache, discover_model_voices, find_bundled_voice_sample,
    is_valid_preview_cache_key, is_vietnamese_model_hint, percent_encode_query,
    preview_sample_text, serialize_model_preset_item, sync_model_preset_voices,
    validate_voice_meta_fields, voice_preview_cache_dir, voice_preview_cache_key,
};
use crate::state::AppState;
use crate::workers::{
    detect_local_model_format, is_format_compatible_with_native_binary, load_driver_registry,
    resolve_effective_native_binary_name,
};

/// Register installed model listing, loading, preset inspection/preview, and deletion routes.
pub fn router() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/v1/models", get(list_models))
        .route(
            "/api/v1/models/voice-previews/{cache_key}",
            get(serve_model_voice_preview),
        )
        .route("/api/v1/models/{model_id}/load", post(load_model))
        .route("/api/v1/models/{model_id}/voices", get(list_model_voices))
        .route("/api/v1/models/{model_id}/default-voice", put(set_default_voice))
        .route(
            "/api/v1/models/{model_id}/voices/meta",
            patch(patch_model_voice_meta),
        )
        .route(
            "/api/v1/models/{model_id}/voices/bundled",
            get(serve_bundled_voice_sample),
        )
        .route(
            "/api/v1/models/{model_id}/voices/preview",
            post(preview_model_preset_voice),
        )
        .route("/api/v1/models/{model_id}", delete(delete_model))
}

#[derive(Debug, Deserialize, Default)]
struct LoadQuery {
    #[serde(rename = "async", default)]
    is_async: bool,
}

#[derive(Debug, Deserialize)]
struct BundledVoiceQuery {
    voice_id: String,
}

#[derive(Debug, Deserialize, Default)]
struct ModelVoicePreviewRequest {
    #[serde(default = "default_voice_id")]
    voice_id: String,
    language: Option<String>,
}

#[derive(Debug, Deserialize)]
struct DefaultVoiceRequest {
    /// `preset:<vid>`, a saved voice ID, or `null` for the model's built-in default.
    voice_id: Option<String>,
}

fn default_voice_id() -> String {
    "__default__".to_string()
}

#[derive(Debug, Deserialize)]
struct ModelVoiceMetaPatchRequest {
    voice_id: String,
    name: Option<String>,
    gender: Option<String>,
    age: Option<String>,
    accent: Option<String>,
    style: Option<String>,
    language: Option<String>,
    description: Option<String>,
    favorite: Option<bool>,
    pitch_semitones: Option<f32>,
    warmth_db: Option<f32>,
    brightness_db: Option<f32>,
    #[serde(default)]
    reset_meta: bool,
}

fn model_requires_reference_audio(
    repo_id: &str,
    driver_id: &str,
    driver_requires_ref: bool,
) -> bool {
    if driver_requires_ref {
        return true;
    }
    let repo_low = repo_id.to_ascii_lowercase();
    if matches!(driver_id, "chatterbox-onnx" | "chatterbox-flash")
        || repo_low.contains("chatterbox-turbo-onnx")
        || repo_low.contains("chatterbox-flash")
    {
        return true;
    }
    if (repo_low.contains("qwen3-tts")
        && repo_low.contains("-base")
        && !repo_low.contains("customvoice")
        && !repo_low.contains("voicedesign"))
        || repo_low.contains("gwen-tts")
    {
        return true;
    }
    driver_id == "cosyvoice"
        && (repo_low.contains("cosyvoice2") || repo_low.contains("cosyvoice3"))
}

async fn list_models(State(state): State<Arc<AppState>>) -> Result<Json<Value>, AppError> {
    let cfg = state.settings.read().await.clone();
    let registry = load_driver_registry(&cfg);
    let rows = state.db.list_models().await?;
    let pool_status = state.pool.status().await;
    let slots = pool_status.get("slots").and_then(Value::as_object);

    let models: Vec<Value> = rows
        .iter()
        .map(|m| {
            let active_slot = slots.and_then(|map| {
                map.values()
                    .find(|s| s.get("model_id").and_then(Value::as_str) == Some(&m.id))
            });
            let loaded = active_slot.is_some();
            let native_runtime = registry
                .get(&m.driver_id)
                .and_then(|d| {
                    let local_path = Path::new(&m.local_path);
                    let dir_opt = local_path.exists().then_some(local_path);
                    resolve_effective_native_binary_name(d, dir_opt)
                })
                .and_then(|bin| {
                    let local_path = Path::new(&m.local_path);
                    if local_path.exists() {
                        let fmt = detect_local_model_format(local_path);
                        if is_format_compatible_with_native_binary(bin, fmt) {
                            let stem = Path::new(bin)
                                .file_name()
                                .and_then(|n| n.to_str())
                                .map(|n| n.strip_suffix(".exe").unwrap_or(n))
                                .unwrap_or("");
                            match stem {
                                "vs-worker-onnx" => Some("onnx"),
                                "vs-worker-gguf" | "vs-worker-vieneu" => Some("gguf"),
                                "vs-worker-whisper" => Some("whisper"),
                                "vs-worker-tinyasr" => Some("tinyasr"),
                                _ => detect_native_runtime_hint(&m.hf_repo_id, &m.driver_id, &[]),
                            }
                        } else {
                            None
                        }
                    } else {
                        detect_native_runtime_hint(&m.hf_repo_id, &m.driver_id, &[])
                    }
                });
            let native_supported = native_runtime.is_some();
            let runtime = active_slot
                .and_then(|s| s.get("runtime").and_then(Value::as_str))
                .map(str::to_string)
                .or_else(|| {
                    Some(if native_supported { "native" } else { "python" }.to_string())
                });
            let metadata: Value =
                serde_json::from_str(&m.metadata_json).unwrap_or_else(|_| json!({}));
            let mut caps: Vec<String> =
                get_model_capabilities(&m.hf_repo_id, &m.driver_id, &m.metadata_json, &registry)
                    .into_iter()
                    .collect();
            caps.sort();
            let requires_tasks = get_model_requires_tasks(&m.hf_repo_id, &m.driver_id);
            let dependents = compute_model_dependents(m, &rows, &registry);
            let estimated_ram_bytes = get_model_estimated_ram_bytes(&m.hf_repo_id, m.size_bytes);
            let driver_emotions: Vec<String> = registry
                .get(&m.driver_id)
                .map(|d| d.manifest.capabilities.emotions.clone())
                .unwrap_or_default();
            let driver_requires_ref = registry
                .get(&m.driver_id)
                .is_some_and(|d| d.manifest.capabilities.requires_reference_audio);
            let requires_reference_audio =
                model_requires_reference_audio(&m.hf_repo_id, &m.driver_id, driver_requires_ref);
            let supported_tags = resolve_model_supported_tags(
                &m.hf_repo_id,
                &m.driver_id,
                &m.task_type,
                &driver_emotions,
            );
            json!({
                "id": m.id,
                "hf_repo_id": m.hf_repo_id,
                "revision_sha": m.revision_sha,
                "task_type": m.task_type,
                "driver_id": m.driver_id,
                "local_path": m.local_path,
                "size_bytes": m.size_bytes,
                "trust_remote_code_approved": m.trust_remote_code_approved,
                "status": m.status,
                "metadata": metadata,
                "created_at": m.created_at,
                "loaded": loaded,
                "runtime": runtime,
                "native_supported": native_supported,
                "native_runtime": native_runtime,
                "estimated_ram_bytes": estimated_ram_bytes,
                "capabilities": caps,
                "requires_reference_audio": requires_reference_audio,
                "supported_tags": supported_tags,
                "requires_tasks": requires_tasks,
                "dependents": dependents,
                "default_voice": m.default_voice,
            })
        })
        .collect();
    Ok(Json(json!({ "models": models })))
}

async fn load_model(
    AxumPath(model_id): AxumPath<String>,
    Query(query): Query<LoadQuery>,
    State(state): State<Arc<AppState>>,
) -> Result<Json<Value>, AppError> {
    let model = state
        .db
        .get_model(&model_id)
        .await?
        .ok_or_else(|| AppError::NotFound("Model not found".into()))?;
    let driver = resolve_driver(&state, &model).await?;

    if query.is_async {
        let st = state.clone();
        let repo_id = model.hf_repo_id.clone();
        let mid = model.id.clone();
        let task_type = model.task_type.clone();
        let job = state
            .queue
            .submit_background(
                "model_load",
                json!({ "model_id": mid, "repo_id": repo_id, "stage": "loading" }),
                Some(format!("load:{mid}")),
                move || async move {
                    let _ = acquire_driver_worker(&st, &model, &driver, &task_type)
                        .await
                        .map_err(|e| e.to_string())?;
                    if task_type == "tts" {
                        let cfg = st.settings.read().await.clone();
                        let _ = sync_model_preset_voices(&st.db, &model, &cfg, Some(&st.pool)).await;
                    }
                    let pool = st.pool.status().await;
                    Ok(json!({ "loaded": true, "model_id": mid, "pool": pool }))
                },
            )
            .await;
        return Ok(Json(json!({
            "status": "loading",
            "loaded": false,
            "job_id": job.id,
            "model_id": model_id,
        })));
    }

    let _ = acquire_driver_worker(&state, &model, &driver, &model.task_type).await?;
    if model.task_type == "tts" {
        let cfg = state.settings.read().await.clone();
        let _ = sync_model_preset_voices(&state.db, &model, &cfg, Some(&state.pool)).await;
    }
    let pool = state.pool.status().await;
    Ok(Json(json!({
        "loaded": true,
        "model_id": model.id,
        "pool": pool,
    })))
}

async fn serve_model_voice_preview(
    AxumPath(cache_key): AxumPath<String>,
    State(state): State<Arc<AppState>>,
) -> Result<Response, AppError> {
    if !is_valid_preview_cache_key(&cache_key) {
        return Err(AppError::BadRequest(
            "Invalid voice preview cache key".into(),
        ));
    }
    let cfg = state.settings.read().await.clone();
    let cache_root = voice_preview_cache_dir(&cfg)
        .canonicalize()
        .map_err(|_| AppError::NotFound("Voice preview not found".into()))?;
    let target = cache_root
        .join(format!("{cache_key}.wav"))
        .canonicalize()
        .map_err(|_| AppError::NotFound("Voice preview not found".into()))?;
    if target.parent() != Some(cache_root.as_path()) || !target.is_file() {
        return Err(AppError::NotFound("Voice preview not found".into()));
    }
    let bytes = fs::read(&target)?;
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "audio/wav")
        .body(Body::from(bytes))
        .map_err(|e| AppError::Internal(e.to_string()))
}

async fn list_model_voices(
    AxumPath(model_id): AxumPath<String>,
    State(state): State<Arc<AppState>>,
) -> Result<Json<Value>, AppError> {
    let model = state
        .db
        .get_model(&model_id)
        .await?
        .ok_or_else(|| AppError::NotFound("Model not found".into()))?;
    let cfg = state.settings.read().await.clone();
    let (source, synced) =
        sync_model_preset_voices(&state.db, &model, &cfg, Some(&state.pool)).await?;
    let registry = load_driver_registry(&cfg);
    let driver_emotions: Vec<String> = registry
        .get(&model.driver_id)
        .map(|d| d.manifest.capabilities.emotions.clone())
        .unwrap_or_default();
    let supported_tags = resolve_model_supported_tags(
        &model.hf_repo_id,
        &model.driver_id,
        &model.task_type,
        &driver_emotions,
    );
    let expression_support = resolve_model_expression_support(
        &model.hf_repo_id,
        &model.driver_id,
        &model.task_type,
        false,
    );
    let voices: Vec<Value> = synced
        .iter()
        .map(|row| {
            let mut item = serialize_model_preset_item(row, &model, &cfg);
            if let Some(obj) = item.as_object_mut() {
                obj.insert("supported_tags".to_string(), json!(supported_tags));
                obj.insert("expression_support".to_string(), json!(expression_support));
            }
            item
        })
        .collect();
    Ok(Json(json!({
        "model_id": model.id,
        "hf_repo_id": model.hf_repo_id,
        "driver_id": model.driver_id,
        "source": source,
        "supported_tags": supported_tags,
        "expression_support": expression_support,
        "default_voice": model.default_voice,
        "voices": voices,
    })))
}

/// Set the voice `model_id` uses when a request names none.
async fn set_default_voice(
    AxumPath(model_id): AxumPath<String>,
    State(state): State<Arc<AppState>>,
    Json(payload): Json<DefaultVoiceRequest>,
) -> Result<Json<Value>, AppError> {
    let model = state
        .db
        .get_model(&model_id)
        .await?
        .ok_or_else(|| AppError::NotFound("Model not found".into()))?;
    if model.task_type != "tts" {
        return Err(AppError::BadRequest(
            "Only text-to-speech models have a default voice".into(),
        ));
    }

    let voice = payload
        .voice_id
        .as_deref()
        .map(str::trim)
        .filter(|v| !v.is_empty());
    if let Some(raw) = voice {
        let cfg = state.settings.read().await.clone();
        if let Some(vid) = raw.strip_prefix("preset:") {
            let (_, presets) =
                sync_model_preset_voices(&state.db, &model, &cfg, Some(&state.pool)).await?;
            if !presets
                .iter()
                .any(|p| p.preset_voice_id.as_deref() == Some(vid))
            {
                return Err(AppError::NotFound(format!("This model has no voice '{vid}'")));
            }
        } else {
            let profile = state
                .db
                .get_voice_profile(raw)
                .await?
                .filter(|p| p.voice_type == "cloned")
                .ok_or_else(|| AppError::NotFound(format!("Saved voice '{raw}' not found")))?;
            let supports_cloning = load_driver_registry(&cfg)
                .get(&model.driver_id)
                .is_some_and(|d| d.manifest.capabilities.voice_cloning);
            if !supports_cloning {
                return Err(AppError::BadRequest(
                    "This model does not support saved voices".into(),
                ));
            }
            if state.db.list_voice_samples(&profile.id).await?.is_empty() {
                return Err(AppError::BadRequest(
                    "Add an audio sample to this voice first".into(),
                ));
            }
        }
    }
    if !state.db.set_model_default_voice(&model.id, voice).await? {
        return Err(AppError::NotFound(
            "The model or voice is no longer available".into(),
        ));
    }
    Ok(Json(json!({ "model_id": model.id, "default_voice": voice })))
}

async fn patch_model_voice_meta(
    AxumPath(model_id): AxumPath<String>,
    State(state): State<Arc<AppState>>,
    Json(payload): Json<ModelVoiceMetaPatchRequest>,
) -> Result<Json<Value>, AppError> {
    let raw_vid = payload.voice_id.trim();
    if raw_vid.is_empty() || raw_vid.len() > 255 {
        return Err(AppError::BadRequest(
            "voice_id must be between 1 and 255 characters".into(),
        ));
    }
    let validated = validate_voice_meta_fields(
        payload.name.as_deref(),
        payload.gender.as_deref(),
        payload.age.as_deref(),
        payload.accent.as_deref(),
        payload.style.as_deref(),
        payload.language.as_deref(),
        payload.description.as_deref(),
    )?;

    let model = state
        .db
        .get_model(&model_id)
        .await?
        .ok_or_else(|| AppError::NotFound("Model not found".into()))?;
    let cfg = state.settings.read().await.clone();
    let (_, synced) = sync_model_preset_voices(&state.db, &model, &cfg, Some(&state.pool)).await?;

    let target = match synced
        .into_iter()
        .find(|r| r.preset_voice_id.as_deref() == Some(raw_vid))
    {
        Some(row) => row,
        None => {
            state
                .db
                .create_voice_profile(NewVoiceProfile {
                    voice_type: "preset",
                    source_model_id: Some(&model.id),
                    preset_voice_id: Some(raw_vid),
                    name: raw_vid,
                    language: "en",
                    description: "",
                    default_model_id: Some(&model.id),
                    design_prompt: None,
                    tags_json: "[]",
                    gender: "",
                    age: "",
                    accent: "",
                    style: "",
                    favorite: false,
                    is_default: false,
                })
                .await?
        }
    };

    let patch = if payload.reset_meta {
        let (_, defaults) = discover_model_voices(&model, &cfg, Some(&state.pool)).await;
        if let Some(def) = defaults.into_iter().find(|v| v.id == raw_vid) {
            VoiceProfilePatch {
                name: Some(def.name),
                gender: Some(def.gender),
                age: Some(def.age),
                accent: Some(def.accent),
                style: Some(def.style),
                language: Some(def.language),
                description: Some(def.description),
                favorite: payload.favorite,
                is_customized: Some(false),
                pitch_semitones: Some(0.0),
                warmth_db: Some(0.0),
                brightness_db: Some(0.0),
                ..Default::default()
            }
        } else {
            VoiceProfilePatch {
                favorite: payload.favorite,
                is_customized: Some(false),
                pitch_semitones: Some(0.0),
                warmth_db: Some(0.0),
                brightness_db: Some(0.0),
                ..Default::default()
            }
        }
    } else {
        let name_edit = validated.name.filter(|n| !n.is_empty());
        let has_meta_edit = name_edit.is_some()
            || validated.gender.is_some()
            || validated.age.is_some()
            || validated.accent.is_some()
            || validated.style.is_some()
            || validated.language.is_some()
            || validated.description.is_some()
            || payload.pitch_semitones.is_some()
            || payload.warmth_db.is_some()
            || payload.brightness_db.is_some();
        VoiceProfilePatch {
            name: name_edit,
            gender: validated.gender,
            age: validated.age,
            accent: validated.accent,
            style: validated.style,
            language: validated.language,
            description: validated.description,
            favorite: payload.favorite,
            is_customized: if has_meta_edit { Some(true) } else { None },
            pitch_semitones: payload.pitch_semitones,
            warmth_db: payload.warmth_db,
            brightness_db: payload.brightness_db,
            ..Default::default()
        }
    };

    let updated = state
        .db
        .update_voice_profile(&target.id, patch)
        .await?
        .ok_or_else(|| AppError::NotFound("Voice profile not found".into()))?;
    Ok(Json(json!({
        "voice": serialize_model_preset_item(&updated, &model, &cfg),
    })))
}

async fn serve_bundled_voice_sample(
    AxumPath(model_id): AxumPath<String>,
    Query(query): Query<BundledVoiceQuery>,
    State(state): State<Arc<AppState>>,
) -> Result<Response, AppError> {
    let model = state
        .db
        .get_model(&model_id)
        .await?
        .ok_or_else(|| AppError::NotFound("Model not found".into()))?;
    let cfg = state.settings.read().await.clone();
    let sample_path = find_bundled_voice_sample(&model, &cfg, &query.voice_id)
        .ok_or_else(|| AppError::NotFound("Bundled voice sample not found".into()))?;
    let bytes = fs::read(&sample_path)?;
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "audio/wav")
        .body(Body::from(bytes))
        .map_err(|e| AppError::Internal(e.to_string()))
}

async fn preview_model_preset_voice(
    AxumPath(model_id): AxumPath<String>,
    State(state): State<Arc<AppState>>,
    Json(payload): Json<ModelVoicePreviewRequest>,
) -> Result<Json<Value>, AppError> {
    let model = state
        .db
        .get_model(&model_id)
        .await?
        .ok_or_else(|| AppError::NotFound("Model not found".into()))?;
    let cfg = state.settings.read().await.clone();

    let mut raw_vid = payload.voice_id.trim().to_string();
    if raw_vid.is_empty() || raw_vid == "__default__" {
        // Audition the default the user set. A saved voice has its own sample to play instead.
        if let Some(vid) = model
            .default_voice
            .as_deref()
            .and_then(|v| v.strip_prefix("preset:"))
        {
            raw_vid = vid.to_string();
        }
    }
    let is_default_voice = raw_vid.is_empty() || raw_vid == "__default__";

    let preset_dsp = if !is_default_voice {
        state
            .db
            .get_preset_voice_profile(&model.id, &raw_vid)
            .await?
            .map(|r| {
                VoiceToneDsp {
                    pitch_semitones: r.pitch_semitones,
                    warmth_db: r.warmth_db,
                    brightness_db: r.brightness_db,
                }
                .clamped()
            })
            .unwrap_or_default()
    } else {
        VoiceToneDsp::default()
    };

    if !is_default_voice
        && let Some(bundled) = find_bundled_voice_sample(&model, &cfg, &raw_vid)
    {
        if preset_dsp.is_neutral() {
            let duration_sec = wav_meta(&bundled).map(|(_, d)| d).unwrap_or(0.0);
            let encoded = percent_encode_query(&raw_vid);
            return Ok(Json(json!({
                "audio_url": format!("/api/v1/models/{}/voices/bundled?voice_id={encoded}", model.id),
                "cached": true,
                "duration_sec": (duration_sec * 1000.0).round() / 1000.0,
                "sample_text": Value::Null,
            })));
        }
        let cache_key = voice_preview_cache_key(
            &model.hf_repo_id,
            Some(&format!("{raw_vid}::dsp:{}", preset_dsp.cache_key())),
        );
        let cache_dir = voice_preview_cache_dir(&cfg);
        fs::create_dir_all(&cache_dir)?;
        let cache_path = cache_dir.join(format!("{cache_key}.wav"));
        let audio_url = format!("/api/v1/models/voice-previews/{cache_key}");
        if !cache_path.is_file() || !fs::metadata(&cache_path).is_ok_and(|m| m.len() > 44) {
            let tmp_path = cache_dir.join(format!(
                ".tmp_{cache_key}_{}.wav",
                &Uuid::new_v4().simple().to_string()[..8]
            ));
            fs::copy(&bundled, &tmp_path)?;
            if let Err(err) = apply_voice_tone_dsp(&tmp_path, preset_dsp).await {
                let _ = fs::remove_file(&tmp_path);
                return Err(err);
            }
            if let Err(err) = fs::rename(&tmp_path, &cache_path) {
                let _ = fs::remove_file(&tmp_path);
                return Err(err.into());
            }
        }
        let duration_sec = wav_meta(&cache_path).map(|(_, d)| d).unwrap_or(0.0);
        return Ok(Json(json!({
            "audio_url": audio_url,
            "cached": true,
            "duration_sec": (duration_sec * 1000.0).round() / 1000.0,
            "sample_text": Value::Null,
        })));
    }

    let mut resolved_lang = payload
        .language
        .as_deref()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase()
        .split('-')
        .next()
        .unwrap_or("")
        .to_string();
    if resolved_lang.is_empty() {
        let (_, discovered) = discover_model_voices(&model, &cfg, Some(&state.pool)).await;
        if !is_default_voice {
            if let Some(m) = discovered.iter().find(|v| v.id == raw_vid) {
                resolved_lang = m.language.clone();
            }
        } else if let Some(def) = discovered
            .iter()
            .find(|v| v.is_default)
            .or_else(|| discovered.first())
        {
            resolved_lang = def.language.clone();
        }
    }
    if resolved_lang.is_empty() {
        resolved_lang = if is_vietnamese_model_hint(&model) {
            "vi"
        } else {
            "en"
        }
        .to_string();
    }
    let sample_text = preview_sample_text(&resolved_lang).to_string();

    let key_vid = if is_default_voice { "__default__" } else { &raw_vid };
    let cache_seed = if preset_dsp.is_neutral() {
        key_vid.to_string()
    } else {
        format!("{key_vid}::dsp:{}", preset_dsp.cache_key())
    };
    let cache_key = voice_preview_cache_key(&model.hf_repo_id, Some(&cache_seed));
    let cache_dir = voice_preview_cache_dir(&cfg);
    fs::create_dir_all(&cache_dir)?;
    let cache_path = cache_dir.join(format!("{cache_key}.wav"));
    let audio_url = format!("/api/v1/models/voice-previews/{cache_key}");

    if cache_path.is_file() && fs::metadata(&cache_path).is_ok_and(|m| m.len() > 44) {
        let duration_sec = wav_meta(&cache_path).map(|(_, d)| d).unwrap_or(0.0);
        return Ok(Json(json!({
            "audio_url": audio_url,
            "cached": true,
            "duration_sec": (duration_sec * 1000.0).round() / 1000.0,
            "sample_text": sample_text,
        })));
    }

    let sample_text_for_resp = sample_text.clone();
    let tmp_path = cache_dir.join(format!(
        ".tmp_{cache_key}_{}.wav",
        &Uuid::new_v4().simple().to_string()[..8]
    ));
    let model_id_str = model.id.clone();
    let voice_ref = if is_default_voice {
        None
    } else {
        Some(format!("preset:{raw_vid}"))
    };
    let st = state.clone();
    let dst = cache_path.clone();
    let tmp_for_job = tmp_path.clone();
    let (_, rx) = state
        .queue
        .submit(
            "voice_preview",
            1,
            json!({ "model_id": model_id_str }),
            move || async move {
                let res = synthesize_to_wav_unlocked(
                    st,
                    SynthesizeWavParams {
                        model_id_or_repo: Some(model_id_str),
                        text: sample_text,
                        voice_id_or_name: voice_ref,
                        speed: 1.0,
                        language: Some(resolved_lang),
                        extra_params: json!({ "lock_default_voice": true }),
                        output_path: tmp_for_job.clone(),
                        record_history: false,
                        job_id: None,
                        report_progress: false,
                        voice_anchor_path: None,
                        pcm_tx: None,
                    },
                )
                .await;
                match res {
                    Ok(outcome) => {
                        if let Err(err) = fs::rename(&tmp_for_job, &dst) {
                            let _ = fs::remove_file(&tmp_for_job);
                            return Err(format!("Failed to persist preview cache: {err}"));
                        }
                        Ok(json!({ "duration_sec": outcome.duration_sec }))
                    }
                    Err(err) => {
                        let _ = fs::remove_file(&tmp_for_job);
                        Err(err.to_string())
                    }
                }
            },
        )
        .await;

    let job_res = rx
        .await
        .map_err(|_| AppError::Internal("Voice preview job channel dropped".into()))?
        .map_err(|msg| AppError::Internal(format!("Voice preview failed: {msg}")))?;
    let duration_sec = job_res
        .get("duration_sec")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);

    Ok(Json(json!({
        "audio_url": audio_url,
        "cached": false,
        "duration_sec": duration_sec,
        "sample_text": sample_text_for_resp,
    })))
}

#[derive(Debug, Default)]
struct ModelDiskCleanupReport {
    deleted_files: bool,
    freed_bytes: u64,
    deleted_venv: bool,
    venv_freed_bytes: u64,
    skipped_external_path: bool,
    deleted_paths: Vec<String>,
    failed_paths: Vec<String>,
    skipped_paths: Vec<String>,
    deleted_companion_repos: Vec<String>,
}

fn driver_companion_repos(driver_id: &str) -> &'static [&'static str] {
    match driver_id.trim().to_ascii_lowercase().as_str() {
        "heartmula" => &["HeartMuLa/HeartMuLaGen", "HeartMuLa/HeartCodec-oss"],
        "orpheus-tts" => &["hubertsiuzdak/snac_24khz"],
        "vieneu-tts" => &["neuphonic/neucodec-onnx-decoder-int8", "neuphonic/neucodec"],
        "dia" => &["descript/dac_44khz"],
        "dia2" => &["kyutai/mimi"],
        "moss-tts" => &["OpenMOSS-Team/MOSS-Audio-Tokenizer-v2"],
        "moss-tts-nano" => &["OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano"],
        _ => &[],
    }
}

fn find_matching_hf_repo_dirs(
    hf_home: &Path,
    repo_id: &str,
    managed_roots: &[PathBuf],
) -> Vec<PathBuf> {
    if !is_safe_repo_component(repo_id) {
        return Vec::new();
    }
    let target_lower = format!("models--{}", repo_id.replace('/', "--")).to_ascii_lowercase();
    let mut matches = Vec::new();
    for base in [hf_home.join("hub"), hf_home.to_path_buf()] {
        let Ok(entries) = fs::read_dir(&base) else {
            continue;
        };
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
            if name == target_lower
                && let Some(canon) = canonicalize_if_strictly_inside(&entry.path(), managed_roots)
            {
                matches.push(canon);
            }
        }
    }
    matches.sort();
    matches.dedup();
    matches
}

fn remove_dir_all_with_retry(path: &Path) -> std::io::Result<()> {
    match fs::remove_dir_all(path) {
        Ok(()) => Ok(()),
        Err(_) => {
            std::thread::sleep(std::time::Duration::from_millis(150));
            fs::remove_dir_all(path)
        }
    }
}

fn dir_disk_bytes(path: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(path) else {
        return 0;
    };
    let mut sum = 0_u64;
    for entry in entries.flatten() {
        let p = entry.path();
        let Ok(meta) = fs::symlink_metadata(&p) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            sum = sum.saturating_add(dir_disk_bytes(&p));
        } else if meta.is_file() {
            sum = sum.saturating_add(meta.len());
        }
    }
    sum
}

fn is_safe_repo_component(value: &str) -> bool {
    let trimmed = value.trim();
    !trimmed.is_empty() && !trimmed.contains("..") && !trimmed.contains('\0')
}

fn is_safe_driver_id(driver_id: &str) -> bool {
    let trimmed = driver_id.trim();
    !trimmed.is_empty()
        && !trimmed.contains("..")
        && !trimmed.contains('/')
        && !trimmed.contains('\\')
        && !trimmed.contains('\0')
}

fn resolve_managed_model_roots(cfg: &Settings) -> Vec<PathBuf> {
    let mut roots = Vec::new();
    for cand in [
        cfg.hf_home.clone(),
        cfg.hf_home.join("hub"),
        cfg.data_dir.join("models"),
    ] {
        if cand.is_dir()
            && let Ok(canon) = fs::canonicalize(&cand)
            && !roots.contains(&canon)
        {
            roots.push(canon);
        }
    }
    roots
}

fn canonicalize_if_strictly_inside(target: &Path, roots: &[PathBuf]) -> Option<PathBuf> {
    let meta = fs::symlink_metadata(target).ok()?;
    if meta.file_type().is_symlink() {
        return None;
    }
    let canon = fs::canonicalize(target).ok()?;
    if roots.iter().any(|r| &canon == r) {
        return None;
    }
    roots
        .iter()
        .any(|r| canon != *r && canon.starts_with(r))
        .then_some(canon)
}

fn hf_repo_root_from_local_path(local_path: &Path) -> Option<PathBuf> {
    let parent = local_path.parent()?;
    if parent.file_name()?.to_str()? != "snapshots" {
        return None;
    }
    let grandparent = parent.parent()?;
    let gp_name = grandparent.file_name()?.to_str()?;
    gp_name
        .starts_with("models--")
        .then(|| grandparent.to_path_buf())
}

fn purge_model_files_on_disk(
    model: &ModelRow,
    remaining_models: &[ModelRow],
    cfg: &Settings,
) -> ModelDiskCleanupReport {
    let mut report = ModelDiskCleanupReport::default();
    let managed_roots = resolve_managed_model_roots(cfg);

    let mut remaining_repos: HashSet<String> = HashSet::new();
    let mut protected_paths: Vec<PathBuf> = Vec::new();
    for other in remaining_models {
        remaining_repos.insert(other.hf_repo_id.to_ascii_lowercase());
        let other_local = Path::new(&other.local_path);
        if let Ok(canon) = fs::canonicalize(other_local) {
            protected_paths.push(canon);
        }
        if let Some(repo_root) = hf_repo_root_from_local_path(other_local)
            && let Ok(canon) = fs::canonicalize(&repo_root)
        {
            protected_paths.push(canon);
        }
        for canon in find_matching_hf_repo_dirs(&cfg.hf_home, &other.hf_repo_id, &managed_roots) {
            protected_paths.push(canon);
        }
    }

    let mut candidates: Vec<PathBuf> = Vec::new();
    if !remaining_repos.contains(&model.hf_repo_id.to_ascii_lowercase()) {
        candidates.extend(find_matching_hf_repo_dirs(
            &cfg.hf_home,
            &model.hf_repo_id,
            &managed_roots,
        ));
    }

    let local = Path::new(&model.local_path);
    if local.exists() {
        let preferred = hf_repo_root_from_local_path(local)
            .and_then(|gp| canonicalize_if_strictly_inside(&gp, &managed_roots));
        let chosen = preferred.or_else(|| canonicalize_if_strictly_inside(local, &managed_roots));
        if let Some(canon) = chosen {
            candidates.push(canon);
        } else {
            report.skipped_external_path = true;
            report.skipped_paths.push(local.to_string_lossy().into_owned());
        }
    }

    candidates.sort();
    candidates.dedup();
    let deduped: Vec<PathBuf> = candidates
        .iter()
        .filter(|cand| {
            !candidates
                .iter()
                .any(|other| *other != **cand && cand.starts_with(other))
        })
        .cloned()
        .collect();

    for cand in deduped {
        let is_protected = protected_paths
            .iter()
            .any(|prot| prot == &cand || prot.starts_with(&cand) || cand.starts_with(prot));
        if is_protected {
            continue;
        }
        let bytes = dir_disk_bytes(&cand);
        match remove_dir_all_with_retry(&cand) {
            Ok(()) => {
                report.deleted_files = true;
                report.freed_bytes = report.freed_bytes.saturating_add(bytes);
                report.deleted_paths.push(cand.to_string_lossy().into_owned());
            }
            Err(err) => {
                tracing::warn!(
                    "Failed to delete model directory {}: {err}",
                    cand.display()
                );
                report.failed_paths.push(cand.to_string_lossy().into_owned());
            }
        }
    }

    let driver_still_used = remaining_models
        .iter()
        .any(|m| m.driver_id.eq_ignore_ascii_case(&model.driver_id));
    if !driver_still_used {
        let remaining_companion_repos: HashSet<String> = remaining_models
            .iter()
            .flat_map(|m| driver_companion_repos(&m.driver_id).iter().copied())
            .map(str::to_ascii_lowercase)
            .collect();
        for comp_repo in driver_companion_repos(&model.driver_id) {
            let comp_lower = comp_repo.to_ascii_lowercase();
            if remaining_repos.contains(&comp_lower)
                || remaining_companion_repos.contains(&comp_lower)
            {
                continue;
            }
            let comp_dirs = find_matching_hf_repo_dirs(&cfg.hf_home, comp_repo, &managed_roots);
            let mut removed_any = false;
            for cand in comp_dirs {
                let is_protected = protected_paths
                    .iter()
                    .any(|prot| prot == &cand || prot.starts_with(&cand) || cand.starts_with(prot));
                if is_protected {
                    continue;
                }
                let bytes = dir_disk_bytes(&cand);
                match remove_dir_all_with_retry(&cand) {
                    Ok(()) => {
                        removed_any = true;
                        report.freed_bytes = report.freed_bytes.saturating_add(bytes);
                        report.deleted_paths.push(cand.to_string_lossy().into_owned());
                    }
                    Err(err) => {
                        tracing::warn!(
                            "Failed to delete companion repo directory {}: {err}",
                            cand.display()
                        );
                        report.failed_paths.push(cand.to_string_lossy().into_owned());
                    }
                }
            }
            if removed_any {
                report.deleted_companion_repos.push((*comp_repo).to_string());
            }
        }
    }
    if !driver_still_used && is_safe_driver_id(&model.driver_id) {
        let envs_root = cfg.envs_dir();
        let venv_dir = envs_root.join(&model.driver_id);
        if venv_dir.is_dir()
            && fs::symlink_metadata(&venv_dir).is_ok_and(|m| !m.file_type().is_symlink())
            && let (Ok(canon_envs), Ok(canon_venv)) =
                (fs::canonicalize(&envs_root), fs::canonicalize(&venv_dir))
            && canon_venv != canon_envs
            && canon_venv.starts_with(&canon_envs)
        {
            let venv_bytes = dir_disk_bytes(&canon_venv);
            match remove_dir_all_with_retry(&canon_venv) {
                Ok(()) => {
                    report.deleted_venv = true;
                    report.venv_freed_bytes = venv_bytes;
                    report.freed_bytes = report.freed_bytes.saturating_add(venv_bytes);
                    report
                        .deleted_paths
                        .push(canon_venv.to_string_lossy().into_owned());
                }
                Err(err) => {
                    tracing::warn!(
                        "Failed to remove unused driver venv {}: {err}",
                        canon_venv.display()
                    );
                    report
                        .failed_paths
                        .push(canon_venv.to_string_lossy().into_owned());
                }
            }
        }
    }

    report
}

async fn delete_model(
    AxumPath(model_id): AxumPath<String>,
    State(state): State<Arc<AppState>>,
) -> Result<Json<Value>, AppError> {
    let model = state
        .db
        .get_model(&model_id)
        .await?
        .ok_or_else(|| AppError::NotFound("Model not found".into()))?;
    let preset_vids: Vec<String> = state
        .db
        .list_voice_profiles(Some("preset"), Some(&model_id))
        .await?
        .into_iter()
        .filter_map(|p| p.preset_voice_id)
        .collect();
    let _ = state.pool.unload_model(&model_id).await;
    let deleted = state.db.delete_model(&model_id).await?;
    let remaining_models = state.db.list_models().await.unwrap_or_default();
    let cfg = state.settings.read().await.clone();
    let model_for_disk = model.clone();
    let cfg_for_disk = cfg.clone();
    let cleanup = tokio::task::spawn_blocking(move || {
        purge_model_files_on_disk(&model_for_disk, &remaining_models, &cfg_for_disk)
    })
    .await
    .map_err(|err| AppError::Internal(format!("Disk cleanup task failed: {err}")))?;
    invalidate_model_updates_cache().await;
    cleanup_model_preview_cache(&state.db, &model, &cfg, &preset_vids).await;
    Ok(Json(json!({
        "deleted": deleted,
        "id": model_id,
        "deleted_files": cleanup.deleted_files,
        "freed_bytes": cleanup.freed_bytes,
        "deleted_venv": cleanup.deleted_venv,
        "venv_freed_bytes": cleanup.venv_freed_bytes,
        "skipped_external_path": cleanup.skipped_external_path,
        "failed_paths": cleanup.failed_paths,
        "skipped_paths": cleanup.skipped_paths,
        "deleted_companion_repos": cleanup.deleted_companion_repos,
    })))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_requires_reference_audio_identifies_clone_only_models() {
        assert!(model_requires_reference_audio("SWivid/F5-TTS", "f5-tts", true));
        assert!(model_requires_reference_audio("YatharthS/LuxTTS", "luxtts", true));
        assert!(model_requires_reference_audio(
            "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
            "qwen3-tts",
            false
        ));
        assert!(model_requires_reference_audio(
            "g-group-ai-lab/gwen-tts-0.6B",
            "qwen3-tts",
            false
        ));
        assert!(model_requires_reference_audio(
            "FunAudioLLM/CosyVoice2-0.5B",
            "cosyvoice",
            false
        ));
        assert!(!model_requires_reference_audio(
            "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
            "qwen3-tts",
            false
        ));
        assert!(!model_requires_reference_audio(
            "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
            "qwen3-tts",
            false
        ));
        assert!(!model_requires_reference_audio(
            "onnx-community/Kokoro-82M-v1.0-ONNX",
            "kokoro",
            false
        ));
        assert!(!model_requires_reference_audio(
            "ResembleAI/chatterbox",
            "chatterbox",
            false
        ));
        assert!(model_requires_reference_audio(
            "ResembleAI/chatterbox-turbo-ONNX",
            "chatterbox-onnx",
            false
        ));
        assert!(model_requires_reference_audio(
            "ResembleAI/chatterbox-flash",
            "chatterbox-flash",
            false
        ));
    }

    fn make_model_row(id: &str, repo: &str, driver: &str, local_path: &Path) -> ModelRow {
        ModelRow {
            id: id.to_string(),
            hf_repo_id: repo.to_string(),
            revision_sha: "rev1".to_string(),
            task_type: "tts".to_string(),
            driver_id: driver.to_string(),
            local_path: local_path.to_string_lossy().into_owned(),
            size_bytes: 0,
            trust_remote_code_approved: false,
            status: "installed".to_string(),
            metadata_json: "{}".to_string(),
            created_at: "2026-01-01T00:00:00Z".to_string(),
            default_voice: None,
        }
    }

    #[test]
    fn purge_model_files_removes_hf_repo_and_unused_driver_venv() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("data");
        let hf_home = dir.path().join("hf");
        let repo_root = hf_home.join("hub").join("models--org--demo");
        let snap = repo_root.join("snapshots").join("rev1");
        let blobs = repo_root.join("blobs");
        fs::create_dir_all(&snap).unwrap();
        fs::create_dir_all(&blobs).unwrap();
        let blob_file = blobs.join("abc");
        fs::write(&blob_file, vec![42_u8; 4096]).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&blob_file, snap.join("weights.bin")).unwrap();
        #[cfg(not(unix))]
        fs::write(snap.join("weights.bin"), vec![42_u8; 4096]).unwrap();

        let venv = data_dir.join("envs").join("qwen3-tts");
        fs::create_dir_all(venv.join("bin")).unwrap();
        fs::write(venv.join("bin").join("python"), vec![1_u8; 1024]).unwrap();

        let cfg = Settings::for_dirs(data_dir, hf_home);
        let model = make_model_row("m1", "org/demo", "qwen3-tts", &snap);
        let report = purge_model_files_on_disk(&model, &[], &cfg);

        assert!(report.deleted_files);
        assert!(report.deleted_venv);
        assert!(!report.skipped_external_path);
        assert!(!repo_root.exists());
        assert!(!venv.exists());
        #[cfg(unix)]
        assert_eq!(report.freed_bytes, 4096 + 1024);
        assert_eq!(report.venv_freed_bytes, 1024);
    }

    #[test]
    fn purge_model_files_keeps_venv_when_another_model_uses_same_driver() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("data");
        let hf_home = dir.path().join("hf");
        let snap1 = hf_home
            .join("hub")
            .join("models--org--first")
            .join("snapshots")
            .join("r1");
        let snap2 = hf_home
            .join("hub")
            .join("models--org--second")
            .join("snapshots")
            .join("r2");
        fs::create_dir_all(&snap1).unwrap();
        fs::create_dir_all(&snap2).unwrap();
        fs::write(snap1.join("model.bin"), vec![1_u8; 2048]).unwrap();
        fs::write(snap2.join("model.bin"), vec![2_u8; 2048]).unwrap();

        let venv = data_dir.join("envs").join("qwen3-tts");
        fs::create_dir_all(&venv).unwrap();
        fs::write(venv.join("marker"), b"ok").unwrap();

        let cfg = Settings::for_dirs(data_dir, hf_home);
        let m1 = make_model_row("m1", "org/first", "qwen3-tts", &snap1);
        let m2 = make_model_row("m2", "org/second", "qwen3-tts", &snap2);
        let report = purge_model_files_on_disk(&m1, &[m2], &cfg);

        assert!(report.deleted_files);
        assert!(!report.deleted_venv);
        assert!(!snap1.exists());
        assert!(snap2.exists());
        assert!(venv.exists());
    }

    #[test]
    fn purge_model_files_never_deletes_external_path_outside_hf_home() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("data");
        let hf_home = dir.path().join("hf");
        let external = dir.path().join("user_custom_model");
        fs::create_dir_all(&hf_home).unwrap();
        fs::create_dir_all(&external).unwrap();
        fs::write(external.join("weights.bin"), b"keep-me").unwrap();

        let cfg = Settings::for_dirs(data_dir, hf_home);
        let model = make_model_row("m1", "org/external", "kokoro", &external);
        let report = purge_model_files_on_disk(&model, &[], &cfg);

        assert!(!report.deleted_files);
        assert!(report.skipped_external_path);
        assert!(external.join("weights.bin").is_file());
    }

    #[test]
    fn purge_model_files_keeps_shared_repo_folder_if_referenced_by_remaining_model() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("data");
        let hf_home = dir.path().join("hf");
        let repo_root = hf_home.join("hub").join("models--org--shared");
        let snap = repo_root.join("snapshots").join("r1");
        fs::create_dir_all(&snap).unwrap();
        fs::write(snap.join("weights.bin"), b"shared").unwrap();

        let cfg = Settings::for_dirs(data_dir, hf_home);
        let m1 = make_model_row("m1", "org/shared", "kokoro", &snap);
        let m2 = make_model_row("m2", "org/shared", "kokoro", &snap);
        let report = purge_model_files_on_disk(&m1, &[m2], &cfg);

        assert!(!report.deleted_files);
        assert!(!report.deleted_venv);
        assert!(snap.join("weights.bin").is_file());
    }

    #[test]
    fn purge_model_files_matches_case_different_repo_dir() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("data");
        let hf_home = dir.path().join("hf");
        let repo_root = hf_home.join("hub").join("models--Org--demo");
        let snap = repo_root.join("snapshots").join("r1");
        fs::create_dir_all(&snap).unwrap();
        fs::write(snap.join("model.safetensors"), b"weights").unwrap();

        let cfg = Settings::for_dirs(data_dir, hf_home);
        let model = make_model_row("m1", "org/Demo", "kokoro", &snap);
        let report = purge_model_files_on_disk(&model, &[], &cfg);

        assert!(report.deleted_files);
        assert!(report.failed_paths.is_empty());
        assert!(!repo_root.exists());
    }

    #[test]
    fn purge_model_files_removes_unused_driver_companion_repos_and_keeps_when_shared() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("data");
        let hf_home = dir.path().join("hf");
        let hub = hf_home.join("hub");

        let main_snap = hub.join("models--HeartMuLa--HeartMuLa-oss-3B").join("snapshots").join("r1");
        let other_snap = hub.join("models--HeartMuLa--HeartMuLa-oss-7B").join("snapshots").join("r1");
        let codec_dir = hub.join("models--HeartMuLa--HeartCodec-oss");
        let gen_dir = hub.join("models--HeartMuLa--HeartMuLaGen");

        for p in [
            main_snap.clone(),
            other_snap.clone(),
            codec_dir.join("snapshots").join("r1"),
            gen_dir.join("snapshots").join("r1"),
        ] {
            fs::create_dir_all(&p).unwrap();
            fs::write(p.join("weights.bin"), vec![1_u8; 512]).unwrap();
        }

        let cfg = Settings::for_dirs(data_dir, hf_home);
        let m1 = make_model_row("m1", "HeartMuLa/HeartMuLa-oss-3B", "heartmula", &main_snap);
        let m2 = make_model_row("m2", "HeartMuLa/HeartMuLa-oss-7B", "heartmula", &other_snap);

        // When another heartmula model remains, companion repos are kept.
        let shared = purge_model_files_on_disk(&m1, &[m2], &cfg);
        assert!(shared.deleted_files);
        assert!(shared.deleted_companion_repos.is_empty());
        assert!(codec_dir.exists());
        assert!(gen_dir.exists());

        // When deleting the last heartmula model, companion repos are purged.
        let final_del = purge_model_files_on_disk(&m1, &[], &cfg);
        assert!(final_del.deleted_companion_repos.contains(&"HeartMuLa/HeartCodec-oss".to_string()));
        assert!(final_del.deleted_companion_repos.contains(&"HeartMuLa/HeartMuLaGen".to_string()));
        assert!(!codec_dir.exists());
        assert!(!gen_dir.exists());
    }
}
