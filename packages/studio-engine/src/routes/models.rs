//! Installed model management and preset voice routes (`/api/v1/models`).

use std::fs;
use std::path::Path;
use std::sync::Arc;

use axum::body::Body;
use axum::extract::{Path as AxumPath, Query, State};
use axum::http::{StatusCode, header};
use axum::response::Response;
use axum::routing::{delete, get, patch, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};
use uuid::Uuid;

use crate::db::{NewVoiceProfile, VoiceProfilePatch};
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
    if repo_low.contains("qwen3-tts")
        && repo_low.contains("-base")
        && !repo_low.contains("customvoice")
        && !repo_low.contains("voicedesign")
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
                                "vs-worker-gguf" => Some("gguf"),
                                "vs-worker-whisper" => Some("whisper"),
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
        "voices": voices,
    })))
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

    let raw_vid = payload.voice_id.trim().to_string();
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
    invalidate_model_updates_cache().await;
    let cfg = state.settings.read().await.clone();
    cleanup_model_preview_cache(&state.db, &model, &cfg, &preset_vids).await;
    Ok(Json(json!({
        "deleted": deleted,
        "id": model_id,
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
    }
}
