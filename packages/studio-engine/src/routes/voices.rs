// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
//! Voice profile and reference sample management routes (`/api/v1/voices`).

use std::collections::{HashMap, HashSet};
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
use serde_json::{Map, Value, json};
use uuid::Uuid;

use crate::config::Settings;
use crate::db::{ModelRow, NewVoiceProfile, VoiceProfilePatch, VoiceProfileRow};
use crate::error::AppError;
use crate::inference::{
    SttPipelineRequest, TtsPipelineRequest, run_stt_pipeline, run_tts_pipeline,
};
use crate::media::{
    ModelSupportedTags, VoiceExpressionSupport, delivery_tag_to_instruction,
    resolve_model_expression_support, resolve_model_supported_tags,
};
use crate::media_production::normalize_voice_sample;
use crate::model_voices::{
    compute_preset_preview_info, discover_model_voices, sync_model_preset_voices,
    validate_voice_meta_fields,
};
use crate::state::AppState;
use crate::workers::{DriverSpec, load_driver_registry};

/// Register voice profile, reference sample, and static sample serving routes.
pub fn router() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/v1/voices", get(list_voices).post(create_voice))
        .route("/api/v1/voices/samples/{filename}", get(serve_sample))
        .route("/api/v1/voices/design/preview", post(preview_voice_design))
        .route(
            "/api/v1/voices/design/previews/{preview_id}",
            get(serve_voice_design_preview),
        )
        .route("/api/v1/voices/design/save", post(save_designed_voice))
        .route(
            "/api/v1/voices/{voice_id}",
            get(get_voice).patch(update_voice).delete(delete_voice),
        )
        .route("/api/v1/voices/{voice_id}/preview", post(preview_voice_clone))
        .route(
            "/api/v1/voices/{voice_id}/auto-transcribe",
            post(auto_transcribe_voice),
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

#[derive(Debug, Deserialize, Default)]
struct VoiceDetailQuery {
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
    pitch_semitones: Option<f32>,
    warmth_db: Option<f32>,
    brightness_db: Option<f32>,
    #[serde(default)]
    reset_meta: bool,
}

#[derive(Debug, Deserialize)]
struct UpdateSampleRequest {
    transcript: String,
}

#[derive(Debug, Deserialize)]
struct VoicePreviewRequest {
    text: String,
    model_id: Option<String>,
    #[serde(default = "default_preview_speed")]
    speed: f32,
    pitch_semitones: Option<f32>,
    warmth_db: Option<f32>,
    brightness_db: Option<f32>,
}

fn default_preview_speed() -> f32 {
    1.0
}

#[derive(Debug, Deserialize, Default)]
struct AutoTranscribeRequest {
    stt_model_id: Option<String>,
    sample_id: Option<String>,
}

#[derive(Debug, Deserialize)]
struct VoiceDesignPreviewRequest {
    model_id: String,
    design_prompt: String,
    preview_text: String,
    #[serde(default = "default_lang")]
    language: String,
    #[serde(default = "default_preview_speed")]
    speed: f32,
}

#[derive(Debug, Deserialize)]
struct VoiceDesignSaveRequest {
    name: String,
    preview_id: String,
    design_prompt: String,
    preview_text: String,
    #[serde(default = "default_lang")]
    language: String,
    #[serde(default)]
    description: String,
    default_model_id: Option<String>,
    #[serde(default = "default_true")]
    clean_audio: bool,
    #[serde(default)]
    tags: Vec<String>,
}

fn default_true() -> bool {
    true
}

/// Collect currently loaded model IDs from the worker pool status JSON.
pub async fn collect_loaded_model_ids(state: &AppState) -> HashSet<String> {
    state
        .pool
        .status()
        .await
        .get("slots")
        .and_then(Value::as_object)
        .into_iter()
        .flat_map(|m| m.values())
        .filter_map(|slot| slot.get("model_id").and_then(Value::as_str).map(str::to_string))
        .collect()
}

/// Sync preset voices into `voice_profiles` for any installed TTS models missing rows.
pub async fn sync_all_tts_presets_if_needed(
    state: &AppState,
    cfg: &Settings,
    voice_type_filter: Option<&str>,
) -> Result<(), AppError> {
    if voice_type_filter == Some("cloned") {
        return Ok(());
    }
    let tts_models = state.db.list_models_by_task("tts").await?;
    for model in tts_models {
        let existing = state
            .db
            .list_voice_profiles(Some("preset"), Some(&model.id))
            .await?;
        if existing.is_empty() {
            let _ = sync_model_preset_voices(&state.db, &model, cfg, Some(&state.pool)).await;
        }
    }
    Ok(())
}

fn empty_supported_tags() -> ModelSupportedTags {
    ModelSupportedTags {
        sounds: Vec::new(),
        delivery: Vec::new(),
        pause: Some("[pause Xs]".to_string()),
        syntax: "pause_only".to_string(),
    }
}

fn empty_expression_support() -> VoiceExpressionSupport {
    VoiceExpressionSupport {
        supports_emotion_tone: false,
        emotion_presets: Vec::new(),
        supports_style_prompt: false,
        style_prompt_mode: "none".to_string(),
        structured_style_hint: None,
    }
}

fn find_model_by_ref<'a>(models: &'a [ModelRow], model_ref: &str) -> Option<&'a ModelRow> {
    let needle = model_ref.trim();
    if needle.is_empty() {
        return None;
    }
    models
        .iter()
        .find(|m| m.id.eq_ignore_ascii_case(needle) || m.hf_repo_id.eq_ignore_ascii_case(needle))
}

fn model_tags_and_expression(
    model: &ModelRow,
    registry: &HashMap<String, DriverSpec>,
    is_cloned_voice: bool,
) -> (ModelSupportedTags, VoiceExpressionSupport) {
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
        is_cloned_voice,
    );
    (supported_tags, expression_support)
}

/// Serialize a `VoiceProfileRow` enriched with metadata, `supported_tags`, `expression_support`,
/// and (for cloned voices) `compatible_models`.
pub async fn serialize_voice_enriched(
    state: &AppState,
    row: VoiceProfileRow,
    models: &[ModelRow],
    registry: &HashMap<String, DriverSpec>,
    loaded_ids: &HashSet<String>,
    cfg: &Settings,
    override_model_id: Option<&str>,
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
    let is_preset = row.voice_type == "preset";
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
        "pitch_semitones": row.pitch_semitones,
        "warmth_db": row.warmth_db,
        "brightness_db": row.brightness_db,
        "created_at": row.created_at,
        "samples": sample_values,
    });

    if let Some(obj) = payload.as_object_mut() {
        let tts_models: Vec<&ModelRow> = models
            .iter()
            .filter(|m| m.task_type.eq_ignore_ascii_case("tts"))
            .collect();

        if is_preset {
            let raw_vid = row.preset_voice_id.as_deref().unwrap_or("").trim();
            let model_id = row
                .source_model_id
                .as_deref()
                .or(row.default_model_id.as_deref());
            let model_ref = model_id.and_then(|mid| find_model_by_ref(models, mid));
            let scoped_id = match (model_id, raw_vid.is_empty()) {
                (Some(mid), false) => Some(format!("preset:{mid}:{raw_vid}")),
                _ => None,
            };
            let (preview_url, preview_cached) = match (model_ref, raw_vid.is_empty()) {
                (Some(m), false) => compute_preset_preview_info(m, cfg, raw_vid),
                _ => (None, false),
            };
            let (supported_tags, expression_support) = match model_ref {
                Some(m) => model_tags_and_expression(m, registry, false),
                None => (empty_supported_tags(), empty_expression_support()),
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
            obj.insert("supported_tags".to_string(), json!(supported_tags));
            obj.insert("expression_support".to_string(), json!(expression_support));
        } else {
            let cloning_models: Vec<&ModelRow> = tts_models
                .iter()
                .copied()
                .filter(|m| {
                    registry
                        .get(&m.driver_id)
                        .is_some_and(|d| d.manifest.capabilities.voice_cloning)
                })
                .collect();

            let effective_model = override_model_id
                .and_then(|mid| find_model_by_ref(models, mid))
                .or_else(|| {
                    row.default_model_id
                        .as_deref()
                        .and_then(|mid| find_model_by_ref(models, mid))
                })
                .or_else(|| {
                    cloning_models
                        .iter()
                        .copied()
                        .find(|m| loaded_ids.contains(&m.id))
                })
                .or_else(|| cloning_models.first().copied())
                .or_else(|| tts_models.first().copied());

            let (supported_tags, expression_support) = match effective_model {
                Some(m) => model_tags_and_expression(m, registry, true),
                None => (empty_supported_tags(), empty_expression_support()),
            };
            let compatible_models: Vec<Value> = cloning_models
                .into_iter()
                .map(|m| {
                    let (m_tags, m_expr) = model_tags_and_expression(m, registry, true);
                    json!({
                        "id": m.id,
                        "hf_repo_id": m.hf_repo_id,
                        "driver_id": m.driver_id,
                        "loaded": loaded_ids.contains(&m.id),
                        "supported_tags": m_tags,
                        "expression_support": m_expr,
                    })
                })
                .collect();

            obj.insert(
                "effective_model_id".to_string(),
                json!(effective_model.map(|m| m.id.as_str())),
            );
            obj.insert(
                "effective_hf_repo_id".to_string(),
                json!(effective_model.map(|m| m.hf_repo_id.as_str())),
            );
            obj.insert("supported_tags".to_string(), json!(supported_tags));
            obj.insert("expression_support".to_string(), json!(expression_support));
            obj.insert("compatible_models".to_string(), json!(compatible_models));
        }
    }
    Ok(payload)
}

/// Resolve a voice profile row by UUID, `preset:<model>:<vid>`, `preset:<vid>`, `preset_voice_id`, or `name`.
pub async fn resolve_voice_profile_row(
    state: &AppState,
    cfg: &Settings,
    voice_ref: &str,
) -> Result<Option<VoiceProfileRow>, AppError> {
    let trimmed = voice_ref.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    sync_all_tts_presets_if_needed(state, cfg, None).await?;

    // 1. Exact UUID match
    if let Some(direct) = state.db.get_voice_profile(trimmed).await? {
        return Ok(Some(direct));
    }

    let all_rows = state.db.list_voice_profiles(None, None).await?;
    let models = state.db.list_models().await?;

    // 2 & 3. `preset:<model_id_or_repo>:<vid>` or `preset:<vid>`
    if let Some(body) = trimmed.strip_prefix("preset:") {
        let body = body.trim();
        if let Some((model_key, vid)) = body.split_once(':') {
            let model_key = model_key.trim();
            let vid = vid.trim();
            let matched_model_id = find_model_by_ref(&models, model_key).map(|m| m.id.as_str());
            if let Some(found) = all_rows.iter().find(|r| {
                r.voice_type == "preset"
                    && r.preset_voice_id
                        .as_deref()
                        .is_some_and(|pid| pid.eq_ignore_ascii_case(vid))
                    && (r.source_model_id.as_deref() == matched_model_id
                        || r.source_model_id
                            .as_deref()
                            .is_some_and(|sm| sm.eq_ignore_ascii_case(model_key)))
            }) {
                return Ok(Some(found.clone()));
            }
        }
        if let Some(found) = all_rows.iter().find(|r| {
            r.voice_type == "preset"
                && r.preset_voice_id
                    .as_deref()
                    .is_some_and(|pid| pid.eq_ignore_ascii_case(body))
        }) {
            return Ok(Some(found.clone()));
        }
    }

    // 4. Exact `preset_voice_id` (case-insensitive)
    if let Some(found) = all_rows.iter().find(|r| {
        r.voice_type == "preset"
            && r.preset_voice_id
                .as_deref()
                .is_some_and(|pid| pid.eq_ignore_ascii_case(trimmed))
    }) {
        return Ok(Some(found.clone()));
    }

    // 5. Exact `name` (case-insensitive; prefer cloned, then favorite)
    let mut name_matches: Vec<VoiceProfileRow> = all_rows
        .into_iter()
        .filter(|r| r.name.eq_ignore_ascii_case(trimmed))
        .collect();
    name_matches.sort_by_key(|r| (r.voice_type != "cloned", !r.favorite));
    Ok(name_matches.into_iter().next())
}

/// Build the full voice detail payload (`voice`, `delivery_instructions`, `usage_hint`).
pub async fn build_voice_detail_payload(
    state: &AppState,
    voice_ref: &str,
    override_model_id: Option<&str>,
) -> Result<Option<Value>, AppError> {
    let cfg = state.settings.read().await.clone();
    let Some(row) = resolve_voice_profile_row(state, &cfg, voice_ref).await? else {
        return Ok(None);
    };
    let models = state.db.list_models().await?;
    let registry = load_driver_registry(&cfg);
    let loaded_ids = collect_loaded_model_ids(state).await;
    let voice_val = serialize_voice_enriched(
        state,
        row,
        &models,
        &registry,
        &loaded_ids,
        &cfg,
        override_model_id,
    )
    .await?;

    let mut relevant_delivery: HashSet<String> = HashSet::new();
    if let Some(arr) = voice_val
        .pointer("/supported_tags/delivery")
        .and_then(Value::as_array)
    {
        for item in arr {
            if let Some(tag) = item.as_str() {
                relevant_delivery.insert(tag.to_string());
            }
        }
    }
    if let Some(models_arr) = voice_val.get("compatible_models").and_then(Value::as_array) {
        for m in models_arr {
            if let Some(arr) = m
                .pointer("/supported_tags/delivery")
                .and_then(Value::as_array)
            {
                for item in arr {
                    if let Some(tag) = item.as_str() {
                        relevant_delivery.insert(tag.to_string());
                    }
                }
            }
        }
    }
    let mut delivery_instructions = Map::new();
    for tag in &relevant_delivery {
        if let Some(inst) = delivery_tag_to_instruction(tag) {
            delivery_instructions.insert(tag.clone(), json!(inst));
        }
    }

    let voice_id_for_call = voice_val
        .get("scoped_id")
        .and_then(Value::as_str)
        .or_else(|| voice_val.get("id").and_then(Value::as_str))
        .unwrap_or("");
    let voice_name = voice_val.get("name").and_then(Value::as_str).unwrap_or("");
    let sounds_len = voice_val
        .pointer("/supported_tags/sounds")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    let delivery_len = voice_val
        .pointer("/supported_tags/delivery")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    let supports_emo = voice_val
        .pointer("/expression_support/supports_emotion_tone")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let style_mode = voice_val
        .pointer("/expression_support/style_prompt_mode")
        .and_then(Value::as_str)
        .unwrap_or("none");

    let mut caps_parts = vec!["[pause Xs]".to_string()];
    if sounds_len > 0 {
        caps_parts.push(format!("{sounds_len} sound tag(s)"));
    }
    if delivery_len > 0 {
        caps_parts.push(format!("{delivery_len} delivery tag(s)"));
    }
    if supports_emo {
        caps_parts.push("emotion presets".to_string());
    }
    if style_mode == "structured_omnivoice" {
        caps_parts.push("structured OmniVoice style_prompt".to_string());
    } else if style_mode == "freeform" {
        caps_parts.push("freeform style_prompt".to_string());
    }
    let usage_hint = format!(
        "Pass voice='{voice_id_for_call}' ({voice_name}). Supported controls: {}.",
        caps_parts.join(", ")
    );

    Ok(Some(json!({
        "voice": voice_val,
        "delivery_instructions": delivery_instructions,
        "usage_hint": usage_hint,
    })))
}

async fn list_voices(
    Query(query): Query<VoicesQuery>,
    State(state): State<Arc<AppState>>,
) -> Result<Json<Value>, AppError> {
    let cfg = state.settings.read().await.clone();
    sync_all_tts_presets_if_needed(&state, &cfg, query.voice_type.as_deref()).await?;
    let models = state.db.list_models().await?;
    let registry = load_driver_registry(&cfg);
    let loaded_ids = collect_loaded_model_ids(&state).await;
    let rows = state
        .db
        .list_voice_profiles(query.voice_type.as_deref(), query.model_id.as_deref())
        .await?;
    let mut voices = Vec::with_capacity(rows.len());
    for row in rows {
        voices.push(
            serialize_voice_enriched(
                &state,
                row,
                &models,
                &registry,
                &loaded_ids,
                &cfg,
                query.model_id.as_deref(),
            )
            .await?,
        );
    }
    Ok(Json(json!({ "voices": voices })))
}

async fn get_voice(
    AxumPath(voice_id): AxumPath<String>,
    Query(query): Query<VoiceDetailQuery>,
    State(state): State<Arc<AppState>>,
) -> Result<Json<Value>, AppError> {
    let detail =
        build_voice_detail_payload(&state, &voice_id, query.model_id.as_deref())
            .await?
            .ok_or_else(|| AppError::NotFound(format!("Voice '{voice_id}' not found")))?;
    Ok(Json(detail))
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
    let models = state.db.list_models().await?;
    let registry = load_driver_registry(&cfg);
    let loaded_ids = collect_loaded_model_ids(&state).await;
    Ok(Json(
        serialize_voice_enriched(&state, row, &models, &registry, &loaded_ids, &cfg, None).await?,
    ))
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
    let models = state.db.list_models().await?;
    let models_by_id: HashMap<String, ModelRow> =
        models.iter().cloned().map(|m| (m.id.clone(), m)).collect();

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
                pitch_semitones: Some(0.0),
                warmth_db: Some(0.0),
                brightness_db: Some(0.0),
            }
        } else {
            VoiceProfilePatch {
                default_model_id: payload.default_model_id,
                design_prompt: payload.design_prompt,
                tags_json,
                favorite: payload.favorite,
                is_default: payload.is_default,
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
            || validated.language.is_some()
            || validated.description.is_some()
            || validated.gender.is_some()
            || validated.age.is_some()
            || validated.accent.is_some()
            || validated.style.is_some()
            || payload.pitch_semitones.is_some()
            || payload.warmth_db.is_some()
            || payload.brightness_db.is_some();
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
            pitch_semitones: payload.pitch_semitones,
            warmth_db: payload.warmth_db,
            brightness_db: payload.brightness_db,
        }
    };

    let updated = state
        .db
        .update_voice_profile(&voice_id, patch)
        .await?
        .ok_or_else(|| AppError::NotFound("Voice profile not found".into()))?;
    let registry = load_driver_registry(&cfg);
    let loaded_ids = collect_loaded_model_ids(&state).await;
    Ok(Json(
        serialize_voice_enriched(&state, updated, &models, &registry, &loaded_ids, &cfg, None)
            .await?,
    ))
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
    let profile = state
        .db
        .get_voice_profile(&voice_id)
        .await?
        .ok_or_else(|| AppError::NotFound("Voice profile not found".into()))?;

    let mut file_bytes: Option<Vec<u8>> = None;
    let mut orig_name = "sample.wav".to_string();
    let mut transcript = String::new();
    let mut auto_transcribe = false;
    let mut stt_model_id: Option<String> = None;
    let mut trim_start_sec: Option<f64> = None;
    let mut trim_end_sec: Option<f64> = None;
    let mut clean_audio = false;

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
            Some("auto_transcribe") => {
                if let Ok(val) = field.text().await {
                    auto_transcribe = matches!(
                        val.trim().to_ascii_lowercase().as_str(),
                        "1" | "true" | "yes" | "on"
                    );
                }
            }
            Some("stt_model_id") => {
                if let Ok(val) = field.text().await {
                    let trimmed = val.trim();
                    if !trimmed.is_empty() {
                        stt_model_id = Some(trimmed.to_string());
                    }
                }
            }
            Some("trim_start_sec") => {
                if let Ok(val) = field.text().await {
                    trim_start_sec = val.trim().parse::<f64>().ok();
                }
            }
            Some("trim_end_sec") => {
                if let Ok(val) = field.text().await {
                    trim_end_sec = val.trim().parse::<f64>().ok();
                }
            }
            Some("clean_audio") => {
                if let Ok(val) = field.text().await {
                    clean_audio = matches!(
                        val.trim().to_ascii_lowercase().as_str(),
                        "1" | "true" | "yes" | "on"
                    );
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
    let tag = &Uuid::new_v4().simple().to_string()[..12];
    let voices_dir = state.settings.read().await.voices_dir();
    fs::create_dir_all(&voices_dir)?;
    let tmp_src = voices_dir.join(format!(".upload_{tag}.{ext}"));
    let filename = format!("sample_{tag}.wav");
    let target = voices_dir.join(&filename);
    fs::write(&tmp_src, &bytes)?;

    let norm_res = normalize_voice_sample(
        &tmp_src,
        &target,
        trim_start_sec,
        trim_end_sec,
        clean_audio,
    )
    .await;
    let _ = fs::remove_file(&tmp_src);
    let duration_sec = match norm_res {
        Ok(dur) => dur,
        Err(err) => {
            let _ = fs::remove_file(&target);
            return Err(AppError::BadRequest(format!("Invalid audio sample: {err}")));
        }
    };

    let mut final_transcript = transcript.trim().to_string();
    if auto_transcribe && final_transcript.is_empty()
        && let Ok(stt_res) = run_stt_pipeline(
            state.clone(),
            SttPipelineRequest {
                model_id_or_repo: stt_model_id,
                audio_path: target.clone(),
                language: Some(profile.language.clone()),
                task: "transcribe".to_string(),
                priority: 0,
            },
        )
        .await
        && let Some(text) = stt_res.get("text").and_then(Value::as_str)
    {
        final_transcript = text.trim().to_string();
    }

    let sample = state
        .db
        .insert_voice_sample(
            &voice_id,
            &target.to_string_lossy(),
            &final_transcript,
            duration_sec,
        )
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

async fn auto_transcribe_voice(
    AxumPath(voice_id): AxumPath<String>,
    State(state): State<Arc<AppState>>,
    Json(payload): Json<AutoTranscribeRequest>,
) -> Result<Json<Value>, AppError> {
    let profile = state
        .db
        .get_voice_profile(&voice_id)
        .await?
        .ok_or_else(|| AppError::NotFound("Voice profile not found".into()))?;
    if profile.voice_type == "preset" {
        return Err(AppError::BadRequest(
            "Cannot auto-transcribe a built-in model preset voice.".into(),
        ));
    }
    let samples = state.db.list_voice_samples(&voice_id).await?;
    let sample = if let Some(ref sid) = payload.sample_id {
        samples.into_iter().find(|s| s.id == *sid)
    } else {
        samples.into_iter().next()
    }
    .ok_or_else(|| AppError::NotFound("Voice sample not found".into()))?;

    let stt_res = run_stt_pipeline(
        state.clone(),
        SttPipelineRequest {
            model_id_or_repo: payload.stt_model_id,
            audio_path: std::path::PathBuf::from(&sample.audio_path),
            language: Some(profile.language),
            task: "transcribe".to_string(),
            priority: 0,
        },
    )
    .await?;
    let text = stt_res
        .get("text")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    let _ = state
        .db
        .update_voice_sample_transcript(&voice_id, &sample.id, &text)
        .await?;
    Ok(Json(json!({ "sample_id": sample.id, "transcript": text })))
}

async fn preview_voice_clone(
    AxumPath(voice_id): AxumPath<String>,
    State(state): State<Arc<AppState>>,
    Json(payload): Json<VoicePreviewRequest>,
) -> Result<Json<Value>, AppError> {
    let profile = state
        .db
        .get_voice_profile(&voice_id)
        .await?
        .ok_or_else(|| AppError::NotFound("Voice profile not found".into()))?;
    let samples = state.db.list_voice_samples(&voice_id).await?;
    if profile.voice_type != "preset"
        && samples.is_empty()
        && profile
            .design_prompt
            .as_deref()
            .is_none_or(|p| p.trim().is_empty())
    {
        return Err(AppError::BadRequest(
            "Voice profile requires at least one reference sample before previewing".into(),
        ));
    }
    let text = payload.text.trim();
    if text.is_empty() {
        return Err(AppError::BadRequest("Preview text cannot be empty".into()));
    }
    let mut extra = Map::new();
    if let Some(p) = payload.pitch_semitones {
        extra.insert("pitch_semitones".to_string(), json!(p));
    }
    if let Some(w) = payload.warmth_db {
        extra.insert("warmth_db".to_string(), json!(w));
    }
    if let Some(b) = payload.brightness_db {
        extra.insert("brightness_db".to_string(), json!(b));
    }
    let model_ref = payload.model_id.or(profile.default_model_id);
    let res = run_tts_pipeline(
        state,
        TtsPipelineRequest {
            model_id_or_repo: model_ref,
            text: text.to_string(),
            voice_id_or_name: Some(voice_id),
            speed: payload.speed.clamp(0.5, 2.0),
            language: Some(profile.language),
            extra_params: Value::Object(extra),
            priority: 1,
            record_history: false,
            pcm_tx: None,
        },
    )
    .await?;
    Ok(Json(res))
}

fn is_valid_design_preview_id(id: &str) -> bool {
    (8..=32).contains(&id.len()) && id.bytes().all(|b| b.is_ascii_hexdigit())
}

async fn design_previews_dir(state: &AppState) -> std::path::PathBuf {
    state.settings.read().await.outputs_dir().join(".design_previews")
}

fn prune_stale_design_previews(dir: &Path) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let max_age = std::time::Duration::from_secs(3600);
    let now = std::time::SystemTime::now();
    for entry in entries.flatten() {
        let path = entry.path();
        if let Ok(meta) = entry.metadata()
            && meta.is_file()
            && let Ok(modified) = meta.modified()
            && now.duration_since(modified).is_ok_and(|age| age > max_age)
        {
            let _ = fs::remove_file(path);
        }
    }
}

async fn preview_voice_design(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<VoiceDesignPreviewRequest>,
) -> Result<Json<Value>, AppError> {
    let prompt = payload.design_prompt.trim().to_string();
    let preview_text = payload.preview_text.trim().to_string();
    if prompt.len() < 3 {
        return Err(AppError::BadRequest(
            "design_prompt must be at least 3 characters".into(),
        ));
    }
    if preview_text.is_empty() {
        return Err(AppError::BadRequest("preview_text cannot be empty".into()));
    }
    let previews_dir = design_previews_dir(&state).await;
    fs::create_dir_all(&previews_dir)?;
    prune_stale_design_previews(&previews_dir);

    let preview_id: String = Uuid::new_v4().simple().to_string()[..16].to_string();
    let preview_path = previews_dir.join(format!("design_{preview_id}.wav"));
    let st = state.clone();
    let model_id = payload.model_id.clone();
    let prompt_for_job = prompt.clone();
    let text_for_job = preview_text.clone();
    let lang = payload.language.clone();
    let speed = payload.speed.clamp(0.5, 2.0);
    let dst = preview_path.clone();

    let (_, rx) = state
        .queue
        .submit(
            "voice_design_preview",
            1,
            json!({ "model_id": model_id }),
            move || async move {
                let res = crate::inference::synthesize_to_wav_unlocked(
                    st,
                    crate::inference::SynthesizeWavParams {
                        model_id_or_repo: Some(model_id),
                        text: text_for_job,
                        voice_id_or_name: None,
                        speed,
                        language: Some(lang),
                        extra_params: json!({
                            "voice_design_prompt": prompt_for_job,
                            "lock_default_voice": true,
                        }),
                        output_path: dst.clone(),
                        record_history: false,
                        job_id: None,
                        report_progress: false,
                        voice_anchor_path: None,
                        pcm_tx: None,
                    },
                )
                .await;
                match res {
                    Ok(outcome) => Ok(json!({
                        "duration_sec": outcome.duration_sec,
                        "sample_rate": outcome.sample_rate,
                    })),
                    Err(err) => {
                        let _ = fs::remove_file(&dst);
                        Err(err.to_string())
                    }
                }
            },
        )
        .await;

    let out = rx
        .await
        .map_err(|_| AppError::Internal("Voice design preview channel dropped".into()))?
        .map_err(|msg| AppError::Internal(format!("Voice design preview failed: {msg}")))?;

    Ok(Json(json!({
        "preview_id": preview_id,
        "audio_url": format!("/api/v1/voices/design/previews/{preview_id}"),
        "duration_sec": out.get("duration_sec").and_then(Value::as_f64).unwrap_or(0.0),
        "sample_rate": out.get("sample_rate").and_then(Value::as_u64).unwrap_or(24000),
        "model_id": payload.model_id,
        "design_prompt": prompt,
        "preview_text": preview_text,
    })))
}

async fn serve_voice_design_preview(
    AxumPath(preview_id): AxumPath<String>,
    State(state): State<Arc<AppState>>,
) -> Result<Response, AppError> {
    if !is_valid_design_preview_id(&preview_id) {
        return Err(AppError::BadRequest("Invalid design preview id".into()));
    }
    let root = design_previews_dir(&state)
        .await
        .canonicalize()
        .map_err(|_| AppError::NotFound("Design preview not found".into()))?;
    let target = root
        .join(format!("design_{preview_id}.wav"))
        .canonicalize()
        .map_err(|_| AppError::NotFound("Design preview not found".into()))?;
    if target.parent() != Some(root.as_path()) || !target.is_file() {
        return Err(AppError::NotFound("Design preview not found".into()));
    }
    let bytes = fs::read(&target)?;
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "audio/wav")
        .body(Body::from(bytes))
        .map_err(|e| AppError::Internal(e.to_string()))
}

async fn save_designed_voice(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<VoiceDesignSaveRequest>,
) -> Result<Json<Value>, AppError> {
    let name = payload.name.trim();
    if name.is_empty() {
        return Err(AppError::BadRequest("voice name cannot be empty".into()));
    }
    if !is_valid_design_preview_id(&payload.preview_id) {
        return Err(AppError::BadRequest("Invalid design preview id".into()));
    }
    let root = design_previews_dir(&state)
        .await
        .canonicalize()
        .map_err(|_| AppError::NotFound("Design preview take not found or expired".into()))?;
    let preview_path = root
        .join(format!("design_{}.wav", payload.preview_id))
        .canonicalize()
        .map_err(|_| AppError::NotFound("Design preview take not found or expired".into()))?;
    if preview_path.parent() != Some(root.as_path()) || !preview_path.is_file() {
        return Err(AppError::NotFound(
            "Design preview take not found or expired".into(),
        ));
    }

    let voices_dir = state.settings.read().await.voices_dir();
    fs::create_dir_all(&voices_dir)?;
    let dst_wav = voices_dir.join(format!(
        "voice_design_{}.wav",
        &Uuid::new_v4().simple().to_string()[..10]
    ));
    let duration_sec = normalize_voice_sample(
        &preview_path,
        &dst_wav,
        None,
        Some(15.0),
        payload.clean_audio,
    )
    .await
    .map_err(|e| {
        let _ = fs::remove_file(&dst_wav);
        AppError::BadRequest(format!("Failed to bake voice sample: {e}"))
    })?;

    let mut merged_tags = vec!["designed".to_string()];
    for tag in payload.tags {
        let trimmed = tag.trim();
        if !trimmed.is_empty() && !merged_tags.iter().any(|t| t == trimmed) {
            merged_tags.push(trimmed.to_string());
        }
    }
    let tags_json = serde_json::to_string(&merged_tags).unwrap_or_else(|_| "[\"designed\"]".into());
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
            design_prompt: Some(payload.design_prompt.trim()),
            tags_json: &tags_json,
            gender: "",
            age: "",
            accent: "",
            style: "",
            favorite: false,
            is_default: false,
        })
        .await?;
    let _ = state
        .db
        .insert_voice_sample(
            &row.id,
            &dst_wav.to_string_lossy(),
            payload.preview_text.trim(),
            duration_sec,
        )
        .await?;
    let _ = fs::remove_file(&preview_path);

    let cfg = state.settings.read().await.clone();
    let models = state.db.list_models().await?;
    let registry = load_driver_registry(&cfg);
    let loaded_ids = collect_loaded_model_ids(&state).await;
    Ok(Json(
        serialize_voice_enriched(&state, row, &models, &registry, &loaded_ids, &cfg, None).await?,
    ))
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
