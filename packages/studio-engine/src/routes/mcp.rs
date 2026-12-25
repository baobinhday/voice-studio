// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
//! Stateless Streamable HTTP MCP JSON-RPC 2.0 endpoint (`/mcp`).

use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use serde_json::{Value, json};
use uuid::Uuid;

use crate::db::NewVoiceProfile;
use crate::hf::catalog::get_model_capabilities;
use crate::hf::downloader::install_hf_model_job;
use crate::hf::inspector::{inspect_repo, resolve_hf_endpoint};
use crate::inference::{SttPipelineRequest, TtsPipelineRequest, run_stt_pipeline, run_tts_pipeline};
use crate::media::{
    CANONICAL_DELIVERY_TAGS, CANONICAL_SOUND_TAGS, TranscriptSegment, delivery_instructions_map,
    format_segments_as_srt, format_segments_as_vtt, resolve_model_supported_tags,
};
use crate::media_production::normalize_to_24k_mono_wav;
use crate::routes::production::{
    AudiobookChapter, AudiobookExportParams, DialogueLine, DubSrtParams, dub_srt_pipeline,
    export_audiobook_pipeline, render_dialogue_pipeline,
};
use crate::routes::voices::{
    build_voice_detail_payload, collect_loaded_model_ids, serialize_voice_enriched,
    sync_all_tts_presets_if_needed,
};
use crate::state::AppState;
use crate::workers::load_driver_registry;

/// Register `/mcp` Streamable HTTP routes.
pub fn router() -> Router<Arc<AppState>> {
    Router::new()
        .route("/mcp", post(handle_mcp_post))
        .route("/mcp", get(handle_mcp_get))
        .route("/mcp", delete(handle_mcp_delete))
}

async fn handle_mcp_get() -> Response {
    (StatusCode::METHOD_NOT_ALLOWED, "Method Not Allowed").into_response()
}

async fn handle_mcp_delete() -> Response {
    StatusCode::OK.into_response()
}

fn jsonrpc_ok(id: Value, result: Value) -> Response {
    (
        StatusCode::OK,
        Json(json!({ "jsonrpc": "2.0", "id": id, "result": result })),
    )
        .into_response()
}

fn jsonrpc_err(id: Value, code: i64, message: &str) -> Response {
    (
        StatusCode::OK,
        Json(json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": code, "message": message }
        })),
    )
        .into_response()
}

fn mcp_tools_schema() -> Value {
    json!([
        {
            "name": "list_models",
            "description": "List all installed TTS/STT models and currently loaded RAM/VRAM pool slots.",
            "inputSchema": { "type": "object", "properties": {} }
        },
        {
            "name": "inspect_hf_model",
            "description": "Inspect a Hugging Face repo for compatibility, size estimate, and security status.",
            "inputSchema": {
                "type": "object",
                "properties": { "repo_id": { "type": "string" } },
                "required": ["repo_id"]
            }
        },
        {
            "name": "install_hf_model",
            "description": "Download and install a safe Hugging Face model (rejects unapproved trust_remote_code).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "driver_override": { "type": ["string", "null"] }
                },
                "required": ["repo_id"]
            }
        },
        {
            "name": "list_voices",
            "description": "List saved cloned voices and built-in model preset voices with full metadata (gender, age, accent, style, language, description), supported_tags, expression_support, and compatible_models (for cloned voices).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "model_id": { "type": ["string", "null"] },
                    "voice_type": { "type": "string", "default": "all" },
                    "include_presets": { "type": "boolean", "default": true }
                }
            }
        },
        {
            "name": "get_voice",
            "description": "Inspect a single voice by UUID, display name (e.g. 'Heart', 'Bình'), preset_voice_id (e.g. 'af_heart'), or 'preset:...'. Returns full attributes, supported_tags, expression_support, delivery_instructions, compatible_models (for cloned voices), and usage_hint.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "voice": { "type": "string" },
                    "model_id": { "type": ["string", "null"] }
                },
                "required": ["voice"]
            }
        },
        {
            "name": "clone_voice",
            "description": "Create a new Voice Profile from a local reference audio file.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "name": { "type": "string" },
                    "audio_path": { "type": "string" },
                    "language": { "type": "string", "default": "vi" },
                    "transcript": { "type": "string", "default": "" },
                    "auto_transcribe": { "type": "boolean", "default": false }
                },
                "required": ["name", "audio_path"]
            }
        },
        {
            "name": "list_expression_tags",
            "description": "List canonical Sound & Delivery expression tags, pause syntax, delivery instructions, and per-model supported_tags.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "model_id": { "type": ["string", "null"] }
                }
            }
        },
        {
            "name": "speak_text",
            "description": "Synthesize text with [pause Xs] and canonical Sounds/Delivery [tag] expressions. Inspect voices with list_voices or get_voice first to see exact per-voice supported_tags, expression_support, accent, and style before annotating dialogue.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "text": { "type": "string" },
                    "model_id": { "type": ["string", "null"] },
                    "voice": { "type": ["string", "null"] },
                    "speed": { "type": "number", "default": 1.0 },
                    "language": { "type": ["string", "null"] },
                    "emotion": { "type": ["string", "null"] },
                    "style_prompt": { "type": ["string", "null"] }
                },
                "required": ["text"]
            }
        },
        {
            "name": "transcribe_audio",
            "description": "Transcribe a local audio file into text, SRT, or WebVTT.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "audio_path": { "type": "string" },
                    "model_id": { "type": ["string", "null"] },
                    "language": { "type": ["string", "null"] },
                    "response_format": { "type": "string", "default": "json" }
                },
                "required": ["audio_path"]
            }
        },
        {
            "name": "render_dialogue",
            "description": "Synthesize multi-speaker podcast dialogue from a list of speaker turns.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "lines": { "type": "array", "items": { "type": "object" } },
                    "default_model_id": { "type": ["string", "null"] },
                    "pause_between_sec": { "type": "number", "default": 0.35 },
                    "output_format": { "type": "string", "default": "wav" }
                },
                "required": ["lines"]
            }
        },
        {
            "name": "dub_srt",
            "description": "Synthesize timestamp-synced dubbing audio from .srt subtitle content.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "srt_text": { "type": "string" },
                    "default_model_id": { "type": ["string", "null"] },
                    "default_voice_id": { "type": ["string", "null"] },
                    "time_stretch": { "type": "boolean", "default": true },
                    "output_format": { "type": "string", "default": "wav" }
                },
                "required": ["srt_text"]
            }
        },
        {
            "name": "export_audiobook",
            "description": "Synthesize chapters and export a chaptered .m4b audiobook.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "title": { "type": "string" },
                    "chapters": { "type": "array", "items": { "type": "object" } },
                    "author": { "type": "string", "default": "Voice Studio" },
                    "default_model_id": { "type": ["string", "null"] },
                    "default_voice_id": { "type": ["string", "null"] }
                },
                "required": ["title", "chapters"]
            }
        },
        {
            "name": "get_job_status",
            "description": "Get status and progress of an active or completed job.",
            "inputSchema": {
                "type": "object",
                "properties": { "job_id": { "type": "string" } },
                "required": ["job_id"]
            }
        },
        {
            "name": "get_system_status",
            "description": "Return host hardware, active pool slots, and queue summary.",
            "inputSchema": { "type": "object", "properties": {} }
        }
    ])
}

async fn call_tool(state: Arc<AppState>, name: &str, args: &Value) -> Result<Value, String> {
    match name {
        "list_models" => {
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
            let rows = state.db.list_models().await.map_err(|e| e.to_string())?;
            let models: Vec<Value> = rows
                .into_iter()
                .map(|m| {
                    let loaded = loaded_ids.contains(&m.id);
                    let mut caps: Vec<String> = get_model_capabilities(
                        &m.hf_repo_id,
                        &m.driver_id,
                        &m.metadata_json,
                        &registry,
                    )
                    .into_iter()
                    .collect();
                    caps.sort();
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
                        "task_type": m.task_type,
                        "driver_id": m.driver_id,
                        "loaded": loaded,
                        "capabilities": caps,
                        "supported_tags": supported_tags,
                    })
                })
                .collect();
            Ok(json!({ "models": models, "pool": pool_status }))
        }
        "list_expression_tags" => {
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
            let filter_ref = args
                .get("model_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let rows = state.db.list_models().await.map_err(|e| e.to_string())?;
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
            Ok(json!({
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
            }))
        }
        "inspect_hf_model" => {
            let repo_id = args
                .get("repo_id")
                .and_then(Value::as_str)
                .ok_or_else(|| "repo_id is required".to_string())?;
            let cfg = state.settings.read().await.clone();
            let endpoint = resolve_hf_endpoint(cfg.hf_endpoint.as_deref());
            let res = inspect_repo(
                &state.http_client,
                &endpoint,
                repo_id,
                &state.hardware,
                cfg.hf_token.as_deref(),
            )
            .await
            .map_err(|e| e.to_string())?;
            serde_json::to_value(res).map_err(|e| e.to_string())
        }
        "install_hf_model" => {
            let repo_id = args
                .get("repo_id")
                .and_then(Value::as_str)
                .ok_or_else(|| "repo_id is required".to_string())?;
            let driver_override = args
                .get("driver_override")
                .and_then(Value::as_str)
                .map(str::to_string);
            let cfg = state.settings.read().await.clone();
            let endpoint = resolve_hf_endpoint(cfg.hf_endpoint.as_deref());
            let inspect_res = inspect_repo(
                &state.http_client,
                &endpoint,
                repo_id,
                &state.hardware,
                cfg.hf_token.as_deref(),
            )
            .await
            .map_err(|e| e.to_string())?;
            if inspect_res.security.requires_trust_remote_code {
                return Ok(json!({
                    "installed": false,
                    "error": "Repository requires trust_remote_code=True; please review Python files and approve installation inside the Voice Studio Desktop UI.",
                    "python_files": inspect_res.security.python_files,
                }));
            }
            let job_id = install_hf_model_job(
                repo_id.to_string(),
                driver_override,
                false,
                None,
                cfg,
                state.db.clone(),
                state.event_bus.clone(),
                state.hardware.clone(),
                state.queue.clone(),
                state.downloads.clone(),
                state.provisioner.clone(),
                state.runtime_provisioner.clone(),
                state.http_client.clone(),
            )
            .await
            .map_err(|e| e.to_string())?;
            Ok(json!({ "installed": true, "job_id": job_id, "status": "queued" }))
        }
        "list_voices" => {
            let include_presets = args
                .get("include_presets")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let req_type = args
                .get("voice_type")
                .and_then(Value::as_str)
                .unwrap_or("all");
            let eff_type = if !include_presets {
                Some("cloned")
            } else if matches!(req_type, "cloned" | "preset") {
                Some(req_type)
            } else {
                None
            };
            let model_id = args.get("model_id").and_then(Value::as_str);
            let cfg = state.settings.read().await.clone();
            sync_all_tts_presets_if_needed(&state, &cfg, eff_type)
                .await
                .map_err(|e| e.to_string())?;
            let models = state.db.list_models().await.map_err(|e| e.to_string())?;
            let registry = load_driver_registry(&cfg);
            let loaded_ids = collect_loaded_model_ids(&state).await;
            let rows = state
                .db
                .list_voice_profiles(eff_type, model_id)
                .await
                .map_err(|e| e.to_string())?;
            let mut voices = Vec::with_capacity(rows.len());
            let mut cloned_voices = Vec::new();
            let mut preset_voices = Vec::new();
            for row in rows {
                let is_cloned = row.voice_type == "cloned";
                let v = serialize_voice_enriched(
                    &state,
                    row,
                    &models,
                    &registry,
                    &loaded_ids,
                    &cfg,
                    model_id,
                )
                .await
                .map_err(|e| e.to_string())?;
                if is_cloned {
                    cloned_voices.push(v.clone());
                } else {
                    preset_voices.push(v.clone());
                }
                voices.push(v);
            }
            Ok(json!({
                "voices": voices,
                "cloned_voices": cloned_voices,
                "preset_voices": preset_voices,
                "cloned_count": cloned_voices.len(),
                "preset_count": preset_voices.len(),
            }))
        }
        "get_voice" => {
            let voice_ref = args
                .get("voice")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "voice is required".to_string())?;
            let model_id = args
                .get("model_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            build_voice_detail_payload(&state, voice_ref, model_id)
                .await
                .map_err(|e| e.to_string())?
                .ok_or_else(|| format!("Voice '{voice_ref}' not found"))
        }
        "clone_voice" => {
            let voice_name = args
                .get("name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "name is required".to_string())?;
            let audio_path = args
                .get("audio_path")
                .and_then(Value::as_str)
                .ok_or_else(|| "audio_path is required".to_string())?;
            let src = PathBuf::from(audio_path)
                .canonicalize()
                .map_err(|_| format!("Audio file not found: {audio_path}"))?;
            if !src.is_file() {
                return Err(format!("Audio file not found: {audio_path}"));
            }
            let language = args
                .get("language")
                .and_then(Value::as_str)
                .unwrap_or("vi");
            let mut transcript = args
                .get("transcript")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string();
            let auto_transcribe = args
                .get("auto_transcribe")
                .and_then(Value::as_bool)
                .unwrap_or(false);

            let profile = state
                .db
                .create_voice_profile(NewVoiceProfile {
                    voice_type: "cloned",
                    source_model_id: None,
                    preset_voice_id: None,
                    name: voice_name,
                    language,
                    description: "",
                    default_model_id: None,
                    design_prompt: None,
                    tags_json: "[]",
                    gender: "",
                    age: "",
                    accent: "",
                    style: "",
                    favorite: false,
                    is_default: false,
                })
                .await
                .map_err(|e| e.to_string())?;

            let voices_dir = state.settings.read().await.voices_dir();
            fs::create_dir_all(&voices_dir).map_err(|e| e.to_string())?;
            let short_id: String = profile.id.chars().take(8).collect();
            let dst_wav = voices_dir.join(format!(
                "voice_{short_id}_{}.wav",
                &Uuid::new_v4().simple().to_string()[..10]
            ));
            let duration_sec = normalize_to_24k_mono_wav(&src, &dst_wav)
                .await
                .map_err(|e| e.to_string())?;

            if auto_transcribe && transcript.is_empty() {
                let stt = run_stt_pipeline(
                    state.clone(),
                    SttPipelineRequest {
                        model_id_or_repo: None,
                        audio_path: dst_wav.clone(),
                        language: Some(language.to_string()),
                        task: "transcribe".to_string(),
                        priority: 0,
                    },
                )
                .await
                .map_err(|e| e.to_string())?;
                transcript = stt
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .to_string();
            }
            let sample = state
                .db
                .insert_voice_sample(
                    &profile.id,
                    &dst_wav.to_string_lossy(),
                    &transcript,
                    duration_sec,
                )
                .await
                .map_err(|e| e.to_string())?;

            Ok(json!({
                "voice_id": profile.id,
                "name": profile.name,
                "sample_id": sample.id,
                "duration_sec": duration_sec,
                "transcript": transcript,
            }))
        }
        "speak_text" => {
            let text = args
                .get("text")
                .and_then(Value::as_str)
                .ok_or_else(|| "text is required".to_string())?;
            let mut extra = serde_json::Map::new();
            if let Some(emotion) = args
                .get("emotion")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                extra.insert("emotion".to_string(), json!(emotion));
            }
            if let Some(style_prompt) = args
                .get("style_prompt")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                extra.insert("voice_design_prompt".to_string(), json!(style_prompt));
            }
            run_tts_pipeline(
                state,
                TtsPipelineRequest {
                    model_id_or_repo: args
                        .get("model_id")
                        .and_then(Value::as_str)
                        .map(str::to_string),
                    text: text.to_string(),
                    voice_id_or_name: args
                        .get("voice")
                        .and_then(Value::as_str)
                        .map(str::to_string),
                    speed: args.get("speed").and_then(Value::as_f64).unwrap_or(1.0) as f32,
                    language: args
                        .get("language")
                        .and_then(Value::as_str)
                        .map(str::to_string),
                    extra_params: Value::Object(extra),
                    priority: 1,
                    record_history: true,
                    pcm_tx: None,
                },
            )
            .await
            .map_err(|e| e.to_string())
        }
        "transcribe_audio" => {
            let audio_path = args
                .get("audio_path")
                .and_then(Value::as_str)
                .ok_or_else(|| "audio_path is required".to_string())?;
            let src = PathBuf::from(audio_path)
                .canonicalize()
                .map_err(|_| format!("Audio file not found: {audio_path}"))?;
            let res = run_stt_pipeline(
                state,
                SttPipelineRequest {
                    model_id_or_repo: args
                        .get("model_id")
                        .and_then(Value::as_str)
                        .map(str::to_string),
                    audio_path: src,
                    language: args
                        .get("language")
                        .and_then(Value::as_str)
                        .map(str::to_string),
                    task: "transcribe".to_string(),
                    priority: 0,
                },
            )
            .await
            .map_err(|e| e.to_string())?;
            let fmt = args
                .get("response_format")
                .and_then(Value::as_str)
                .unwrap_or("json")
                .to_ascii_lowercase();
            let segments: Vec<TranscriptSegment> = res
                .get("segments")
                .cloned()
                .and_then(|v| serde_json::from_value(v).ok())
                .unwrap_or_default();
            let text = res.get("text").and_then(Value::as_str).unwrap_or("");
            if fmt == "srt" {
                Ok(json!({ "srt": format_segments_as_srt(&segments), "text": text }))
            } else if fmt == "vtt" {
                Ok(json!({ "vtt": format_segments_as_vtt(&segments), "text": text }))
            } else {
                Ok(res)
            }
        }
        "render_dialogue" => {
            let raw_lines = args
                .get("lines")
                .cloned()
                .ok_or_else(|| "lines is required".to_string())?;
            let lines: Vec<DialogueLine> =
                serde_json::from_value(raw_lines).map_err(|e| format!("invalid lines: {e}"))?;
            let fmt = args
                .get("output_format")
                .and_then(Value::as_str)
                .unwrap_or("wav");
            let fmt = if matches!(fmt, "wav" | "mp3" | "flac") {
                fmt
            } else {
                "wav"
            };
            render_dialogue_pipeline(
                state,
                lines,
                args.get("default_model_id")
                    .and_then(Value::as_str)
                    .map(str::to_string),
                args.get("pause_between_sec")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.35),
                Some(-16.0),
                fmt.to_string(),
            )
            .await
            .map_err(|e| e.to_string())
        }
        "dub_srt" => {
            let srt_text = args
                .get("srt_text")
                .and_then(Value::as_str)
                .ok_or_else(|| "srt_text is required".to_string())?;
            let fmt = args
                .get("output_format")
                .and_then(Value::as_str)
                .unwrap_or("wav");
            let fmt = if matches!(fmt, "wav" | "mp3" | "flac") {
                fmt
            } else {
                "wav"
            };
            dub_srt_pipeline(
                state,
                DubSrtParams {
                    srt_text: Some(srt_text.to_string()),
                    entries: None,
                    default_model_id: args
                        .get("default_model_id")
                        .and_then(Value::as_str)
                        .map(str::to_string),
                    default_voice_id: args
                        .get("default_voice_id")
                        .and_then(Value::as_str)
                        .map(str::to_string),
                    time_stretch: args
                        .get("time_stretch")
                        .and_then(Value::as_bool)
                        .unwrap_or(true),
                    max_speedup: 1.65,
                    normalize_lufs: Some(-16.0),
                    output_format: fmt.to_string(),
                    video_path: None,
                    original_audio_mode: "mute".to_string(),
                    original_volume: 0.2,
                    output_stem: None,
                },
            )
            .await
            .map_err(|e| e.to_string())
        }
        "export_audiobook" => {
            let title = args
                .get("title")
                .and_then(Value::as_str)
                .ok_or_else(|| "title is required".to_string())?;
            let raw_chapters = args
                .get("chapters")
                .cloned()
                .ok_or_else(|| "chapters is required".to_string())?;
            let chapters: Vec<AudiobookChapter> = serde_json::from_value(raw_chapters)
                .map_err(|e| format!("invalid chapters: {e}"))?;
            export_audiobook_pipeline(
                state,
                AudiobookExportParams {
                    title: title.to_string(),
                    author: args
                        .get("author")
                        .and_then(Value::as_str)
                        .unwrap_or("Voice Studio")
                        .to_string(),
                    chapters,
                    default_model_id: args
                        .get("default_model_id")
                        .and_then(Value::as_str)
                        .map(str::to_string),
                    default_voice_id: args
                        .get("default_voice_id")
                        .and_then(Value::as_str)
                        .map(str::to_string),
                    normalize_lufs: Some(-16.0),
                    default_speed: 1.0,
                    sentence_pause_sec: 0.0,
                    newline_pause_sec: 0.0,
                    chapter_pause_sec: 1.5,
                    speak_chapter_title: true,
                    output_format: "m4b".to_string(),
                    cover_image_base64: None,
                },
            )
            .await
            .map_err(|e| e.to_string())
        }
        "get_job_status" => {
            let job_id = args
                .get("job_id")
                .and_then(Value::as_str)
                .ok_or_else(|| "job_id is required".to_string())?;
            match state.queue.get_job(job_id).await {
                Some(job) => {
                    let mut obj = serde_json::to_value(job)
                        .ok()
                        .and_then(|v| v.as_object().cloned())
                        .unwrap_or_default();
                    obj.insert("found".to_string(), json!(true));
                    Ok(Value::Object(obj))
                }
                None => Ok(json!({ "found": false, "job_id": job_id })),
            }
        }
        "get_system_status" => Ok(json!({
            "status": "ok",
            "hardware": state.hardware,
            "pool": state.pool.status().await,
            "jobs_count": state.queue.list_jobs().await.len(),
        })),
        other => Err(format!("Unknown MCP tool: {other}")),
    }
}

async fn handle_mcp_post(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    let Some(method) = body.get("method").and_then(Value::as_str) else {
        return jsonrpc_err(
            body.get("id").cloned().unwrap_or(Value::Null),
            -32600,
            "Invalid Request: missing method",
        );
    };
    let Some(id) = body.get("id").cloned() else {
        // JSON-RPC notification (e.g., notifications/initialized).
        return StatusCode::ACCEPTED.into_response();
    };
    let params = body.get("params").cloned().unwrap_or_else(|| json!({}));

    match method {
        "initialize" => {
            let protocol = params
                .get("protocolVersion")
                .and_then(Value::as_str)
                .unwrap_or("2025-03-26");
            jsonrpc_ok(
                id,
                json!({
                    "protocolVersion": protocol,
                    "capabilities": { "tools": { "listChanged": false } },
                    "serverInfo": {
                        "name": "Voice Studio",
                        "version": env!("CARGO_PKG_VERSION"),
                    },
                }),
            )
        }
        "ping" => jsonrpc_ok(id, json!({})),
        "tools/list" => jsonrpc_ok(id, json!({ "tools": mcp_tools_schema() })),
        "tools/call" => {
            let Some(tool_name) = params.get("name").and_then(Value::as_str) else {
                return jsonrpc_err(id, -32602, "Invalid params: missing tool name");
            };
            let args = params.get("arguments").unwrap_or(&Value::Null);
            match call_tool(state, tool_name, args).await {
                Ok(data) => {
                    let text = serde_json::to_string(&data).unwrap_or_else(|_| "{}".to_string());
                    jsonrpc_ok(
                        id,
                        json!({
                            "content": [{ "type": "text", "text": text }],
                            "structuredContent": data,
                            "isError": false,
                        }),
                    )
                }
                Err(err) => jsonrpc_ok(
                    id,
                    json!({
                        "content": [{ "type": "text", "text": err }],
                        "isError": true,
                    }),
                ),
            }
        }
        _ => jsonrpc_err(id, -32601, &format!("Method not found: {method}")),
    }
}
