//! Installed model management routes (`/api/v1/models`).

use std::sync::Arc;
use std::time::Duration;

use axum::extract::{Path as AxumPath, Query, State};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::error::AppError;
use crate::hf::catalog::{
    compute_model_dependents, get_model_capabilities, get_model_estimated_ram_bytes,
    get_model_requires_tasks,
};
use crate::inference::{acquire_driver_worker, resolve_driver};
use crate::state::AppState;
use crate::workers::load_driver_registry;

/// Register installed model listing, loading, preset inspection, and deletion routes.
pub fn router() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/v1/models", get(list_models))
        .route("/api/v1/models/{model_id}/load", post(load_model))
        .route("/api/v1/models/{model_id}/voices", get(list_model_voices))
        .route("/api/v1/models/{model_id}", delete(delete_model))
}

#[derive(Debug, Deserialize, Default)]
struct LoadQuery {
    #[serde(rename = "async", default)]
    is_async: bool,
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
            let runtime = active_slot
                .and_then(|s| s.get("runtime").and_then(Value::as_str))
                .map(str::to_string);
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
                "estimated_ram_bytes": estimated_ram_bytes,
                "capabilities": caps,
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
    let pool = state.pool.status().await;
    Ok(Json(json!({
        "loaded": true,
        "model_id": model.id,
        "pool": pool,
    })))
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

    let db_presets = state
        .db
        .list_voice_profiles(Some("preset"), Some(&model.id))
        .await?;
    if !db_presets.is_empty() {
        let voices: Vec<Value> = db_presets
            .into_iter()
            .map(|p| {
                let tags: Value = serde_json::from_str(&p.tags_json).unwrap_or_else(|_| json!([]));
                json!({
                    "id": p.preset_voice_id.as_deref().unwrap_or(&p.id),
                    "profile_id": p.id,
                    "name": p.name,
                    "description": p.description,
                    "language": p.language,
                    "gender": p.gender,
                    "age": p.age,
                    "accent": p.accent,
                    "style": p.style,
                    "tags": tags,
                    "favorite": p.favorite,
                    "is_default": p.is_default,
                })
            })
            .collect();
        return Ok(Json(json!({ "voices": voices })));
    }

    if let Some(worker) = state.pool.get_loaded_worker(&model.id).await
        && let Ok(res) = worker
            .call("list_voices", json!({}), Duration::from_secs(15), None)
            .await
    {
        return Ok(Json(json!({
            "voices": res.get("voices").cloned().unwrap_or_else(|| json!([])),
        })));
    }
    Ok(Json(json!({ "voices": [] })))
}

async fn delete_model(
    AxumPath(model_id): AxumPath<String>,
    State(state): State<Arc<AppState>>,
) -> Result<Json<Value>, AppError> {
    let existed = state.db.get_model(&model_id).await?.is_some();
    if !existed {
        return Err(AppError::NotFound("Model not found".into()));
    }
    let _ = state.pool.unload_model(&model_id).await;
    let deleted = state.db.delete_model(&model_id).await?;
    Ok(Json(json!({
        "deleted": deleted,
        "id": model_id,
    })))
}
