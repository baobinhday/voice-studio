//! Hugging Face Model Hub inspection, catalog, bundle, search, download, and rescan routes.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use axum::extract::{Query, State};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::error::AppError;
use crate::hf::catalog::{
    find_bundle, get_compatible_catalog, repo_id_variants, resolve_feature_readiness,
    resolve_install_plan, summarize_hardware,
};
use crate::hf::downloader::{
    ResumeSpec, install_bundle_job, install_hf_model_job, sync_local_hf_cache_report,
};
use crate::hf::inspector::{inspect_repo, resolve_hf_endpoint, search_hf_models};
use crate::state::AppState;
use crate::workers::load_driver_registry;

/// Register `/api/v1/hf/*` routes.
pub fn router() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/v1/hf/catalog", get(hf_catalog))
        .route("/api/v1/hf/bundles", get(hf_bundles))
        .route("/api/v1/hf/search", get(hf_search))
        .route("/api/v1/hf/inspect", post(hf_inspect))
        .route("/api/v1/hf/install", post(hf_install))
        .route("/api/v1/hf/install-bundle", post(hf_install_bundle))
        .route("/api/v1/hf/downloads", get(hf_downloads))
        .route("/api/v1/hf/downloads/pause", post(hf_download_pause))
        .route("/api/v1/hf/downloads/resume", post(hf_download_resume))
        .route("/api/v1/hf/downloads/cancel", post(hf_download_cancel))
        .route("/api/v1/hf/rescan", post(hf_rescan_cache))
}

#[derive(Debug, Deserialize, Default)]
struct CatalogQuery {
    task: Option<String>,
    #[serde(default)]
    smooth_only: bool,
}

#[derive(Debug, Deserialize, Default)]
struct SearchQuery {
    #[serde(default)]
    q: String,
    task: Option<String>,
    #[serde(default = "default_limit")]
    limit: usize,
    #[serde(default = "default_true")]
    compatible_only: bool,
    #[serde(default)]
    smooth_only: bool,
}

fn default_limit() -> usize {
    12
}

const fn default_true() -> bool {
    true
}

#[derive(Debug, Deserialize)]
struct InspectRequest {
    repo_id: String,
    hf_token: Option<String>,
}

#[derive(Debug, Deserialize)]
struct InstallRequest {
    repo_id: String,
    driver_override: Option<String>,
    #[serde(default)]
    trust_remote_code_approved: bool,
    hf_token: Option<String>,
    #[serde(default = "default_true")]
    include_dependencies: bool,
}

#[derive(Debug, Deserialize, Default)]
struct InstallBundleRequest {
    bundle_id: Option<String>,
    #[serde(default)]
    repo_ids: Vec<String>,
    #[serde(default)]
    overrides: HashMap<String, String>,
    #[serde(default = "default_true")]
    include_dependencies: bool,
    #[serde(default)]
    trust_remote_code_approved: bool,
    hf_token: Option<String>,
}

#[derive(Debug, Deserialize)]
struct DownloadActionRequest {
    repo_id: String,
}

async fn installed_repo_map(state: &AppState) -> Result<HashMap<String, (String, bool)>, AppError> {
    let pool_status = state.pool.status().await;
    let loaded_ids: HashSet<String> = pool_status
        .get("slots")
        .and_then(Value::as_object)
        .into_iter()
        .flat_map(|m| m.values())
        .filter_map(|s| s.get("model_id").and_then(Value::as_str).map(str::to_string))
        .collect();
    let rows = state.db.list_models().await?;
    let mut map = HashMap::new();
    for row in rows {
        let info = (row.id.clone(), loaded_ids.contains(&row.id));
        for variant in repo_id_variants(&row.hf_repo_id) {
            map.insert(variant, info.clone());
        }
    }
    Ok(map)
}

fn annotate_installed(mut items: Vec<Value>, installed: &HashMap<String, (String, bool)>) -> Vec<Value> {
    for item in &mut items {
        let Some(obj) = item.as_object_mut() else {
            continue;
        };
        let repo_id = obj
            .get("repo_id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let mut candidates: Vec<String> = repo_id_variants(&repo_id).into_iter().collect();
        if let Some(aliases) = obj.get("aliases").and_then(Value::as_array) {
            for a in aliases {
                if let Some(s) = a.as_str() {
                    candidates.push(s.to_ascii_lowercase());
                }
            }
        }
        let matched = candidates.iter().find_map(|c| installed.get(c));
        obj.insert("installed".to_string(), json!(matched.is_some()));
        obj.insert(
            "installed_model_id".to_string(),
            matched.map_or(Value::Null, |(id, _)| json!(id)),
        );
        obj.insert(
            "loaded".to_string(),
            json!(matched.is_some_and(|(_, loaded)| *loaded)),
        );
    }
    items
}

async fn hf_catalog(
    Query(query): Query<CatalogQuery>,
    State(state): State<Arc<AppState>>,
) -> Result<Json<Value>, AppError> {
    let items = get_compatible_catalog(
        &state.hardware,
        query.task.as_deref(),
        query.smooth_only,
    );
    let installed = installed_repo_map(&state).await?;
    Ok(Json(json!({
        "hardware": summarize_hardware(&state.hardware),
        "items": annotate_installed(items, &installed),
    })))
}

async fn hf_bundles(State(state): State<Arc<AppState>>) -> Result<Json<Value>, AppError> {
    let cfg = state.settings.read().await.clone();
    let registry = load_driver_registry(&cfg);
    let installed = state.db.list_models().await?;
    let readiness = resolve_feature_readiness(&state.hardware, &installed, &registry);
    Ok(Json(json!({
        "hardware": summarize_hardware(&state.hardware),
        "bundles": readiness,
    })))
}

async fn hf_search(
    Query(query): Query<SearchQuery>,
    State(state): State<Arc<AppState>>,
) -> Result<Json<Value>, AppError> {
    let cfg = state.settings.read().await.clone();
    let endpoint = resolve_hf_endpoint(cfg.hf_endpoint.as_deref());
    let limit = query.limit.clamp(1, 30);
    let res = search_hf_models(
        &state.http_client,
        &endpoint,
        &query.q,
        query.task.as_deref(),
        limit,
        cfg.hf_token.as_deref(),
        &state.hardware,
        query.compatible_only,
        query.smooth_only,
    )
    .await?;
    let raw_items = res
        .get("items")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let installed = installed_repo_map(&state).await?;
    Ok(Json(json!({
        "items": annotate_installed(raw_items, &installed),
        "filtered_out_count": res.get("filtered_out_count").and_then(Value::as_u64).unwrap_or(0),
        "hardware": summarize_hardware(&state.hardware),
    })))
}

async fn hf_inspect(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<InspectRequest>,
) -> Result<Json<Value>, AppError> {
    let cfg = state.settings.read().await.clone();
    let endpoint = resolve_hf_endpoint(cfg.hf_endpoint.as_deref());
    let token = payload
        .hf_token
        .as_deref()
        .or(cfg.hf_token.as_deref());
    let res = inspect_repo(
        &state.http_client,
        &endpoint,
        &payload.repo_id,
        &state.hardware,
        token,
    )
    .await?;
    Ok(Json(serde_json::to_value(res).unwrap_or_else(|_| json!({}))))
}

async fn hf_install(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<InstallRequest>,
) -> Result<Json<Value>, AppError> {
    let cfg = state.settings.read().await.clone();
    if payload.include_dependencies && payload.driver_override.as_deref().is_none_or(|s| s.trim().is_empty()) {
        let registry = load_driver_registry(&cfg);
        let installed = state.db.list_models().await?;
        let plan = resolve_install_plan(
            &state.hardware,
            &installed,
            &registry,
            None,
            std::slice::from_ref(&payload.repo_id),
            &HashMap::new(),
            true,
        )?;
        if plan.len() > 1 {
            let bundle_name = payload
                .repo_id
                .rsplit('/')
                .next()
                .unwrap_or(&payload.repo_id)
                .to_string();
            let job_id = install_bundle_job(
                plan.clone(),
                format!("deps:{}", payload.repo_id),
                bundle_name,
                payload.trust_remote_code_approved,
                payload.hf_token,
                cfg,
                state.db.clone(),
                state.event_bus.clone(),
                state.hardware.clone(),
                state.queue.clone(),
                state.downloads.clone(),
                state.http_client.clone(),
            )
            .await?;
            return Ok(Json(json!({ "job_id": job_id, "status": "queued", "plan": plan })));
        }
    }

    let job_id = install_hf_model_job(
        payload.repo_id,
        payload.driver_override,
        payload.trust_remote_code_approved,
        payload.hf_token,
        cfg,
        state.db.clone(),
        state.event_bus.clone(),
        state.hardware.clone(),
        state.queue.clone(),
        state.downloads.clone(),
        state.http_client.clone(),
    )
    .await?;
    Ok(Json(json!({ "job_id": job_id, "status": "queued" })))
}

async fn hf_install_bundle(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<InstallBundleRequest>,
) -> Result<Json<Value>, AppError> {
    if payload.bundle_id.as_deref().is_none_or(|s| s.trim().is_empty())
        && payload.repo_ids.is_empty()
    {
        return Err(AppError::BadRequest(
            "bundle_id or repo_ids is required".into(),
        ));
    }
    let cfg = state.settings.read().await.clone();
    let registry = load_driver_registry(&cfg);
    let installed = state.db.list_models().await?;
    let plan = resolve_install_plan(
        &state.hardware,
        &installed,
        &registry,
        payload.bundle_id.as_deref(),
        &payload.repo_ids,
        &payload.overrides,
        payload.include_dependencies,
    )?;
    if plan.is_empty() {
        return Ok(Json(json!({
            "job_id": Value::Null,
            "status": "already_satisfied",
            "plan": [],
            "already_satisfied": true,
        })));
    }
    let bundle_id = payload
        .bundle_id
        .clone()
        .unwrap_or_else(|| "custom".to_string());
    let bundle_name = find_bundle(&bundle_id)
        .map(|s| s.name_en.to_string())
        .unwrap_or_else(|| bundle_id.clone());
    let job_id = install_bundle_job(
        plan.clone(),
        bundle_id,
        bundle_name,
        payload.trust_remote_code_approved,
        payload.hf_token,
        cfg,
        state.db.clone(),
        state.event_bus.clone(),
        state.hardware.clone(),
        state.queue.clone(),
        state.downloads.clone(),
        state.http_client.clone(),
    )
    .await?;
    Ok(Json(json!({
        "job_id": job_id,
        "status": "queued",
        "plan": plan,
        "already_satisfied": false,
    })))
}

async fn hf_downloads(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({ "downloads": state.downloads.list_downloads().await }))
}

async fn hf_download_pause(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<DownloadActionRequest>,
) -> Result<Json<Value>, AppError> {
    let paused = state
        .downloads
        .pause(&payload.repo_id, &state.event_bus, &state.queue)
        .await
        .ok_or_else(|| AppError::NotFound(format!("No active download for '{}'", payload.repo_id)))?;
    Ok(Json(json!({ "status": "paused", "download": paused })))
}

async fn hf_download_resume(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<DownloadActionRequest>,
) -> Result<Json<Value>, AppError> {
    let spec = state
        .downloads
        .get_resume_spec(&payload.repo_id)
        .await
        .ok_or_else(|| AppError::NotFound(format!("No paused download for '{}'", payload.repo_id)))?;
    let cfg = state.settings.read().await.clone();
    let job_id = match spec {
        ResumeSpec::Single {
            repo_id,
            driver_override,
            trust_remote_code_approved,
            hf_token,
        } => {
            install_hf_model_job(
                repo_id,
                driver_override,
                trust_remote_code_approved,
                hf_token,
                cfg,
                state.db.clone(),
                state.event_bus.clone(),
                state.hardware.clone(),
                state.queue.clone(),
                state.downloads.clone(),
                state.http_client.clone(),
            )
            .await?
        }
        ResumeSpec::Bundle {
            bundle_id,
            bundle_name,
            plan,
            trust_remote_code_approved,
            hf_token,
        } => {
            install_bundle_job(
                plan,
                bundle_id,
                bundle_name,
                trust_remote_code_approved,
                hf_token,
                cfg,
                state.db.clone(),
                state.event_bus.clone(),
                state.hardware.clone(),
                state.queue.clone(),
                state.downloads.clone(),
                state.http_client.clone(),
            )
            .await?
        }
    };
    state.downloads.mark_resumed(&payload.repo_id).await;
    Ok(Json(json!({
        "job_id": job_id,
        "status": "queued",
        "repo_id": payload.repo_id,
    })))
}

async fn hf_download_cancel(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<DownloadActionRequest>,
) -> Result<Json<Value>, AppError> {
    let hf_home = state.settings.read().await.hf_home.clone();
    let res = state
        .downloads
        .cancel(&payload.repo_id, &hf_home, &state.event_bus, &state.queue)
        .await
        .ok_or_else(|| {
            AppError::NotFound(format!(
                "No active or paused download for '{}'",
                payload.repo_id
            ))
        })?;
    Ok(Json(res))
}

async fn hf_rescan_cache(State(state): State<Arc<AppState>>) -> Result<Json<Value>, AppError> {
    let cfg = state.settings.read().await.clone();
    let report = sync_local_hf_cache_report(&cfg, &state.db, &state.hardware).await?;
    if let Some(pruned) = report.get("pruned").and_then(Value::as_array) {
        for item in pruned {
            if let Some(id) = item.get("id").and_then(Value::as_str) {
                let _ = state.pool.unload_model(id).await;
            }
        }
    }
    Ok(Json(report))
}
