// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
//! Hugging Face Model Hub inspection, catalog, bundle, search, download, and rescan routes.

use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use axum::extract::{Query, State};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::{RwLock, Semaphore};
use tokio::task::JoinSet;

use crate::config::Settings;
use crate::error::AppError;
use crate::hardware::{
    DISK_LOW_REMAINING_WARN_BYTES, DISK_SAFETY_BUFFER_BYTES, ESTIMATED_PYTHON_VENV_BYTES,
    assess_disk_space, disk_space_for_path,
};
use crate::hf::catalog::{
    catalog_entry_supports_emotions, detect_native_runtime_hint, find_bundle,
    get_compatible_catalog, hf_source_repo, repo_id_variants, resolve_feature_readiness,
    resolve_install_plan, summarize_hardware,
};
use crate::hf::downloader::{
    ResumeSpec, check_installed_model_updates, install_bundle_job, install_hf_model_job,
    sync_local_hf_cache_report, update_installed_model_job,
};
use crate::hf::inspector::{inspect_repo, resolve_hf_endpoint, search_hf_models};
use crate::state::AppState;
use crate::workers::load_driver_registry;

const UPDATE_CACHE_TTL: Duration = Duration::from_secs(6 * 60 * 60);
static UPDATE_CHECK_CACHE: OnceLock<RwLock<Option<(Instant, Value)>>> = OnceLock::new();

fn updates_cache() -> &'static RwLock<Option<(Instant, Value)>> {
    UPDATE_CHECK_CACHE.get_or_init(|| RwLock::new(None))
}

/// Clear the cached Hugging Face model update check result (called on install/update/delete/rescan).
pub async fn invalidate_model_updates_cache() {
    *updates_cache().write().await = None;
}

#[derive(Debug, Deserialize, Default)]
struct UpdatesQuery {
    #[serde(default)]
    force: bool,
}

#[derive(Debug, Deserialize)]
struct UpdateModelRequest {
    model_id: String,
    #[serde(default)]
    trust_remote_code_approved: bool,
    hf_token: Option<String>,
}

/// Register `/api/v1/hf/*` routes.
pub fn router() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/v1/hf/catalog", get(hf_catalog))
        .route("/api/v1/hf/bundles", get(hf_bundles))
        .route("/api/v1/hf/search", get(hf_search))
        .route("/api/v1/hf/inspect", post(hf_inspect))
        .route("/api/v1/hf/install", post(hf_install))
        .route("/api/v1/hf/install-bundle", post(hf_install_bundle))
        .route("/api/v1/hf/updates", get(hf_check_updates))
        .route("/api/v1/hf/update", post(hf_update_model))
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
    sort: Option<String>,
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

const HF_METRICS_TTL: Duration = Duration::from_secs(6 * 60 * 60);

struct HfMetricsCache {
    fetched_at: Option<Instant>,
    rate_limited_until: Option<Instant>,
    entries: HashMap<String, (u64, u64)>,
}

fn hf_metrics_cache() -> &'static RwLock<HfMetricsCache> {
    static CACHE: OnceLock<RwLock<HfMetricsCache>> = OnceLock::new();
    CACHE.get_or_init(|| {
        RwLock::new(HfMetricsCache {
            fetched_at: None,
            rate_limited_until: None,
            entries: HashMap::new(),
        })
    })
}

fn hf_metrics_in_flight() -> &'static AtomicBool {
    static FLAG: AtomicBool = AtomicBool::new(false);
    &FLAG
}

fn tier_sort_rank(tier: &str) -> u8 {
    match tier {
        "optimal" => 0,
        "compatible" => 1,
        "heavy" => 2,
        _ => 3,
    }
}

async fn get_cached_hf_metrics(
    client: reqwest::Client,
    endpoint: String,
    repo_ids: Vec<String>,
    token: Option<String>,
) -> HashMap<String, (u64, u64)> {
    if std::env::var("VOICE_STUDIO_DISABLE_HF_METRICS")
        .ok()
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    {
        return HashMap::new();
    }
    let cache = hf_metrics_cache();
    {
        let guard = cache.read().await;
        if guard
            .rate_limited_until
            .is_some_and(|until| Instant::now() < until)
        {
            return guard.entries.clone();
        }
        let fresh = guard
            .fetched_at
            .is_some_and(|t| t.elapsed() < HF_METRICS_TTL);
        let covers_all = repo_ids
            .iter()
            .all(|id| guard.entries.contains_key(&id.to_ascii_lowercase()));
        if fresh && covers_all {
            return guard.entries.clone();
        }
    }

    let missing_repos: Vec<String> = {
        let guard = cache.read().await;
        let fresh = guard
            .fetched_at
            .is_some_and(|t| t.elapsed() < HF_METRICS_TTL);
        if fresh {
            repo_ids
                .into_iter()
                .filter(|id| !guard.entries.contains_key(&id.to_ascii_lowercase()))
                .collect()
        } else {
            repo_ids
        }
    };

    if !missing_repos.is_empty()
        && hf_metrics_in_flight()
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    {
        let has_token = token.as_deref().is_some_and(|s| !s.trim().is_empty());
        let handle = tokio::spawn(async move {
            let sem = Arc::new(Semaphore::new(if has_token { 4 } else { 2 }));
            let rate_limited = Arc::new(AtomicBool::new(false));
            let mut set = JoinSet::new();
            let base = endpoint.trim_end_matches('/').to_string();
            for repo_id in missing_repos {
                let permit_sem = sem.clone();
                let cli = client.clone();
                let base_url = base.clone();
                let tok = token.clone();
                let rl_flag = rate_limited.clone();
                set.spawn(async move {
                    if rl_flag.load(Ordering::Acquire) {
                        return None;
                    }
                    let Ok(_permit) = permit_sem.acquire_owned().await else {
                        return None;
                    };
                    if rl_flag.load(Ordering::Acquire) {
                        return None;
                    }
                    let url = format!("{base_url}/api/models/{}", hf_source_repo(&repo_id));
                    let mut req = cli.get(&url).timeout(Duration::from_secs(3));
                    if let Some(t) = tok.as_deref().filter(|s| !s.trim().is_empty()) {
                        req = req.bearer_auth(t.trim());
                    }
                    let resp = req.send().await.ok()?;
                    if resp.status() == reqwest::StatusCode::TOO_MANY_REQUESTS {
                        rl_flag.store(true, Ordering::Release);
                        return None;
                    }
                    if !resp.status().is_success() {
                        return None;
                    }
                    let body: Value = resp.json().await.ok()?;
                    let downloads = body.get("downloads").and_then(Value::as_u64).unwrap_or(0);
                    let likes = body.get("likes").and_then(Value::as_u64).unwrap_or(0);
                    Some((repo_id.to_ascii_lowercase(), (downloads, likes)))
                });
            }
            let mut updates = Vec::new();
            while let Some(res) = set.join_next().await {
                if let Ok(Some(pair)) = res {
                    updates.push(pair);
                }
            }
            {
                let mut guard = cache.write().await;
                for (k, v) in updates {
                    guard.entries.insert(k, v);
                }
                if rate_limited.load(Ordering::Acquire) {
                    guard.rate_limited_until = Some(Instant::now() + Duration::from_secs(30 * 60));
                } else {
                    guard.fetched_at = Some(Instant::now());
                    guard.rate_limited_until = None;
                }
            }
            hf_metrics_in_flight().store(false, Ordering::Release);
        });
        let _ = tokio::time::timeout(Duration::from_millis(1800), handle).await;
    }

    cache.read().await.entries.clone()
}

async fn installed_repo_map_and_usage(
    state: &AppState,
) -> Result<(HashMap<String, (String, bool)>, HashMap<String, u64>), AppError> {
    let pool_status = state.pool.status().await;
    let loaded_ids: HashSet<String> = pool_status
        .get("slots")
        .and_then(Value::as_object)
        .into_iter()
        .flat_map(|m| m.values())
        .filter_map(|s| s.get("model_id").and_then(Value::as_str).map(str::to_string))
        .collect();
    let rows = state.db.list_models().await?;
    let usage_by_id = state.db.get_model_usage_counts().await?;
    let mut map = HashMap::new();
    let mut usage_by_variant = HashMap::new();
    for row in rows {
        let info = (row.id.clone(), loaded_ids.contains(&row.id));
        let usage = usage_by_id.get(&row.id).copied().unwrap_or(0);
        for variant in repo_id_variants(&row.hf_repo_id) {
            map.insert(variant.clone(), info.clone());
            *usage_by_variant.entry(variant).or_insert(0) += usage;
        }
    }
    Ok((map, usage_by_variant))
}

async fn installed_repo_map(state: &AppState) -> Result<HashMap<String, (String, bool)>, AppError> {
    Ok(installed_repo_map_and_usage(state).await?.0)
}

fn annotate_catalog_items(
    mut items: Vec<Value>,
    installed: &HashMap<String, (String, bool)>,
    usage_by_variant: &HashMap<String, u64>,
    hf_metrics: &HashMap<String, (u64, u64)>,
) -> Vec<Value> {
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
        let mut seen_variants = HashSet::new();
        let usage_count: u64 = candidates
            .iter()
            .filter(|c| seen_variants.insert((*c).clone()))
            .filter_map(|c| usage_by_variant.get(c))
            .sum();
        let (downloads, likes) = hf_metrics
            .get(&repo_id.to_ascii_lowercase())
            .copied()
            .unwrap_or((0, 0));
        obj.insert("installed".to_string(), json!(matched.is_some()));
        obj.insert(
            "installed_model_id".to_string(),
            matched.map_or(Value::Null, |(id, _)| json!(id)),
        );
        obj.insert(
            "loaded".to_string(),
            json!(matched.is_some_and(|(_, loaded)| *loaded)),
        );
        obj.insert("downloads".to_string(), json!(downloads));
        obj.insert("likes".to_string(), json!(likes));
        obj.insert("usage_count".to_string(), json!(usage_count));
    }
    items
}

fn sort_catalog_items(items: &mut [Value], sort: &str) {
    items.sort_by_key(|v| {
        let downloads = v.get("downloads").and_then(Value::as_u64).unwrap_or(0);
        let usage = v.get("usage_count").and_then(Value::as_u64).unwrap_or(0);
        let installed = u8::from(!v.get("installed").and_then(Value::as_bool).unwrap_or(false));
        let native = u8::from(!v.get("native_supported").and_then(Value::as_bool).unwrap_or(false));
        let featured = u8::from(!v.get("featured").and_then(Value::as_bool).unwrap_or(false));
        let tier = tier_sort_rank(
            v.get("compatibility")
                .and_then(|c| c.get("tier"))
                .and_then(Value::as_str)
                .unwrap_or(""),
        );
        let ram = v
            .get("estimated_ram_bytes")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        match sort {
            "downloads" => (Reverse(downloads), featured as u64, tier as u64, ram),
            "usage" => (Reverse(usage), installed as u64, downloads ^ u64::MAX, tier as u64),
            "ram" => (Reverse(0), ram, tier as u64, downloads ^ u64::MAX),
            _ => (
                Reverse(0),
                ((native as u64) << 16) | ((featured as u64) << 8) | (tier as u64),
                downloads ^ u64::MAX,
                ram,
            ),
        }
    });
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
        let rec_driver = obj
            .get("recommended_driver")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let tags: Vec<String> = obj
            .get("tags")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect();
        let native_runtime = detect_native_runtime_hint(&repo_id, &rec_driver, &tags);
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
        obj.insert("native_supported".to_string(), json!(native_runtime.is_some()));
        obj.insert("native_runtime".to_string(), json!(native_runtime));
        if !obj.contains_key("supports_emotions") {
            let task_type = obj
                .get("task_type")
                .and_then(Value::as_str)
                .unwrap_or("tts");
            obj.insert(
                "supports_emotions".to_string(),
                json!(catalog_entry_supports_emotions(&repo_id, &rec_driver, task_type)),
            );
        }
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
    let repo_ids: Vec<String> = items
        .iter()
        .filter_map(|v| v.get("repo_id").and_then(Value::as_str).map(str::to_string))
        .collect();
    let cfg = state.settings.read().await.clone();
    let endpoint = resolve_hf_endpoint(cfg.hf_endpoint.as_deref());
    let has_token = cfg.hf_token.as_deref().is_some_and(|t| !t.trim().is_empty());
    let sort_mode = query.sort.as_deref().unwrap_or("recommended");
    let hf_metrics = if sort_mode == "downloads" || has_token {
        get_cached_hf_metrics(state.http_client.clone(), endpoint, repo_ids, cfg.hf_token).await
    } else {
        hf_metrics_cache().read().await.entries.clone()
    };
    let (installed, usage_by_variant) = installed_repo_map_and_usage(&state).await?;
    let mut annotated = annotate_catalog_items(items, &installed, &usage_by_variant, &hf_metrics);
    sort_catalog_items(&mut annotated, sort_mode);
    Ok(Json(json!({
        "hardware": summarize_hardware(&state.hardware),
        "items": annotated,
    })))
}

fn is_driver_provisioned(
    cfg: &Settings,
    hw: &crate::hardware::HardwareProfile,
    spec: &crate::workers::DriverSpec,
) -> bool {
    let env_dir = cfg.envs_dir().join(&spec.manifest.id);
    let expected_marker = crate::workers::env_provision_marker_value(&spec.manifest.version, hw);
    [".provisioned", ".installed-version"].iter().any(|marker| {
        std::fs::read_to_string(env_dir.join(marker))
            .is_ok_and(|content| content.trim() == expected_marker)
    })
}

fn estimate_driver_venv_bytes(
    cfg: &Settings,
    hw: &crate::hardware::HardwareProfile,
    registry: &HashMap<String, crate::workers::DriverSpec>,
    driver_id: &str,
    repo_id: &str,
    tags: &[String],
) -> u64 {
    if detect_native_runtime_hint(repo_id, driver_id, tags).is_some() {
        return 0;
    }
    let Some(spec) = registry.get(driver_id) else {
        return 0;
    };
    if spec.manifest.runtime == "native" || is_driver_provisioned(cfg, hw, spec) {
        0
    } else {
        ESTIMATED_PYTHON_VENV_BYTES
    }
}

async fn hf_bundles(State(state): State<Arc<AppState>>) -> Result<Json<Value>, AppError> {
    let cfg = state.settings.read().await.clone();
    let registry = load_driver_registry(&cfg);
    let installed = state.db.list_models().await?;
    let readiness = resolve_feature_readiness(&state.hardware, &installed, &registry);
    let mut unprovisioned_python_drivers: Vec<String> = registry
        .values()
        .filter(|spec| {
            spec.manifest.runtime != "native" && !is_driver_provisioned(&cfg, &state.hardware, spec)
        })
        .map(|spec| spec.manifest.id.clone())
        .collect();
    unprovisioned_python_drivers.sort();
    let hf_home = cfg.hf_home.clone();
    let disk_snap = tokio::task::spawn_blocking(move || disk_space_for_path(&hf_home))
        .await
        .ok()
        .flatten();
    let disk_space = disk_snap.map(|snap| {
        json!({
            "mount_point": snap.mount_point,
            "available_bytes": snap.available_bytes,
            "total_bytes": snap.total_bytes,
            "safety_buffer_bytes": DISK_SAFETY_BUFFER_BYTES,
            "low_warn_bytes": DISK_LOW_REMAINING_WARN_BYTES,
            "estimated_venv_bytes": ESTIMATED_PYTHON_VENV_BYTES,
            "unprovisioned_python_drivers": unprovisioned_python_drivers,
        })
    });
    Ok(Json(json!({
        "hardware": summarize_hardware(&state.hardware),
        "bundles": readiness,
        "disk_space": disk_space,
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
    let mut val = serde_json::to_value(res).unwrap_or_else(|_| json!({}));
    let registry = load_driver_registry(&cfg);
    let recommended_driver = val
        .get("recommended_driver")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let estimated_disk_bytes = val
        .get("estimated_disk_bytes")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let repo_id = val
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or(&payload.repo_id)
        .to_string();
    let tags: Vec<String> = val
        .get("tags")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_string)
        .collect();
    let mut driver_venv_bytes_map: HashMap<String, u64> = HashMap::new();
    if let Some(drivers) = val.get("supported_drivers").and_then(Value::as_array) {
        for drv in drivers.iter().filter_map(Value::as_str) {
            driver_venv_bytes_map.insert(
                drv.to_string(),
                estimate_driver_venv_bytes(&cfg, &state.hardware, &registry, drv, &repo_id, &tags),
            );
        }
    }
    if !recommended_driver.is_empty() && !driver_venv_bytes_map.contains_key(&recommended_driver) {
        driver_venv_bytes_map.insert(
            recommended_driver.clone(),
            estimate_driver_venv_bytes(
                &cfg,
                &state.hardware,
                &registry,
                &recommended_driver,
                &repo_id,
                &tags,
            ),
        );
    }
    let default_venv_bytes = driver_venv_bytes_map
        .get(&recommended_driver)
        .copied()
        .unwrap_or(0);
    let hf_home = cfg.hf_home.clone();
    let disk_snap = tokio::task::spawn_blocking(move || disk_space_for_path(&hf_home))
        .await
        .ok()
        .flatten();
    let disk_space = disk_snap
        .map(|snap| assess_disk_space(&snap, estimated_disk_bytes, default_venv_bytes));
    let token_configured = token
        .map(str::trim)
        .is_some_and(|s| !s.is_empty())
        || ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"].iter().any(|k| {
            std::env::var(k)
                .ok()
                .is_some_and(|v| !v.trim().is_empty())
        });
    let gated_requirement = val
        .get("gated_repo_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(|gid| {
            let alt = val
                .get("recommended_ungated_repo_id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty());
            json!({
                "gated_repo_id": gid,
                "gated_repo_url": format!("https://huggingface.co/{gid}"),
                "token_configured": token_configured,
                "recommended_ungated_repo_id": alt,
            })
        });
    if let Some(obj) = val.as_object_mut() {
        obj.insert("driver_venv_bytes_map".to_string(), json!(driver_venv_bytes_map));
        obj.insert("disk_space".to_string(), json!(disk_space));
        obj.insert("gated_requirement".to_string(), json!(gated_requirement));
    }
    Ok(Json(val))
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
                state.provisioner.clone(),
                state.runtime_provisioner.clone(),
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
        state.provisioner.clone(),
        state.runtime_provisioner.clone(),
        state.http_client.clone(),
    )
    .await?;
    invalidate_model_updates_cache().await;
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
        state.provisioner.clone(),
        state.runtime_provisioner.clone(),
        state.http_client.clone(),
    )
    .await?;
    invalidate_model_updates_cache().await;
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
                state.provisioner.clone(),
                state.runtime_provisioner.clone(),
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
                state.provisioner.clone(),
                state.runtime_provisioner.clone(),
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

async fn hf_check_updates(
    Query(query): Query<UpdatesQuery>,
    State(state): State<Arc<AppState>>,
) -> Result<Json<Value>, AppError> {
    let hf_home = state.settings.read().await.hf_home.clone();
    if !query.force
        && let Some((ts, cached_val)) = updates_cache().read().await.clone()
        && ts.elapsed() < UPDATE_CACHE_TTL
    {
        let disk_space = tokio::task::spawn_blocking(move || disk_space_for_path(&hf_home))
            .await
            .ok()
            .flatten();
        let mut val = cached_val;
        if let Some(obj) = val.as_object_mut() {
            obj.insert("cached".to_string(), json!(true));
            obj.insert("disk_space".to_string(), json!(disk_space));
        }
        return Ok(Json(val));
    }

    let cfg = state.settings.read().await.clone();
    let mut fresh =
        check_installed_model_updates(&cfg, &state.db, &state.hardware, &state.http_client).await?;
    *updates_cache().write().await = Some((Instant::now(), fresh.clone()));
    let disk_space = tokio::task::spawn_blocking(move || disk_space_for_path(&hf_home))
        .await
        .ok()
        .flatten();
    if let Some(obj) = fresh.as_object_mut() {
        obj.insert("cached".to_string(), json!(false));
        obj.insert("disk_space".to_string(), json!(disk_space));
    }
    Ok(Json(fresh))
}

async fn hf_update_model(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<UpdateModelRequest>,
) -> Result<Json<Value>, AppError> {
    invalidate_model_updates_cache().await;
    let res = update_installed_model_job(
        payload.model_id,
        payload.trust_remote_code_approved,
        payload.hf_token,
        state,
    )
    .await?;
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
    invalidate_model_updates_cache().await;
    Ok(Json(report))
}
