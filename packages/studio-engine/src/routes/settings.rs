// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
//! Dynamic Settings (`HF_HOME`, `HF_TOKEN`, slot mode, LAN mode) & Bearer API Key routes.

use std::fs;
use std::net::{SocketAddr, TcpListener, UdpSocket};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;

use axum::extract::{ConnectInfo, Path as AxumPath, State};
use axum::http::Extensions;
use axum::routing::{delete, get};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::config::{
    PerformanceMode, normalize_user_path, paths_equal_normalized, paths_overlap,
    write_network_config,
};
use crate::db::PathRewriteScope;
use crate::error::AppError;
use crate::hf::downloader::sync_local_hf_cache_report;
use crate::security::{generate_api_key, hash_api_key, is_loopback_ip};
use crate::state::AppState;
use crate::workers::SlotMode;

const HF_MIGRATE_SAFETY_BUFFER_BYTES: u64 = 256 * 1024 * 1024;

/// Register settings and API key management routes.
pub fn router() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/v1/settings", get(get_settings).patch(update_settings))
        .route("/api/v1/api-keys", get(list_api_keys).post(create_api_key))
        .route("/api/v1/api-keys/{key_id}", delete(revoke_api_key))
}

#[derive(Debug, Deserialize)]
struct SettingsUpdateRequest {
    lan_mode: Option<bool>,
    port: Option<u16>,
    hf_home: Option<String>,
    #[serde(default)]
    migrate_hf_home: bool,
    hf_token: Option<String>,
    #[serde(default)]
    clear_hf_token: bool,
    idle_unload_sec: Option<u64>,
    slot_mode: Option<String>,
    tts_streaming: Option<bool>,
    performance_mode: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ApiKeyCreateRequest {
    name: String,
}

fn detect_lan_ip() -> Option<String> {
    let sock = UdpSocket::bind("0.0.0.0:0").ok()?;
    sock.connect("8.8.8.8:80").ok()?;
    let ip = sock.local_addr().ok()?.ip().to_string();
    if ip.is_empty() || ip.starts_with("127.") {
        None
    } else {
        Some(ip)
    }
}

fn is_port_available(port: u16, check_lan: bool) -> bool {
    let bind_host = if check_lan { "0.0.0.0" } else { "127.0.0.1" };
    TcpListener::bind((bind_host, port)).is_ok()
}

async fn get_settings(State(state): State<Arc<AppState>>) -> Json<Value> {
    let cfg = state.settings.read().await.clone();
    let lan_mode = state.security.lan_mode().await;
    let active_keys_count = state.security.active_keys_count().await;
    let slot_mode = state.pool.slot_mode().await;
    let configured_port = state.configured_port.load(Ordering::Relaxed);
    // In a container this would be an internal address that clients cannot reach.
    let lan_ip = if cfg.server_mode { None } else { detect_lan_ip() };
    let lan_url = lan_ip.as_ref().map(|ip| format!("http://{ip}:{}", cfg.port));

    Json(json!({
        "server_mode": cfg.server_mode,
        "lan_mode": lan_mode,
        "hf_home": cfg.hf_home.to_string_lossy(),
        "data_dir": cfg.data_dir.to_string_lossy(),
        "idle_unload_sec": cfg.idle_unload_sec,
        "slot_mode": slot_mode.as_str(),
        "tts_streaming": cfg.tts_streaming,
        "performance_mode": cfg.performance_mode.as_str(),
        "hf_token_configured": cfg.hf_token.as_deref().is_some_and(|t| !t.is_empty()),
        "active_api_keys_count": active_keys_count,
        "port": cfg.port,
        "configured_port": configured_port,
        "bind_host": cfg.host,
        "lan_ip": lan_ip,
        "lan_url": lan_url,
    }))
}

fn verify_writable_dir(dir: &Path) -> Result<(), AppError> {
    fs::create_dir_all(dir)
        .map_err(|err| AppError::BadRequest(format!("Cannot create folder '{}': {err}", dir.display())))?;
    let probe = dir.join(".vs_write_probe");
    fs::write(&probe, b"ok").map_err(|err| {
        AppError::BadRequest(format!("Folder '{}' is not writable: {err}", dir.display()))
    })?;
    let _ = fs::remove_file(&probe);
    Ok(())
}

fn dir_regular_bytes_and_files(path: &Path) -> (u64, u64) {
    if !path.exists() {
        return (0, 0);
    }
    let Ok(meta) = fs::symlink_metadata(path) else {
        return (0, 0);
    };
    if meta.file_type().is_symlink() {
        return (0, 1);
    }
    if meta.is_file() {
        return (meta.len(), 1);
    }
    let mut bytes = 0_u64;
    let mut files = 0_u64;
    let mut stack = vec![path.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(entries) = fs::read_dir(cur) else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(m) = fs::symlink_metadata(entry.path()) else {
                continue;
            };
            if m.file_type().is_symlink() {
                files += 1;
            } else if m.is_dir() {
                stack.push(entry.path());
            } else if m.is_file() {
                bytes = bytes.saturating_add(m.len());
                files += 1;
            }
        }
    }
    (bytes, files)
}

fn copy_entry_recursive(src: &Path, dst: &Path) -> std::io::Result<(u64, u64)> {
    let meta = fs::symlink_metadata(src)?;
    if meta.file_type().is_symlink() {
        #[cfg(unix)]
        {
            let target = fs::read_link(src)?;
            if dst.exists() || fs::symlink_metadata(dst).is_ok() {
                let _ = fs::remove_file(dst);
            }
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent)?;
            }
            std::os::unix::fs::symlink(target, dst)?;
            return Ok((0, 1));
        }
        #[cfg(not(unix))]
        {
            // Fallback on non-Unix: copy target if readable.
            let target_meta = fs::metadata(src)?;
            if target_meta.is_file() {
                if let Some(parent) = dst.parent() {
                    fs::create_dir_all(parent)?;
                }
                let copied = fs::copy(src, dst)?;
                return Ok((copied, 1));
            }
            return Ok((0, 0));
        }
    }
    if meta.is_file() {
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)?;
        }
        let copied = fs::copy(src, dst)?;
        return Ok((copied, 1));
    }
    fs::create_dir_all(dst)?;
    let mut total_bytes = 0_u64;
    let mut total_files = 0_u64;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let child_dst = dst.join(entry.file_name());
        let (b, f) = copy_entry_recursive(&entry.path(), &child_dst)?;
        total_bytes = total_bytes.saturating_add(b);
        total_files = total_files.saturating_add(f);
    }
    Ok((total_bytes, total_files))
}

fn move_entry_safe(src: &Path, dst: &Path) -> std::io::Result<(u64, u64, u64)> {
    let (bytes, files) = dir_regular_bytes_and_files(src);
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)?;
    }
    if !dst.exists() && fs::rename(src, dst).is_ok() {
        return Ok((bytes, files, bytes));
    }
    let (copied_bytes, copied_files) = copy_entry_recursive(src, dst)?;
    if src.is_dir() && !fs::symlink_metadata(src)?.file_type().is_symlink() {
        fs::remove_dir_all(src)?;
    } else {
        fs::remove_file(src)?;
    }
    Ok((copied_bytes, copied_files, bytes))
}

fn migrate_hf_home_contents(old_home: &Path, new_home: &Path) -> Result<(u64, u64, u64), AppError> {
    let mut pairs: Vec<(PathBuf, PathBuf)> = Vec::new();
    let old_hub = old_home.join("hub");
    if old_hub.is_dir()
        && let Ok(entries) = fs::read_dir(&old_hub)
    {
        for entry in entries.flatten() {
            let name = entry.file_name();
            pairs.push((entry.path(), new_home.join("hub").join(name)));
        }
    }
    if let Ok(entries) = fs::read_dir(old_home) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            if name.to_string_lossy().starts_with("models--") && entry.path().is_dir() {
                pairs.push((entry.path(), new_home.join(name)));
            }
        }
    }

    let mut needed_bytes = 0_u64;
    for (src, _) in &pairs {
        needed_bytes = needed_bytes.saturating_add(dir_regular_bytes_and_files(src).0);
    }

    if needed_bytes > 0 {
        let old_disk = crate::hardware::disk_space_for_path(old_home);
        let new_disk = crate::hardware::disk_space_for_path(new_home);
        let same_mount = matches!(
            (&old_disk, &new_disk),
            (Some(a), Some(b)) if a.mount_point == b.mount_point
        );
        if !same_mount
            && let Some(disk) = new_disk
            && disk.available_bytes < needed_bytes.saturating_add(HF_MIGRATE_SAFETY_BUFFER_BYTES)
        {
            return Err(AppError::BadRequest(format!(
                "Not enough free space on '{}': need {:.1} GB (+256 MB buffer), available {:.1} GB.",
                disk.mount_point,
                needed_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                disk.available_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
            )));
        }
    }

    let mut migrated_bytes = 0_u64;
    let mut migrated_files = 0_u64;
    let mut freed_bytes = 0_u64;
    for (src, dst) in pairs {
        let (b, f, freed) = move_entry_safe(&src, &dst).map_err(|err| {
            AppError::Internal(format!(
                "Failed to move '{}' to '{}': {err}",
                src.display(),
                dst.display()
            ))
        })?;
        migrated_bytes = migrated_bytes.saturating_add(b);
        migrated_files = migrated_files.saturating_add(f);
        freed_bytes = freed_bytes.saturating_add(freed);
    }

    // Remove empty hub directory left behind after migration.
    if old_hub.is_dir()
        && fs::read_dir(&old_hub).is_ok_and(|mut it| it.next().is_none())
    {
        let _ = fs::remove_dir(&old_hub);
    }

    Ok((migrated_bytes, migrated_files, freed_bytes))
}

async fn update_settings(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<SettingsUpdateRequest>,
) -> Result<Json<Value>, AppError> {
    if state.settings.read().await.server_mode
        && (payload.lan_mode.is_some() || payload.port.is_some() || payload.hf_home.is_some())
    {
        return Err(AppError::BadRequest(
            "lan_mode, port and hf_home are managed by the server configuration.".to_string(),
        ));
    }
    if payload.lan_mode == Some(true) && !state.security.has_active_keys().await {
        return Err(AppError::BadRequest(
            "Create at least one active Bearer API key before enabling LAN mode.".to_string(),
        ));
    }
    if let Some(port) = payload.port
        && !(1024..=65535).contains(&port)
    {
        return Err(AppError::BadRequest(
            "Port must be between 1024 and 65535.".to_string(),
        ));
    }
    if let Some(idle) = payload.idle_unload_sec
        && idle > 86_400
    {
        return Err(AppError::BadRequest(
            "idle_unload_sec must be <= 86400.".to_string(),
        ));
    }
    if let Some(ref mode) = payload.slot_mode
        && !matches!(mode.as_str(), "dual" | "single")
    {
        return Err(AppError::BadRequest(
            "slot_mode must be 'dual' or 'single'.".to_string(),
        ));
    }
    if let Some(ref mode) = payload.performance_mode
        && PerformanceMode::parse(mode).is_none()
    {
        return Err(AppError::BadRequest(
            "performance_mode must be 'eco', 'balanced', or 'max'.".to_string(),
        ));
    }

    let current_port = state.settings.read().await.port;
    let effective_lan = match payload.lan_mode {
        Some(v) => v,
        None => state.security.lan_mode().await,
    };
    if let Some(port) = payload.port
        && port != current_port
        && !is_port_available(port, effective_lan)
    {
        return Err(AppError::Conflict(format!(
            "Port {port} is already in use by another application."
        )));
    }

    let network_file = state.settings.read().await.network_file();
    if let Some(lan_mode) = payload.lan_mode {
        state.security.set_lan_mode(lan_mode).await;
        state.settings.write().await.lan_mode = lan_mode;
        state.db.upsert_setting("lan_mode", &json!(lan_mode)).await?;
    }
    if let Some(port) = payload.port {
        state.configured_port.store(port, Ordering::Relaxed);
        state.db.upsert_setting("port", &json!(port)).await?;
    }
    if payload.lan_mode.is_some() || payload.port.is_some() {
        let lan_now = state.security.lan_mode().await;
        let port_now = state.configured_port.load(Ordering::Relaxed);
        write_network_config(&network_file, lan_now, port_now)?;
    }

    let mut migration_summary: Option<Value> = None;
    if let Some(hf_home_raw) = payload.hf_home {
        let trimmed = hf_home_raw.trim();
        if trimmed.is_empty() {
            return Err(AppError::BadRequest(
                "Model folder path cannot be empty.".to_string(),
            ));
        }
        let resolved = normalize_user_path(trimmed);
        verify_writable_dir(&resolved)?;

        let old_hf_home = state.settings.read().await.hf_home.clone();
        if !paths_equal_normalized(&old_hf_home, &resolved) {
            let has_active_download = state.queue.list_jobs().await.into_iter().any(|j| {
                j.status == "running"
                    && (j.job_type.contains("download")
                        || j.job_type.contains("install")
                        || j.job_type.contains("update"))
            });
            if has_active_download {
                return Err(AppError::Conflict(
                    "Pause or wait for active model downloads before moving the model folder."
                        .to_string(),
                ));
            }
            if payload.migrate_hf_home && paths_overlap(&old_hf_home, &resolved) {
                return Err(AppError::BadRequest(
                    "Cannot migrate between overlapping folders (one folder is inside the other). Choose a separate destination folder.".to_string(),
                ));
            }

            state.pool.unload_all().await;

            let (migrated_bytes, migrated_files, freed_bytes) = if payload.migrate_hf_home {
                let src = old_hf_home.clone();
                let dst = resolved.clone();
                let stats = tokio::task::spawn_blocking(move || migrate_hf_home_contents(&src, &dst))
                    .await
                    .map_err(|err| AppError::Internal(err.to_string()))??;
                state
                    .db
                    .rewrite_path_prefixes(&old_hf_home, &resolved, PathRewriteScope::HfHome)
                    .await?;
                stats
            } else {
                (0, 0, 0)
            };

            state.settings.write().await.hf_home = resolved.clone();
            state
                .db
                .upsert_setting("hf_home", &json!(resolved.to_string_lossy()))
                .await?;

            let cfg_snapshot = state.settings.read().await.clone();
            let discovered_models = sync_local_hf_cache_report(
                &cfg_snapshot,
                &state.db,
                &state.hardware,
            )
            .await
            .ok()
            .and_then(|v| v.get("discovered").and_then(|d| d.as_array()).map(Vec::len))
            .unwrap_or(0);

            migration_summary = Some(json!({
                "migrated_bytes": migrated_bytes,
                "migrated_files": migrated_files,
                "freed_bytes": freed_bytes,
                "discovered_models": discovered_models,
            }));
        } else {
            // Keep canonicalized/normalized form stored without triggering migration.
            state.settings.write().await.hf_home = resolved.clone();
            state
                .db
                .upsert_setting("hf_home", &json!(resolved.to_string_lossy()))
                .await?;
        }
    }
    if let Some(hf_token_raw) = payload.hf_token {
        let cleaned = hf_token_raw.trim();
        let val = if cleaned.is_empty() {
            None
        } else {
            Some(cleaned.to_string())
        };
        state.settings.write().await.hf_token = val.clone();
        state.db.upsert_setting("hf_token", &json!(val)).await?;
    } else if payload.clear_hf_token {
        state.settings.write().await.hf_token = None;
        state.db.upsert_setting("hf_token", &Value::Null).await?;
    }
    if let Some(idle_sec) = payload.idle_unload_sec {
        state.settings.write().await.idle_unload_sec = idle_sec;
        state.pool.set_idle_unload_sec(idle_sec).await;
        state
            .db
            .upsert_setting("idle_unload_sec", &json!(idle_sec))
            .await?;
    }
    if let Some(mode_str) = payload.slot_mode {
        state.pool.set_slot_mode(SlotMode::from_label(&mode_str)).await;
        state.db.upsert_setting("slot_mode", &json!(mode_str)).await?;
    }
    if let Some(enabled) = payload.tts_streaming {
        state.settings.write().await.tts_streaming = enabled;
        state.db.upsert_setting("tts_streaming", &json!(enabled)).await?;
    }
    if let Some(mode_str) = payload.performance_mode
        && let Some(parsed) = PerformanceMode::parse(&mode_str)
    {
        state.settings.write().await.performance_mode = parsed;
        state
            .db
            .upsert_setting("performance_mode", &json!(parsed.as_str()))
            .await?;
    }

    let mut response = get_settings(State(state)).await.0;
    if let (Some(summary), Some(obj)) = (migration_summary, response.as_object_mut()) {
        obj.insert("migration".to_string(), summary);
    }
    Ok(Json(response))
}

async fn list_api_keys(
    extensions: Extensions,
    State(state): State<Arc<AppState>>,
) -> Result<Json<Value>, AppError> {
    let is_local = extensions
        .get::<ConnectInfo<SocketAddr>>()
        .is_none_or(|ConnectInfo(addr)| is_loopback_ip(addr.ip()));
    let rows = state.db.list_active_api_keys().await?;
    let api_keys: Vec<Value> = rows
        .into_iter()
        .map(|k| {
            json!({
                "id": k.id,
                "name": k.name,
                "key_prefix": k.key_prefix,
                "secret_key": if is_local { k.secret_key } else { None },
                "created_at": k.created_at,
            })
        })
        .collect();
    Ok(Json(json!({ "api_keys": api_keys })))
}

async fn create_api_key(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<ApiKeyCreateRequest>,
) -> Result<Json<Value>, AppError> {
    let trimmed = payload.name.trim();
    if trimmed.is_empty() || trimmed.chars().count() > 128 {
        return Err(AppError::BadRequest(
            "API key name must be between 1 and 128 characters.".to_string(),
        ));
    }
    let raw_key = generate_api_key();
    let key_hash = hash_api_key(&raw_key);
    let key_prefix: String = raw_key.chars().take(10).collect();

    let rec = state
        .db
        .insert_api_key(trimmed, &key_prefix, &key_hash, &raw_key)
        .await?;
    state.security.add_key_hash(key_hash).await;

    Ok(Json(json!({
        "id": rec.id,
        "name": rec.name,
        "key_prefix": rec.key_prefix,
        "api_key": raw_key,
        "created_at": rec.created_at,
    })))
}

async fn revoke_api_key(
    AxumPath(key_id): AxumPath<String>,
    State(state): State<Arc<AppState>>,
) -> Result<Json<Value>, AppError> {
    let Some(revoked_hash) = state.db.revoke_api_key(&key_id).await? else {
        return Err(AppError::NotFound("API key not found".to_string()));
    };
    state.security.remove_key_hash(&revoked_hash).await;

    let mut lan_auto_disabled = false;
    if state.security.lan_mode().await && !state.security.has_active_keys().await {
        state.security.set_lan_mode(false).await;
        let (network_file, configured_port) = {
            let mut cfg = state.settings.write().await;
            cfg.lan_mode = false;
            (cfg.network_file(), state.configured_port.load(Ordering::Relaxed))
        };
        state.db.upsert_setting("lan_mode", &json!(false)).await?;
        write_network_config(&network_file, false, configured_port)?;
        lan_auto_disabled = true;
    }

    Ok(Json(json!({
        "revoked": true,
        "id": key_id,
        "lan_mode": state.security.lan_mode().await,
        "lan_auto_disabled": lan_auto_disabled,
    })))
}
