// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
//! Dynamic Settings (`HF_HOME`, `HF_TOKEN`, slot mode, LAN mode) & Bearer API Key routes.

use std::net::{SocketAddr, TcpListener, UdpSocket};
use std::sync::Arc;
use std::sync::atomic::Ordering;

use axum::extract::{ConnectInfo, Path as AxumPath, State};
use axum::http::Extensions;
use axum::routing::{delete, get};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::config::{expand_tilde, write_network_config};
use crate::error::AppError;
use crate::security::{generate_api_key, hash_api_key, is_loopback_ip};
use crate::state::AppState;
use crate::workers::SlotMode;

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
    hf_token: Option<String>,
    #[serde(default)]
    clear_hf_token: bool,
    idle_unload_sec: Option<u64>,
    slot_mode: Option<String>,
    tts_streaming: Option<bool>,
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
        "hf_token_configured": cfg.hf_token.as_deref().is_some_and(|t| !t.is_empty()),
        "active_api_keys_count": active_keys_count,
        "port": cfg.port,
        "configured_port": configured_port,
        "bind_host": cfg.host,
        "lan_ip": lan_ip,
        "lan_url": lan_url,
    }))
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
    if let Some(hf_home_raw) = payload.hf_home {
        let expanded = expand_tilde(hf_home_raw.trim());
        std::fs::create_dir_all(&expanded)?;
        let resolved = expanded.canonicalize().unwrap_or(expanded);
        state.settings.write().await.hf_home = resolved.clone();
        state
            .db
            .upsert_setting("hf_home", &json!(resolved.to_string_lossy()))
            .await?;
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

    Ok(get_settings(State(state)).await)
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
