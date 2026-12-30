// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
//! System status, health check, job queue, storage, SSE events, and model unload routes.

use std::convert::Infallible;
use std::fs;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use axum::extract::{ConnectInfo, Path as AxumPath, Query, State};
use axum::http::Extensions;
use axum::response::sse::{Event, Sse};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream::Stream;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::config::Settings;
use crate::error::AppError;
use crate::hardware::{app_rss_bytes, cpu_usage_percent, detect_os_version_info, memory_snapshot};
use crate::security::is_loopback_ip;
use crate::state::AppState;
use crate::workers::{
    resolve_espeak_ng_dylib, resolve_ort_dylib, resolve_sea_g2p_runtime, resolve_uv_binary,
};

/// Register system, job, SSE, and pool-unload routes.
pub fn router() -> Router<Arc<AppState>> {
    Router::new()
        .route("/health", get(health))
        .route("/api/v1/system/status", get(system_status))
        .route("/api/v1/system/diagnostics", get(system_diagnostics))
        .route("/api/v1/events", get(stream_events))
        .route("/api/v1/jobs", get(list_jobs))
        .route("/api/v1/jobs/{job_id}/cancel", post(cancel_job))
        .route("/api/v1/system/storage", get(storage_stats))
        .route("/api/v1/system/clear-outputs", post(clear_outputs))
        .route("/api/v1/system/shutdown", post(shutdown_engine))
        .route("/api/v1/models/unload-all", post(unload_all_models))
        .route("/api/v1/models/{model_id}/unload", post(unload_model))
}

fn ensure_loopback(extensions: &Extensions, message: &str) -> Result<(), AppError> {
    if let Some(ConnectInfo(addr)) = extensions.get::<ConnectInfo<SocketAddr>>()
        && !is_loopback_ip(addr.ip())
    {
        return Err(AppError::Forbidden(message.to_string()));
    }
    Ok(())
}

/// Like [`ensure_loopback`], but also accepts remote clients in server mode, where the security
/// middleware has already verified their API key.
async fn ensure_loopback_or_server_mode(
    extensions: &Extensions,
    state: &AppState,
    message: &str,
) -> Result<(), AppError> {
    if state.settings.read().await.server_mode {
        return Ok(());
    }
    ensure_loopback(extensions, message)
}

async fn health() -> Json<Value> {
    Json(json!({
        "status": "ok",
        "service": "voice-studio-engine",
    }))
}

async fn system_status(State(state): State<Arc<AppState>>) -> Json<Value> {
    let mem = memory_snapshot();
    let cfg = state.settings.read().await.clone();
    let pool_status = state.pool.status().await;
    let mut jobs = state.queue.list_jobs().await;
    jobs.truncate(20);

    let cpu_percent = cpu_usage_percent();
    let stats = state.db.usage_summary().await.unwrap_or_default();

    Json(json!({
        "status": "ok",
        "hardware": state.hardware,
        "memory": {
            "total_bytes": mem.total_bytes,
            "available_bytes": mem.available_bytes,
            "used_bytes": mem.used_bytes,
            "percent": mem.percent,
            "app_rss_bytes": app_rss_bytes(),
        },
        "cpu": {
            "percent": cpu_percent,
        },
        "pool": pool_status,
        "jobs": jobs,
        "stats": stats,
        "config": {
            "hf_home": cfg.hf_home.to_string_lossy(),
            "data_dir": cfg.data_dir.to_string_lossy(),
            "lan_mode": state.security.lan_mode().await,
            "idle_unload_sec": cfg.idle_unload_sec,
            "performance_mode": cfg.performance_mode.as_str(),
        },
    }))
}

async fn stream_events(
    State(state): State<Arc<AppState>>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>> + Send + 'static> {
    state.event_bus.sse_response(state.shutdown.subscribe())
}

async fn list_jobs(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({ "jobs": state.queue.list_jobs().await }))
}

async fn cancel_job(
    AxumPath(job_id): AxumPath<String>,
    State(state): State<Arc<AppState>>,
) -> Result<Json<Value>, AppError> {
    if !state.queue.cancel(&job_id).await {
        return Err(AppError::NotFound(
            "Job not found or already finished".to_string(),
        ));
    }
    Ok(Json(json!({ "cancelled": true, "job_id": job_id })))
}

fn dir_stats(folder: &Path) -> Value {
    if !folder.exists() {
        return json!({
            "path": folder.to_string_lossy(),
            "bytes": 0_u64,
            "files": 0_u64,
            "exists": false,
        });
    }
    let mut total_bytes = 0_u64;
    let mut file_count = 0_u64;
    let mut stack = vec![folder.to_path_buf()];
    while let Some(current) = stack.pop() {
        let Ok(entries) = fs::read_dir(current) else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            if meta.is_dir() {
                stack.push(entry.path());
            } else if meta.is_file() {
                total_bytes = total_bytes.saturating_add(meta.len());
                file_count = file_count.saturating_add(1);
            }
        }
    }
    json!({
        "path": folder.to_string_lossy(),
        "bytes": total_bytes,
        "files": file_count,
        "exists": true,
    })
}

fn has_ffmpeg() -> bool {
    if let Ok(explicit) = std::env::var("VOICE_STUDIO_FFMPEG_BIN")
        && Path::new(explicit.trim()).is_file()
    {
        return true;
    }
    std::process::Command::new("ffmpeg")
        .arg("-version")
        .output()
        .is_ok_and(|o| o.status.success())
}

#[derive(Debug, Default, Deserialize)]
struct StorageStatsQuery {
    scope: Option<String>,
}

async fn storage_stats(
    State(state): State<Arc<AppState>>,
    Query(query): Query<StorageStatsQuery>,
) -> Json<Value> {
    let cfg = state.settings.read().await.clone();
    let tray_only = query.scope.as_deref() == Some("tray");
    let result = tokio::task::spawn_blocking(move || {
        let hf_home = dir_stats(&cfg.hf_home);
        let outputs = dir_stats(&cfg.outputs_dir());
        let disk = crate::hardware::disk_space_for_path(&cfg.hf_home);
        if tray_only {
            let total_bytes =
                hf_home["bytes"].as_u64().unwrap_or(0) + outputs["bytes"].as_u64().unwrap_or(0);
            return json!({
                "hf_home": hf_home,
                "outputs": outputs,
                "total_bytes": total_bytes,
                "disk": disk,
            });
        }
        let envs = dir_stats(&cfg.envs_dir());
        let uv_cache = dir_stats(&cfg.uv_cache_dir());
        let runtimes = dir_stats(&cfg.runtimes_dir());
        let voices = dir_stats(&cfg.voices_dir());
        let data_dir = dir_stats(&cfg.data_dir);
        let data_disk = crate::hardware::disk_space_for_path(&cfg.data_dir);
        let total_bytes = hf_home["bytes"].as_u64().unwrap_or(0)
            + envs["bytes"].as_u64().unwrap_or(0)
            + uv_cache["bytes"].as_u64().unwrap_or(0)
            + runtimes["bytes"].as_u64().unwrap_or(0)
            + outputs["bytes"].as_u64().unwrap_or(0)
            + voices["bytes"].as_u64().unwrap_or(0);
        json!({
            "hf_home": hf_home,
            "envs": envs,
            "uv_cache": uv_cache,
            "runtimes": runtimes,
            "outputs": outputs,
            "voices": voices,
            "data_dir": data_dir,
            "total_bytes": total_bytes,
            "ffmpeg_available": has_ffmpeg(),
            "disk": disk,
            "data_disk": data_disk,
        })
    })
    .await
    .unwrap_or_else(|_| json!({ "total_bytes": 0, "ffmpeg_available": false }));
    Json(result)
}

async fn clear_outputs(
    extensions: Extensions,
    State(state): State<Arc<AppState>>,
) -> Result<Json<Value>, AppError> {
    ensure_loopback_or_server_mode(
        &extensions,
        &state,
        "Clear outputs endpoint is restricted to loopback clients",
    )
    .await?;
    let outputs_dir = state.settings.read().await.outputs_dir();
    let mut deleted_files = 0_u64;
    let mut freed_bytes = 0_u64;
    if outputs_dir.is_dir()
        && let Ok(entries) = fs::read_dir(&outputs_dir)
    {
        for entry in entries.flatten() {
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            if meta.is_file()
                && !meta.file_type().is_symlink()
                && fs::remove_file(entry.path()).is_ok()
            {
                deleted_files += 1;
                freed_bytes += meta.len();
            }
        }
    }
    let sessions_dir = outputs_dir.join(".dub_sessions");
    if sessions_dir.is_dir() {
        let stats = dir_stats(&sessions_dir);
        let sess_bytes = stats["bytes"].as_u64().unwrap_or(0);
        let sess_files = stats["files"].as_u64().unwrap_or(0);
        if fs::remove_dir_all(&sessions_dir).is_ok() {
            deleted_files += sess_files;
            freed_bytes += sess_bytes;
        }
    }
    state.db.clear_generations().await?;
    Ok(Json(json!({
        "deleted_files": deleted_files,
        "freed_bytes": freed_bytes,
    })))
}

async fn shutdown_engine(
    extensions: Extensions,
    State(state): State<Arc<AppState>>,
) -> Result<Json<Value>, AppError> {
    ensure_loopback(
        &extensions,
        "Shutdown endpoint is restricted to loopback clients",
    )?;
    let shutdown = state.shutdown.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(50)).await;
        shutdown.send_replace(true);
    });
    Ok(Json(json!({ "status": "shutting_down" })))
}

async fn unload_all_models(State(state): State<Arc<AppState>>) -> Json<Value> {
    let count = state.pool.unload_all().await;
    let pool = state.pool.status().await;
    Json(json!({
        "unloaded_count": count,
        "pool": pool,
    }))
}

fn redact_prefixed_path(input: &str, prefix: &str, replacement: &str, sep: char) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(pos) = rest.find(prefix) {
        let after_prefix = &rest[pos + prefix.len()..];
        let seg_end = after_prefix.find(|c: char| {
            c == sep || c.is_whitespace() || matches!(c, '"' | '\'' | ')' | ']' | ',' | ';')
        });
        if let Some(end_idx) = seg_end
            && end_idx > 0
            && after_prefix.as_bytes().get(end_idx) == Some(&(sep as u8))
        {
            out.push_str(&rest[..pos]);
            out.push_str(replacement);
            rest = &after_prefix[end_idx + 1..];
        } else {
            out.push_str(&rest[..pos + prefix.len()]);
            rest = after_prefix;
        }
    }
    out.push_str(rest);
    out
}

fn redact_windows_user_paths(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0_usize;
    while i < bytes.len() {
        if i + 9 <= bytes.len()
            && bytes[i].is_ascii_alphabetic()
            && bytes[i + 1] == b':'
            && (bytes[i + 2] == b'\\' || bytes[i + 2] == b'/')
        {
            let sep = bytes[i + 2];
            let marker = &bytes[i + 3..];
            if marker.len() >= 6
                && marker[..5].eq_ignore_ascii_case(b"users")
                && (marker[5] == b'\\' || marker[5] == b'/')
            {
                let after_users = &marker[6..];
                if let Some(rel_end) = after_users.iter().position(|&b| b == b'\\' || b == b'/')
                    && rel_end > 0
                    && !after_users[..rel_end]
                        .iter()
                        .any(|b| b.is_ascii_whitespace())
                {
                    out.push_str("%USERPROFILE%");
                    out.push(sep as char);
                    i = i + 9 + rel_end + 1;
                    continue;
                }
            }
        }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn redact_hf_tokens(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(pos) = rest.find("hf_") {
        let before_ok = pos == 0
            || !rest[..pos]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
        let after = &rest[pos + 3..];
        let tok_len = after
            .bytes()
            .take_while(|b| b.is_ascii_alphanumeric())
            .count();
        if before_ok && tok_len >= 10 {
            out.push_str(&rest[..pos]);
            out.push_str("[REDACTED_HF_TOKEN]");
            rest = &after[tok_len..];
        } else {
            out.push_str(&rest[..pos + 3]);
            rest = after;
        }
    }
    out.push_str(rest);
    out
}

fn redact_bearer_tokens(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0_usize;
    while i < bytes.len() {
        if i + 7 <= bytes.len() && bytes[i..i + 7].eq_ignore_ascii_case(b"bearer ") {
            let after = &input[i + 7..];
            let tok_len = after
                .bytes()
                .take_while(|b| !b.is_ascii_whitespace() && !matches!(b, b'"' | b'\'' | b',' | b';'))
                .count();
            if tok_len >= 4 {
                out.push_str(&input[i..i + 7]);
                out.push_str("[REDACTED]");
                i += 7 + tok_len;
                continue;
            }
        }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Strip personal paths and sensitive credentials from diagnostic text before exporting.
pub(crate) fn sanitize_diagnostic_text(raw: &str) -> String {
    let mut lines = Vec::new();
    for line in raw.lines() {
        if line
            .trim_start()
            .to_ascii_lowercase()
            .starts_with("authorization:")
        {
            lines.push("Authorization: [REDACTED]".to_string());
            continue;
        }
        let step1 = redact_prefixed_path(line, "/Users/", "~/", '/');
        let step2 = redact_prefixed_path(&step1, "/home/", "~/", '/');
        let step3 = redact_windows_user_paths(&step2);
        let step4 = redact_hf_tokens(&step3);
        let step5 = redact_bearer_tokens(&step4);
        lines.push(step5);
    }
    lines.join("\n")
}

fn read_sanitized_log_tail(cfg: &Settings, max_lines: usize, max_chars: usize) -> String {
    let candidates = [cfg.data_dir.join("engine.log"), cfg.logs_dir().join("engine.log")];
    let Some(raw) = candidates
        .iter()
        .find_map(|p| fs::read_to_string(p).ok().filter(|s| !s.trim().is_empty()))
    else {
        return String::new();
    };
    let tail_lines: Vec<&str> = raw.lines().rev().take(max_lines).collect();
    let joined = tail_lines.into_iter().rev().collect::<Vec<_>>().join("\n");
    let sanitized = sanitize_diagnostic_text(&joined);
    let total_chars = sanitized.chars().count();
    if total_chars <= max_chars {
        sanitized
    } else {
        sanitized
            .chars()
            .skip(total_chars.saturating_sub(max_chars))
            .collect()
    }
}

async fn system_diagnostics(
    extensions: Extensions,
    State(state): State<Arc<AppState>>,
) -> Result<Json<Value>, AppError> {
    ensure_loopback_or_server_mode(
        &extensions,
        &state,
        "Diagnostics endpoint is restricted to loopback clients",
    )
    .await?;
    let cfg = state.settings.read().await.clone();
    let mem = memory_snapshot();
    let pool_status = state.pool.status().await;
    let jobs = state.queue.list_jobs().await;
    let failed_jobs: Vec<Value> = jobs
        .into_iter()
        .filter(|j| j.status == "failed")
        .take(10)
        .map(|j| {
            json!({
                "id": j.id,
                "job_type": j.job_type,
                "error_message": j.error_message.as_deref().map(sanitize_diagnostic_text),
                "meta": j.meta,
            })
        })
        .collect();
    let installed_models: Vec<Value> = state
        .db
        .list_models()
        .await
        .unwrap_or_default()
        .into_iter()
        .take(30)
        .map(|m| {
            json!({
                "hf_repo_id": m.hf_repo_id,
                "driver_id": m.driver_id,
                "task_type": m.task_type,
                "revision_sha": m.revision_sha,
                "size_bytes": m.size_bytes,
            })
        })
        .collect();

    let (sea_lib, sea_data) = resolve_sea_g2p_runtime(&cfg);
    let (espeak_lib, espeak_data) = resolve_espeak_ng_dylib(&cfg);
    Ok(Json(json!({
        "app_version": env!("CARGO_PKG_VERSION"),
        "os_info": detect_os_version_info(),
        "hardware": state.hardware,
        "memory": {
            "total_bytes": mem.total_bytes,
            "available_bytes": mem.available_bytes,
            "used_bytes": mem.used_bytes,
            "percent": mem.percent,
            "app_rss_bytes": app_rss_bytes(),
        },
        "runtimes": {
            "ffmpeg": has_ffmpeg(),
            "uv": resolve_uv_binary().is_ok(),
            "ort": resolve_ort_dylib(&cfg).is_some(),
            "espeak_ng": espeak_lib.is_some() && (!cfg!(windows) || espeak_data.is_some()),
            "sea_g2p": sea_lib.is_some() && sea_data.is_some(),
        },
        "pool": pool_status,
        "installed_models": installed_models,
        "failed_jobs": failed_jobs,
        "engine_log_tail": read_sanitized_log_tail(&cfg, 60, 6000),
    })))
}

async fn unload_model(
    AxumPath(model_id): AxumPath<String>,
    State(state): State<Arc<AppState>>,
) -> Json<Value> {
    let unloaded = state.pool.unload_model(&model_id).await;
    let pool = state.pool.status().await;
    Json(json!({
        "unloaded": unloaded,
        "pool": pool,
    }))
}

#[cfg(test)]
mod tests {
    use super::sanitize_diagnostic_text;

    #[test]
    fn sanitize_diagnostic_text_redacts_paths_and_tokens() {
        let raw = "\
Error loading /Users/alice/models/weights.bin
Linux path /home/bob/.cache/huggingface/hub
Windows path C:\\Users\\Charlie\\AppData\\Local\\VoiceStudio\\engine.log
Token hf_1234567890abcdefXYZ leaked
Header: Bearer sk-secret-token-999
Authorization: Basic abcdefg12345";
        let clean = sanitize_diagnostic_text(raw);
        assert!(!clean.contains("alice"));
        assert!(!clean.contains("bob"));
        assert!(!clean.contains("Charlie"));
        assert!(!clean.contains("hf_1234567890abcdefXYZ"));
        assert!(!clean.contains("sk-secret-token-999"));
        assert!(!clean.contains("abcdefg12345"));
        assert!(clean.contains("~/models/weights.bin"));
        assert!(clean.contains("~/.cache/huggingface/hub"));
        assert!(clean.contains("%USERPROFILE%\\AppData\\Local\\VoiceStudio\\engine.log"));
        assert!(clean.contains("[REDACTED_HF_TOKEN]"));
        assert!(clean.contains("Bearer [REDACTED]"));
        assert!(clean.contains("Authorization: [REDACTED]"));
    }
}
