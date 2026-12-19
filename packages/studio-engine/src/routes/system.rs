//! System status, health check, job queue, storage, SSE events, and model unload routes.

use std::convert::Infallible;
use std::fs;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use axum::extract::{ConnectInfo, Path as AxumPath, State};
use axum::http::Extensions;
use axum::response::sse::{Event, Sse};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream::Stream;
use serde_json::{Value, json};
use sysinfo::{CpuRefreshKind, System};

use crate::error::AppError;
use crate::hardware::{app_rss_bytes, memory_snapshot};
use crate::security::is_loopback_ip;
use crate::state::AppState;

/// Register system, job, SSE, and pool-unload routes.
pub fn router() -> Router<Arc<AppState>> {
    Router::new()
        .route("/health", get(health))
        .route("/api/v1/system/status", get(system_status))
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

    let mut sys = System::new();
    sys.refresh_cpu_specifics(CpuRefreshKind::nothing().with_cpu_usage());
    let cpu_percent = (f64::from(sys.global_cpu_usage()) * 10.0).round() / 10.0;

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
        "config": {
            "hf_home": cfg.hf_home.to_string_lossy(),
            "data_dir": cfg.data_dir.to_string_lossy(),
            "lan_mode": state.security.lan_mode().await,
            "idle_unload_sec": cfg.idle_unload_sec,
        },
    }))
}

async fn stream_events(
    State(state): State<Arc<AppState>>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>> + Send + 'static> {
    state.event_bus.sse_response()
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

async fn storage_stats(State(state): State<Arc<AppState>>) -> Json<Value> {
    let cfg = state.settings.read().await.clone();
    let result = tokio::task::spawn_blocking(move || {
        let hf_home = dir_stats(&cfg.hf_home);
        let envs = dir_stats(&cfg.envs_dir());
        let outputs = dir_stats(&cfg.outputs_dir());
        let voices = dir_stats(&cfg.voices_dir());
        let data_dir = dir_stats(&cfg.data_dir);
        let total_bytes = hf_home["bytes"].as_u64().unwrap_or(0)
            + envs["bytes"].as_u64().unwrap_or(0)
            + outputs["bytes"].as_u64().unwrap_or(0)
            + voices["bytes"].as_u64().unwrap_or(0);
        json!({
            "hf_home": hf_home,
            "envs": envs,
            "outputs": outputs,
            "voices": voices,
            "data_dir": data_dir,
            "total_bytes": total_bytes,
            "ffmpeg_available": has_ffmpeg(),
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
    ensure_loopback(
        &extensions,
        "Clear outputs endpoint is restricted to loopback clients",
    )?;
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
    let notify = state.shutdown.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(50)).await;
        notify.notify_waiters();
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
