//! Driver registry and user Adapter Plugin routes (`/api/v1/drivers`, `/api/v1/adapters`).

use std::fs;
use std::path::Path;
use std::sync::Arc;

use axum::extract::{Path as AxumPath, State};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::config::expand_tilde;
use crate::error::AppError;
use crate::state::AppState;
use crate::workers::{
    AdapterManifest, evaluate_driver_host_status, load_driver_registry,
    resolve_native_binary_for_driver,
};

/// Register driver and adapter management routes.
pub fn router() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/v1/drivers", get(list_drivers))
        .route("/api/v1/adapters", get(list_adapters))
        .route("/api/v1/adapters/import", post(import_adapter))
        .route("/api/v1/adapters/{adapter_id}", delete(delete_adapter))
}

#[derive(Debug, Deserialize)]
struct AdapterImportRequest {
    source_dir: String,
    #[serde(default)]
    approved: bool,
}

fn is_valid_adapter_id(id: &str) -> bool {
    let bytes = id.as_bytes();
    if bytes.len() < 2 || bytes.len() > 63 {
        return false;
    }
    let first = bytes[0];
    if !(first.is_ascii_lowercase() || first.is_ascii_digit()) {
        return false;
    }
    bytes
        .iter()
        .all(|&b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> std::io::Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let ft = entry.file_type()?;
        if ft.is_symlink() {
            continue;
        }
        let target = dst.join(entry.file_name());
        if ft.is_dir() {
            copy_dir_recursive(&entry.path(), &target)?;
        } else if ft.is_file() {
            fs::copy(entry.path(), target)?;
        }
    }
    Ok(())
}

async fn list_drivers(State(state): State<Arc<AppState>>) -> Json<Value> {
    let cfg = state.settings.read().await.clone();
    let registry = load_driver_registry(&cfg);
    let mut drivers: Vec<Value> = registry
        .values()
        .map(|spec| {
            let (venv_ready, compatible, supported_accelerators) =
                evaluate_driver_host_status(&spec.manifest, &state.hardware, &cfg.envs_dir());
            let native_ready =
                resolve_native_binary_for_driver(spec, None, &cfg).is_some();
            json!({
                "id": spec.manifest.id,
                "name": spec.manifest.name,
                "version": spec.manifest.version,
                "task": spec.manifest.task,
                "runtime": spec.manifest.runtime,
                "native_binary": spec.manifest.native_binary,
                "is_builtin": spec.is_builtin,
                "capabilities": spec.manifest.capabilities,
                "env_ready": venv_ready || native_ready,
                "compatible": compatible,
                "supported_accelerators": supported_accelerators,
            })
        })
        .collect();
    drivers.sort_by(|a, b| {
        a["name"]
            .as_str()
            .unwrap_or("")
            .to_lowercase()
            .cmp(&b["name"].as_str().unwrap_or("").to_lowercase())
    });
    Json(json!({ "drivers": drivers }))
}

async fn list_adapters(State(state): State<Arc<AppState>>) -> Json<Value> {
    let cfg = state.settings.read().await.clone();
    let registry = load_driver_registry(&cfg);
    let mut items: Vec<(bool, bool, String, Value)> = registry
        .values()
        .map(|spec| {
            let (env_ready, compatible, supported_accelerators) =
                evaluate_driver_host_status(&spec.manifest, &state.hardware, &cfg.envs_dir());
            let val = json!({
                "id": spec.manifest.id,
                "name": spec.manifest.name,
                "version": spec.manifest.version,
                "task": spec.manifest.task,
                "runtime": spec.manifest.runtime,
                "native_binary": spec.manifest.native_binary,
                "is_builtin": spec.is_builtin,
                "capabilities": spec.manifest.capabilities,
                "dependencies": spec.manifest.dependencies,
                "hf_match": spec.manifest.hf_match,
                "hardware": spec.manifest.hardware,
                "path": spec.root_dir.to_string_lossy(),
                "env_ready": env_ready,
                "compatible": compatible,
                "supported_accelerators": supported_accelerators,
            });
            (
                !compatible,
                !spec.is_builtin,
                spec.manifest.name.to_lowercase(),
                val,
            )
        })
        .collect();
    items.sort_by(|a, b| (a.0, a.1, &a.2).cmp(&(b.0, b.1, &b.2)));
    let adapters: Vec<Value> = items.into_iter().map(|(_, _, _, v)| v).collect();
    Json(json!({ "adapters": adapters }))
}

async fn import_adapter(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<AdapterImportRequest>,
) -> Result<Json<Value>, AppError> {
    if !payload.approved {
        return Err(AppError::BadRequest(
            "Custom adapter plugins execute arbitrary Python code and require explicit user approval."
                .to_string(),
        ));
    }

    let expanded = expand_tilde(payload.source_dir.trim());
    let src_dir = expanded
        .canonicalize()
        .map_err(|_| AppError::BadRequest("Adapter directory does not exist".into()))?;
    let manifest_file = src_dir.join("manifest.yaml");
    let adapter_file = src_dir.join("adapter.py");
    if !src_dir.is_dir() || !manifest_file.is_file() || !adapter_file.is_file() {
        return Err(AppError::BadRequest(
            "Adapter directory must contain both manifest.yaml and adapter.py".into(),
        ));
    }

    let raw = fs::read_to_string(&manifest_file)?;
    let manifest: AdapterManifest = serde_yaml::from_str(&raw)
        .map_err(|e| AppError::BadRequest(format!("Invalid manifest.yaml: {e}")))?;
    if !is_valid_adapter_id(&manifest.id) {
        return Err(AppError::BadRequest(
            "Adapter id must match ^[a-z0-9][a-z0-9_-]{1,62}$".into(),
        ));
    }

    let cfg = state.settings.read().await.clone();
    let registry = load_driver_registry(&cfg);
    if registry
        .get(&manifest.id)
        .is_some_and(|spec| spec.is_builtin)
    {
        return Err(AppError::BadRequest(format!(
            "Cannot overwrite built-in driver '{}'",
            manifest.id
        )));
    }

    let dest_dir = cfg.adapters_dir().join(&manifest.id);
    if dest_dir.exists() {
        let _ = fs::remove_dir_all(&dest_dir);
    }
    copy_dir_recursive(&src_dir, &dest_dir)?;

    Ok(Json(json!({
        "imported": true,
        "id": manifest.id,
        "name": manifest.name,
        "version": manifest.version,
        "path": dest_dir.to_string_lossy(),
    })))
}

async fn delete_adapter(
    AxumPath(adapter_id): AxumPath<String>,
    State(state): State<Arc<AppState>>,
) -> Result<Json<Value>, AppError> {
    let cfg = state.settings.read().await.clone();
    let registry = load_driver_registry(&cfg);
    let spec = registry
        .get(&adapter_id)
        .ok_or_else(|| AppError::NotFound("Adapter not found".into()))?;
    if spec.is_builtin {
        return Err(AppError::BadRequest(
            "Cannot delete built-in driver".into(),
        ));
    }
    let _ = fs::remove_dir_all(&spec.root_dir);
    let venv_dir = cfg.envs_dir().join(&adapter_id);
    if venv_dir.exists() {
        let _ = fs::remove_dir_all(&venv_dir);
    }
    Ok(Json(json!({ "deleted": true, "id": adapter_id })))
}
