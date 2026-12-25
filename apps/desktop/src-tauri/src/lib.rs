//! Tauri v2 desktop application setup and IPC commands for Voice Studio.

pub mod audio;
pub mod desktop_prefs;
pub mod dictation;
pub mod sidecar;
pub mod tray;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use audio::{AudioCaptureState, AudioDeviceInfo, CaptureMode, CaptureResult};
use desktop_prefs::{DesktopPrefs, DesktopPrefsState};
use dictation::{DictationConfig, DictationSnapshot, DictationState};
use sidecar::{BackendState, SidecarStatus};
use tauri::{Emitter, Manager, WebviewUrl, WebviewWindowBuilder};
use tray::PopoverLifecycleState;

#[derive(Clone, Default)]
struct AppExitGuard(Arc<AtomicBool>);

impl AppExitGuard {
    fn allow_exit(&self) {
        self.0.store(true, Ordering::SeqCst);
    }

    fn is_exiting(&self) -> bool {
        self.0.load(Ordering::SeqCst)
    }
}

#[derive(Debug, serde::Serialize)]
struct EngineHttpResponse {
    status: u16,
    body: String,
}

fn is_safe_engine_path(path: &str) -> bool {
    path.starts_with('/')
        && !path.starts_with("//")
        && !path.contains('\r')
        && !path.contains('\n')
        && !path.contains('\\')
}

fn engine_http_client() -> Result<&'static reqwest::Client, String> {
    static CLIENT: std::sync::OnceLock<Result<reqwest::Client, String>> =
        std::sync::OnceLock::new();
    CLIENT
        .get_or_init(|| {
            reqwest::Client::builder()
                .no_proxy()
                .connect_timeout(std::time::Duration::from_secs(15))
                .timeout(std::time::Duration::from_secs(1800))
                .pool_idle_timeout(std::time::Duration::from_secs(30))
                .build()
                .map_err(|err| format!("failed to build loopback HTTP client: {err}"))
        })
        .as_ref()
        .map_err(Clone::clone)
}

#[tauri::command]
async fn engine_http_request(
    method: String,
    path: String,
    body: Option<String>,
    headers: Option<std::collections::HashMap<String, String>>,
    state: tauri::State<'_, BackendState>,
) -> Result<EngineHttpResponse, String> {
    if !is_safe_engine_path(&path) {
        return Err("Invalid engine API path".to_string());
    }
    let normalized_method = method.trim().to_ascii_uppercase();
    if !matches!(
        normalized_method.as_str(),
        "GET" | "POST" | "PUT" | "PATCH" | "DELETE" | "HEAD"
    ) {
        return Err(format!("Unsupported HTTP method: {method}"));
    }
    let parsed_method = reqwest::Method::from_bytes(normalized_method.as_bytes())
        .map_err(|err| format!("Invalid HTTP method: {err}"))?;

    let url = format!("{}{}", state.base_url().trim_end_matches('/'), path);
    if !is_loopback_http_url(&url) {
        return Err("Refusing non-loopback engine request".to_string());
    }

    let client = engine_http_client()?;
    let mut req = client.request(parsed_method, &url);
    let mut has_content_type = false;
    if let Some(hdrs) = headers {
        for (k, v) in hdrs {
            let lower = k.to_ascii_lowercase();
            if lower == "host" || lower == "content-length" {
                continue;
            }
            if lower == "content-type" {
                has_content_type = true;
            }
            req = req.header(k, v);
        }
    }
    if let Some(payload) = body {
        if !has_content_type {
            req = req.header("Content-Type", "application/json");
        }
        req = req.body(payload);
    }

    let resp = req
        .send()
        .await
        .map_err(|err| format!("Engine request failed: {err}"))?;
    let status = resp.status().as_u16();
    let text = resp
        .text()
        .await
        .map_err(|err| format!("Failed to read engine response: {err}"))?;
    Ok(EngineHttpResponse { status, body: text })
}

#[tauri::command]
fn get_backend_url(state: tauri::State<'_, BackendState>) -> String {
    state.base_url().to_string()
}

#[tauri::command]
async fn get_sidecar_status(state: tauri::State<'_, BackendState>) -> Result<SidecarStatus, String> {
    Ok(state.status().await)
}

#[tauri::command]
async fn restart_backend(state: tauri::State<'_, BackendState>) -> Result<SidecarStatus, String> {
    state.shutdown().await;
    state
        .ensure_started()
        .await
        .map_err(|err| err.to_string())?;
    Ok(state.status().await)
}

#[tauri::command]
fn list_audio_devices() -> Result<Vec<AudioDeviceInfo>, String> {
    audio::list_audio_devices()
}

#[tauri::command]
fn start_audio_capture(
    mode: CaptureMode,
    state: tauri::State<'_, AudioCaptureState>,
) -> Result<(), String> {
    state.start(mode)
}

#[tauri::command]
fn stop_audio_capture(state: tauri::State<'_, AudioCaptureState>) -> Result<CaptureResult, String> {
    state.stop()
}

#[tauri::command]
fn open_permission_settings(kind: String) -> Result<(), String> {
    audio::open_permission_settings(&kind)
}

#[derive(Debug, serde::Serialize)]
struct RelocateDataDirResult {
    data_dir: String,
    moved_bytes: u64,
    freed_bytes: u64,
    url: String,
}

fn dir_regular_bytes(path: &std::path::Path) -> u64 {
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return 0;
    };
    if meta.file_type().is_symlink() {
        return 0;
    }
    if meta.is_file() {
        return meta.len();
    }
    let mut total = 0_u64;
    let mut stack = vec![path.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(cur) else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(m) = std::fs::symlink_metadata(entry.path()) else {
                continue;
            };
            if m.file_type().is_symlink() {
                continue;
            }
            if m.is_dir() {
                stack.push(entry.path());
            } else if m.is_file() {
                total = total.saturating_add(m.len());
            }
        }
    }
    total
}

fn copy_entry_recursive(src: &std::path::Path, dst: &std::path::Path) -> Result<u64, String> {
    let meta = std::fs::symlink_metadata(src)
        .map_err(|err| format!("failed to stat '{}': {err}", src.display()))?;
    if meta.file_type().is_symlink() {
        #[cfg(unix)]
        {
            let target = std::fs::read_link(src)
                .map_err(|err| format!("failed to read symlink '{}': {err}", src.display()))?;
            if dst.exists() || std::fs::symlink_metadata(dst).is_ok() {
                let _ = std::fs::remove_file(dst);
            }
            if let Some(parent) = dst.parent() {
                std::fs::create_dir_all(parent)
                    .map_err(|err| format!("failed to create '{}': {err}", parent.display()))?;
            }
            std::os::unix::fs::symlink(target, dst)
                .map_err(|err| format!("failed to create symlink '{}': {err}", dst.display()))?;
            return Ok(0);
        }
        #[cfg(not(unix))]
        {
            if let Ok(target_meta) = std::fs::metadata(src)
                && target_meta.is_file()
            {
                if let Some(parent) = dst.parent() {
                    std::fs::create_dir_all(parent)
                        .map_err(|err| format!("failed to create '{}': {err}", parent.display()))?;
                }
                let n = std::fs::copy(src, dst)
                    .map_err(|err| format!("failed to copy '{}': {err}", src.display()))?;
                return Ok(n);
            }
            return Ok(0);
        }
    }
    if meta.is_file() {
        if let Some(parent) = dst.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|err| format!("failed to create '{}': {err}", parent.display()))?;
        }
        let n = std::fs::copy(src, dst)
            .map_err(|err| format!("failed to copy '{}' to '{}': {err}", src.display(), dst.display()))?;
        return Ok(n);
    }
    std::fs::create_dir_all(dst)
        .map_err(|err| format!("failed to create '{}': {err}", dst.display()))?;
    let mut copied = 0_u64;
    let entries = std::fs::read_dir(src)
        .map_err(|err| format!("failed to read directory '{}': {err}", src.display()))?;
    for entry in entries {
        let entry = entry.map_err(|err| format!("failed to read dir entry: {err}"))?;
        copied = copied.saturating_add(copy_entry_recursive(&entry.path(), &dst.join(entry.file_name()))?);
    }
    Ok(copied)
}

fn canonical_cmp_path(path: &std::path::Path) -> String {
    let clean = desktop_prefs::strip_windows_verbatim_prefix(path.to_path_buf());
    let unified = clean.to_string_lossy().replace('\\', "/");
    let trimmed = unified.trim_end_matches('/');
    if cfg!(windows) {
        trimmed.to_ascii_lowercase()
    } else {
        trimmed.to_string()
    }
}

fn paths_overlap_check(a: &std::path::Path, b: &std::path::Path) -> bool {
    let sa = canonical_cmp_path(a);
    let sb = canonical_cmp_path(b);
    if sa.is_empty() || sb.is_empty() {
        return false;
    }
    if sa == sb {
        return true;
    }
    sb.starts_with(&format!("{sa}/")) || sa.starts_with(&format!("{sb}/"))
}

fn verify_dir_writable(dir: &std::path::Path) -> Result<(), String> {
    std::fs::create_dir_all(dir)
        .map_err(|err| format!("Cannot create folder '{}': {err}", dir.display()))?;
    let probe = dir.join(".vs_write_probe");
    std::fs::write(&probe, b"ok")
        .map_err(|err| format!("Folder '{}' is not writable: {err}", dir.display()))?;
    let _ = std::fs::remove_file(&probe);
    Ok(())
}

/// Safely migrate persistent data from `old_dir` to `new_dir` and clean up old disposable dirs.
///
/// Strictly preserves `desktop-prefs.json` in `old_dir` so the bootstrap pointer survives.
pub(crate) fn relocate_data_dir_files(
    old_dir: &std::path::Path,
    new_dir: &std::path::Path,
    migrate_data: bool,
) -> Result<(u64, u64), String> {
    verify_dir_writable(new_dir)?;
    if migrate_data && paths_overlap_check(old_dir, new_dir) {
        return Err(
            "Cannot migrate between overlapping folders (one folder is inside the other)."
                .to_string(),
        );
    }
    if !migrate_data {
        return Ok((0, 0));
    }

    const PERSISTENT_FILES: &[&str] = &["studio.db", "studio.db-wal", "studio.db-shm", "network.json"];
    const PERSISTENT_DIRS: &[&str] = &["voices", "outputs", "runtimes", "adapters"];
    const DISPOSABLE_ITEMS: &[&str] = &[
        "envs",
        "uv-cache",
        "python",
        "engine-venv",
        "logs",
        "engine.log",
        "runtime.json",
    ];

    let mut moved_bytes = 0_u64;
    for name in PERSISTENT_FILES {
        let src = old_dir.join(name);
        if src.is_file() {
            moved_bytes = moved_bytes.saturating_add(copy_entry_recursive(&src, &new_dir.join(name))?);
        }
    }
    for name in PERSISTENT_DIRS {
        let src = old_dir.join(name);
        if src.is_dir() {
            moved_bytes = moved_bytes.saturating_add(copy_entry_recursive(&src, &new_dir.join(name))?);
        }
    }

    let marker_payload = serde_json::json!({
        "old_data_dir": desktop_prefs::strip_windows_verbatim_prefix(old_dir.to_path_buf())
            .to_string_lossy()
    });
    std::fs::write(new_dir.join(".migrated-from.json"), marker_payload.to_string())
        .map_err(|err| format!("failed to write migration marker: {err}"))?;

    // Only remove old files/dirs after every copy succeeded. NEVER remove `desktop-prefs.json`.
    let mut freed_bytes = 0_u64;
    for name in PERSISTENT_FILES.iter().chain(PERSISTENT_DIRS.iter()).chain(DISPOSABLE_ITEMS.iter()) {
        if *name == "desktop-prefs.json" {
            continue;
        }
        let target = old_dir.join(name);
        if !target.exists() && std::fs::symlink_metadata(&target).is_err() {
            continue;
        }
        freed_bytes = freed_bytes.saturating_add(dir_regular_bytes(&target));
        let meta = std::fs::symlink_metadata(&target);
        if let Ok(m) = meta {
            if m.is_dir() && !m.file_type().is_symlink() {
                let _ = std::fs::remove_dir_all(&target);
            } else {
                let _ = std::fs::remove_file(&target);
            }
        }
    }

    Ok((moved_bytes, freed_bytes))
}

#[tauri::command]
async fn pick_folder() -> Result<Option<String>, String> {
    let chosen_opt = tokio::task::spawn_blocking(pick_folder_destination)
        .await
        .map_err(|err| err.to_string())??;
    Ok(chosen_opt.map(|p| {
        desktop_prefs::normalize_user_path(&p.to_string_lossy())
            .to_string_lossy()
            .to_string()
    }))
}

#[tauri::command]
async fn relocate_data_dir(
    new_data_dir: String,
    migrate_data: bool,
    backend: tauri::State<'_, BackendState>,
    prefs: tauri::State<'_, DesktopPrefsState>,
) -> Result<RelocateDataDirResult, String> {
    let trimmed = new_data_dir.trim();
    if trimmed.is_empty() {
        return Err("Data folder path cannot be empty.".to_string());
    }
    let new_dir = desktop_prefs::normalize_user_path(trimmed);
    let old_dir = sidecar::studio_data_dir()
        .ok_or_else(|| "Could not determine current data directory.".to_string())?;

    if canonical_cmp_path(&old_dir) == canonical_cmp_path(&new_dir) {
        return Ok(RelocateDataDirResult {
            data_dir: new_dir.to_string_lossy().to_string(),
            moved_bytes: 0,
            freed_bytes: 0,
            url: backend.base_url(),
        });
    }

    // Pre-validate before interrupting the running engine.
    verify_dir_writable(&new_dir)?;
    if migrate_data && paths_overlap_check(&old_dir, &new_dir) {
        return Err(
            "Cannot migrate between overlapping folders (one folder is inside the other)."
                .to_string(),
        );
    }

    backend.shutdown().await;
    tokio::time::sleep(std::time::Duration::from_millis(250)).await;

    let src = old_dir.clone();
    let dst = new_dir.clone();
    let relocate_res =
        tokio::task::spawn_blocking(move || relocate_data_dir_files(&src, &dst, migrate_data))
            .await
            .map_err(|err| err.to_string())
            .and_then(|r| r);

    let (moved_bytes, freed_bytes) = match relocate_res {
        Ok(stats) => stats,
        Err(err) => {
            let _ = backend.ensure_started().await;
            return Err(err);
        }
    };

    let new_dir_str = new_dir.to_string_lossy().to_string();
    prefs.set_custom_data_dir(Some(new_dir_str.clone()))?;
    backend
        .ensure_started()
        .await
        .map_err(|err| format!("Data moved, but engine failed to restart: {err}"))?;

    Ok(RelocateDataDirResult {
        data_dir: new_dir_str,
        moved_bytes,
        freed_bytes,
        url: backend.base_url(),
    })
}

#[tauri::command]
fn open_folder(path: String) -> Result<(), String> {
    let target = std::path::PathBuf::from(path.trim());
    if !target.is_dir() {
        return Err("Folder does not exist".to_string());
    }
    #[cfg(target_os = "macos")]
    let mut cmd = {
        let mut c = std::process::Command::new("open");
        c.arg(&target);
        c
    };
    #[cfg(target_os = "windows")]
    let mut cmd = {
        let mut c = std::process::Command::new("explorer");
        c.arg(&target);
        c
    };
    #[cfg(all(unix, not(target_os = "macos")))]
    let mut cmd = {
        let mut c = std::process::Command::new("xdg-open");
        c.arg(&target);
        c
    };
    cmd.spawn()
        .map(|_| ())
        .map_err(|err| format!("failed to open folder: {err}"))
}

#[derive(Debug, serde::Serialize)]
struct SaveFileResult {
    saved: bool,
    path: Option<String>,
}

#[derive(Debug, serde::Deserialize)]
struct BatchSaveItem {
    url: String,
    filename: String,
}

#[derive(Debug, serde::Serialize)]
struct BatchSaveResult {
    saved: bool,
    folder: Option<String>,
    count: usize,
}

#[derive(Debug, serde::Serialize)]
struct PickedMediaFile {
    path: String,
    name: String,
    size: u64,
}

const WIN_RESERVED_FILENAMES: &[&str] = &[
    "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8",
    "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
];

fn sanitize_download_filename(raw: &str) -> String {
    let base = raw.trim().rsplit(['/', '\\']).next().unwrap_or("").trim();
    let cleaned: String = base
        .chars()
        .filter(|&c| !c.is_control())
        .map(|c| {
            if matches!(c, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*') {
                '_'
            } else {
                c
            }
        })
        .collect();
    let cleaned = cleaned.trim().trim_matches('.').trim();
    if cleaned.is_empty() {
        return "voice-studio-audio.wav".to_string();
    }
    let stem = cleaned.split('.').next().unwrap_or(cleaned).trim();
    if WIN_RESERVED_FILENAMES
        .iter()
        .any(|reserved| stem.eq_ignore_ascii_case(reserved))
    {
        format!("_{cleaned}")
    } else {
        cleaned.to_string()
    }
}

#[cfg(any(target_os = "windows", test))]
fn parse_dialog_stdout_path(stdout: &[u8]) -> Option<std::path::PathBuf> {
    let raw = String::from_utf8_lossy(stdout);
    let cleaned = raw.trim_start_matches('\u{feff}');
    let chosen = cleaned
        .lines()
        .map(|line| line.trim().trim_start_matches('\u{feff}').trim())
        .filter(|line| !line.is_empty())
        .next_back()?;
    Some(desktop_prefs::strip_windows_verbatim_prefix(
        std::path::PathBuf::from(chosen),
    ))
}

fn sanitize_save_dest_path(dest: std::path::PathBuf) -> std::path::PathBuf {
    let clean = desktop_prefs::strip_windows_verbatim_prefix(dest);
    let Some(file_name) = clean.file_name().and_then(|n| n.to_str()) else {
        return clean;
    };
    let safe_name = sanitize_download_filename(file_name);
    match clean.parent() {
        Some(parent) => parent.join(safe_name),
        None => std::path::PathBuf::from(safe_name),
    }
}

fn is_loopback_http_url(url: &str) -> bool {
    url.starts_with("http://127.0.0.1:") || url.starts_with("http://localhost:")
}

fn is_safe_external_url(url: &str) -> bool {
    let trimmed = url.trim();
    if trimmed.len() <= 8 || trimmed.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return false;
    }
    trimmed.starts_with("https://") || trimmed.starts_with("http://")
}

fn detect_desktop_os_version() -> String {
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = std::process::Command::new("sw_vers")
            .arg("-productVersion")
            .output()
            && out.status.success()
        {
            let v = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !v.is_empty() {
                return format!("macOS {v}");
            }
        }
        return "macOS".to_string();
    }
    #[cfg(target_os = "windows")]
    {
        if let Ok(out) = std::process::Command::new("cmd")
            .args(["/C", "ver"])
            .output()
            && out.status.success()
        {
            let v = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !v.is_empty() {
                return v;
            }
        }
        return "Windows".to_string();
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if let Ok(raw) = std::fs::read_to_string("/etc/os-release") {
            for line in raw.lines() {
                if let Some(val) = line.strip_prefix("PRETTY_NAME=") {
                    return val.trim_matches('"').trim().to_string();
                }
            }
        }
        return "Linux".to_string();
    }
}

fn sanitize_desktop_diag(raw: &str) -> String {
    let mut out_lines = Vec::new();
    for line in raw.lines() {
        if line
            .trim_start()
            .to_ascii_lowercase()
            .starts_with("authorization:")
        {
            out_lines.push("Authorization: [REDACTED]".to_string());
            continue;
        }
        let mut s = line.to_string();
        for (prefix, repl) in [("/Users/", "~/"), ("/home/", "~/")] {
            let mut rebuilt = String::with_capacity(s.len());
            let mut rest = s.as_str();
            while let Some(pos) = rest.find(prefix) {
                let after = &rest[pos + prefix.len()..];
                if let Some(end) = after.find(['/', ' ', '"', '\''])
                    && end > 0
                    && after.as_bytes().get(end) == Some(&b'/')
                {
                    rebuilt.push_str(&rest[..pos]);
                    rebuilt.push_str(repl);
                    rest = &after[end + 1..];
                } else {
                    rebuilt.push_str(&rest[..pos + prefix.len()]);
                    rest = after;
                }
            }
            rebuilt.push_str(rest);
            s = rebuilt;
        }
        // Mask Windows user profile paths (e.g. C:\Users\Name\ or C:/Users/Name/)
        let bytes = s.as_bytes();
        let mut win_clean = String::with_capacity(s.len());
        let mut wi = 0_usize;
        while wi < bytes.len() {
            if wi + 9 <= bytes.len()
                && bytes[wi].is_ascii_alphabetic()
                && bytes[wi + 1] == b':'
                && (bytes[wi + 2] == b'\\' || bytes[wi + 2] == b'/')
                && bytes[wi + 3..].len() >= 6
                && bytes[wi + 3..wi + 8].eq_ignore_ascii_case(b"users")
                && (bytes[wi + 8] == b'\\' || bytes[wi + 8] == b'/')
            {
                let after = &bytes[wi + 9..];
                if let Some(end) = after.iter().position(|&b| b == b'\\' || b == b'/')
                    && end > 0
                    && !after[..end].iter().any(|b| b.is_ascii_whitespace())
                {
                    win_clean.push_str("%USERPROFILE%");
                    win_clean.push(bytes[wi + 2] as char);
                    wi = wi + 9 + end + 1;
                    continue;
                }
            }
            let ch = s[wi..].chars().next().unwrap();
            win_clean.push(ch);
            wi += ch.len_utf8();
        }
        s = win_clean;
        // Mask hf_ tokens
        let mut hf_clean = String::with_capacity(s.len());
        let mut rest = s.as_str();
        while let Some(pos) = rest.find("hf_") {
            let after = &rest[pos + 3..];
            let tok_len = after.bytes().take_while(|b| b.is_ascii_alphanumeric()).count();
            if tok_len >= 10 {
                hf_clean.push_str(&rest[..pos]);
                hf_clean.push_str("[REDACTED_HF_TOKEN]");
                rest = &after[tok_len..];
            } else {
                hf_clean.push_str(&rest[..pos + 3]);
                rest = after;
            }
        }
        hf_clean.push_str(rest);
        // Mask Bearer tokens
        let mut bearer_clean = String::with_capacity(hf_clean.len());
        let b_bytes = hf_clean.as_bytes();
        let mut bi = 0_usize;
        while bi < b_bytes.len() {
            if bi + 7 <= b_bytes.len() && b_bytes[bi..bi + 7].eq_ignore_ascii_case(b"bearer ") {
                let after = &hf_clean[bi + 7..];
                let tok_len = after
                    .bytes()
                    .take_while(|b| !b.is_ascii_whitespace() && !matches!(b, b'"' | b'\'' | b',' | b';'))
                    .count();
                if tok_len >= 4 {
                    bearer_clean.push_str(&hf_clean[bi..bi + 7]);
                    bearer_clean.push_str("[REDACTED]");
                    bi += 7 + tok_len;
                    continue;
                }
            }
            let ch = hf_clean[bi..].chars().next().unwrap();
            bearer_clean.push(ch);
            bi += ch.len_utf8();
        }
        out_lines.push(bearer_clean);
    }
    out_lines.join("\n")
}

#[tauri::command]
async fn collect_desktop_diagnostics(
    state: tauri::State<'_, BackendState>,
) -> Result<serde_json::Value, String> {
    let (phase, last_error) = state.diagnostics_snapshot();
    let log_tail = sidecar::studio_data_dir()
        .map(|dir| {
            let primary = dir.join("engine.log");
            let fallback = dir.join("logs").join("engine.log");
            if primary.is_file() {
                sidecar::read_log_tail(&primary, 4000)
            } else if fallback.is_file() {
                sidecar::read_log_tail(&fallback, 4000)
            } else {
                String::new()
            }
        })
        .unwrap_or_default();

    Ok(serde_json::json!({
        "app_version": env!("CARGO_PKG_VERSION"),
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "os_version": detect_desktop_os_version(),
        "sidecar_phase": phase,
        "sidecar_last_error": last_error.as_deref().map(sanitize_desktop_diag),
        "engine_log_tail": sanitize_desktop_diag(&log_tail),
    }))
}

#[cfg(target_os = "windows")]
fn open_url_windows(url: &str) -> Result<(), String> {
    use std::ffi::c_void;
    use std::iter::once;
    use std::os::windows::ffi::OsStrExt;

    #[link(name = "shell32")]
    unsafe extern "system" {
        fn ShellExecuteW(
            hwnd: *mut c_void,
            lp_operation: *const u16,
            lp_file: *const u16,
            lp_parameters: *const u16,
            lp_directory: *const u16,
            n_show_cmd: i32,
        ) -> isize;
    }

    const SW_SHOWNORMAL: i32 = 1;
    let verb: Vec<u16> = std::ffi::OsStr::new("open")
        .encode_wide()
        .chain(once(0))
        .collect();
    let target: Vec<u16> = std::ffi::OsStr::new(url)
        .encode_wide()
        .chain(once(0))
        .collect();

    // SAFETY: `verb` and `target` are NUL-terminated UTF-16 buffers that stay alive across the
    // `ShellExecuteW` call, and all optional pointers are null.
    let rc = unsafe {
        ShellExecuteW(
            std::ptr::null_mut(),
            verb.as_ptr(),
            target.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            SW_SHOWNORMAL,
        )
    };
    if rc <= 32 {
        return Err(format!("ShellExecuteW failed with code {rc}"));
    }
    Ok(())
}

#[tauri::command]
fn open_external_url(url: String) -> Result<(), String> {
    let trimmed = url.trim();
    if !is_safe_external_url(trimmed) {
        return Err("Only valid http(s) URLs can be opened".to_string());
    }
    #[cfg(target_os = "windows")]
    {
        return open_url_windows(trimmed);
    }
    #[cfg(target_os = "macos")]
    let mut cmd = {
        let mut c = std::process::Command::new("open");
        c.arg(trimmed);
        c
    };
    #[cfg(all(unix, not(target_os = "macos")))]
    let mut cmd = {
        let mut c = std::process::Command::new("xdg-open");
        c.arg(trimmed);
        c
    };
    #[cfg(not(target_os = "windows"))]
    cmd.spawn()
        .map(|_| ())
        .map_err(|err| format!("failed to open url: {err}"))
}

fn pick_save_destination(default_name: &str) -> Result<Option<std::path::PathBuf>, String> {
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("osascript")
            .args([
                "-e",
                "on run argv",
                "-e",
                "set targetFile to choose file name default name (item 1 of argv)",
                "-e",
                "return POSIX path of targetFile",
                "-e",
                "end run",
                "--",
                default_name,
            ])
            .output()
            .map_err(|err| format!("failed to open save dialog: {err}"))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            if stderr.contains("-128") || stderr.to_ascii_lowercase().contains("cancel") {
                return Ok(None);
            }
            return Err(stderr.trim().to_string());
        }
        let chosen = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if chosen.is_empty() {
            return Ok(None);
        }
        return Ok(Some(std::path::PathBuf::from(chosen)));
    }

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        let script = r#"
Add-Type -AssemblyName System.Windows.Forms
$dlg = New-Object System.Windows.Forms.SaveFileDialog
$dlg.FileName = $env:VOICE_STUDIO_SAVE_NAME
if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {
  Write-Output $dlg.FileName
}
"#;
        let out = std::process::Command::new("powershell")
            .args(["-NoProfile", "-Command", script])
            .env("VOICE_STUDIO_SAVE_NAME", default_name)
            .creation_flags(0x0800_0000)
            .output()
            .map_err(|err| format!("failed to open save dialog: {err}"))?;
        if !out.status.success() {
            return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
        }
        return Ok(parse_dialog_stdout_path(&out.stdout));
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let out = std::process::Command::new("zenity")
            .args([
                "--file-selection",
                "--save",
                "--confirm-overwrite",
                &format!("--filename={default_name}"),
            ])
            .output()
            .map_err(|err| format!("failed to open save dialog: {err}"))?;
        if !out.status.success() {
            return Ok(None);
        }
        let chosen = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if chosen.is_empty() {
            return Ok(None);
        }
        Ok(Some(std::path::PathBuf::from(chosen)))
    }
}

#[tauri::command]
async fn save_file_from_url(
    url: String,
    filename: Option<String>,
) -> Result<SaveFileResult, String> {
    if !is_loopback_http_url(&url) {
        return Err("Only local Voice Studio engine downloads are permitted".to_string());
    }
    let safe_name = match filename {
        Some(ref name) if !name.trim().is_empty() => sanitize_download_filename(name),
        _ => url
            .split('?')
            .next()
            .and_then(|u| u.rsplit('/').next())
            .map(sanitize_download_filename)
            .unwrap_or_else(|| "voice-studio-audio.wav".to_string()),
    };

    let dialog_name = safe_name.clone();
    let dest_opt = tokio::task::spawn_blocking(move || pick_save_destination(&dialog_name))
        .await
        .map_err(|err| err.to_string())??;

    let Some(dest) = dest_opt else {
        return Ok(SaveFileResult {
            saved: false,
            path: None,
        });
    };

    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(std::time::Duration::from_secs(120))
        .build()
        .map_err(|err| err.to_string())?;
    let resp = client
        .get(&url)
        .send()
        .await
        .map_err(|err| format!("download failed: {err}"))?;
    if !resp.status().is_success() {
        return Err(format!("download failed: HTTP {}", resp.status()));
    }
    let bytes = resp
        .bytes()
        .await
        .map_err(|err| format!("failed to read download body: {err}"))?;

    let dest = sanitize_save_dest_path(dest);
    let dest_str = dest.to_string_lossy().to_string();
    tokio::task::spawn_blocking(move || {
        if let Some(parent) = dest.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&dest, &bytes)
    })
    .await
    .map_err(|err| err.to_string())?
    .map_err(|err| format!("failed to write file: {err}"))?;

    Ok(SaveFileResult {
        saved: true,
        path: Some(dest_str),
    })
}

fn pick_folder_destination() -> Result<Option<std::path::PathBuf>, String> {
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("osascript")
            .args(["-e", "return POSIX path of (choose folder)"])
            .output()
            .map_err(|err| format!("failed to open folder dialog: {err}"))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            if stderr.contains("-128") || stderr.to_ascii_lowercase().contains("cancel") {
                return Ok(None);
            }
            return Err(stderr.trim().to_string());
        }
        let chosen = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if chosen.is_empty() {
            return Ok(None);
        }
        return Ok(Some(std::path::PathBuf::from(chosen)));
    }

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        let script = r#"
Add-Type -AssemblyName System.Windows.Forms
$dlg = New-Object System.Windows.Forms.FolderBrowserDialog
if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {
  Write-Output $dlg.SelectedPath
}
"#;
        let out = std::process::Command::new("powershell")
            .args(["-NoProfile", "-Command", script])
            .creation_flags(0x0800_0000)
            .output()
            .map_err(|err| format!("failed to open folder dialog: {err}"))?;
        if !out.status.success() {
            return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
        }
        return Ok(parse_dialog_stdout_path(&out.stdout));
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let out = std::process::Command::new("zenity")
            .args(["--file-selection", "--directory"])
            .output()
            .map_err(|err| format!("failed to open folder dialog: {err}"))?;
        if !out.status.success() {
            return Ok(None);
        }
        let chosen = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if chosen.is_empty() {
            return Ok(None);
        }
        Ok(Some(std::path::PathBuf::from(chosen)))
    }
}

fn deduplicate_batch_filename(
    raw: &str,
    seen: &mut std::collections::HashSet<String>,
) -> String {
    let base = sanitize_download_filename(raw);
    let path = std::path::Path::new(&base);
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("voice-studio-audio");
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| format!(".{e}"))
        .unwrap_or_default();

    let mut candidate = base.clone();
    let mut counter: usize = 2;
    while !seen.insert(candidate.to_lowercase()) {
        candidate = format!("{stem} ({counter}){ext}");
        counter += 1;
    }
    candidate
}

#[tauri::command]
async fn save_files_to_folder(items: Vec<BatchSaveItem>) -> Result<BatchSaveResult, String> {
    if items.is_empty() {
        return Err("No files provided to save".to_string());
    }
    for item in &items {
        if !is_loopback_http_url(&item.url) {
            return Err("Only local Voice Studio engine downloads are permitted".to_string());
        }
    }

    let folder_opt = tokio::task::spawn_blocking(pick_folder_destination)
        .await
        .map_err(|err| err.to_string())??;

    let Some(folder) = folder_opt else {
        return Ok(BatchSaveResult {
            saved: false,
            folder: None,
            count: 0,
        });
    };

    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(std::time::Duration::from_secs(120))
        .build()
        .map_err(|err| err.to_string())?;

    let mut seen = std::collections::HashSet::new();
    let mut saved_count: usize = 0;

    for item in items {
        let target_name = deduplicate_batch_filename(&item.filename, &mut seen);
        let dest = folder.join(&target_name);
        let resp = client
            .get(&item.url)
            .send()
            .await
            .map_err(|err| format!("download failed ({target_name}): {err}"))?;
        if !resp.status().is_success() {
            return Err(format!(
                "download failed ({target_name}): HTTP {}",
                resp.status()
            ));
        }
        let bytes = resp
            .bytes()
            .await
            .map_err(|err| format!("failed to read download body ({target_name}): {err}"))?;
        tokio::task::spawn_blocking(move || std::fs::write(&dest, &bytes))
            .await
            .map_err(|err| err.to_string())?
            .map_err(|err| format!("failed to write file ({target_name}): {err}"))?;
        saved_count += 1;
    }

    Ok(BatchSaveResult {
        saved: true,
        folder: Some(folder.to_string_lossy().to_string()),
        count: saved_count,
    })
}

fn sanitize_archive_segment(raw: &str) -> Option<String> {
    let cleaned: String = raw
        .chars()
        .map(|ch| {
            if matches!(ch, '\0'..='\x1f' | '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*') {
                '_'
            } else {
                ch
            }
        })
        .collect();
    let trimmed = cleaned.trim_matches(|ch: char| ch.is_whitespace() || ch == '.');
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn extract_zip_bytes_to_folder(
    zip_bytes: &[u8],
    dest_root: &std::path::Path,
) -> Result<usize, String> {
    let cursor = std::io::Cursor::new(zip_bytes);
    let mut archive =
        zip::ZipArchive::new(cursor).map_err(|err| format!("Invalid ZIP archive: {err}"))?;
    let mut extracted_count: usize = 0;

    for idx in 0..archive.len() {
        let mut entry = archive
            .by_index(idx)
            .map_err(|err| format!("Failed to read ZIP entry #{idx}: {err}"))?;
        if entry.is_dir() {
            continue;
        }
        let enclosed = entry
            .enclosed_name()
            .ok_or_else(|| "Unsafe path inside ZIP archive".to_string())?;
        let mut rel = std::path::PathBuf::new();
        for component in enclosed.components() {
            match component {
                std::path::Component::Normal(seg) => {
                    let seg_str = seg.to_string_lossy();
                    let safe_seg = sanitize_archive_segment(&seg_str)
                        .ok_or_else(|| "Unsafe empty segment inside ZIP archive".to_string())?;
                    rel.push(safe_seg);
                }
                _ => return Err("Unsafe path component inside ZIP archive".to_string()),
            }
        }
        if rel.as_os_str().is_empty() {
            continue;
        }
        let target = dest_root.join(&rel);
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|err| format!("failed to create folder ({}): {err}", parent.display()))?;
        }
        let mut out_file = std::fs::File::create(&target)
            .map_err(|err| format!("failed to create file ({}): {err}", target.display()))?;
        std::io::copy(&mut entry, &mut out_file)
            .map_err(|err| format!("failed to extract file ({}): {err}", target.display()))?;
        extracted_count += 1;
    }

    Ok(extracted_count)
}

#[tauri::command]
async fn save_zip_to_folder(url: String) -> Result<BatchSaveResult, String> {
    if !is_loopback_http_url(&url) {
        return Err("Only local Voice Studio engine downloads are permitted".to_string());
    }

    let folder_opt = tokio::task::spawn_blocking(pick_folder_destination)
        .await
        .map_err(|err| err.to_string())??;

    let Some(folder) = folder_opt else {
        return Ok(BatchSaveResult {
            saved: false,
            folder: None,
            count: 0,
        });
    };

    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(std::time::Duration::from_secs(300))
        .build()
        .map_err(|err| err.to_string())?;
    let resp = client
        .get(&url)
        .send()
        .await
        .map_err(|err| format!("download failed: {err}"))?;
    if !resp.status().is_success() {
        return Err(format!("download failed: HTTP {}", resp.status()));
    }
    let bytes = resp
        .bytes()
        .await
        .map_err(|err| format!("failed to read download body: {err}"))?;

    let folder_str = folder.to_string_lossy().to_string();
    let count = tokio::task::spawn_blocking(move || extract_zip_bytes_to_folder(&bytes, &folder))
        .await
        .map_err(|err| err.to_string())??;

    Ok(BatchSaveResult {
        saved: true,
        folder: Some(folder_str),
        count,
    })
}

fn pick_media_source(video_only: bool) -> Result<Option<std::path::PathBuf>, String> {
    #[cfg(target_os = "macos")]
    {
        let script = if video_only {
            r#"set chosenFile to choose file of type {"public.movie"}"#
        } else {
            r#"set chosenFile to choose file of type {"public.audio", "public.movie"}"#
        };
        let out = std::process::Command::new("osascript")
            .args([
                "-e",
                script,
                "-e",
                "return POSIX path of chosenFile",
            ])
            .output()
            .map_err(|err| format!("failed to open file picker: {err}"))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            if stderr.contains("-128") || stderr.to_ascii_lowercase().contains("cancel") {
                return Ok(None);
            }
            return Err(stderr.trim().to_string());
        }
        let chosen = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if chosen.is_empty() {
            return Ok(None);
        }
        return Ok(Some(std::path::PathBuf::from(chosen)));
    }

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        let filter = if video_only {
            "Video|*.mp4;*.mov;*.mkv;*.webm;*.avi;*.m4v;*.ts|All Files|*.*"
        } else {
            "Audio/Video|*.wav;*.mp3;*.m4a;*.flac;*.ogg;*.opus;*.aac;*.mp4;*.mov;*.mkv;*.webm;*.avi;*.m4v;*.ts|All Files|*.*"
        };
        let script = r#"
Add-Type -AssemblyName System.Windows.Forms
$dlg = New-Object System.Windows.Forms.OpenFileDialog
$dlg.Filter = $env:VOICE_STUDIO_MEDIA_FILTER
if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {
  Write-Output $dlg.FileName
}
"#;
        let out = std::process::Command::new("powershell")
            .args(["-NoProfile", "-Command", script])
            .env("VOICE_STUDIO_MEDIA_FILTER", filter)
            .creation_flags(0x0800_0000)
            .output()
            .map_err(|err| format!("failed to open file picker: {err}"))?;
        if !out.status.success() {
            return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
        }
        return Ok(parse_dialog_stdout_path(&out.stdout));
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let filter_arg = if video_only {
            "--file-filter=Video | *.mp4 *.mov *.mkv *.webm *.avi *.m4v *.ts"
        } else {
            "--file-filter=Audio & Video | *.wav *.mp3 *.m4a *.flac *.ogg *.opus *.aac *.mp4 *.mov *.mkv *.webm *.avi *.m4v *.ts"
        };
        let out = std::process::Command::new("zenity")
            .args(["--file-selection", filter_arg])
            .output()
            .map_err(|err| format!("failed to open file picker: {err}"))?;
        if !out.status.success() {
            return Ok(None);
        }
        let chosen = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if chosen.is_empty() {
            return Ok(None);
        }
        Ok(Some(std::path::PathBuf::from(chosen)))
    }
}

#[tauri::command]
async fn pick_media_file(media_kind: Option<String>) -> Result<Option<PickedMediaFile>, String> {
    let video_only = matches!(media_kind.as_deref(), Some("video"));
    let chosen_opt = tokio::task::spawn_blocking(move || pick_media_source(video_only))
        .await
        .map_err(|err| err.to_string())??;

    let Some(chosen) = chosen_opt else {
        return Ok(None);
    };

    let meta = tokio::task::spawn_blocking({
        let p = chosen.clone();
        move || std::fs::metadata(&p)
    })
    .await
    .map_err(|err| err.to_string())?
    .map_err(|err| format!("failed to read file metadata: {err}"))?;

    let name = chosen
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("media")
        .to_string();
    Ok(Some(PickedMediaFile {
        path: chosen.to_string_lossy().to_string(),
        name,
        size: meta.len(),
    }))
}

#[tauri::command]
async fn save_text_file(content: String, filename: String) -> Result<SaveFileResult, String> {
    let safe_name = sanitize_download_filename(&filename);
    let dialog_name = safe_name.clone();
    let dest_opt = tokio::task::spawn_blocking(move || pick_save_destination(&dialog_name))
        .await
        .map_err(|err| err.to_string())??;

    let Some(dest) = dest_opt else {
        return Ok(SaveFileResult {
            saved: false,
            path: None,
        });
    };

    let dest = sanitize_save_dest_path(dest);
    let dest_str = dest.to_string_lossy().to_string();
    tokio::task::spawn_blocking(move || {
        if let Some(parent) = dest.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&dest, content.as_bytes())
    })
    .await
    .map_err(|err| err.to_string())?
    .map_err(|err| format!("failed to write file: {err}"))?;

    Ok(SaveFileResult {
        saved: true,
        path: Some(dest_str),
    })
}

#[tauri::command]
async fn get_dictation_state(
    state: tauri::State<'_, DictationState>,
) -> Result<DictationSnapshot, String> {
    Ok(state.snapshot().await)
}

#[tauri::command]
async fn update_dictation_config(
    app: tauri::AppHandle,
    hotkey: String,
    auto_paste: bool,
    language: String,
    stt_model_id: Option<String>,
    dictation_state: tauri::State<'_, DictationState>,
    audio_state: tauri::State<'_, AudioCaptureState>,
    backend_state: tauri::State<'_, BackendState>,
) -> Result<DictationSnapshot, String> {
    let cfg = DictationConfig {
        hotkey: hotkey.clone(),
        auto_paste,
        language,
        stt_model_id,
    };
    dictation_state.update_config(cfg).await;
    dictation::register_hotkey(
        &app,
        &hotkey,
        dictation_state.inner().clone(),
        audio_state.inner().clone(),
        backend_state.inner().clone(),
    )?;
    Ok(dictation_state.snapshot().await)
}

#[tauri::command]
async fn toggle_dictation_cmd(
    app: tauri::AppHandle,
    dictation_state: tauri::State<'_, DictationState>,
    audio_state: tauri::State<'_, AudioCaptureState>,
    backend_state: tauri::State<'_, BackendState>,
) -> Result<DictationSnapshot, String> {
    dictation::toggle_dictation(
        &app,
        dictation_state.inner(),
        audio_state.inner(),
        backend_state.inner(),
    )
    .await
}

#[tauri::command]
fn get_desktop_prefs(state: tauri::State<'_, DesktopPrefsState>) -> DesktopPrefs {
    state.snapshot()
}

#[tauri::command]
fn update_desktop_prefs(
    prefs: DesktopPrefs,
    state: tauri::State<'_, DesktopPrefsState>,
) -> Result<DesktopPrefs, String> {
    state.update(prefs)
}

#[tauri::command]
fn open_main_window(app: tauri::AppHandle) {
    open_or_focus_main_window(&app);
}

#[tauri::command]
fn hide_tray_popover_cmd(app: tauri::AppHandle) {
    tray::hide_tray_popover(&app, false);
}

#[tauri::command]
fn quit_app(app: tauri::AppHandle) {
    request_quit(&app);
}

pub(crate) fn open_or_focus_main_window(app_handle: &tauri::AppHandle) -> bool {
    tray::hide_tray_popover(app_handle, false);
    #[cfg(target_os = "macos")]
    {
        let _ = app_handle.set_activation_policy(tauri::ActivationPolicy::Regular);
    }
    if let Some(win) = app_handle.get_webview_window("main") {
        let _ = win.unminimize();
        let _ = win.show();
        let _ = win.set_focus();
        return false;
    }
    if let Ok(win) = WebviewWindowBuilder::new(
        app_handle,
        "main",
        WebviewUrl::App("index.html".into()),
    )
    .title("Voice Studio Pro Max")
    .inner_size(1280.0, 820.0)
    .min_inner_size(960.0, 640.0)
    .resizable(true)
    .center()
    .build()
    {
        let _ = win.show();
        let _ = win.set_focus();
    }
    true
}

pub(crate) fn request_quit(app_handle: &tauri::AppHandle) {
    if let Some(guard) = app_handle.try_state::<AppExitGuard>() {
        guard.allow_exit();
    }
    app_handle.exit(0);
}

pub(crate) fn show_main_and_open_about(app_handle: &tauri::AppHandle) {
    let created = open_or_focus_main_window(app_handle);
    let _ = app_handle.emit("open-about", ());
    if created {
        let app_c = app_handle.clone();
        tauri::async_runtime::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(700)).await;
            let _ = app_c.emit("open-about", ());
        });
    }
}

#[cfg(target_os = "macos")]
fn setup_macos_app_menu(app: &tauri::App) -> tauri::Result<()> {
    use tauri::menu::{Menu, MenuItem, PredefinedMenuItem, Submenu};

    let about_item = MenuItem::with_id(
        app,
        "menu-about",
        "About Voice Studio Pro Max",
        true,
        None::<&str>,
    )?;
    let app_submenu = Submenu::with_items(
        app,
        "Voice Studio Pro Max",
        true,
        &[
            &about_item,
            &PredefinedMenuItem::separator(app)?,
            &PredefinedMenuItem::services(app, None)?,
            &PredefinedMenuItem::separator(app)?,
            &PredefinedMenuItem::hide(app, None)?,
            &PredefinedMenuItem::hide_others(app, None)?,
            &PredefinedMenuItem::show_all(app, None)?,
            &PredefinedMenuItem::separator(app)?,
            &MenuItem::with_id(
                app,
                "menu-quit",
                "Quit Voice Studio Pro Max",
                true,
                Some("CmdOrCtrl+Q"),
            )?,
        ],
    )?;

    let edit_submenu = Submenu::with_items(
        app,
        "Edit",
        true,
        &[
            &PredefinedMenuItem::undo(app, None)?,
            &PredefinedMenuItem::redo(app, None)?,
            &PredefinedMenuItem::separator(app)?,
            &PredefinedMenuItem::cut(app, None)?,
            &PredefinedMenuItem::copy(app, None)?,
            &PredefinedMenuItem::paste(app, None)?,
            &PredefinedMenuItem::select_all(app, None)?,
        ],
    )?;

    let window_submenu = Submenu::with_items(
        app,
        "Window",
        true,
        &[
            &PredefinedMenuItem::minimize(app, None)?,
            &PredefinedMenuItem::maximize(app, None)?,
            &PredefinedMenuItem::separator(app)?,
            &PredefinedMenuItem::close_window(app, None)?,
        ],
    )?;

    let menu = Menu::with_items(app, &[&app_submenu, &edit_submenu, &window_submenu])?;
    app.set_menu(menu)?;
    Ok(())
}

/// Build and run the Tauri desktop application.
#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let backend_state = BackendState::new();
    let audio_state = AudioCaptureState::default();
    let dictation_state = DictationState::new();
    let prefs_state = DesktopPrefsState::load();
    let popover_state = PopoverLifecycleState::new();
    let exit_guard = AppExitGuard::default();

    let startup_backend = backend_state.clone();
    let setup_backend = backend_state.clone();
    let setup_audio = audio_state.clone();
    let setup_dictation = dictation_state.clone();
    let setup_prefs = prefs_state.clone();

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_global_shortcut::Builder::new().build())
        .manage(backend_state)
        .manage(audio_state)
        .manage(dictation_state)
        .manage(prefs_state)
        .manage(popover_state)
        .manage(exit_guard)
        .setup(move |app| {
            if let Ok(res_dir) = app.path().resource_dir() {
                setup_backend.set_resource_dir(res_dir);
            }
            #[cfg(target_os = "macos")]
            {
                let _ = setup_macos_app_menu(app);
            }
            let _ = tray::setup_system_tray(app);
            let start_minimized = setup_prefs.snapshot().start_minimized
                || std::env::args().any(|a| a == "--minimized");
            if start_minimized {
                if let Some(win) = app.get_webview_window("main") {
                    let _ = win.destroy();
                }
                #[cfg(target_os = "macos")]
                {
                    let _ = app.set_activation_policy(tauri::ActivationPolicy::Accessory);
                }
            } else if let Some(win) = app.get_webview_window("main") {
                let _ = win.show();
                let _ = win.set_focus();
            }
            let default_cfg = DictationConfig::default();
            let _ = dictation::register_hotkey(
                app.handle(),
                &default_cfg.hotkey,
                setup_dictation,
                setup_audio,
                setup_backend,
            );
            tauri::async_runtime::spawn(async move {
                if let Err(err) = startup_backend.ensure_started().await {
                    eprintln!("[voice-studio] failed to start local engine: {err}");
                }
            });
            Ok(())
        })
        .on_window_event(|window, event| match (window.label(), event) {
            ("main", tauri::WindowEvent::CloseRequested { .. }) => {
                let app_handle = window.app_handle();
                let exiting = app_handle
                    .try_state::<AppExitGuard>()
                    .is_some_and(|g| g.is_exiting());
                let close_to_tray = app_handle
                    .try_state::<DesktopPrefsState>()
                    .is_some_and(|p| p.snapshot().close_to_tray);
                if close_to_tray && !exiting {
                    #[cfg(target_os = "macos")]
                    {
                        let _ = app_handle.set_activation_policy(tauri::ActivationPolicy::Accessory);
                    }
                } else if let Some(guard) = app_handle.try_state::<AppExitGuard>() {
                    guard.allow_exit();
                }
            }
            (tray::TRAY_POPOVER_LABEL, tauri::WindowEvent::Focused(false)) => {
                tray::hide_tray_popover(window.app_handle(), true);
            }
            _ => {}
        })
        .on_menu_event(|app_handle, event| match event.id().as_ref() {
            "menu-about" => show_main_and_open_about(app_handle),
            "menu-quit" => request_quit(app_handle),
            _ => {}
        })
        .invoke_handler(tauri::generate_handler![
            get_backend_url,
            engine_http_request,
            get_sidecar_status,
            restart_backend,
            list_audio_devices,
            start_audio_capture,
            stop_audio_capture,
            open_permission_settings,
            open_folder,
            pick_folder,
            relocate_data_dir,
            open_external_url,
            collect_desktop_diagnostics,
            pick_media_file,
            save_file_from_url,
            save_files_to_folder,
            save_zip_to_folder,
            save_text_file,
            get_dictation_state,
            update_dictation_config,
            toggle_dictation_cmd,
            get_desktop_prefs,
            update_desktop_prefs,
            open_main_window,
            hide_tray_popover_cmd,
            quit_app
        ])
        .build(tauri::generate_context!())
        .expect("error while building Voice Studio Tauri application");

    app.run(|app_handle, event| match event {
        tauri::RunEvent::ExitRequested { api, .. } => {
            let exiting = app_handle
                .try_state::<AppExitGuard>()
                .is_some_and(|g| g.is_exiting());
            let close_to_tray = app_handle
                .try_state::<DesktopPrefsState>()
                .is_some_and(|p| p.snapshot().close_to_tray);
            if close_to_tray && !exiting {
                api.prevent_exit();
            }
        }
        #[cfg(target_os = "macos")]
        tauri::RunEvent::Reopen {
            has_visible_windows: false,
            ..
        } => {
            open_or_focus_main_window(app_handle);
        }
        tauri::RunEvent::Exit => {
            let state = app_handle.state::<BackendState>().inner().clone();
            tauri::async_runtime::block_on(async move {
                state.shutdown().await;
            });
        }
        _ => {}
    });
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::{
        deduplicate_batch_filename, extract_zip_bytes_to_folder, is_loopback_http_url,
        is_safe_engine_path, is_safe_external_url, parse_dialog_stdout_path, paths_overlap_check,
        relocate_data_dir_files, sanitize_download_filename, sanitize_save_dest_path,
    };

    #[test]
    fn validates_safe_engine_paths() {
        assert!(is_safe_engine_path("/api/v1/tts/generate"));
        assert!(is_safe_engine_path("/api/v1/models?task=tts"));
        assert!(!is_safe_engine_path("//evil.com/x"));
        assert!(!is_safe_engine_path("https://evil.com/api"));
        assert!(!is_safe_engine_path("/api\r\nHost: evil"));
        assert!(!is_safe_engine_path("/api\nHost: evil"));
        assert!(!is_safe_engine_path("\\evil"));
    }

    #[test]
    fn validates_loopback_download_urls() {
        assert!(is_loopback_http_url("http://127.0.0.1:6868/api/v1/outputs/a.wav"));
        assert!(is_loopback_http_url("http://localhost:6868/api/v1/outputs/a.wav"));
        assert!(!is_loopback_http_url("https://evil.example/a.wav"));
        assert!(!is_loopback_http_url("file:///etc/passwd"));
    }

    #[test]
    fn validates_safe_external_urls() {
        assert!(is_safe_external_url("https://github.com/nasa8x/voice-studio"));
        assert!(!is_safe_external_url("file:///etc/passwd"));
        assert!(!is_safe_external_url("javascript:alert(1)"));
        assert!(!is_safe_external_url("https://github.com/nasa8x/voice studio"));
    }

    #[test]
    fn sanitizes_download_filenames() {
        assert_eq!(sanitize_download_filename("../../etc/clip.wav"), "clip.wav");
        assert_eq!(sanitize_download_filename("   "), "voice-studio-audio.wav");
        assert_eq!(sanitize_download_filename("my-voice.mp3"), "my-voice.mp3");
        assert_eq!(
            sanitize_download_filename("00:01:23_clip?.wav"),
            "00_01_23_clip_.wav"
        );
        assert_eq!(
            sanitize_download_filename("a<b>c:\"d|e*f.wav.  "),
            "a_b_c__d_e_f.wav"
        );
        assert_eq!(sanitize_download_filename("CON.wav"), "_CON.wav");
        assert_eq!(sanitize_download_filename("nul.txt"), "_nul.txt");
        assert_eq!(sanitize_download_filename("com1"), "_com1");
    }

    #[test]
    fn parses_dialog_stdout_with_bom_and_banner_lines() {
        let raw = "\u{feff}Profile loaded\r\n\r\n\\\\?\\D:\\Audio\\out.wav\r\n".as_bytes();
        assert_eq!(
            parse_dialog_stdout_path(raw),
            Some(std::path::PathBuf::from(r"D:\Audio\out.wav"))
        );
        assert_eq!(parse_dialog_stdout_path(b"   \r\n\t "), None);

        let sanitized = sanitize_save_dest_path(std::path::PathBuf::from("/tmp/00:01:23?.wav"));
        assert_eq!(
            sanitized.file_name().and_then(|n| n.to_str()),
            Some("00_01_23_.wav")
        );
    }

    #[test]
    fn deduplicates_batch_filenames_case_insensitively() {
        let mut seen = HashSet::new();
        assert_eq!(deduplicate_batch_filename("ep01.mp3", &mut seen), "ep01.mp3");
        assert_eq!(
            deduplicate_batch_filename("Ep01.mp3", &mut seen),
            "Ep01 (2).mp3"
        );
        assert_eq!(
            deduplicate_batch_filename("../dir/ep01.mp3", &mut seen),
            "ep01 (3).mp3"
        );
    }

    #[test]
    fn extracts_zip_folders_and_blocks_zip_slip() {
        use std::io::Write;
        let tmp_dir = std::env::temp_dir().join(format!(
            "vs_zip_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let mut good_buf = Vec::new();
        {
            let mut zw = zip::ZipWriter::new(std::io::Cursor::new(&mut good_buf));
            let opts = zip::write::SimpleFileOptions::default();
            zw.start_file("Tập 01/Tập 01.wav", opts).unwrap();
            zw.write_all(b"merged-audio").unwrap();
            zw.start_file("Tập 01/cues/001_00-00-00.200_00-00-01.000.wav", opts)
                .unwrap();
            zw.write_all(b"cue-audio").unwrap();
            zw.finish().unwrap();
        }
        let extracted = extract_zip_bytes_to_folder(&good_buf, &tmp_dir).unwrap();
        assert_eq!(extracted, 2);
        assert_eq!(
            std::fs::read(tmp_dir.join("Tập 01/Tập 01.wav")).unwrap(),
            b"merged-audio"
        );
        assert_eq!(
            std::fs::read(tmp_dir.join("Tập 01/cues/001_00-00-00.200_00-00-01.000.wav")).unwrap(),
            b"cue-audio"
        );

        let mut evil_buf = Vec::new();
        {
            let mut zw = zip::ZipWriter::new(std::io::Cursor::new(&mut evil_buf));
            let opts = zip::write::SimpleFileOptions::default();
            zw.start_file("../escape.txt", opts).unwrap();
            zw.write_all(b"pwned").unwrap();
            zw.finish().unwrap();
        }
        assert!(extract_zip_bytes_to_folder(&evil_buf, &tmp_dir).is_err());

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn relocate_data_dir_copies_persistent_cleans_disposable_and_keeps_prefs() {
        let root = std::env::temp_dir().join(format!(
            "vs_relocate_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let old_dir = root.join("old");
        let new_dir = root.join("new");
        std::fs::create_dir_all(old_dir.join("voices")).unwrap();
        std::fs::create_dir_all(old_dir.join("outputs")).unwrap();
        std::fs::create_dir_all(old_dir.join("envs")).unwrap();
        std::fs::create_dir_all(old_dir.join("uv-cache")).unwrap();
        std::fs::write(old_dir.join("studio.db"), b"sqlite-data").unwrap();
        std::fs::write(old_dir.join("voices/sample.wav"), b"voice-bytes").unwrap();
        std::fs::write(old_dir.join("outputs/out.wav"), b"output-bytes").unwrap();
        std::fs::write(old_dir.join("envs/venv.bin"), b"heavy-env").unwrap();
        std::fs::write(old_dir.join("uv-cache/wheel.whl"), b"heavy-cache").unwrap();
        std::fs::write(old_dir.join("desktop-prefs.json"), b"{\"close_to_tray\":true}").unwrap();

        let (moved, freed) = relocate_data_dir_files(&old_dir, &new_dir, true).unwrap();
        assert!(moved >= 34);
        assert!(freed >= moved + 20);
        assert!(new_dir.join("studio.db").is_file());
        assert!(new_dir.join("voices/sample.wav").is_file());
        assert!(new_dir.join("outputs/out.wav").is_file());
        assert!(new_dir.join(".migrated-from.json").is_file());
        assert!(!old_dir.join("studio.db").exists());
        assert!(!old_dir.join("envs").exists());
        assert!(!old_dir.join("uv-cache").exists());
        assert!(old_dir.join("desktop-prefs.json").is_file());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn relocate_data_dir_rejects_overlapping_paths() {
        let root = std::env::temp_dir().join(format!(
            "vs_overlap_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let nested = root.join("child");
        assert!(paths_overlap_check(&root, &nested));
        assert!(paths_overlap_check(&nested, &root));
        assert!(relocate_data_dir_files(&root, &nested, true).is_err());
        let _ = std::fs::remove_dir_all(&root);
    }
}
