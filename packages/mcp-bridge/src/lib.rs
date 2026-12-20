//! Thin `stdio` to Streamable HTTP MCP bridge with headless engine auto-wake.

use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;

use anyhow::{Context, Result};
use reqwest::header::{ACCEPT, CONTENT_TYPE, HeaderMap, HeaderValue};
use serde::Deserialize;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;

const DEFAULT_PORT: u16 = 6868;
pub const DEFAULT_URL: &str = "http://127.0.0.1:6868";
#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

fn user_home_dir() -> Option<PathBuf> {
    if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(home));
    }
    if let Some(profile) = std::env::var_os("USERPROFILE").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(profile));
    }
    None
}

fn studio_data_dir() -> Option<PathBuf> {
    std::env::var_os("VOICE_STUDIO_DATA_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| user_home_dir().map(|h| h.join(".voice-studio")))
}

/// Resolve the user's configured engine port from `network.json` or default 6868.
#[must_use]
pub fn resolve_configured_port() -> u16 {
    let Some(dir) = studio_data_dir() else {
        return DEFAULT_PORT;
    };
    let Ok(raw) = std::fs::read_to_string(dir.join("network.json")) else {
        return DEFAULT_PORT;
    };
    serde_json::from_str::<serde_json::Value>(&raw)
        .ok()
        .and_then(|val| val.get("port").and_then(serde_json::Value::as_u64))
        .and_then(|p| u16::try_from(p).ok())
        .filter(|&p| p >= 1024)
        .unwrap_or(DEFAULT_PORT)
}

#[derive(Debug, Deserialize)]
struct RuntimeInfo {
    host: String,
    port: u16,
}

/// Parse `~/.voice-studio/runtime.json` content into a base URL.
#[must_use]
pub fn parse_runtime_json(raw: &str) -> Option<String> {
    let info: RuntimeInfo = serde_json::from_str(raw).ok()?;
    let host = if info.host == "0.0.0.0" {
        "127.0.0.1"
    } else {
        info.host.as_str()
    };
    Some(format!("http://{host}:{}", info.port))
}

/// Resolve the active Voice Studio Engine URL from runtime.json or fallback default.
#[must_use]
pub fn resolve_runtime_url() -> String {
    if let Ok(explicit) = std::env::var("VOICE_STUDIO_URL")
        && !explicit.trim().is_empty()
    {
        return explicit.trim_end_matches('/').to_string();
    }
    let data_dir = studio_data_dir();

    if let Some(dir) = data_dir {
        let runtime_file = dir.join("runtime.json");
        if let Ok(raw) = std::fs::read_to_string(runtime_file)
            && let Some(url) = parse_runtime_json(&raw)
        {
            return url;
        }
    }
    format!("http://127.0.0.1:{}", resolve_configured_port())
}

/// Extract newline-delimited JSON-RPC payloads from either JSON or SSE (`text/event-stream`).
#[must_use]
pub fn extract_jsonrpc_messages(content_type: &str, body: &str) -> Vec<String> {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if content_type.to_ascii_lowercase().contains("text/event-stream")
        || trimmed.starts_with("event:")
        || trimmed.starts_with("data:")
    {
        return trimmed
            .lines()
            .filter_map(|line| line.strip_prefix("data:"))
            .map(str::trim)
            .filter(|data| !data.is_empty() && *data != "[DONE]")
            .map(ToString::to_string)
            .collect();
    }
    vec![trimmed.to_string()]
}

fn exe_filename(base: &str) -> String {
    #[cfg(target_os = "windows")]
    {
        format!("{base}.exe")
    }
    #[cfg(not(target_os = "windows"))]
    {
        base.to_string()
    }
}

fn resolve_bundled_bin(name: &str) -> Option<PathBuf> {
    let bin_name = exe_filename(name);
    if let Ok(exe) = std::env::current_exe()
        && let Some(parent) = exe.parent()
    {
        let sibling = parent.join(&bin_name);
        if sibling.is_file() {
            return Some(sibling);
        }
    }
    None
}

fn resolve_uv() -> PathBuf {
    if let Some(explicit) = std::env::var_os("VOICE_STUDIO_UV_BIN")
        && !explicit.is_empty()
    {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return p;
        }
    }
    if let Some(bundled) = resolve_bundled_bin("voice-studio-uv") {
        return bundled;
    }
    let uv_name = exe_filename("uv");
    if let Some(home) = user_home_dir() {
        for rel in [".local/bin", ".cargo/bin"] {
            let candidate = home.join(rel).join(&uv_name);
            if candidate.is_file() {
                return candidate;
            }
        }
    }
    #[cfg(target_os = "windows")]
    if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA") {
        let candidate = PathBuf::from(local_app_data).join("uv").join(&uv_name);
        if candidate.is_file() {
            return candidate;
        }
    }
    PathBuf::from(uv_name)
}

fn resolve_engine_dir() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("services/engine"));
        candidates.push(cwd.join("../../services/engine"));
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(parent) = exe.parent()
    {
        candidates.push(parent.join("engine"));
        candidates.push(parent.join("../Resources/engine"));
        candidates.push(parent.join("../resources/engine"));
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    candidates.push(PathBuf::from("/usr/lib/Voice Studio Pro Max/engine"));

    candidates
        .into_iter()
        .find(|p| p.join("pyproject.toml").is_file())
}

fn resolve_venv_python(venv_dir: &std::path::Path) -> Option<PathBuf> {
    let candidates = [
        venv_dir.join("bin/python"),
        venv_dir.join("Scripts/python.exe"),
    ];
    candidates.into_iter().find(|p| p.is_file())
}

fn resolve_sdk_dir(engine_dir: &std::path::Path) -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(parent) = engine_dir.parent() {
        candidates.push(parent.join("adapter-sdk"));
    }
    if let Some(root) = engine_dir.parent().and_then(std::path::Path::parent) {
        candidates.push(root.join("packages/adapter-sdk"));
    }
    candidates
        .into_iter()
        .find(|p| p.join("pyproject.toml").is_file())
}

async fn is_voice_studio_healthy(client: &reqwest::Client, base_url: &str) -> bool {
    let health_url = format!("{base_url}/health");
    let Ok(resp) = client.get(&health_url).send().await else {
        return false;
    };
    if !resp.status().is_success() {
        return false;
    }
    let Ok(json) = resp.json::<serde_json::Value>().await else {
        return false;
    };
    json.get("service").and_then(|v| v.as_str()) == Some("voice-studio-engine")
}

fn resolve_rust_engine_bin(engine_dir: Option<&std::path::Path>) -> Option<PathBuf> {
    if std::env::var("VOICE_STUDIO_ENGINE_BACKEND")
        .ok()
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("python"))
    {
        return None;
    }
    if let Some(explicit) = std::env::var_os("VOICE_STUDIO_ENGINE_BIN")
        && !explicit.is_empty()
    {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Some(bundled) = resolve_bundled_bin("voice-studio-engine") {
        return Some(bundled);
    }
    let bin_name = exe_filename("voice-studio-engine");
    if let Some(dir) = engine_dir {
        for ancestor in dir.ancestors().take(4) {
            for profile in ["release", "debug"] {
                let cand = ancestor
                    .join("packages/studio-engine/target")
                    .join(profile)
                    .join(&bin_name);
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
    }
    None
}

fn resolve_native_workers_dir(engine_dir: Option<&std::path::Path>) -> Option<PathBuf> {
    if let Some(explicit) = std::env::var_os("VOICE_STUDIO_NATIVE_WORKERS_DIR")
        && !explicit.is_empty()
    {
        let p = PathBuf::from(explicit);
        if p.is_dir() {
            return Some(p);
        }
    }
    if let Some(bundled_dir) = ["vs-worker-onnx", "vs-worker-whisper", "vs-worker-gguf"]
        .iter()
        .find_map(|name| resolve_bundled_bin(name))
        .and_then(|p| p.parent().map(std::path::Path::to_path_buf))
    {
        return Some(bundled_dir);
    }
    if let Some(dir) = engine_dir {
        let worker_bins = [
            exe_filename("vs-worker-onnx"),
            exe_filename("vs-worker-whisper"),
            exe_filename("vs-worker-gguf"),
        ];
        for ancestor in dir.ancestors().take(4) {
            for profile in ["release", "debug"] {
                let cand_dir = ancestor
                    .join("packages/native-worker/target")
                    .join(profile);
                if worker_bins.iter().any(|name| cand_dir.join(name).is_file()) {
                    return Some(cand_dir);
                }
            }
        }
    }
    None
}

/// Ensure the local Voice Studio engine is healthy, spawning it headless if needed.
///
/// # Errors
/// Returns an error if the engine is unreachable and cannot be spawned or fails health check.
pub async fn ensure_engine_running(client: &reqwest::Client, base_url: &str) -> Result<String> {
    if is_voice_studio_healthy(client, base_url).await {
        return Ok(base_url.to_string());
    }

    let engine_dir = resolve_engine_dir();
    let uv_bin = resolve_uv();
    let sdk_dir = engine_dir.as_deref().and_then(resolve_sdk_dir);
    let data_dir = studio_data_dir();
    let port = resolve_configured_port();
    let port_str = port.to_string();

    let mut cmd = if let Some(rust_bin) = resolve_rust_engine_bin(engine_dir.as_deref()) {
        let mut c = Command::new(rust_bin);
        if let Some(ref dir) = engine_dir {
            c.env("VOICE_STUDIO_DRIVERS_DIR", dir.join("drivers"));
        }
        c
    } else {
        let py_dir = engine_dir.clone().context("services/engine directory not found")?;
        let prebuilt_python = resolve_venv_python(&py_dir.join(".venv")).or_else(|| {
            data_dir
                .as_ref()
                .and_then(|d| resolve_venv_python(&d.join("engine-venv")))
        });
        if let Some(python_bin) = prebuilt_python {
            let mut c = Command::new(python_bin);
            c.args([
                "-m",
                "uvicorn",
                "app.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                &port_str,
            ])
            .current_dir(&py_dir);
            c
        } else {
            let mut c = Command::new(&uv_bin);
            c.args([
                "run",
                "--directory",
                &py_dir.to_string_lossy(),
                "uvicorn",
                "app.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                &port_str,
            ]);
            c
        }
    };

    cmd.env("VOICE_STUDIO_PORT", &port_str)
        .env("VOICE_STUDIO_IDLE_EXIT_SEC", "900")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    if let Some(bundled_uv) = resolve_bundled_bin("voice-studio-uv") {
        cmd.env("VOICE_STUDIO_UV_BIN", bundled_uv);
    }
    if let Some(bundled_ffmpeg) = resolve_bundled_bin("voice-studio-ffmpeg") {
        cmd.env("VOICE_STUDIO_FFMPEG_BIN", bundled_ffmpeg);
    }
    if let Some(bundled_ffprobe) = resolve_bundled_bin("voice-studio-ffprobe") {
        cmd.env("VOICE_STUDIO_FFPROBE_BIN", bundled_ffprobe);
    }
    if let Some(native_dir) = resolve_native_workers_dir(engine_dir.as_deref()) {
        cmd.env("VOICE_STUDIO_NATIVE_WORKERS_DIR", native_dir);
    }
    if let Some(ref sdk) = sdk_dir {
        cmd.env("VOICE_STUDIO_SDK_DIR", sdk);
    }
    if let Some(ref dir) = data_dir {
        cmd.env("UV_CACHE_DIR", dir.join("uv-cache"));
        cmd.env("UV_PYTHON_INSTALL_DIR", dir.join("python"));
    }

    #[cfg(target_os = "windows")]
    {
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let _child = cmd
        .spawn()
        .context("failed to wake headless voice-studio engine")?;

    let fallback_url = format!("http://127.0.0.1:{port}");
    for _ in 0..60 {
        if is_voice_studio_healthy(client, &fallback_url).await {
            return Ok(fallback_url);
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }

    anyhow::bail!("voice-studio engine did not respond on {fallback_url}/health")
}

/// Run the stdio-to-Streamable-HTTP MCP proxy loop.
///
/// # Errors
/// Returns an error on fatal I/O or engine startup failure.
pub async fn run_stdio_bridge() -> Result<()> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(300))
        .build()?;

    let initial_url = resolve_runtime_url();
    let base_url = ensure_engine_running(&client, &initial_url).await?;
    let mcp_url = format!("{base_url}/mcp");

    let mut reader = BufReader::new(tokio::io::stdin());
    let mut stdout = tokio::io::stdout();
    let mut session_id: Option<String> = None;
    let mut line = String::new();

    loop {
        line.clear();
        let bytes_read = reader.read_line(&mut line).await?;
        if bytes_read == 0 {
            break;
        }
        let payload = line.trim();
        if payload.is_empty() {
            continue;
        }

        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        headers.insert(
            ACCEPT,
            HeaderValue::from_static("application/json, text/event-stream"),
        );
        if let Some(sid) = &session_id
            && let Ok(val) = HeaderValue::from_str(sid)
        {
            headers.insert("Mcp-Session-Id", val);
        }

        let resp = client
            .post(&mcp_url)
            .headers(headers)
            .body(payload.to_string())
            .send()
            .await?;

        if let Some(sid_hdr) = resp.headers().get("mcp-session-id")
            && let Ok(sid_str) = sid_hdr.to_str()
        {
            session_id = Some(sid_str.to_string());
        }

        let content_type = resp
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();
        let body = resp.text().await?;

        for msg in extract_jsonrpc_messages(&content_type, &body) {
            stdout.write_all(msg.as_bytes()).await?;
            stdout.write_all(b"\n").await?;
        }
        stdout.flush().await?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_runtime_json_loopback() {
        let url = parse_runtime_json(r#"{"host":"0.0.0.0","port":18493,"pid":123}"#);
        assert_eq!(url.as_deref(), Some("http://127.0.0.1:18493"));
    }

    #[test]
    fn extracts_json_from_sse_and_plain_json() {
        let sse = "event: message\ndata: {\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{}}\n\n";
        assert_eq!(
            extract_jsonrpc_messages("text/event-stream", sse),
            vec![r#"{"jsonrpc":"2.0","id":1,"result":{}}"#]
        );

        let plain = r#"{"jsonrpc":"2.0","id":2,"result":{"ok":true}}"#;
        assert_eq!(
            extract_jsonrpc_messages("application/json", plain),
            vec![plain]
        );
        assert!(extract_jsonrpc_messages("application/json", "   ").is_empty());
    }
}
