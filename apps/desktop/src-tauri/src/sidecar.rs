//! Sidecar lifecycle manager for the local Python FastAPI engine.

use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, RwLock};
use std::time::Duration;

use serde::Serialize;
use thiserror::Error;
use tokio::process::{Child, Command};
use tokio::sync::Mutex;

pub const DEFAULT_ENGINE_HOST: &str = "127.0.0.1";
pub const DEFAULT_ENGINE_PORT: u16 = 6868;
const FALLBACK_PORT_SPAN: u16 = 17;
#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Errors raised while managing the Python FastAPI engine subprocess.
#[derive(Debug, Error)]
pub enum SidecarError {
    #[error("failed to locate engine directory")]
    EngineDirNotFound,
    #[error("no free local port found starting at {0}")]
    NoFreePort(u16),
    #[error("failed to spawn uv engine process: {0}")]
    SpawnFailed(#[from] std::io::Error),
    #[error("failed to provision bundled Python engine environment: {0}")]
    ProvisionFailed(String),
    #[error("backend process exited before becoming healthy: {0}")]
    ProcessExited(String),
    #[error("backend health check timed out")]
    HealthTimeout,
}

/// Public status snapshot returned to the React frontend.
#[derive(Debug, Clone, Serialize)]
pub struct SidecarStatus {
    pub url: String,
    pub running: bool,
    pub healthy: bool,
    pub phase: String,
    pub last_error: Option<String>,
}

/// Shared state managing the FastAPI sidecar process.
#[derive(Clone)]
pub struct BackendState {
    inner: Arc<Mutex<Option<Child>>>,
    base_url: Arc<RwLock<String>>,
    resource_dir: Arc<RwLock<Option<PathBuf>>>,
    phase: Arc<RwLock<String>>,
    last_error: Arc<RwLock<Option<String>>>,
}

fn hide_window(cmd: &mut Command) {
    #[cfg(target_os = "windows")]
    {
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = cmd;
    }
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

/// Open and truncate `engine.log` inside `data_dir`, returning cloned stdout/stderr handles.
fn open_engine_log(data_dir: Option<&Path>) -> Option<(PathBuf, std::fs::File, std::fs::File)> {
    let dir = data_dir?;
    std::fs::create_dir_all(dir).ok()?;
    let log_path = dir.join("engine.log");
    let stdout_file = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&log_path)
        .ok()?;
    let stderr_file = stdout_file.try_clone().ok()?;
    Some((log_path, stdout_file, stderr_file))
}

/// Read up to the last `max_chars` characters of a log file safely on UTF-8 boundaries.
pub(crate) fn read_log_tail(log_path: &Path, max_chars: usize) -> String {
    let Ok(raw) = std::fs::read_to_string(log_path) else {
        return String::new();
    };
    let trimmed = raw.trim();
    let total_chars = trimmed.chars().count();
    if total_chars <= max_chars {
        return trimmed.to_string();
    }
    trimmed
        .chars()
        .skip(total_chars.saturating_sub(max_chars))
        .collect()
}

/// Resolve the current user's home directory across macOS, Linux, and Windows.
#[must_use]
pub fn user_home_dir() -> Option<PathBuf> {
    if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(home));
    }
    if let Some(profile) = std::env::var_os("USERPROFILE").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(profile));
    }
    match (
        std::env::var_os("HOMEDRIVE").filter(|v| !v.is_empty()),
        std::env::var_os("HOMEPATH").filter(|v| !v.is_empty()),
    ) {
        (Some(drive), Some(path)) => Some(PathBuf::from(format!(
            "{}{}",
            drive.to_string_lossy(),
            path.to_string_lossy()
        ))),
        _ => None,
    }
}

/// Resolve the persistent user-writable Voice Studio data directory.
#[must_use]
pub fn studio_data_dir() -> Option<PathBuf> {
    std::env::var_os("VOICE_STUDIO_DATA_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(crate::desktop_prefs::load_custom_data_dir)
        .or_else(|| user_home_dir().map(|h| h.join(".voice-studio")))
}

impl BackendState {
    /// Create a new [`BackendState`] pointing at the default local loopback URL.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(None)),
            base_url: Arc::new(RwLock::new(format!(
                "http://{DEFAULT_ENGINE_HOST}:{DEFAULT_ENGINE_PORT}"
            ))),
            resource_dir: Arc::new(RwLock::new(None)),
            phase: Arc::new(RwLock::new("idle".to_string())),
            last_error: Arc::new(RwLock::new(None)),
        }
    }

    /// Store Tauri's resolved resource directory so packaged engine/adapter-sdk can be found.
    pub fn set_resource_dir(&self, dir: PathBuf) {
        if let Ok(mut guard) = self.resource_dir.write() {
            *guard = Some(dir);
        }
    }

    fn current_resource_dir(&self) -> Option<PathBuf> {
        self.resource_dir.read().ok().and_then(|g| g.clone())
    }

    fn set_phase(&self, phase: &str) {
        if let Ok(mut guard) = self.phase.write() {
            *guard = phase.to_string();
        }
    }

    fn set_last_error(&self, err: Option<String>) {
        if let Ok(mut guard) = self.last_error.write() {
            *guard = err;
        }
    }

    /// Return `(phase, last_error)` snapshot for offline desktop diagnostics.
    pub(crate) fn diagnostics_snapshot(&self) -> (String, Option<String>) {
        let phase = self
            .phase
            .read()
            .map(|g| g.clone())
            .unwrap_or_else(|_| "unknown".to_string());
        let last_error = self.last_error.read().ok().and_then(|g| g.clone());
        (phase, last_error)
    }

    /// Return the active backend base URL.
    #[must_use]
    pub fn base_url(&self) -> String {
        self.base_url
            .read()
            .map(|g| g.clone())
            .unwrap_or_else(|_| format!("http://{DEFAULT_ENGINE_HOST}:{DEFAULT_ENGINE_PORT}"))
    }

    fn resolve_bundled_bin_from(
        name: &str,
        exe: Option<&Path>,
        resource_dir: Option<&Path>,
    ) -> Option<PathBuf> {
        let bin_name = exe_filename(name);
        if let Some(exe_path) = exe
            && let Some(parent) = exe_path.parent()
        {
            let sibling = parent.join(&bin_name);
            if sibling.is_file() {
                return Some(sibling);
            }
        }
        if let Some(res_dir) = resource_dir {
            let in_bin = res_dir.join("bin").join(&bin_name);
            if in_bin.is_file() {
                return Some(in_bin);
            }
            let in_root = res_dir.join(&bin_name);
            if in_root.is_file() {
                return Some(in_root);
            }
        }
        None
    }

    fn resolve_bundled_bin(&self, name: &str) -> Option<PathBuf> {
        let exe = std::env::current_exe().ok();
        let res_dir = self.current_resource_dir();
        Self::resolve_bundled_bin_from(name, exe.as_deref(), res_dir.as_deref())
    }

    /// Locate the compiled Rust `voice-studio-engine` binary unless explicitly opted out.
    fn resolve_rust_engine_bin_from(
        engine_dir: Option<&Path>,
        exe: Option<&Path>,
        resource_dir: Option<&Path>,
    ) -> Option<PathBuf> {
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
        if let Some(bundled) =
            Self::resolve_bundled_bin_from("voice-studio-engine", exe, resource_dir)
        {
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

    fn resolve_rust_engine_bin(&self, engine_dir: Option<&Path>) -> Option<PathBuf> {
        let exe = std::env::current_exe().ok();
        let res_dir = self.current_resource_dir();
        Self::resolve_rust_engine_bin_from(engine_dir, exe.as_deref(), res_dir.as_deref())
    }

    /// Locate the directory holding compiled `vs-worker-*` binaries (env, bundled, or dev workspace).
    fn resolve_native_workers_dir_from(
        engine_dir: Option<&Path>,
        exe: Option<&Path>,
        resource_dir: Option<&Path>,
    ) -> Option<PathBuf> {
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
            .find_map(|name| Self::resolve_bundled_bin_from(name, exe, resource_dir))
            .and_then(|p| p.parent().map(Path::to_path_buf))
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

    fn resolve_native_workers_dir(&self, engine_dir: Option<&Path>) -> Option<PathBuf> {
        let exe = std::env::current_exe().ok();
        let res_dir = self.current_resource_dir();
        Self::resolve_native_workers_dir_from(engine_dir, exe.as_deref(), res_dir.as_deref())
    }

    /// Locate `uv` binary from env override, bundled sidecar, or standard installation paths.
    fn resolve_uv(&self) -> PathBuf {
        if let Some(explicit) = std::env::var_os("VOICE_STUDIO_UV_BIN")
            && !explicit.is_empty()
        {
            let p = PathBuf::from(explicit);
            if p.is_file() {
                return p;
            }
        }

        if let Some(bundled) = self.resolve_bundled_bin("voice-studio-uv") {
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

        #[cfg(target_os = "macos")]
        for dir in ["/opt/homebrew/bin", "/usr/local/bin"] {
            let candidate = Path::new(dir).join(&uv_name);
            if candidate.is_file() {
                return candidate;
            }
        }

        PathBuf::from(uv_name)
    }

    /// Locate `services/engine` relative to the executable, resource dir, or workspace ancestors.
    fn resolve_engine_dir(&self) -> Result<PathBuf, SidecarError> {
        let cwd = std::env::current_dir().ok();
        let exe = std::env::current_exe().ok();
        let res_dir = self.current_resource_dir();
        Self::resolve_engine_dir_from(cwd.as_deref(), exe.as_deref(), res_dir.as_deref())
    }

    fn resolve_engine_dir_from(
        cwd: Option<&Path>,
        exe: Option<&Path>,
        resource_dir: Option<&Path>,
    ) -> Result<PathBuf, SidecarError> {
        let mut candidates = Vec::new();
        if let Some(dir) = cwd {
            for ancestor in dir.ancestors().take(6) {
                candidates.push(ancestor.join("services/engine"));
            }
            if dir.join("pyproject.toml").is_file() && dir.join("app/main.py").is_file() {
                candidates.push(dir.to_path_buf());
            }
        }
        if let Some(res_dir) = resource_dir {
            candidates.push(res_dir.join("engine"));
        }
        if let Some(exe_path) = exe
            && let Some(parent) = exe_path.parent()
        {
            candidates.push(parent.join("engine"));
            candidates.push(parent.join("../Resources/engine"));
        }
        #[cfg(all(unix, not(target_os = "macos")))]
        candidates.push(PathBuf::from("/usr/lib/Voice Studio Pro Max/engine"));

        candidates
            .into_iter()
            .find(|p| p.join("pyproject.toml").is_file())
            .ok_or(SidecarError::EngineDirNotFound)
    }

    /// Locate `adapter-sdk` directory next to the bundled engine or in the monorepo.
    #[must_use]
    pub fn resolve_sdk_dir(engine_dir: &Path, resource_dir: Option<&Path>) -> Option<PathBuf> {
        let mut candidates = Vec::new();
        if let Some(res_dir) = resource_dir {
            candidates.push(res_dir.join("adapter-sdk"));
        }
        if let Some(parent) = engine_dir.parent() {
            candidates.push(parent.join("adapter-sdk"));
        }
        if let Some(root) = engine_dir.parent().and_then(Path::parent) {
            candidates.push(root.join("packages/adapter-sdk"));
        }
        candidates
            .into_iter()
            .find(|p| p.join("pyproject.toml").is_file())
    }

    /// Prefer the pre-provisioned `.venv` Python binary so Tauri owns the engine PID directly.
    fn resolve_venv_python(venv_dir: &Path) -> Option<PathBuf> {
        let candidates = [
            venv_dir.join("bin/python"),
            venv_dir.join("Scripts/python.exe"),
        ];
        candidates.into_iter().find(|p| p.is_file())
    }

    fn pick_available_port(preferred: u16) -> Result<u16, SidecarError> {
        let max_port = preferred.saturating_add(FALLBACK_PORT_SPAN);
        for port in preferred..=max_port {
            if TcpListener::bind((DEFAULT_ENGINE_HOST, port)).is_ok() {
                return Ok(port);
            }
        }
        Err(SidecarError::NoFreePort(preferred))
    }

    /// Parse `network.json` content into `(lan_mode, port)` with validation and safe defaults.
    #[must_use]
    pub fn parse_network_config(raw: &str) -> (bool, u16) {
        let Ok(val) = serde_json::from_str::<serde_json::Value>(raw) else {
            return (false, DEFAULT_ENGINE_PORT);
        };
        let lan_mode = val
            .get("lan_mode")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let port = val
            .get("port")
            .and_then(serde_json::Value::as_u64)
            .and_then(|p| u16::try_from(p).ok())
            .filter(|&p| p >= 1024)
            .unwrap_or(DEFAULT_ENGINE_PORT);
        (lan_mode, port)
    }

    fn read_network_config() -> (bool, u16) {
        let Some(dir) = studio_data_dir() else {
            return (false, DEFAULT_ENGINE_PORT);
        };
        let Ok(raw) = std::fs::read_to_string(dir.join("network.json")) else {
            return (false, DEFAULT_ENGINE_PORT);
        };
        Self::parse_network_config(&raw)
    }

    async fn run_uv_command(
        uv_bin: &Path,
        args: &[String],
        data_dir: &Path,
    ) -> Result<(), SidecarError> {
        let mut cmd = Command::new(uv_bin);
        cmd.args(args)
            .env("UV_CACHE_DIR", data_dir.join("uv-cache"))
            .env("UV_PYTHON_INSTALL_DIR", data_dir.join("python"))
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        hide_window(&mut cmd);

        let output = cmd.output().await?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
            let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
            let detail = if stderr.is_empty() { stdout } else { stderr };
            return Err(SidecarError::ProvisionFailed(detail));
        }
        Ok(())
    }

    async fn ensure_packaged_engine_venv(
        &self,
        uv_bin: &Path,
        engine_dir: &Path,
        sdk_dir: Option<&Path>,
        data_dir: &Path,
    ) -> Result<PathBuf, SidecarError> {
        let venv_dir = data_dir.join("engine-venv");
        let marker = venv_dir.join(".provisioned-version");
        let expected_version = env!("CARGO_PKG_VERSION");

        if let Some(python_bin) = Self::resolve_venv_python(&venv_dir)
            && std::fs::read_to_string(&marker)
                .map(|v| v.trim() == expected_version)
                .unwrap_or(false)
        {
            return Ok(python_bin);
        }

        self.set_phase("provisioning");
        std::fs::create_dir_all(data_dir)
            .map_err(|err| SidecarError::ProvisionFailed(err.to_string()))?;
        if venv_dir.exists() {
            let _ = std::fs::remove_dir_all(&venv_dir);
        }

        Self::run_uv_command(
            uv_bin,
            &[
                "venv".to_string(),
                venv_dir.to_string_lossy().to_string(),
                "--python".to_string(),
                "3.12".to_string(),
            ],
            data_dir,
        )
        .await?;

        let python_bin = Self::resolve_venv_python(&venv_dir).ok_or_else(|| {
            SidecarError::ProvisionFailed("created engine venv is missing python binary".into())
        })?;

        if let Some(sdk) = sdk_dir {
            Self::run_uv_command(
                uv_bin,
                &[
                    "pip".to_string(),
                    "install".to_string(),
                    "--python".to_string(),
                    python_bin.to_string_lossy().to_string(),
                    sdk.to_string_lossy().to_string(),
                ],
                data_dir,
            )
            .await?;
        }

        let reqs_file = engine_dir.join("requirements-engine.txt");
        Self::run_uv_command(
            uv_bin,
            &[
                "pip".to_string(),
                "install".to_string(),
                "--python".to_string(),
                python_bin.to_string_lossy().to_string(),
                "-r".to_string(),
                reqs_file.to_string_lossy().to_string(),
            ],
            data_dir,
        )
        .await?;

        std::fs::write(&marker, expected_version)
            .map_err(|err| SidecarError::ProvisionFailed(err.to_string()))?;
        Ok(python_bin)
    }

    /// Spawn the FastAPI engine if not already healthy.
    pub async fn ensure_started(&self) -> Result<(), SidecarError> {
        if self.check_health().await {
            self.set_phase("running");
            self.set_last_error(None);
            return Ok(());
        }

        self.set_last_error(None);
        let result = self.ensure_started_inner().await;
        if let Err(ref err) = result {
            self.set_phase("error");
            self.set_last_error(Some(err.to_string()));
        } else {
            self.set_phase("running");
        }
        result
    }

    async fn ensure_started_inner(&self) -> Result<(), SidecarError> {
        let (lan_mode, preferred_port) = Self::read_network_config();
        let port = Self::pick_available_port(preferred_port)?;
        let new_url = format!("http://{DEFAULT_ENGINE_HOST}:{port}");
        if let Ok(mut guard) = self.base_url.write() {
            *guard = new_url;
        }

        let bind_host = if lan_mode {
            "0.0.0.0"
        } else {
            DEFAULT_ENGINE_HOST
        };

        let engine_dir = self.resolve_engine_dir().ok();
        let res_dir = self.current_resource_dir();
        let sdk_dir = engine_dir
            .as_deref()
            .and_then(|d| Self::resolve_sdk_dir(d, res_dir.as_deref()));
        let uv_bin = self.resolve_uv();
        let data_dir = studio_data_dir();
        let port_str = port.to_string();
        let parent_pid = std::process::id().to_string();

        let mut cmd = if let Some(rust_bin) = self.resolve_rust_engine_bin(engine_dir.as_deref()) {
            self.set_phase("starting");
            let mut c = Command::new(rust_bin);
            if let Some(ref dir) = engine_dir {
                c.env("VOICE_STUDIO_DRIVERS_DIR", dir.join("drivers"));
            }
            c
        } else {
            let py_engine_dir = engine_dir.clone().ok_or(SidecarError::EngineDirNotFound)?;
            let dev_venv_python = Self::resolve_venv_python(&py_engine_dir.join(".venv"));
            if let Some(python_bin) = dev_venv_python {
                self.set_phase("starting");
                let mut c = Command::new(python_bin);
                c.args([
                    "-m",
                    "uvicorn",
                    "app.main:app",
                    "--host",
                    bind_host,
                    "--port",
                    &port_str,
                ])
                .current_dir(&py_engine_dir);
                c
            } else if py_engine_dir.join("requirements-engine.txt").is_file()
                && let Some(ref dir) = data_dir
            {
                let python_bin = self
                    .ensure_packaged_engine_venv(&uv_bin, &py_engine_dir, sdk_dir.as_deref(), dir)
                    .await?;
                self.set_phase("starting");
                let mut c = Command::new(python_bin);
                c.args([
                    "-m",
                    "uvicorn",
                    "app.main:app",
                    "--host",
                    bind_host,
                    "--port",
                    &port_str,
                ])
                .current_dir(&py_engine_dir);
                c
            } else {
                self.set_phase("starting");
                let mut c = Command::new(&uv_bin);
                c.args([
                    "run",
                    "--directory",
                    &py_engine_dir.to_string_lossy(),
                    "uvicorn",
                    "app.main:app",
                    "--host",
                    bind_host,
                    "--port",
                    &port_str,
                ]);
                c
            }
        };

        cmd.env("VOICE_STUDIO_HOST", bind_host)
            .env("VOICE_STUDIO_PORT", &port_str)
            .env("VOICE_STUDIO_PARENT_PID", &parent_pid)
            .stdin(Stdio::null())
            .kill_on_drop(true);
        hide_window(&mut cmd);

        let log_path = if let Some((path, stdout_file, stderr_file)) =
            open_engine_log(data_dir.as_deref())
        {
            cmd.stdout(Stdio::from(stdout_file))
                .stderr(Stdio::from(stderr_file));
            Some(path)
        } else {
            cmd.stdout(Stdio::inherit()).stderr(Stdio::inherit());
            None
        };

        if let Some(bundled_uv) = self.resolve_bundled_bin("voice-studio-uv") {
            cmd.env("VOICE_STUDIO_UV_BIN", bundled_uv);
        }
        if let Some(bundled_ffmpeg) = self.resolve_bundled_bin("voice-studio-ffmpeg") {
            cmd.env("VOICE_STUDIO_FFMPEG_BIN", bundled_ffmpeg);
        }
        if let Some(bundled_ffprobe) = self.resolve_bundled_bin("voice-studio-ffprobe") {
            cmd.env("VOICE_STUDIO_FFPROBE_BIN", bundled_ffprobe);
        }
        if let Some(native_dir) = self.resolve_native_workers_dir(engine_dir.as_deref()) {
            cmd.env("VOICE_STUDIO_NATIVE_WORKERS_DIR", native_dir);
        }
        if let Some(ref sdk) = sdk_dir {
            cmd.env("VOICE_STUDIO_SDK_DIR", sdk);
        }
        if let Some(ref dir) = data_dir {
            cmd.env("VOICE_STUDIO_DATA_DIR", dir);
            cmd.env("UV_CACHE_DIR", dir.join("uv-cache"));
            cmd.env("UV_PYTHON_INSTALL_DIR", dir.join("python"));
        }

        let child = cmd.spawn()?;

        {
            let mut guard = self.inner.lock().await;
            *guard = Some(child);
        }

        for _ in 0..120 {
            if self.check_health().await {
                return Ok(());
            }
            let exited = {
                let mut guard = self.inner.lock().await;
                match guard.as_mut() {
                    Some(child) => match child.try_wait() {
                        Ok(Some(status)) => Some(status.to_string()),
                        _ => None,
                    },
                    None => None,
                }
            };
            if let Some(status_str) = exited {
                let tail = log_path
                    .as_deref()
                    .map(|p| read_log_tail(p, 600))
                    .unwrap_or_default();
                let detail = if tail.is_empty() {
                    status_str
                } else {
                    format!("{status_str}\n{tail}")
                };
                return Err(SidecarError::ProcessExited(detail));
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
        Err(SidecarError::HealthTimeout)
    }

    /// Probe `GET /health` and verify the `voice-studio-engine` fingerprint.
    pub async fn check_health(&self) -> bool {
        let Ok(client) = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_millis(800))
            .build()
        else {
            return false;
        };
        let url = format!("{}/health", self.base_url());
        let Ok(resp) = client.get(url).send().await else {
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

    /// Return current [`SidecarStatus`].
    pub async fn status(&self) -> SidecarStatus {
        let running = {
            let mut guard = self.inner.lock().await;
            match guard.as_mut() {
                Some(child) => matches!(child.try_wait(), Ok(None)),
                None => false,
            }
        };
        let healthy = self.check_health().await;
        let phase = if healthy {
            "running".to_string()
        } else {
            self.phase
                .read()
                .map(|g| g.clone())
                .unwrap_or_else(|_| "idle".to_string())
        };
        let last_error = self.last_error.read().ok().and_then(|g| g.clone());
        SidecarStatus {
            url: self.base_url(),
            running,
            healthy,
            phase,
            last_error,
        }
    }

    /// Terminate the managed sidecar process cleanly, escalating to kill on timeout.
    pub async fn shutdown(&self) {
        let child_opt = {
            let mut guard = self.inner.lock().await;
            guard.take()
        };
        if let Some(mut child) = child_opt {
            if let Ok(client) = reqwest::Client::builder()
                .no_proxy()
                .timeout(Duration::from_millis(1500))
                .build()
            {
                let shutdown_url = format!("{}/api/v1/system/shutdown", self.base_url());
                let _ = client.post(shutdown_url).send().await;
            }
            if !matches!(
                tokio::time::timeout(Duration::from_secs(3), child.wait()).await,
                Ok(Ok(_))
            ) {
                let _ = child.kill().await;
                let _ = child.wait().await;
            }
        }
        self.set_phase("idle");
    }
}

#[cfg(test)]
mod tests {
    use super::{BackendState, DEFAULT_ENGINE_PORT, read_log_tail, studio_data_dir, user_home_dir};
    use std::path::Path;

    #[test]
    fn resolves_engine_dir_from_src_tauri_cwd() {
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let resolved = BackendState::resolve_engine_dir_from(Some(manifest_dir), None, None)
            .expect("should resolve services/engine from apps/desktop/src-tauri");
        assert!(resolved.join("pyproject.toml").is_file());
        assert!(resolved.ends_with("services/engine"));
    }

    #[test]
    fn resolves_engine_and_sdk_dir_from_resource_dir() {
        let temp_root = std::env::temp_dir().join(format!(
            "voice_studio_res_test_{}",
            std::process::id()
        ));
        let engine_dir = temp_root.join("engine");
        let sdk_dir = temp_root.join("adapter-sdk");
        let _ = std::fs::remove_dir_all(&temp_root);
        std::fs::create_dir_all(&engine_dir).unwrap();
        std::fs::create_dir_all(&sdk_dir).unwrap();
        std::fs::write(engine_dir.join("pyproject.toml"), "[project]\nname='e'\n").unwrap();
        std::fs::write(sdk_dir.join("pyproject.toml"), "[project]\nname='s'\n").unwrap();

        let resolved_engine =
            BackendState::resolve_engine_dir_from(None, None, Some(&temp_root))
                .expect("should resolve engine from resource_dir");
        assert_eq!(resolved_engine, engine_dir);

        let resolved_sdk = BackendState::resolve_sdk_dir(&resolved_engine, Some(&temp_root))
            .expect("should resolve adapter-sdk from resource_dir");
        assert_eq!(resolved_sdk, sdk_dir);

        let _ = std::fs::remove_dir_all(&temp_root);
    }

    #[test]
    fn user_home_and_data_dir_resolve() {
        assert!(user_home_dir().is_some());
        assert!(studio_data_dir().is_some());
    }

    #[test]
    fn default_port_and_network_config_parser() {
        assert_eq!(DEFAULT_ENGINE_PORT, 6868);
        assert_eq!(
            BackendState::parse_network_config(r#"{"lan_mode":true,"port":8765}"#),
            (true, 8765)
        );
        assert_eq!(
            BackendState::parse_network_config(r#"{"lan_mode":true,"port":80}"#),
            (true, 6868)
        );
        assert_eq!(
            BackendState::parse_network_config(r#"{"lan_mode":false}"#),
            (false, 6868)
        );
        assert_eq!(
            BackendState::parse_network_config("invalid json"),
            (false, 6868)
        );
    }

    #[test]
    fn read_log_tail_handles_utf8_and_truncation() {
        let log_path = std::env::temp_dir().join(format!(
            "voice_studio_log_tail_{}.log",
            std::process::id()
        ));
        std::fs::write(&log_path, "  dòng 1\ndòng 2\nTiếng Việt ok  \n").unwrap();
        assert_eq!(read_log_tail(&log_path, 100), "dòng 1\ndòng 2\nTiếng Việt ok");
        assert_eq!(read_log_tail(&log_path, 13), "Tiếng Việt ok");
        let _ = std::fs::remove_file(&log_path);
    }

    #[test]
    fn resolves_rust_engine_bin_from_resource_dir() {
        let temp_root = std::env::temp_dir().join(format!(
            "voice_studio_rust_bin_test_{}",
            std::process::id()
        ));
        let bin_dir = temp_root.join("bin");
        let _ = std::fs::remove_dir_all(&temp_root);
        std::fs::create_dir_all(&bin_dir).unwrap();
        let bin_name = super::exe_filename("voice-studio-engine");
        let fake_bin = bin_dir.join(&bin_name);
        std::fs::write(&fake_bin, b"stub").unwrap();

        let found = BackendState::resolve_rust_engine_bin_from(None, None, Some(&temp_root));
        if std::env::var("VOICE_STUDIO_ENGINE_BACKEND")
            .ok()
            .is_some_and(|v| v.eq_ignore_ascii_case("python"))
        {
            assert!(found.is_none());
        } else {
            assert_eq!(found, Some(fake_bin));
        }

        let _ = std::fs::remove_dir_all(&temp_root);
    }

    #[test]
    fn resolves_native_workers_dir_from_workspace_engine_dir() {
        let temp_root = std::env::temp_dir().join(format!(
            "voice_studio_workers_rel_test_{}",
            std::process::id()
        ));
        let engine_dir = temp_root.join("services/engine");
        let workers_dir = temp_root.join("packages/native-worker/target/release");
        let _ = std::fs::remove_dir_all(&temp_root);
        std::fs::create_dir_all(&engine_dir).unwrap();
        std::fs::create_dir_all(&workers_dir).unwrap();
        std::fs::write(
            workers_dir.join(super::exe_filename("vs-worker-onnx")),
            b"stub",
        )
        .unwrap();

        let found = BackendState::resolve_native_workers_dir_from(Some(&engine_dir), None, None);
        if std::env::var_os("VOICE_STUDIO_NATIVE_WORKERS_DIR").is_none() {
            assert_eq!(found, Some(workers_dir));
        }

        let _ = std::fs::remove_dir_all(&temp_root);
    }

    #[test]
    fn falls_back_to_debug_native_workers_and_engine_when_release_missing() {
        let temp_root = std::env::temp_dir().join(format!(
            "voice_studio_debug_fallback_test_{}",
            std::process::id()
        ));
        let engine_dir = temp_root.join("services/engine");
        let studio_debug = temp_root.join("packages/studio-engine/target/debug");
        let workers_debug = temp_root.join("packages/native-worker/target/debug");
        let _ = std::fs::remove_dir_all(&temp_root);
        std::fs::create_dir_all(&engine_dir).unwrap();
        std::fs::create_dir_all(&studio_debug).unwrap();
        std::fs::create_dir_all(&workers_debug).unwrap();

        let fake_engine = studio_debug.join(super::exe_filename("voice-studio-engine"));
        std::fs::write(&fake_engine, b"stub").unwrap();
        std::fs::write(
            workers_debug.join(super::exe_filename("vs-worker-gguf")),
            b"stub",
        )
        .unwrap();

        let found_engine =
            BackendState::resolve_rust_engine_bin_from(Some(&engine_dir), None, None);
        if std::env::var("VOICE_STUDIO_ENGINE_BACKEND")
            .ok()
            .is_none_or(|v| !v.eq_ignore_ascii_case("python"))
            && std::env::var_os("VOICE_STUDIO_ENGINE_BIN").is_none()
        {
            assert_eq!(found_engine, Some(fake_engine));
        }

        let found_workers =
            BackendState::resolve_native_workers_dir_from(Some(&engine_dir), None, None);
        if std::env::var_os("VOICE_STUDIO_NATIVE_WORKERS_DIR").is_none() {
            assert_eq!(found_workers, Some(workers_debug));
        }

        let _ = std::fs::remove_dir_all(&temp_root);
    }
}

impl Default for BackendState {
    fn default() -> Self {
        Self::new()
    }
}
