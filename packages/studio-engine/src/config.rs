// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
//! Engine runtime settings and persistent directory layout matching Python `app/config.py`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::json;

/// User-selectable worker parallelism and concurrency profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PerformanceMode {
    Eco,
    #[default]
    Balanced,
    Max,
}

impl PerformanceMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Eco => "eco",
            Self::Balanced => "balanced",
            Self::Max => "max",
        }
    }

    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "eco" => Some(Self::Eco),
            "balanced" => Some(Self::Balanced),
            "max" => Some(Self::Max),
            _ => None,
        }
    }
}

/// Configuration loaded from `VOICE_STUDIO_*` and `HF_HOME` environment variables.
#[derive(Debug, Clone)]
pub struct Settings {
    pub host: String,
    pub port: u16,
    pub data_dir: PathBuf,
    pub hf_home: PathBuf,
    pub drivers_dir: PathBuf,
    pub sdk_dir: PathBuf,
    pub native_workers_dir: Option<PathBuf>,
    pub idle_unload_sec: u64,
    /// Whether `/v1/audio/speech` honours `stream: true`.
    pub tts_streaming: bool,
    pub performance_mode: PerformanceMode,
    pub lan_mode: bool,
    /// Containerized deployment: LAN mode is mandatory and network settings are locked.
    pub server_mode: bool,
    pub api_key_hash: Option<String>,
    pub hf_token: Option<String>,
    pub hf_endpoint: Option<String>,
    pub parent_pid: Option<u32>,
}

impl Settings {
    /// Load settings from process environment variables with cross-platform defaults.
    #[must_use]
    pub fn from_env() -> Self {
        let home = dirs::home_dir().unwrap_or_else(|| PathBuf::from("."));
        let data_dir = env_path("VOICE_STUDIO_DATA_DIR")
            .unwrap_or_else(|| home.join(".voice-studio"));
        let hf_home = env_path("HF_HOME")
            .unwrap_or_else(|| home.join(".cache").join("huggingface"));
        let drivers_dir = env_path("VOICE_STUDIO_DRIVERS_DIR")
            .unwrap_or_else(|| PathBuf::from("services/engine/drivers"));
        let sdk_dir = env_path("VOICE_STUDIO_SDK_DIR")
            .unwrap_or_else(|| PathBuf::from("packages/adapter-sdk"));
        let native_workers_dir = env_path("VOICE_STUDIO_NATIVE_WORKERS_DIR");

        let host = env::var("VOICE_STUDIO_HOST")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "127.0.0.1".to_string());
        let port = env::var("VOICE_STUDIO_PORT")
            .ok()
            .and_then(|s| s.trim().parse::<u16>().ok())
            .unwrap_or(6868);
        let idle_unload_sec = env::var("VOICE_STUDIO_IDLE_UNLOAD_SEC")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(300);
        let performance_mode = env::var("VOICE_STUDIO_PERFORMANCE_MODE")
            .ok()
            .and_then(|s| PerformanceMode::parse(&s))
            .unwrap_or_default();
        let lan_mode = env_flag("VOICE_STUDIO_LAN_MODE");
        let server_mode = env_flag("VOICE_STUDIO_SERVER_MODE");
        let api_key_hash = env::var("VOICE_STUDIO_API_KEY_HASH")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let hf_token = env::var("VOICE_STUDIO_HF_TOKEN")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let hf_endpoint = env::var("VOICE_STUDIO_HF_ENDPOINT")
            .ok()
            .map(|s| s.trim().trim_end_matches('/').to_string())
            .filter(|s| !s.is_empty());
        let parent_pid = env::var("VOICE_STUDIO_PARENT_PID")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .filter(|&pid| pid > 0 && pid != std::process::id());

        Self {
            host,
            port,
            data_dir,
            hf_home,
            drivers_dir,
            sdk_dir,
            native_workers_dir,
            idle_unload_sec,
            tts_streaming: true,
            performance_mode,
            lan_mode,
            server_mode,
            api_key_hash,
            hf_token,
            hf_endpoint,
            parent_pid,
        }
    }

    /// Build a minimal settings instance rooted at `data_dir` and `hf_home` (useful in tests).
    #[must_use]
    pub fn for_dirs(data_dir: PathBuf, hf_home: PathBuf) -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 6868,
            data_dir,
            hf_home,
            drivers_dir: PathBuf::from("services/engine/drivers"),
            sdk_dir: PathBuf::from("packages/adapter-sdk"),
            native_workers_dir: None,
            idle_unload_sec: 300,
            tts_streaming: true,
            performance_mode: PerformanceMode::Balanced,
            lan_mode: false,
            server_mode: false,
            api_key_hash: None,
            hf_token: None,
            hf_endpoint: None,
            parent_pid: None,
        }
    }

    /// Force LAN mode in server mode, refusing to start without a valid API key hash because the
    /// engine then listens on every interface.
    pub fn enforce_server_mode(&mut self) -> Result<(), String> {
        if !self.server_mode {
            return Ok(());
        }
        let valid_hash = self
            .api_key_hash
            .as_deref()
            .is_some_and(|h| h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit()));
        if !valid_hash {
            return Err(
                "VOICE_STUDIO_SERVER_MODE requires VOICE_STUDIO_API_KEY_HASH (SHA-256 hex)".into(),
            );
        }
        self.api_key_hash = self.api_key_hash.take().map(|h| h.to_ascii_lowercase());
        self.lan_mode = true;
        Ok(())
    }

    #[must_use]
    pub fn db_path(&self) -> PathBuf {
        self.data_dir.join("studio.db")
    }

    #[must_use]
    pub fn voices_dir(&self) -> PathBuf {
        self.data_dir.join("voices")
    }

    #[must_use]
    pub fn outputs_dir(&self) -> PathBuf {
        self.data_dir.join("outputs")
    }

    /// Temporary client uploads; created on demand by the upload route.
    #[must_use]
    pub fn uploads_dir(&self) -> PathBuf {
        self.data_dir.join("uploads")
    }

    #[must_use]
    pub fn envs_dir(&self) -> PathBuf {
        self.data_dir.join("envs")
    }

    #[must_use]
    pub fn uv_cache_dir(&self) -> PathBuf {
        self.data_dir.join("uv-cache")
    }

    #[must_use]
    pub fn runtimes_dir(&self) -> PathBuf {
        self.data_dir.join("runtimes")
    }

    #[must_use]
    pub fn adapters_dir(&self) -> PathBuf {
        self.data_dir.join("adapters")
    }

    #[must_use]
    pub fn logs_dir(&self) -> PathBuf {
        self.data_dir.join("logs")
    }

    #[must_use]
    pub fn runtime_file(&self) -> PathBuf {
        self.data_dir.join("runtime.json")
    }

    #[must_use]
    pub fn network_file(&self) -> PathBuf {
        self.data_dir.join("network.json")
    }

    /// Create all required persistent directories if missing.
    pub fn ensure_dirs(&self) -> std::io::Result<()> {
        for folder in [
            self.data_dir.clone(),
            self.voices_dir(),
            self.outputs_dir(),
            self.envs_dir(),
            self.runtimes_dir(),
            self.adapters_dir(),
            self.logs_dir(),
            self.hf_home.clone(),
        ] {
            fs::create_dir_all(folder)?;
        }
        Ok(())
    }
}

fn env_flag(key: &str) -> bool {
    env::var(key)
        .ok()
        .is_some_and(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
}

fn env_path(key: &str) -> Option<PathBuf> {
    env::var(key)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(expand_tilde)
}

/// Expand a leading `~/` or `~\` prefix against the user home directory.
#[must_use]
pub fn expand_tilde(raw: impl AsRef<str>) -> PathBuf {
    let text = raw.as_ref();
    if let Some(rest) = text.strip_prefix("~/").or_else(|| text.strip_prefix("~\\"))
        && let Some(home) = dirs::home_dir()
    {
        return home.join(rest);
    }
    if text == "~"
        && let Some(home) = dirs::home_dir()
    {
        return home;
    }
    PathBuf::from(text)
}

/// Strip Windows verbatim path prefixes (`\\?\` and `\\?\UNC\`) that break Python/ONNX/FFmpeg.
#[must_use]
pub fn strip_windows_verbatim_prefix(path: PathBuf) -> PathBuf {
    let raw = path.to_string_lossy();
    let Some(rest) = raw.strip_prefix(r"\\?\") else {
        return path;
    };
    if rest.len() >= 4 && rest[..4].eq_ignore_ascii_case(r"UNC\") {
        return PathBuf::from(format!(r"\\{}", &rest[4..]));
    }
    PathBuf::from(rest)
}

fn trim_trailing_seps(raw: &str) -> &str {
    let bytes = raw.as_bytes();
    let mut end = bytes.len();
    while end > 0 && (bytes[end - 1] == b'/' || bytes[end - 1] == b'\\') {
        // Keep root `/`
        if end == 1 {
            break;
        }
        // Keep Windows drive root like `D:\` or `D:/`
        if end == 3 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
            break;
        }
        end -= 1;
    }
    &raw[..end]
}

/// Trim whitespace, expand leading `~`, strip Windows `\\?\` prefix, and remove redundant trailing separators.
#[must_use]
pub fn normalize_user_path(raw: &str) -> PathBuf {
    let trimmed = raw.trim();
    let expanded = expand_tilde(trimmed);
    let stripped = strip_windows_verbatim_prefix(expanded);
    let s = stripped.to_string_lossy();
    PathBuf::from(trim_trailing_seps(&s))
}

fn canonical_cmp_string(path: &Path, case_insensitive: bool) -> String {
    let stripped = strip_windows_verbatim_prefix(path.to_path_buf());
    let unified = stripped.to_string_lossy().replace('\\', "/");
    let trimmed = trim_trailing_seps(&unified);
    if case_insensitive {
        trimmed.to_ascii_lowercase()
    } else {
        trimmed.to_string()
    }
}

/// Check whether two paths refer to the same directory after normalization.
#[must_use]
pub fn paths_equal_normalized(a: &Path, b: &Path) -> bool {
    let ci = cfg!(windows);
    canonical_cmp_string(a, ci) == canonical_cmp_string(b, ci)
}

/// Check whether `a` equals `b` or either path is nested inside the other.
#[must_use]
pub fn paths_overlap(a: &Path, b: &Path) -> bool {
    let ci = cfg!(windows);
    let sa = canonical_cmp_string(a, ci);
    let sb = canonical_cmp_string(b, ci);
    if sa.is_empty() || sb.is_empty() {
        return false;
    }
    if sa == sb {
        return true;
    }
    let a_prefix = if sa.ends_with('/') {
        sa.clone()
    } else {
        format!("{sa}/")
    };
    let b_prefix = if sb.ends_with('/') {
        sb.clone()
    } else {
        format!("{sb}/")
    };
    sb.starts_with(&a_prefix) || sa.starts_with(&b_prefix)
}

/// Persist LAN bind flag and configured port for the desktop sidecar and MCP bridge.
pub fn write_network_config(network_file: &Path, lan_mode: bool, port: u16) -> std::io::Result<()> {
    if let Some(parent) = network_file.parent() {
        fs::create_dir_all(parent)?;
    }
    let payload = json!({ "lan_mode": lan_mode, "port": port });
    fs::write(network_file, payload.to_string())
}

/// Persist live runtime endpoint metadata for the thin stdio MCP bridge.
pub fn write_runtime_file(runtime_file: &Path, host: &str, port: u16, pid: u32) -> std::io::Result<()> {
    if let Some(parent) = runtime_file.parent() {
        fs::create_dir_all(parent)?;
    }
    let payload = json!({ "host": host, "port": port, "pid": pid });
    fs::write(runtime_file, payload.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn server_mode_requires_valid_key_hash_and_forces_lan() {
        let mut cfg = Settings::for_dirs("data".into(), "hf".into());
        assert!(cfg.enforce_server_mode().is_ok());
        assert!(!cfg.lan_mode);

        cfg.server_mode = true;
        for bad in [None, Some("plain-key".to_string()), Some("z".repeat(64))] {
            cfg.api_key_hash = bad;
            assert!(cfg.enforce_server_mode().is_err());
            assert!(!cfg.lan_mode);
        }

        cfg.api_key_hash = Some("AB".repeat(32));
        assert!(cfg.enforce_server_mode().is_ok());
        assert!(cfg.lan_mode);
        assert_eq!(cfg.api_key_hash, Some("ab".repeat(32)));
    }

    #[test]
    fn strips_windows_verbatim_prefixes() {
        assert_eq!(
            strip_windows_verbatim_prefix(PathBuf::from(r"\\?\D:\Models")),
            PathBuf::from(r"D:\Models")
        );
        assert_eq!(
            strip_windows_verbatim_prefix(PathBuf::from(r"\\?\UNC\srv\share\models")),
            PathBuf::from(r"\\srv\share\models")
        );
        assert_eq!(
            strip_windows_verbatim_prefix(PathBuf::from(r"\\?\unc\srv\share\models")),
            PathBuf::from(r"\\srv\share\models")
        );
        assert_eq!(
            strip_windows_verbatim_prefix(PathBuf::from("/Users/test/models")),
            PathBuf::from("/Users/test/models")
        );
    }

    #[test]
    fn normalize_user_path_trims_trailing_seps_but_keeps_roots() {
        assert_eq!(
            normalize_user_path(r"  \\?\D:\VoiceStudio\Models\  "),
            PathBuf::from(r"D:\VoiceStudio\Models")
        );
        assert_eq!(normalize_user_path(r"D:\"), PathBuf::from(r"D:\"));
        assert_eq!(normalize_user_path("/"), PathBuf::from("/"));
        assert_eq!(normalize_user_path("/tmp/models///"), PathBuf::from("/tmp/models"));
    }

    #[test]
    fn detects_overlapping_and_separate_paths() {
        assert!(paths_overlap(Path::new("/a/b"), Path::new("/a/b/c")));
        assert!(paths_overlap(Path::new("/a/b/c"), Path::new("/a/b")));
        assert!(paths_overlap(Path::new("/a/b"), Path::new("/a/b")));
        assert!(!paths_overlap(Path::new("/a/b"), Path::new("/a/bc")));
        assert!(!paths_overlap(Path::new(r"C:\Voice"), Path::new(r"D:\Voice")));
    }
}
