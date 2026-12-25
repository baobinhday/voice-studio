// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
//! Engine runtime settings and persistent directory layout matching Python `app/config.py`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::json;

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

/// Expand a leading `~/` prefix against the user home directory.
#[must_use]
pub fn expand_tilde(raw: impl AsRef<str>) -> PathBuf {
    let text = raw.as_ref();
    if let Some(rest) = text.strip_prefix("~/")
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
}
