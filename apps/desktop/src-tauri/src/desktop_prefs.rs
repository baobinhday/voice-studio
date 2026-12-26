//! Persisted desktop preferences and OS-native launch-at-login registration.

use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use serde::{Deserialize, Serialize};

use crate::sidecar::user_home_dir;

/// User-configurable desktop shell preferences stored in `~/.voice-studio/desktop-prefs.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct DesktopPrefs {
    pub close_to_tray: bool,
    pub start_minimized: bool,
    pub launch_at_login: bool,
    pub custom_data_dir: Option<String>,
}

impl Default for DesktopPrefs {
    fn default() -> Self {
        Self {
            close_to_tray: true,
            start_minimized: false,
            launch_at_login: false,
            custom_data_dir: None,
        }
    }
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
        if end == 1 {
            break;
        }
        if end == 3 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
            break;
        }
        end -= 1;
    }
    &raw[..end]
}

/// Trim whitespace, strip Windows `\\?\` prefix, and remove redundant trailing separators.
#[must_use]
pub fn normalize_user_path(raw: &str) -> PathBuf {
    let trimmed = raw.trim();
    let expanded = if let Some(rest) = trimmed.strip_prefix("~/").or_else(|| trimmed.strip_prefix("~\\"))
        && let Some(home) = user_home_dir()
    {
        home.join(rest)
    } else if trimmed == "~"
        && let Some(home) = user_home_dir()
    {
        home
    } else {
        PathBuf::from(trimmed)
    };
    let stripped = strip_windows_verbatim_prefix(expanded);
    let s = stripped.to_string_lossy();
    PathBuf::from(trim_trailing_seps(&s))
}

/// Read the bootstrap `custom_data_dir` pointer from the fixed `~/.voice-studio/desktop-prefs.json`.
#[must_use]
pub fn load_custom_data_dir() -> Option<PathBuf> {
    let prefs_path = user_home_dir()?.join(".voice-studio").join("desktop-prefs.json");
    let prefs = load_prefs_from_path(&prefs_path)?;
    let raw = prefs.custom_data_dir?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(normalize_user_path(trimmed))
}

/// Thread-safe holder for desktop shell preferences.
#[derive(Clone)]
pub struct DesktopPrefsState {
    inner: Arc<RwLock<DesktopPrefs>>,
    prefs_path: Option<PathBuf>,
}

impl DesktopPrefsState {
    /// Load preferences from disk, falling back to [`DesktopPrefs::default`].
    #[must_use]
    pub fn load() -> Self {
        let prefs_path = user_home_dir().map(|h| h.join(".voice-studio").join("desktop-prefs.json"));
        let prefs = prefs_path
            .as_deref()
            .and_then(load_prefs_from_path)
            .unwrap_or_default();
        Self {
            inner: Arc::new(RwLock::new(prefs)),
            prefs_path,
        }
    }

    #[must_use]
    pub fn snapshot(&self) -> DesktopPrefs {
        self.inner
            .read()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    /// Apply OS autostart changes, persist to disk, and update in-memory state.
    ///
    /// Preserves the existing `custom_data_dir` when omitted by callers that only toggle tray prefs.
    ///
    /// # Errors
    /// Returns an error if autostart registration or persisting the preferences file fails.
    pub fn update(&self, mut next: DesktopPrefs) -> Result<DesktopPrefs, String> {
        let current = self.snapshot();
        if next.custom_data_dir.is_none() {
            next.custom_data_dir = current.custom_data_dir.clone();
        }
        if current.launch_at_login != next.launch_at_login
            || (next.launch_at_login && current.start_minimized != next.start_minimized)
        {
            apply_launch_at_login(next.launch_at_login, next.start_minimized)?;
        }
        if let Some(path) = self.prefs_path.as_deref() {
            save_prefs_to_path(path, &next)?;
        }
        if let Ok(mut guard) = self.inner.write() {
            *guard = next.clone();
        }
        Ok(next)
    }

    /// Persist a new bootstrap `custom_data_dir` pointer in `~/.voice-studio/desktop-prefs.json`.
    pub fn set_custom_data_dir(&self, dir: Option<String>) -> Result<DesktopPrefs, String> {
        let mut next = self.snapshot();
        next.custom_data_dir = dir
            .map(|s| normalize_user_path(&s).to_string_lossy().to_string())
            .filter(|s| !s.is_empty());
        if let Some(path) = self.prefs_path.as_deref() {
            save_prefs_to_path(path, &next)?;
        }
        if let Ok(mut guard) = self.inner.write() {
            *guard = next.clone();
        }
        Ok(next)
    }
}

fn load_prefs_from_path(path: &Path) -> Option<DesktopPrefs> {
    let raw = std::fs::read_to_string(path).ok()?;
    serde_json::from_str::<DesktopPrefs>(&raw).ok()
}

fn save_prefs_to_path(path: &Path, prefs: &DesktopPrefs) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|err| format!("failed to create preferences directory: {err}"))?;
    }
    let json = serde_json::to_string_pretty(prefs)
        .map_err(|err| format!("failed to serialize desktop preferences: {err}"))?;
    let tmp_path = path.with_extension("json.tmp");
    std::fs::write(&tmp_path, json.as_bytes())
        .map_err(|err| format!("failed to write desktop preferences: {err}"))?;
    std::fs::rename(&tmp_path, path)
        .map_err(|err| format!("failed to replace desktop preferences file: {err}"))
}

#[cfg(any(target_os = "macos", test))]
fn xml_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

#[cfg(any(target_os = "macos", test))]
pub(crate) fn render_macos_launch_agent_plist(exe_path: &str, start_minimized: bool) -> String {
    let escaped_exe = xml_escape(exe_path);
    let min_arg = if start_minimized {
        "\n        <string>--minimized</string>"
    } else {
        ""
    };
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.voicestudio.desktop</string>
    <key>ProgramArguments</key>
    <array>
        <string>{escaped_exe}</string>{min_arg}
    </array>
    <key>RunAtLoad</key>
    <true/>
    <key>ProcessType</key>
    <string>Interactive</string>
</dict>
</plist>
"#
    )
}

#[cfg(any(all(unix, not(target_os = "macos")), test))]
fn quote_desktop_exec_arg(arg: &str) -> String {
    let escaped = arg
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('$', "\\$")
        .replace('`', "\\`");
    format!("\"{escaped}\"")
}

#[cfg(any(all(unix, not(target_os = "macos")), test))]
pub(crate) fn render_linux_desktop_entry(exe_path: &str, start_minimized: bool) -> String {
    let mut exec = quote_desktop_exec_arg(exe_path);
    if start_minimized {
        exec.push_str(" --minimized");
    }
    format!(
        "[Desktop Entry]\nType=Application\nName=Voice Studio Pro Max\nExec={exec}\nTerminal=false\nX-GNOME-Autostart-enabled=true\n"
    )
}

#[cfg(target_os = "macos")]
fn apply_launch_at_login(enabled: bool, start_minimized: bool) -> Result<(), String> {
    let home = user_home_dir().ok_or_else(|| "unable to resolve home directory".to_string())?;
    let plist_path = home
        .join("Library")
        .join("LaunchAgents")
        .join("com.voicestudio.desktop.plist");

    if !enabled {
        match std::fs::remove_file(&plist_path) {
            Ok(()) => return Ok(()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(err) => return Err(format!("failed to remove LaunchAgent plist: {err}")),
        }
    }

    let exe = std::env::current_exe()
        .map_err(|err| format!("failed to resolve current executable: {err}"))?;
    let exe_str = exe.to_string_lossy();
    if let Some(parent) = plist_path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|err| format!("failed to create LaunchAgents directory: {err}"))?;
    }
    let content = render_macos_launch_agent_plist(&exe_str, start_minimized);
    std::fs::write(&plist_path, content.as_bytes())
        .map_err(|err| format!("failed to write LaunchAgent plist: {err}"))
}

#[cfg(target_os = "windows")]
fn apply_launch_at_login(enabled: bool, start_minimized: bool) -> Result<(), String> {
    use std::os::windows::process::CommandExt;

    const RUN_KEY: &str = r"HKCU\Software\Microsoft\Windows\CurrentVersion\Run";
    const VALUE_NAME: &str = "VoiceStudioProMax";
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    if !enabled {
        let _ = std::process::Command::new("reg")
            .args(["delete", RUN_KEY, "/v", VALUE_NAME, "/f"])
            .creation_flags(CREATE_NO_WINDOW)
            .output();
        return Ok(());
    }

    let exe = std::env::current_exe()
        .map_err(|err| format!("failed to resolve current executable: {err}"))?;
    let mut cmd_value = format!("\"{}\"", exe.to_string_lossy());
    if start_minimized {
        cmd_value.push_str(" --minimized");
    }
    let out = std::process::Command::new("reg")
        .args([
            "add", RUN_KEY, "/v", VALUE_NAME, "/t", "REG_SZ", "/d", &cmd_value, "/f",
        ])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map_err(|err| format!("failed to invoke reg.exe: {err}"))?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
    }
    Ok(())
}

#[cfg(all(unix, not(target_os = "macos")))]
fn apply_launch_at_login(enabled: bool, start_minimized: bool) -> Result<(), String> {
    let config_home = std::env::var_os("XDG_CONFIG_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| user_home_dir().map(|h| h.join(".config")))
        .ok_or_else(|| "unable to resolve XDG config directory".to_string())?;
    let entry_path = config_home
        .join("autostart")
        .join("voice-studio-pro-max.desktop");

    if !enabled {
        match std::fs::remove_file(&entry_path) {
            Ok(()) => return Ok(()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(err) => return Err(format!("failed to remove autostart desktop entry: {err}")),
        }
    }

    let exe = std::env::current_exe()
        .map_err(|err| format!("failed to resolve current executable: {err}"))?;
    if let Some(parent) = entry_path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|err| format!("failed to create autostart directory: {err}"))?;
    }
    let content = render_linux_desktop_entry(&exe.to_string_lossy(), start_minimized);
    std::fs::write(&entry_path, content.as_bytes())
        .map_err(|err| format!("failed to write autostart desktop entry: {err}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_prefs_enable_close_to_tray_only() {
        let p = DesktopPrefs::default();
        assert!(p.close_to_tray);
        assert!(!p.start_minimized);
        assert!(!p.launch_at_login);
    }

    #[test]
    fn renders_escaped_macos_plist_with_and_without_minimized() {
        let path = "/Applications/Voice & Studio <Pro>.app/Contents/MacOS/voice-studio";
        let normal = render_macos_launch_agent_plist(path, false);
        assert!(normal.contains("Voice &amp; Studio &lt;Pro&gt;.app"));
        assert!(!normal.contains("--minimized"));

        let minimized = render_macos_launch_agent_plist(path, true);
        assert!(minimized.contains("<string>--minimized</string>"));
        assert!(minimized.contains("<key>RunAtLoad</key>"));
    }

    #[test]
    fn renders_linux_desktop_entry_with_quoted_exec() {
        let entry = render_linux_desktop_entry("/opt/Voice Studio/app", true);
        assert!(entry.contains("Exec=\"/opt/Voice Studio/app\" --minimized"));
        assert!(entry.contains("X-GNOME-Autostart-enabled=true"));

        let normal = render_linux_desktop_entry("/opt/app", false);
        assert!(normal.contains("Exec=\"/opt/app\"\n"));
        assert!(!normal.contains("--minimized"));
    }

    #[test]
    fn round_trips_prefs_json_with_missing_fields_defaulted() {
        let partial: DesktopPrefs = serde_json::from_str(r#"{"start_minimized":true}"#).unwrap();
        assert!(partial.close_to_tray);
        assert!(partial.start_minimized);
        assert!(!partial.launch_at_login);

        let dir = std::env::temp_dir().join(format!(
            "vs_prefs_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let path = dir.join("desktop-prefs.json");
        let saved = DesktopPrefs {
            close_to_tray: false,
            start_minimized: true,
            launch_at_login: true,
            custom_data_dir: Some("/tmp/custom-vs-data".to_string()),
        };
        save_prefs_to_path(&path, &saved).unwrap();
        assert_eq!(load_prefs_from_path(&path).unwrap(), saved);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn update_preserves_custom_data_dir_and_strips_verbatim_prefix() {
        assert_eq!(
            strip_windows_verbatim_prefix(PathBuf::from(r"\\?\E:\VoiceStudio")),
            PathBuf::from(r"E:\VoiceStudio")
        );
        let dir = std::env::temp_dir().join(format!(
            "vs_prefs_preserve_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let path = dir.join("desktop-prefs.json");
        let state = DesktopPrefsState {
            inner: Arc::new(RwLock::new(DesktopPrefs {
                custom_data_dir: Some("/opt/vs-data".to_string()),
                ..DesktopPrefs::default()
            })),
            prefs_path: Some(path.clone()),
        };
        let updated = state
            .update(DesktopPrefs {
                close_to_tray: false,
                start_minimized: false,
                launch_at_login: false,
                custom_data_dir: None,
            })
            .unwrap();
        assert_eq!(updated.custom_data_dir.as_deref(), Some("/opt/vs-data"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
