//! Global Dictation: Global Hotkey -> Mic Capture -> P0 STT -> Auto-Paste.

use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter};
use tauri_plugin_global_shortcut::{GlobalShortcutExt, ShortcutState};
use tokio::sync::Mutex;

use crate::audio::{AudioCaptureState, CaptureMode};
use crate::sidecar::BackendState;

/// User configuration for OS-wide dictation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DictationConfig {
    pub hotkey: String,
    pub auto_paste: bool,
    pub language: String,
    pub stt_model_id: Option<String>,
}

impl Default for DictationConfig {
    fn default() -> Self {
        Self {
            hotkey: "CommandOrControl+Shift+Space".to_string(),
            auto_paste: true,
            language: "vi".to_string(),
            stt_model_id: None,
        }
    }
}

/// Public dictation snapshot shared with the React UI.
#[derive(Debug, Clone, Serialize)]
pub struct DictationSnapshot {
    pub status: String,
    pub last_text: String,
    pub config: DictationConfig,
}

#[derive(Default)]
struct DictationInner {
    status: String,
    last_text: String,
    config: DictationConfig,
}

/// Thread-safe state for Global Dictation.
#[derive(Clone)]
pub struct DictationState {
    inner: Arc<Mutex<DictationInner>>,
}

impl DictationState {
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(DictationInner {
                status: "idle".to_string(),
                last_text: String::new(),
                config: DictationConfig::default(),
            })),
        }
    }

    pub async fn snapshot(&self) -> DictationSnapshot {
        let guard = self.inner.lock().await;
        DictationSnapshot {
            status: guard.status.clone(),
            last_text: guard.last_text.clone(),
            config: guard.config.clone(),
        }
    }

    /// Set the status and return the resulting snapshot.
    ///
    /// The lock is released before `snapshot` runs: the Tokio mutex is not re-entrant.
    async fn set_status(&self, status: &str) -> DictationSnapshot {
        self.inner.lock().await.status = status.to_string();
        self.snapshot().await
    }

    pub async fn update_config(&self, config: DictationConfig) {
        let mut guard = self.inner.lock().await;
        guard.config = config;
    }
}

impl Default for DictationState {
    fn default() -> Self {
        Self::new()
    }
}

/// Copy `text` to clipboard, trigger Paste shortcut, and restore prior clipboard content.
///
/// Runs inside `tokio::task::spawn_blocking` because `enigo::Enigo` is `!Send` on macOS.
///
/// # Errors
/// Returns an error if clipboard access or keyboard simulation fails.
pub async fn paste_text_to_active_app(text: &str) -> Result<(), String> {
    let text_owned = text.to_string();
    tokio::task::spawn_blocking(move || {
        use enigo::{Direction, Enigo, Key, Keyboard, Settings};

        let mut clipboard = arboard::Clipboard::new()
            .map_err(|err| format!("failed to access clipboard: {err}"))?;
        let previous = clipboard.get_text().ok();

        clipboard
            .set_text(text_owned)
            .map_err(|err| format!("failed to set clipboard text: {err}"))?;

        let mut enigo =
            Enigo::new(&Settings::default()).map_err(|err| format!("enigo init failed: {err}"))?;

        #[cfg(target_os = "macos")]
        let modifier = Key::Meta;
        #[cfg(not(target_os = "macos"))]
        let modifier = Key::Control;

        enigo
            .key(modifier, Direction::Press)
            .map_err(|err| format!("key press failed: {err}"))?;
        let paste_res = enigo.key(Key::Unicode('v'), Direction::Click);
        let _ = enigo.key(modifier, Direction::Release);
        paste_res.map_err(|err| format!("paste keystroke failed: {err}"))?;

        if let Some(prev_text) = previous {
            std::thread::sleep(Duration::from_millis(120));
            let _ = clipboard.set_text(prev_text);
        }
        Ok(())
    })
    .await
    .map_err(|err| format!("paste task join error: {err}"))?
}

/// Register the global shortcut handler that toggles dictation on key press.
///
/// # Errors
/// Returns an error if the shortcut syntax is invalid or already claimed by the OS.
pub fn register_hotkey(
    app: &AppHandle,
    hotkey: &str,
    dictation_state: DictationState,
    audio_state: AudioCaptureState,
    backend_state: BackendState,
) -> Result<(), String> {
    let gs = app.global_shortcut();
    let _ = gs.unregister_all();
    let app_handle = app.clone();

    gs.on_shortcut(hotkey, move |_app, _shortcut, event| {
        if event.state() == ShortcutState::Pressed {
            let app_c = app_handle.clone();
            let d_state = dictation_state.clone();
            let a_state = audio_state.clone();
            let b_state = backend_state.clone();
            tauri::async_runtime::spawn(async move {
                let _ = toggle_dictation(&app_c, &d_state, &a_state, &b_state).await;
            });
        }
    })
    .map_err(|err| format!("failed to register hotkey '{hotkey}': {err}"))
}

/// Toggle dictation between idle -> recording -> transcribing -> auto-paste -> idle.
///
/// # Errors
/// Returns an error if capture, STT upload, or auto-paste fails.
pub async fn toggle_dictation(
    app: &AppHandle,
    dictation_state: &DictationState,
    audio_state: &AudioCaptureState,
    backend_state: &BackendState,
) -> Result<DictationSnapshot, String> {
    let (current_status, config) = {
        let guard = dictation_state.inner.lock().await;
        (guard.status.clone(), guard.config.clone())
    };

    if current_status == "transcribing" {
        return Ok(dictation_state.snapshot().await);
    }

    if current_status == "idle" {
        audio_state.start(CaptureMode::Mic)?;
        let snap = dictation_state.set_status("recording").await;
        let _ = app.emit("dictation://state", &snap);
        return Ok(snap);
    }

    // Stop recording and transcribe on P0 STT endpoint
    let captured = audio_state.stop()?;
    let snap = dictation_state.set_status("transcribing").await;
    let _ = app.emit("dictation://state", &snap);

    let stt_res = upload_to_stt(
        &backend_state.base_url(),
        captured.wav_bytes,
        config.stt_model_id.as_deref(),
        &config.language,
    )
    .await;

    let text = match stt_res {
        Ok(txt) => txt,
        Err(err) => {
            let snap = dictation_state.set_status("idle").await;
            let _ = app.emit("dictation://state", &snap);
            return Err(err);
        }
    };

    if config.auto_paste && !text.is_empty() {
        let _ = paste_text_to_active_app(&text).await;
    }

    {
        let mut guard = dictation_state.inner.lock().await;
        guard.status = "idle".to_string();
        guard.last_text = text;
    }
    let snap = dictation_state.snapshot().await;
    let _ = app.emit("dictation://result", &snap);
    Ok(snap)
}

async fn upload_to_stt(
    base_url: &str,
    wav_bytes: Vec<u8>,
    model_id: Option<&str>,
    language: &str,
) -> Result<String, String> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(60))
        .build()
        .map_err(|err| format!("http client build failed: {err}"))?;

    let part = reqwest::multipart::Part::bytes(wav_bytes)
        .file_name("dictation.wav")
        .mime_str("audio/wav")
        .map_err(|err| format!("multipart mime error: {err}"))?;

    let mut form = reqwest::multipart::Form::new()
        .part("file", part)
        .text("language", language.to_string());
    if let Some(mid) = model_id
        && !mid.is_empty()
    {
        form = form.text("model_id", mid.to_string());
    }

    let resp = client
        .post(format!("{base_url}/api/v1/stt/transcribe"))
        .multipart(form)
        .send()
        .await
        .map_err(|err| format!("STT request failed: {err}"))?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(format!("STT endpoint returned {status}: {body}"));
    }

    #[derive(Deserialize)]
    struct SttResp {
        text: String,
    }
    let parsed: SttResp = resp
        .json()
        .await
        .map_err(|err| format!("failed to parse STT response: {err}"))?;
    Ok(parsed.text.trim().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dictation_config_defaults_are_valid() {
        let cfg = DictationConfig::default();
        assert_eq!(cfg.hotkey, "CommandOrControl+Shift+Space");
        assert!(cfg.auto_paste);
        assert_eq!(cfg.language, "vi");
    }

    #[tokio::test]
    async fn set_status_releases_the_lock() {
        let state = DictationState::new();
        let result = tokio::time::timeout(Duration::from_secs(5), async {
            state.set_status("transcribing").await;
            state.set_status("idle").await
        })
        .await;
        assert_eq!(result.expect("set_status deadlocked").status, "idle");
    }
}
