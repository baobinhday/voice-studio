//! Cross-platform Microphone & System Audio Loopback capture via dedicated worker thread.

use std::path::PathBuf;
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use serde::{Deserialize, Serialize};

/// Audio capture source mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CaptureMode {
    Mic,
    SystemLoopback,
}

/// Discovered audio input / loopback device metadata.
#[derive(Debug, Clone, Serialize)]
pub struct AudioDeviceInfo {
    pub name: String,
    pub is_loopback: bool,
    pub is_default: bool,
}

/// Completed capture payload returned to frontend and dictation pipeline.
#[derive(Debug, Clone, Serialize)]
pub struct CaptureResult {
    pub audio_path: String,
    pub duration_sec: f32,
    pub sample_rate: u32,
    pub wav_bytes: Vec<u8>,
}

struct ActiveCapture {
    stop_tx: Sender<()>,
    handle: JoinHandle<Result<CaptureResult, String>>,
}

/// Thread-safe handle managing at most one active audio capture session.
#[derive(Clone, Default)]
pub struct AudioCaptureState {
    active: Arc<Mutex<Option<ActiveCapture>>>,
}

/// Identify whether a device name represents a loopback / monitor capture device.
#[must_use]
pub fn is_loopback_device_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("loopback")
        || lower.contains("monitor")
        || lower.contains("blackhole")
        || lower.contains("stereo mix")
        || lower.contains("soundflower")
}

/// Enumerate available input and loopback devices on the current host.
///
/// # Errors
/// Returns an error if the audio host fails to enumerate input devices.
pub fn list_audio_devices() -> Result<Vec<AudioDeviceInfo>, String> {
    let host = cpal::default_host();
    let default_name = host
        .default_input_device()
        .and_then(|d| d.description().ok().map(|desc| desc.name().to_string()));

    let devices = host
        .input_devices()
        .map_err(|err| format!("failed to enumerate audio devices: {err}"))?;

    let mut list = Vec::new();
    for dev in devices {
        let name = dev
            .description()
            .map(|d| d.name().to_string())
            .unwrap_or_else(|_| "Unknown Input".to_string());
        let is_default = default_name.as_deref() == Some(name.as_str());
        list.push(AudioDeviceInfo {
            is_loopback: is_loopback_device_name(&name),
            name,
            is_default,
        });
    }
    Ok(list)
}

fn select_capture_device(mode: CaptureMode) -> Result<cpal::Device, String> {
    let host = cpal::default_host();
    if mode == CaptureMode::SystemLoopback
        && let Ok(devices) = host.input_devices()
    {
        for dev in devices {
            if let Ok(desc) = dev.description()
                && is_loopback_device_name(desc.name())
            {
                return Ok(dev);
            }
        }
        return Err(
            "No system audio loopback device found (install BlackHole/Loopback on macOS, or enable PipeWire/WASAPI loopback)"
                .to_string(),
        );
    }

    host.default_input_device()
        .ok_or_else(|| "no default microphone input device found".to_string())
}

impl AudioCaptureState {
    /// Start capturing audio in a dedicated thread owning the `!Send` cpal stream.
    ///
    /// # Errors
    /// Returns an error if a capture is already running or device initialization fails.
    pub fn start(&self, mode: CaptureMode) -> Result<(), String> {
        let mut guard = self
            .active
            .lock()
            .map_err(|_| "audio capture lock poisoned".to_string())?;
        if guard.is_some() {
            return Err("audio capture is already active".to_string());
        }

        let (stop_tx, stop_rx) = mpsc::channel::<()>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(), String>>();

        let handle = thread::spawn(move || run_capture_thread(mode, stop_rx, ready_tx));

        match ready_rx.recv() {
            Ok(Ok(())) => {
                *guard = Some(ActiveCapture { stop_tx, handle });
                Ok(())
            }
            Ok(Err(err)) => {
                let _ = handle.join();
                Err(err)
            }
            Err(_) => {
                let _ = handle.join();
                Err("audio capture thread terminated before initialization".to_string())
            }
        }
    }

    /// Stop active capture and return the recorded PCM16 WAV payload.
    ///
    /// # Errors
    /// Returns an error if no capture is active or recording failed.
    pub fn stop(&self) -> Result<CaptureResult, String> {
        let active = {
            let mut guard = self
                .active
                .lock()
                .map_err(|_| "audio capture lock poisoned".to_string())?;
            guard
                .take()
                .ok_or_else(|| "no active audio capture session".to_string())?
        };
        let _ = active.stop_tx.send(());
        active
            .handle
            .join()
            .map_err(|_| "audio capture thread panicked".to_string())?
    }
}

fn run_capture_thread(
    mode: CaptureMode,
    stop_rx: mpsc::Receiver<()>,
    ready_tx: Sender<Result<(), String>>,
) -> Result<CaptureResult, String> {
    let device = match select_capture_device(mode) {
        Ok(d) => d,
        Err(err) => {
            let _ = ready_tx.send(Err(err.clone()));
            return Err(err);
        }
    };
    let supported_cfg = match device.default_input_config() {
        Ok(cfg) => cfg,
        Err(err) => {
            let msg = format!("failed to read input audio config: {err}");
            let _ = ready_tx.send(Err(msg.clone()));
            return Err(msg);
        }
    };

    let sample_rate = supported_cfg.sample_rate();
    let channels = supported_cfg.channels();
    let sample_format = supported_cfg.sample_format();
    let spec = hound::WavSpec {
        channels,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };

    let out_path: PathBuf = std::env::temp_dir().join(format!(
        "voice_studio_cap_{}.wav",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0)
    ));
    let writer = match hound::WavWriter::create(&out_path, spec) {
        Ok(w) => Arc::new(Mutex::new(Some(w))),
        Err(err) => {
            let msg = format!("failed to create WAV writer: {err}");
            let _ = ready_tx.send(Err(msg.clone()));
            return Err(msg);
        }
    };

    let writer_cb = Arc::clone(&writer);
    let stream_cfg: cpal::StreamConfig = supported_cfg.into();
    let err_fn = |err| eprintln!("audio input stream error: {err}");

    let stream = match sample_format {
        cpal::SampleFormat::F32 => device.build_input_stream(
            stream_cfg,
            move |data: &[f32], _| {
                if let Ok(mut guard) = writer_cb.lock()
                    && let Some(w) = guard.as_mut()
                {
                    for &s in data {
                        let clamped = s.clamp(-1.0, 1.0);
                        let _ = w.write_sample((clamped * i16::MAX as f32) as i16);
                    }
                }
            },
            err_fn,
            None,
        ),
        cpal::SampleFormat::I16 => device.build_input_stream(
            stream_cfg,
            move |data: &[i16], _| {
                if let Ok(mut guard) = writer_cb.lock()
                    && let Some(w) = guard.as_mut()
                {
                    for &s in data {
                        let _ = w.write_sample(s);
                    }
                }
            },
            err_fn,
            None,
        ),
        cpal::SampleFormat::U16 => device.build_input_stream(
            stream_cfg,
            move |data: &[u16], _| {
                if let Ok(mut guard) = writer_cb.lock()
                    && let Some(w) = guard.as_mut()
                {
                    for &s in data {
                        let signed = (i32::from(s) - 32768) as i16;
                        let _ = w.write_sample(signed);
                    }
                }
            },
            err_fn,
            None,
        ),
        other => {
            let msg = format!("unsupported cpal sample format: {other:?}");
            let _ = ready_tx.send(Err(msg.clone()));
            return Err(msg);
        }
    };

    let stream = match stream {
        Ok(s) => s,
        Err(err) => {
            let msg = format!("failed to build input stream: {err}");
            let _ = ready_tx.send(Err(msg.clone()));
            return Err(msg);
        }
    };

    if let Err(err) = stream.play() {
        let msg = format!("failed to start audio stream: {err}");
        let _ = ready_tx.send(Err(msg.clone()));
        return Err(msg);
    }

    let started = Instant::now();
    let _ = ready_tx.send(Ok(()));
    let _ = stop_rx.recv();
    drop(stream);

    if let Ok(mut guard) = writer.lock()
        && let Some(w) = guard.take()
    {
        w.finalize()
            .map_err(|err| format!("failed to finalize WAV file: {err}"))?;
    }

    let wav_bytes =
        std::fs::read(&out_path).map_err(|err| format!("failed to read captured WAV: {err}"))?;
    Ok(CaptureResult {
        audio_path: out_path.to_string_lossy().to_string(),
        duration_sec: started.elapsed().as_secs_f32(),
        sample_rate,
        wav_bytes,
    })
}

/// Open OS privacy settings page for Microphone, Accessibility, or Screen Recording on macOS.
///
/// # Errors
/// Returns an error if launching the OS settings opener fails.
pub fn open_permission_settings(kind: &str) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    {
        let pane = match kind {
            "microphone" => {
                "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone"
            }
            "accessibility" => {
                "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"
            }
            "screen_recording" => {
                "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture"
            }
            _ => "x-apple.systempreferences:com.apple.preference.security",
        };
        std::process::Command::new("open")
            .arg(pane)
            .spawn()
            .map_err(|err| format!("failed to open macOS System Settings: {err}"))?;
        Ok(())
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = kind;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_loopback_device_names() {
        assert!(is_loopback_device_name("BlackHole 2ch"));
        assert!(is_loopback_device_name("Speakers (WASAPI Loopback)"));
        assert!(is_loopback_device_name("Monitor of Built-in Audio"));
        assert!(!is_loopback_device_name("MacBook Pro Microphone"));
    }
}
