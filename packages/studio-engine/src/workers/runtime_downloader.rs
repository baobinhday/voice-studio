// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
//! On-demand downloader for dynamic `libonnxruntime` and `libespeak-ng` (+ `espeak-ng-data`).

use std::env;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use flate2::read::GzDecoder;
use futures_util::StreamExt;
use reqwest::header::USER_AGENT;
use serde_json::{Value, json};
use tar::Archive;
use tokio::sync::Mutex;
use uuid::Uuid;
use zip::ZipArchive;

use crate::config::Settings;
use crate::error::AppError;
use crate::events::EventBus;
use crate::workers::runtimes::{
    is_macho_dsym, resolve_espeak_ng_dylib, resolve_moss_codec_dir, resolve_ort_dylib,
    resolve_sea_g2p_runtime, verify_file_sha256,
};

const MAX_ORT_ARCHIVE_BYTES: u64 = 300 * 1024 * 1024;
const MAX_ESPEAK_WHEEL_BYTES: u64 = 100 * 1024 * 1024;
const MAX_SEA_G2P_FILE_BYTES: u64 = 150 * 1024 * 1024;
const MAX_MOSS_CODEC_FILE_BYTES: u64 = 250 * 1024 * 1024;
const ORT_FALLBACK_VERSION: &str = "1.22.0";
const SEA_G2P_RELEASE_BASE: &str = "https://github.com/pnnbao97/sea-g2p/releases/download/v0.13.0";
const MOSS_CODEC_REPO: &str = "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX";
const MOSS_CODEC_FILES: &[&str] = &[
    "moss_audio_tokenizer_decode_full.onnx",
    "moss_audio_tokenizer_decode_shared.data",
    "moss_audio_tokenizer_decode_step.onnx",
    "codec_browser_onnx_meta.json",
    "moss_audio_tokenizer_encode.onnx",
    "moss_audio_tokenizer_encode.data",
];

/// Thread-safe on-demand provisioner for native shared library runtimes.
#[derive(Clone, Default)]
pub struct RuntimeProvisioner {
    ort_lock: Arc<Mutex<()>>,
    espeak_lock: Arc<Mutex<()>>,
    sea_g2p_lock: Arc<Mutex<()>>,
    moss_codec_lock: Arc<Mutex<()>>,
}

#[allow(clippy::too_many_arguments)]
fn emit_runtime_progress(
    event_bus: Option<&EventBus>,
    runtime: &str,
    label: &str,
    status: &str,
    progress: f64,
    downloaded_bytes: u64,
    total_bytes: Option<u64>,
    error: Option<&str>,
) {
    let Some(bus) = event_bus else {
        return;
    };
    bus.publish(
        "runtime.progress",
        json!({
            "runtime": runtime,
            "label": label,
            "status": status,
            "progress": (progress.clamp(0.0, 1.0) * 1000.0).round() / 1000.0,
            "downloaded_bytes": downloaded_bytes,
            "total_bytes": total_bytes,
            "error": error,
        }),
    );
}

impl RuntimeProvisioner {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Ensure a compatible `onnxruntime` shared library is available locally, downloading if absent.
    pub async fn ensure_ort_dylib(
        &self,
        client: &reqwest::Client,
        settings: &Settings,
        event_bus: Option<&EventBus>,
    ) -> Result<PathBuf, AppError> {
        if let Some(found) = resolve_ort_dylib(settings) {
            return Ok(found);
        }
        let _guard = self.ort_lock.lock().await;
        if let Some(found) = resolve_ort_dylib(settings) {
            return Ok(found);
        }
        self.download_and_install_ort_locked(client, settings, event_bus)
            .await
    }

    /// Force-replace cached `onnxruntime` shared libraries with a fresh download.
    pub async fn refresh_ort_dylib(
        &self,
        client: &reqwest::Client,
        settings: &Settings,
        event_bus: Option<&EventBus>,
    ) -> Result<PathBuf, AppError> {
        let _guard = self.ort_lock.lock().await;
        let target_dir = settings.runtimes_dir().join("onnxruntime");
        if target_dir.is_dir() {
            remove_existing_ort_libs(&target_dir);
        }
        self.download_and_install_ort_locked(client, settings, event_bus)
            .await
    }

    async fn download_and_install_ort_locked(
        &self,
        client: &reqwest::Client,
        settings: &Settings,
        event_bus: Option<&EventBus>,
    ) -> Result<PathBuf, AppError> {
        if runtime_downloads_disabled() {
            return Err(AppError::Internal(
                "ONNX Runtime shared library not found and runtime auto-download is disabled".into(),
            ));
        }

        let (url, expected_sha, is_zip) = resolve_ort_download_spec(client).await?;
        let target_dir = settings.runtimes_dir().join("onnxruntime");
        fs::create_dir_all(&target_dir)?;

        let id = &Uuid::new_v4().simple().to_string()[..8];
        let ext = if is_zip { "zip" } else { "tgz" };
        let part_path = target_dir.join(format!(".dl_{id}.{ext}.part"));
        let stage_dir = target_dir.join(format!(".stage_{id}"));

        let result = async {
            let downloaded = download_to_part(
                client,
                &url,
                &part_path,
                MAX_ORT_ARCHIVE_BYTES,
                expected_sha.as_deref(),
                event_bus,
                "onnxruntime",
                "ONNX Runtime",
            )
            .await?;
            emit_runtime_progress(
                event_bus,
                "onnxruntime",
                "ONNX Runtime",
                "extracting",
                0.92,
                downloaded,
                Some(downloaded),
                None,
            );
            fs::create_dir_all(&stage_dir)?;
            let extracted = if is_zip {
                extract_ort_from_zip(&part_path, &stage_dir)?
            } else {
                extract_ort_from_tgz(&part_path, &stage_dir)?
            };
            if extracted == 0 {
                return Err(AppError::Internal(format!(
                    "No ONNX Runtime shared library found inside downloaded archive {url}"
                )));
            }
            remove_existing_ort_libs(&target_dir);
            move_dir_entries(&stage_dir, &target_dir)?;
            let resolved = resolve_ort_dylib(settings).ok_or_else(|| {
                AppError::Internal(
                    "ONNX Runtime extracted successfully but shared library could not be resolved"
                        .into(),
                )
            })?;
            emit_runtime_progress(
                event_bus,
                "onnxruntime",
                "ONNX Runtime",
                "completed",
                1.0,
                downloaded,
                Some(downloaded),
                None,
            );
            Ok(resolved)
        }
        .await;

        let _ = fs::remove_file(&part_path);
        let _ = fs::remove_dir_all(&stage_dir);
        if let Err(ref err) = result {
            emit_runtime_progress(
                event_bus,
                "onnxruntime",
                "ONNX Runtime",
                "failed",
                0.0,
                0,
                None,
                Some(&err.to_string()),
            );
        }
        result
    }

    /// Ensure `libespeak-ng` and `espeak-ng-data` are available locally, downloading if absent.
    pub async fn ensure_espeak_ng_runtime(
        &self,
        client: &reqwest::Client,
        settings: &Settings,
        event_bus: Option<&EventBus>,
    ) -> Result<(PathBuf, Option<PathBuf>), AppError> {
        if let (Some(lib), data) = resolve_espeak_ng_dylib(settings)
            && (!cfg!(windows) || data.is_some())
        {
            return Ok((lib, data));
        }
        let _guard = self.espeak_lock.lock().await;
        if let (Some(lib), data) = resolve_espeak_ng_dylib(settings)
            && (!cfg!(windows) || data.is_some())
        {
            return Ok((lib, data));
        }
        if runtime_downloads_disabled() {
            return Err(AppError::Internal(
                "libespeak-ng not found and runtime auto-download is disabled".into(),
            ));
        }

        let (url, expected_sha) = resolve_espeak_download_spec(client).await?;
        let target_dir = settings.runtimes_dir().join("espeak-ng");
        fs::create_dir_all(&target_dir)?;

        let id = &Uuid::new_v4().simple().to_string()[..8];
        let part_path = target_dir.join(format!(".dl_{id}.whl.part"));
        let stage_dir = target_dir.join(format!(".stage_{id}"));

        let result = async {
            let downloaded = download_to_part(
                client,
                &url,
                &part_path,
                MAX_ESPEAK_WHEEL_BYTES,
                expected_sha.as_deref(),
                event_bus,
                "espeak-ng",
                "eSpeak-NG",
            )
            .await?;
            emit_runtime_progress(
                event_bus,
                "espeak-ng",
                "eSpeak-NG",
                "extracting",
                0.92,
                downloaded,
                Some(downloaded),
                None,
            );
            fs::create_dir_all(&stage_dir)?;
            let (has_lib, has_data) = extract_espeak_from_wheel(&part_path, &stage_dir)?;
            if !has_lib || !has_data {
                return Err(AppError::Internal(format!(
                    "Downloaded espeakng-loader wheel missing library ({has_lib}) or espeak-ng-data ({has_data})"
                )));
            }
            move_dir_entries(&stage_dir, &target_dir)?;
            let (lib_opt, data_opt) = resolve_espeak_ng_dylib(settings);
            let lib = lib_opt.ok_or_else(|| {
                AppError::Internal(
                    "espeak-ng runtime extracted successfully but library could not be resolved"
                        .into(),
                )
            })?;
            emit_runtime_progress(
                event_bus,
                "espeak-ng",
                "eSpeak-NG",
                "completed",
                1.0,
                downloaded,
                Some(downloaded),
                None,
            );
            Ok((lib, data_opt))
        }
        .await;

        let _ = fs::remove_file(&part_path);
        let _ = fs::remove_dir_all(&stage_dir);
        if let Err(ref err) = result {
            emit_runtime_progress(
                event_bus,
                "espeak-ng",
                "eSpeak-NG",
                "failed",
                0.0,
                0,
                None,
                Some(&err.to_string()),
            );
        }
        result
    }

    /// Ensure `libsea_g2p_rs` and `sea_g2p.bin` are installed locally for native VieNeu-TTS v3 Turbo.
    pub async fn ensure_sea_g2p_runtime(
        &self,
        client: &reqwest::Client,
        settings: &Settings,
        event_bus: Option<&EventBus>,
    ) -> Result<(PathBuf, PathBuf), AppError> {
        if let (Some(lib), Some(dict)) = resolve_sea_g2p_runtime(settings) {
            return Ok((lib, dict));
        }
        let _guard = self.sea_g2p_lock.lock().await;
        if let (Some(lib), Some(dict)) = resolve_sea_g2p_runtime(settings) {
            return Ok((lib, dict));
        }
        if runtime_downloads_disabled() {
            return Err(AppError::Internal(
                "sea-g2p runtime not found and runtime auto-download is disabled".into(),
            ));
        }

        let target_dir = settings.runtimes_dir().join("sea-g2p");
        fs::create_dir_all(&target_dir)?;

        let (existing_lib, existing_dict) = resolve_sea_g2p_runtime(settings);
        let lib_path = if let Some(found) = existing_lib {
            found
        } else {
            let (lib_asset, lib_target_name) = match (env::consts::OS, env::consts::ARCH) {
                ("macos", "aarch64") => ("libsea_g2p_rs-macos-aarch64.dylib", "libsea_g2p_rs.dylib"),
                ("linux", "x86_64") => ("libsea_g2p_rs-linux-x86_64.so", "libsea_g2p_rs.so"),
                ("windows", "x86_64") => ("sea_g2p_rs-windows-x86_64.dll", "sea_g2p_rs.dll"),
                (os, arch) => {
                    return Err(AppError::Internal(format!(
                        "No prebuilt sea-g2p native library for {os}/{arch}"
                    )));
                }
            };
            let dst = target_dir.join(lib_target_name);
            let part = target_dir.join(format!("{lib_target_name}.{}.part", Uuid::new_v4().simple()));
            let url = format!("{SEA_G2P_RELEASE_BASE}/{lib_asset}");
            if let Err(err) = download_to_part(
                client,
                &url,
                &part,
                MAX_SEA_G2P_FILE_BYTES,
                None,
                event_bus,
                "sea-g2p",
                "SEA-G2P",
            )
            .await
            {
                let _ = fs::remove_file(&part);
                emit_runtime_progress(
                    event_bus,
                    "sea-g2p",
                    "SEA-G2P",
                    "failed",
                    0.0,
                    0,
                    None,
                    Some(&err.to_string()),
                );
                return Err(err);
            }
            if dst.exists() {
                let _ = fs::remove_file(&dst);
            }
            fs::rename(&part, &dst)?;
            set_shared_lib_executable(&dst);
            dst
        };

        let dict_path = if let Some(found) = existing_dict {
            found
        } else {
            let dst = target_dir.join("sea_g2p.bin");
            let part = target_dir.join(format!("sea_g2p.bin.{}.part", Uuid::new_v4().simple()));
            let url = format!("{SEA_G2P_RELEASE_BASE}/sea_g2p.bin");
            if let Err(err) = download_to_part(
                client,
                &url,
                &part,
                MAX_SEA_G2P_FILE_BYTES,
                None,
                event_bus,
                "sea-g2p",
                "SEA-G2P",
            )
            .await
            {
                let _ = fs::remove_file(&part);
                emit_runtime_progress(
                    event_bus,
                    "sea-g2p",
                    "SEA-G2P",
                    "failed",
                    0.0,
                    0,
                    None,
                    Some(&err.to_string()),
                );
                return Err(err);
            }
            if dst.exists() {
                let _ = fs::remove_file(&dst);
            }
            fs::rename(&part, &dst)?;
            dst
        };

        emit_runtime_progress(
            event_bus,
            "sea-g2p",
            "SEA-G2P",
            "completed",
            1.0,
            0,
            None,
            None,
        );
        Ok((lib_path, dict_path))
    }

    /// Ensure `MOSS-Audio-Tokenizer-Nano-ONNX` codec files are present locally (reusing `HF_HOME` cache if available).
    pub async fn ensure_moss_codec_runtime(
        &self,
        client: &reqwest::Client,
        settings: &Settings,
        event_bus: Option<&EventBus>,
    ) -> Result<PathBuf, AppError> {
        if let Some(found) = resolve_moss_codec_dir(settings) {
            return Ok(found);
        }
        let _guard = self.moss_codec_lock.lock().await;
        if let Some(found) = resolve_moss_codec_dir(settings) {
            return Ok(found);
        }
        if runtime_downloads_disabled() {
            return Err(AppError::Internal(
                "MOSS-Audio-Tokenizer-Nano-ONNX codec not found and runtime auto-download is disabled".into(),
            ));
        }

        let target_dir = settings.runtimes_dir().join("moss-codec");
        fs::create_dir_all(&target_dir)?;
        let endpoint = settings
            .hf_endpoint
            .as_deref()
            .unwrap_or("https://huggingface.co")
            .trim_end_matches('/');

        for fname in MOSS_CODEC_FILES {
            let dst = target_dir.join(fname);
            if dst.is_file() {
                continue;
            }
            let part = target_dir.join(format!("{fname}.{}.part", Uuid::new_v4().simple()));
            let url = format!("{endpoint}/{MOSS_CODEC_REPO}/resolve/main/{fname}");
            if let Err(err) = download_to_part(
                client,
                &url,
                &part,
                MAX_MOSS_CODEC_FILE_BYTES,
                None,
                event_bus,
                "moss-codec",
                "MOSS Audio Codec",
            )
            .await
            {
                let _ = fs::remove_file(&part);
                emit_runtime_progress(
                    event_bus,
                    "moss-codec",
                    "MOSS Audio Codec",
                    "failed",
                    0.0,
                    0,
                    None,
                    Some(&err.to_string()),
                );
                return Err(err);
            }
            fs::rename(&part, &dst)?;
        }

        emit_runtime_progress(
            event_bus,
            "moss-codec",
            "MOSS Audio Codec",
            "completed",
            1.0,
            0,
            None,
            None,
        );
        Ok(target_dir)
    }
}

fn runtime_downloads_disabled() -> bool {
    env::var("VOICE_STUDIO_DISABLE_RUNTIME_DOWNLOAD")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
}

fn env_non_empty(key: &str) -> Option<String> {
    env::var(key)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn safe_rel_path(raw: &Path) -> Option<PathBuf> {
    let mut clean = PathBuf::new();
    for comp in raw.components() {
        match comp {
            Component::Normal(seg) => clean.push(seg),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    (!clean.as_os_str().is_empty()).then_some(clean)
}

fn is_excluded_archive_path(path: &Path) -> bool {
    path.components().any(|comp| match comp {
        Component::Normal(seg) => {
            let low = seg.to_string_lossy().to_ascii_lowercase();
            low.ends_with(".dsym") || low == "dwarf" || low == "__macosx"
        }
        _ => false,
    })
}

fn is_ort_library_filename(name: &str) -> bool {
    let low = name.to_ascii_lowercase();
    low.contains("onnxruntime")
        && (low.ends_with(".dylib") || low.ends_with(".dll") || low.contains(".so"))
}

fn is_espeak_library_filename(name: &str) -> bool {
    let low = name.to_ascii_lowercase();
    if low.ends_with(".a") || low.ends_with(".lib") || low.ends_with(".py") {
        return false;
    }
    (low.starts_with("libespeak-ng") || low.starts_with("espeak-ng"))
        && (low.ends_with(".dylib") || low.ends_with(".dll") || low.contains(".so"))
}

fn remove_existing_ort_libs(dir: &Path) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file()
            && path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(is_ort_library_filename)
        {
            let _ = fs::remove_file(&path);
        }
    }
}

fn is_zip_symlink(unix_mode: Option<u32>) -> bool {
    unix_mode.is_some_and(|m| (m & 0o170_000) == 0o120_000)
}

#[cfg(unix)]
fn set_shared_lib_executable(path: &Path) {
    use std::os::unix::fs::PermissionsExt;
    let low = path
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    if (low.ends_with(".dylib") || low.contains(".so"))
        && let Ok(meta) = fs::metadata(path)
    {
        let mut perms = meta.permissions();
        perms.set_mode(0o755);
        let _ = fs::set_permissions(path, perms);
    }
}

#[cfg(not(unix))]
fn set_shared_lib_executable(_path: &Path) {}

fn extract_ort_from_tgz(archive_path: &Path, stage_dir: &Path) -> Result<usize, AppError> {
    let file = File::open(archive_path)?;
    let decoder = GzDecoder::new(file);
    let mut archive = Archive::new(decoder);
    let mut count = 0usize;

    let entries = archive
        .entries()
        .map_err(|e| AppError::Internal(format!("Failed to read ORT tgz archive: {e}")))?;
    for entry_res in entries {
        let mut entry = entry_res
            .map_err(|e| AppError::Internal(format!("Corrupt ORT tgz entry: {e}")))?;
        if !entry.header().entry_type().is_file() {
            continue;
        }
        let path = entry
            .path()
            .map_err(|e| AppError::Internal(format!("Invalid ORT tgz entry path: {e}")))?
            .into_owned();
        if is_excluded_archive_path(&path) {
            continue;
        }
        let Some(fname) = path.file_name().and_then(|n| n.to_str()).map(str::to_string) else {
            continue;
        };
        if !is_ort_library_filename(&fname) {
            continue;
        }
        let dst = stage_dir.join(&fname);
        let mut out = File::create(&dst)?;
        io::copy(&mut entry, &mut out)?;
        drop(out);
        if fname.to_ascii_lowercase().ends_with(".dylib") && is_macho_dsym(&dst) {
            let _ = fs::remove_file(&dst);
            continue;
        }
        set_shared_lib_executable(&dst);
        count += 1;
    }
    Ok(count)
}

fn extract_ort_from_zip(archive_path: &Path, stage_dir: &Path) -> Result<usize, AppError> {
    let file = File::open(archive_path)?;
    let mut archive = ZipArchive::new(file)
        .map_err(|e| AppError::Internal(format!("Failed to open ORT zip archive: {e}")))?;
    let mut count = 0usize;

    for idx in 0..archive.len() {
        let mut entry = archive
            .by_index(idx)
            .map_err(|e| AppError::Internal(format!("Corrupt ORT zip entry: {e}")))?;
        if entry.is_dir() || is_zip_symlink(entry.unix_mode()) {
            continue;
        }
        let name = entry
            .name()
            .map_err(|e| AppError::Internal(format!("Invalid ORT zip entry name: {e}")))?
            .into_owned();
        if is_excluded_archive_path(Path::new(&name)) {
            continue;
        }
        let Some(fname) = Path::new(&name)
            .file_name()
            .and_then(|n| n.to_str())
            .map(str::to_string)
        else {
            continue;
        };
        if !is_ort_library_filename(&fname) {
            continue;
        }
        let dst = stage_dir.join(&fname);
        let mut out = File::create(&dst)?;
        io::copy(&mut entry, &mut out)?;
        drop(out);
        if fname.to_ascii_lowercase().ends_with(".dylib") && is_macho_dsym(&dst) {
            let _ = fs::remove_file(&dst);
            continue;
        }
        set_shared_lib_executable(&dst);
        count += 1;
    }
    Ok(count)
}

fn extract_espeak_from_wheel(
    wheel_path: &Path,
    stage_dir: &Path,
) -> Result<(bool, bool), AppError> {
    let file = File::open(wheel_path)?;
    let mut archive = ZipArchive::new(file)
        .map_err(|e| AppError::Internal(format!("Failed to open espeakng-loader wheel: {e}")))?;
    let mut has_lib = false;
    let mut has_data = false;

    for idx in 0..archive.len() {
        let mut entry = archive
            .by_index(idx)
            .map_err(|e| AppError::Internal(format!("Corrupt wheel entry: {e}")))?;
        if entry.is_dir() || is_zip_symlink(entry.unix_mode()) {
            continue;
        }
        let raw_name = entry
            .name()
            .map_err(|e| AppError::Internal(format!("Invalid wheel entry name: {e}")))?
            .into_owned();
        let normalized = raw_name.replace('\\', "/");
        if is_excluded_archive_path(Path::new(&normalized)) {
            continue;
        }

        if let Some(marker_idx) = normalized.find("espeak-ng-data/") {
            let tail = &normalized[marker_idx + "espeak-ng-data/".len()..];
            if tail.is_empty() {
                continue;
            }
            let rel = safe_rel_path(Path::new(tail)).ok_or_else(|| {
                AppError::Internal(format!(
                    "Unsafe path traversal entry in espeak-ng wheel: {raw_name}"
                ))
            })?;
            let dst = stage_dir.join("espeak-ng-data").join(rel);
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent)?;
            }
            let mut out = File::create(&dst)?;
            io::copy(&mut entry, &mut out)?;
            has_data = true;
            continue;
        }

        let Some(fname) = Path::new(&normalized)
            .file_name()
            .and_then(|n| n.to_str())
            .map(str::to_string)
        else {
            continue;
        };
        if is_espeak_library_filename(&fname) {
            let dst = stage_dir.join(&fname);
            let mut out = File::create(&dst)?;
            io::copy(&mut entry, &mut out)?;
            drop(out);
            set_shared_lib_executable(&dst);
            has_lib = true;
        }
    }
    Ok((has_lib, has_data))
}

fn move_dir_entries(src_dir: &Path, dst_dir: &Path) -> Result<(), AppError> {
    fs::create_dir_all(dst_dir)?;
    for entry in fs::read_dir(src_dir)? {
        let entry = entry?;
        let src = entry.path();
        let dst = dst_dir.join(entry.file_name());
        if src.is_dir() {
            if dst.exists() {
                fs::remove_dir_all(&dst)?;
            }
            fs::rename(&src, &dst)?;
        } else {
            if dst.exists() {
                let _ = fs::remove_file(&dst);
            }
            fs::rename(&src, &dst)?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn download_to_part(
    client: &reqwest::Client,
    url: &str,
    part_path: &Path,
    max_bytes: u64,
    expected_sha256: Option<&str>,
    event_bus: Option<&EventBus>,
    runtime_key: &str,
    runtime_label: &str,
) -> Result<u64, AppError> {
    let resp = client
        .get(url)
        .header(USER_AGENT, "voice-studio-engine")
        .send()
        .await
        .map_err(|e| AppError::Internal(format!("Runtime download failed ({url}): {e}")))?;
    if !resp.status().is_success() {
        return Err(AppError::Internal(format!(
            "Runtime download returned HTTP {} for {url}",
            resp.status()
        )));
    }
    let total_bytes = resp.content_length();
    if let Some(len) = total_bytes
        && len > max_bytes
    {
        return Err(AppError::Internal(format!(
            "Runtime archive exceeds maximum allowed size ({len} > {max_bytes} bytes)"
        )));
    }

    emit_runtime_progress(
        event_bus,
        runtime_key,
        runtime_label,
        "downloading",
        0.0,
        0,
        total_bytes,
        None,
    );

    let mut file = File::create(part_path)?;
    let mut stream = resp.bytes_stream();
    let mut downloaded = 0_u64;
    let mut last_emit = Instant::now();
    while let Some(chunk_res) = stream.next().await {
        let chunk = chunk_res
            .map_err(|e| AppError::Internal(format!("Runtime stream error ({url}): {e}")))?;
        downloaded = downloaded.saturating_add(chunk.len() as u64);
        if downloaded > max_bytes {
            drop(file);
            let _ = fs::remove_file(part_path);
            return Err(AppError::Internal(format!(
                "Runtime archive exceeded maximum allowed size ({max_bytes} bytes)"
            )));
        }
        if let Err(err) = file.write_all(&chunk) {
            drop(file);
            let _ = fs::remove_file(part_path);
            return Err(err.into());
        }
        if last_emit.elapsed() >= Duration::from_millis(150) {
            let progress = total_bytes
                .filter(|&t| t > 0)
                .map_or(0.0, |t| (downloaded as f64 / t as f64) * 0.9);
            emit_runtime_progress(
                event_bus,
                runtime_key,
                runtime_label,
                "downloading",
                progress,
                downloaded,
                total_bytes,
                None,
            );
            last_emit = Instant::now();
        }
    }
    file.flush()?;
    drop(file);

    emit_runtime_progress(
        event_bus,
        runtime_key,
        runtime_label,
        "downloading",
        0.9,
        downloaded,
        total_bytes.or(Some(downloaded)),
        None,
    );

    if let Some(expected) = expected_sha256
        && !expected.trim().is_empty()
        && !verify_file_sha256(part_path, expected)
    {
        let _ = fs::remove_file(part_path);
        return Err(AppError::Internal(format!(
            "SHA-256 verification failed for downloaded runtime {url}"
        )));
    }
    Ok(downloaded)
}

fn host_ort_patterns() -> Result<(&'static [&'static str], bool, &'static str), AppError> {
    let os = env::consts::OS;
    let arch = env::consts::ARCH;
    match (os, arch) {
        ("macos", "aarch64") => Ok((
            &["onnxruntime-osx-arm64-", "onnxruntime-osx-universal2-"],
            false,
            "osx-arm64",
        )),
        ("macos", "x86_64") => Ok((
            &["onnxruntime-osx-x86_64-", "onnxruntime-osx-universal2-"],
            false,
            "osx-x86_64",
        )),
        ("windows", "x86_64") => Ok((&["onnxruntime-win-x64-"], true, "win-x64")),
        ("windows", "aarch64") => Ok((&["onnxruntime-win-arm64-"], true, "win-arm64")),
        ("linux", "x86_64") => Ok((&["onnxruntime-linux-x64-"], false, "linux-x64")),
        ("linux", "aarch64") => Ok((&["onnxruntime-linux-aarch64-"], false, "linux-aarch64")),
        _ => Err(AppError::Internal(format!(
            "No automatic ONNX Runtime download mapping for {os}/{arch}"
        ))),
    }
}

async fn resolve_ort_download_spec(
    client: &reqwest::Client,
) -> Result<(String, Option<String>, bool), AppError> {
    if let Some(url) = env_non_empty("VOICE_STUDIO_ORT_ARCHIVE_URL") {
        let is_zip = url.to_ascii_lowercase().ends_with(".zip");
        let sha = env_non_empty("VOICE_STUDIO_ORT_ARCHIVE_SHA256");
        return Ok((url, sha, is_zip));
    }

    let (prefixes, is_zip, fallback_plat) = host_ort_patterns()?;
    let ext = if is_zip { ".zip" } else { ".tgz" };
    if let Ok(resp) = client
        .get("https://api.github.com/repos/microsoft/onnxruntime/releases/latest")
        .header(USER_AGENT, "voice-studio-engine")
        .timeout(Duration::from_secs(20))
        .send()
        .await
        && resp.status().is_success()
        && let Ok(json) = resp.json::<Value>().await
        && let Some(assets) = json.get("assets").and_then(Value::as_array)
    {
        for prefix in prefixes {
            if let Some(asset) = assets.iter().find(|a| {
                let name = a
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_ascii_lowercase();
                name.starts_with(prefix)
                    && name.ends_with(ext)
                    && !name.contains("-gpu")
                    && !name.contains("-training")
                    && !name.contains("-static")
                    && !name.contains("-directml")
                    && !name.ends_with(".sha256")
                    && !name.ends_with(".asc")
            }) && let Some(url) = asset.get("browser_download_url").and_then(Value::as_str)
            {
                let sha = asset
                    .get("digest")
                    .and_then(Value::as_str)
                    .and_then(|d| d.strip_prefix("sha256:"))
                    .map(str::to_string);
                return Ok((url.to_string(), sha, is_zip));
            }
        }
    }

    let fallback_url = format!(
        "https://github.com/microsoft/onnxruntime/releases/download/v{ORT_FALLBACK_VERSION}/onnxruntime-{fallback_plat}-{ORT_FALLBACK_VERSION}{ext}"
    );
    Ok((fallback_url, None, is_zip))
}

fn espeak_wheel_matches_host(filename: &str) -> bool {
    let low = filename.to_ascii_lowercase();
    if !low.ends_with(".whl") {
        return false;
    }
    match (env::consts::OS, env::consts::ARCH) {
        ("macos", "aarch64") => {
            low.contains("macosx") && (low.contains("arm64") || low.contains("universal2"))
        }
        ("macos", "x86_64") => {
            low.contains("macosx") && (low.contains("x86_64") || low.contains("universal2"))
        }
        ("windows", "x86_64") => low.contains("win_amd64"),
        ("windows", "aarch64") => low.contains("win_arm64"),
        ("linux", "x86_64") => low.contains("linux") && low.contains("x86_64"),
        ("linux", "aarch64") => low.contains("linux") && low.contains("aarch64"),
        _ => false,
    }
}

async fn resolve_espeak_download_spec(
    client: &reqwest::Client,
) -> Result<(String, Option<String>), AppError> {
    if let Some(url) = env_non_empty("VOICE_STUDIO_ESPEAK_WHEEL_URL") {
        let sha = env_non_empty("VOICE_STUDIO_ESPEAK_WHEEL_SHA256");
        return Ok((url, sha));
    }

    let resp = client
        .get("https://pypi.org/pypi/espeakng-loader/json")
        .header(USER_AGENT, "voice-studio-engine")
        .timeout(Duration::from_secs(20))
        .send()
        .await
        .map_err(|e| AppError::Internal(format!("Failed to query PyPI for espeakng-loader: {e}")))?;
    if !resp.status().is_success() {
        return Err(AppError::Internal(format!(
            "PyPI espeakng-loader lookup returned HTTP {}",
            resp.status()
        )));
    }
    let meta: Value = resp
        .json()
        .await
        .map_err(|e| AppError::Internal(format!("Invalid PyPI JSON for espeakng-loader: {e}")))?;
    let urls = meta
        .get("urls")
        .and_then(Value::as_array)
        .ok_or_else(|| AppError::Internal("PyPI espeakng-loader metadata missing urls[]".into()))?;
    let item = urls
        .iter()
        .find(|u| {
            u.get("packagetype").and_then(Value::as_str) == Some("bdist_wheel")
                && u.get("filename")
                    .and_then(Value::as_str)
                    .is_some_and(espeak_wheel_matches_host)
        })
        .ok_or_else(|| {
            AppError::Internal(format!(
                "No compatible espeakng-loader wheel found for {}/{}",
                env::consts::OS,
                env::consts::ARCH
            ))
        })?;
    let url = item
        .get("url")
        .and_then(Value::as_str)
        .ok_or_else(|| AppError::Internal("Selected espeakng-loader wheel missing url".into()))?;
    let sha = item
        .get("digests")
        .and_then(|d| d.get("sha256"))
        .and_then(Value::as_str)
        .map(str::to_string);
    Ok((url.to_string(), sha))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn espeak_library_filename_matches_versioned_and_rejects_unrelated() {
        assert!(is_espeak_library_filename("libespeak-ng.dylib"));
        assert!(is_espeak_library_filename("libespeak-ng.1.52.0.1.dylib"));
        assert!(is_espeak_library_filename("libespeak-ng.so.1.1.52"));
        assert!(is_espeak_library_filename("espeak-ng.dll"));
        assert!(is_espeak_library_filename("libespeak-ng.dll"));
        assert!(!is_espeak_library_filename("libespeak-ng.a"));
        assert!(!is_espeak_library_filename("espeak-ng.lib"));
        assert!(!is_espeak_library_filename("loader.py"));
        assert!(!is_espeak_library_filename("libonnxruntime.dylib"));
    }

    #[test]
    fn extract_ort_from_tgz_skips_macos_dsym_entries() {
        use flate2::Compression;
        use flate2::write::GzEncoder;

        let root = env::temp_dir().join(format!("vs_ort_tgz_{}", Uuid::new_v4().simple()));
        let stage_dir = root.join("stage");
        fs::create_dir_all(&stage_dir).unwrap();
        let tgz_path = root.join("ort.tgz");

        let dylib_hdr: [u8; 16] = [
            0xcf, 0xfa, 0xed, 0xfe, 0, 0, 0, 0, 0, 0, 0, 0, 6, 0, 0, 0,
        ];
        let dsym_hdr: [u8; 16] = [
            0xcf, 0xfa, 0xed, 0xfe, 0, 0, 0, 0, 0, 0, 0, 0, 10, 0, 0, 0,
        ];

        {
            let file = File::create(&tgz_path).unwrap();
            let enc = GzEncoder::new(file, Compression::default());
            let mut builder = tar::Builder::new(enc);

            let mut h1 = tar::Header::new_gnu();
            h1.set_size(dylib_hdr.len() as u64);
            h1.set_mode(0o755);
            h1.set_cksum();
            builder
                .append_data(
                    &mut h1,
                    "onnxruntime-osx-arm64-1.32.0/lib/libonnxruntime.1.32.0.dylib",
                    &dylib_hdr[..],
                )
                .unwrap();

            let mut h2 = tar::Header::new_gnu();
            h2.set_size(dsym_hdr.len() as u64);
            h2.set_mode(0o644);
            h2.set_cksum();
            builder
                .append_data(
                    &mut h2,
                    "onnxruntime-osx-arm64-1.32.0/lib/libonnxruntime.1.32.0.dylib.dSYM/Contents/Resources/DWARF/libonnxruntime.1.32.0.dylib",
                    &dsym_hdr[..],
                )
                .unwrap();

            builder.into_inner().unwrap().finish().unwrap();
        }

        let extracted = extract_ort_from_tgz(&tgz_path, &stage_dir).unwrap();
        assert_eq!(extracted, 1);
        let out_lib = stage_dir.join("libonnxruntime.1.32.0.dylib");
        assert_eq!(fs::read(&out_lib).unwrap(), dylib_hdr);
        assert!(!is_macho_dsym(&out_lib));

        let _ = fs::remove_dir_all(&root);
    }
}
